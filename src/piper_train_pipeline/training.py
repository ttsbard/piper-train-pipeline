"""Run-scoped Piper fine-tuning, fixed splits and complete Lightning resume."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .common import PipelineError, load_config, read_json, safe_id, sha256, utc_now, write_json
from .settings import Settings
from .timing_integration import timed_cli, update_current, finish_current


def resolve_checkpoint(run: Path, selector: str) -> Path:
    run = run.resolve()
    base = run / "checkpoints"
    if selector == "last":
        candidates = [base / "last.ckpt", base / "periodic/last.ckpt"]
        # Metadata is saved with each object. Compare trainer steps, not timestamps
        # or checkpoints from any other run. Incomplete files are never selected.
        complete = []
        for candidate in candidates:
            meta_path = candidate.with_suffix(".ckpt.meta.json")
            check_path = candidate.with_suffix(".ckpt.sha256")
            if candidate.is_file() and check_path.is_file():
                if sha256(candidate) == check_path.read_text(encoding="utf-8").strip():
                    step = read_json(meta_path).get("global_step", -1) if meta_path.exists() else -1
                    complete.append((step, candidate))
        if not complete:
            raise PipelineError(f"Нет целого last checkpoint у {run}. Выберите проверенный периодический файл явно.")
        path = max(complete, key=lambda pair: pair[0])[1]
    elif selector == "best":
        index = run / "checkpoint_index.json"
        if not index.is_file() or not read_json(index).get("best"):
            raise PipelineError(f"Нет best checkpoint у {run}. Выберите --checkpoint last или явный файл этого run.")
        path = run / read_json(index)["best"]
    else:
        path = Path(selector)
        if not path.is_absolute():
            path = run / path
    path = path.resolve()
    if not path.is_relative_to(base.resolve()):
        raise PipelineError("Checkpoint должен принадлежать checkpoints/ выбранного run.")
    if not path.is_file() or path.stat().st_size == 0:
        raise PipelineError(f"Нет целого checkpoint: {path}. Выберите явный существующий файл этого run.")
    checksum_path = path.with_suffix(path.suffix + ".sha256")
    if not checksum_path.is_file() or checksum_path.read_text(encoding="utf-8").strip() != sha256(path):
        raise PipelineError(f"Checkpoint не прошёл SHA256: {path}. Выберите другой целый checkpoint этого run.")
    return path


def split_signature(dataset: Path) -> str:
    return hashlib.sha256("".join(sha256(dataset / "splits" / f"{name}.txt")
                                  for name in ("train", "val", "test")).encode()).hexdigest()


def validated_dataset(dataset: Path) -> tuple[dict, str]:
    from .datasets import dataset_fingerprint
    report_path = dataset / "reports/validation.json"
    if not report_path.is_file():
        raise PipelineError(f"Сначала проверьте датасет: python scripts/04_validate_dataset.py --dataset {dataset}")
    report = read_json(report_path)
    if read_json(dataset / "manifest.json").get("status") != "ready":
        raise PipelineError("Датасет не помечен ready. Завершите подготовку и проверку.")
    fingerprint = dataset_fingerprint(dataset)
    if not report.get("valid") or report.get("dataset_fingerprint") != fingerprint:
        raise PipelineError("Датасет изменён или не прошёл проверку. Повторите 04_validate_dataset.py.")
    return report, fingerprint


def update_state(run: Path, state: str, **fields) -> None:
    item = read_json(run / "run.json")
    item.update(state=state, updated_at=utc_now(), **fields)
    write_json(run / "run.json", item)


def start_dashboard(settings: Settings, run: Path) -> str:
    """One TensorBoard per run, readiness checked by listening socket."""
    state_path = run / "tensorboard.json"
    host = settings.get("TENSORBOARD_HOST", "127.0.0.1")
    probe_host = "127.0.0.1" if host == "0.0.0.0" else host
    if state_path.exists():
        previous = read_json(state_path)
        # PID must still belong to this TensorBoard, not an unrelated reused port.
        try:
            with socket.create_connection((probe_host, previous["port"]), timeout=.4):
                import urllib.request
                with urllib.request.urlopen(f"http://{probe_host}:{previous['port']}/data/logdir", timeout=2) as response:
                    if str((run / 'logs').resolve()).replace('\\', '/') in response.read().decode().replace('\\\\', '/'):
                        return previous["url"]
        except (OSError, ValueError):
            pass
    port = int(settings.get("TENSORBOARD_PORT", "6006"))
    for candidate in range(port, port + 30):
        try:
            with socket.socket() as sock:
                sock.bind((host, candidate))
            port = candidate
            break
        except OSError:
            continue
    else:
        raise PipelineError("Нет свободного порта TensorBoard в диапазоне +30 от TENSORBOARD_PORT.")
    log = (run / "logs/tensorboard-process.log").open("a", encoding="utf-8")
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", str(run / "logs"),
                                "--host", host, "--port", str(port)], stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, **kwargs)
    log.close()
    url = f"http://{probe_host}:{port}"
    for _ in range(100):
        if process.poll() is not None:
            raise PipelineError(f"TensorBoard завершился; смотрите {run / 'logs/tensorboard-process.log'}")
        try:
            with socket.create_connection((probe_host, port), timeout=.2):
                write_json(state_path, {"pid": process.pid, "port": port, "url": url, "logdir": str(run / "logs")})
                return url
        except OSError:
            time.sleep(.1)
    process.terminate()
    raise PipelineError("TensorBoard не открыл порт за 10 секунд; см. tensorboard-process.log.")


def process_command(pid: int) -> str | None:
    if os.name == "nt":
        command = f"Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}' | Select-Object -ExpandProperty CommandLine"
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        result = subprocess.run(["ps", "-p", str(int(pid)), "-o", "args="], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None


def stop_dashboard(run: Path) -> None:
    state_path = run / "tensorboard.json"
    if not state_path.exists():
        print("Нет сохранённого процесса TensorBoard.")
        return
    item = read_json(state_path)
    command = process_command(item["pid"])
    if command:
        if "tensorboard.main" not in command or str(run / "logs") not in command:
            raise PipelineError("PID уже не принадлежит TensorBoard этого run; процесс не остановлен.")
        os.kill(item["pid"], signal.SIGTERM)
    state_path.unlink()
    print("TensorBoard остановлен.")


def _fit(run: Path, config: dict, checkpoint: Path, *, resume: bool) -> None:
    """Heavy imports only after inputs and interpreter have been checked."""
    import inspect
    import torch
    from lightning.pytorch import Trainer, seed_everything
    from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import TensorBoardLogger
    from lightning.pytorch.plugins.io import TorchCheckpointIO
    from torch.utils.data import Subset
    from piper.train.vits.dataset import VitsDataModule
    from piper.train.vits.lightning import VitsModel
    from .compat.checkpoints import load_checkpoint
    from .datasets import read_metadata

    dataset = Path(config["dataset_path"])
    parameters = config["parameters"]
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    seed_everything(parameters["seed"], workers=True)
    original = load_checkpoint(checkpoint, map_location="cpu")
    update_current(start_global_step=original.get("global_step", 0) if resume else 0,
                   end_global_step=original.get("global_step", 0) if resume else 0)
    allowed = inspect.signature(VitsModel.__init__).parameters
    hparams = {k: v for k, v in original.get("hyper_parameters", {}).items()
               if k in allowed and k not in ("dataset", "kwargs", "self")}
    # Original checkpoint counters/optimizers are used ONLY for an explicit resume.
    for transient in ("warmstart_ckpt", "vocoder_warmstart_ckpt"):
        hparams.pop(transient, None)
    hparams.update(batch_size=parameters["batch_size"], learning_rate=parameters["learning_rate"],
                   learning_rate_d=parameters["learning_rate_d"])
    if "mos_metric" in allowed:
        hparams["mos_metric"] = None  # no hidden model download for validation
    model = VitsModel(**hparams)
    model.load_state_dict(original["state_dict"], strict=True)
    if model.hparams.sample_rate != parameters["sample_rate"] or model.hparams.num_speakers != 1:
        raise PipelineError("MVP требует single-speaker checkpoint с sample_rate эксперимента.")

    class FixedData(VitsDataModule):
        def setup(self, stage):
            super().setup(stage)
            full = self.train_dataset.dataset
            rows = read_metadata(dataset)
            by_id = {row[0]: index for index, row in enumerate(rows)}
            sets = {}
            used = set()
            for name in ("train", "val", "test"):
                ids = (dataset / "splits" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
                if not ids or any(item not in by_id or item in used for item in ids):
                    raise PipelineError("Некорректный сохранённый split.")
                used.update(ids)
                sets[name] = Subset(full, [by_id[item] for item in ids])
            if used != set(by_id) or len(full) != len(rows):
                raise PipelineError("Preprocessing/split потерял записи датасета.")
            self.train_dataset, self.val_dataset, self.test_dataset = sets["train"], sets["val"], sets["test"]

    phonemes = run / "phoneme_id_map.json"
    if not phonemes.exists():
        write_json(phonemes, read_json(Path(config["base_config"]))["phoneme_id_map"])
    model_keys = ("num_symbols", "sample_rate", "filter_length", "hop_length", "win_length", "segment_size")
    data = FixedData(csv_path=dataset / "metadata.csv", audio_dir=dataset / "wavs",
                     cache_dir=Path(config["cache_path"]), config_path=run / "config.json",
                     voice_name=config["voice_id"], espeak_voice=parameters["espeak_voice"],
                     batch_size=parameters["batch_size"], num_workers=parameters["num_workers"],
                     phonemes_path=phonemes, trim_silence=parameters.get("trim_silence", False),
                     num_test_examples=1, **{k: model.hparams[k] for k in model_keys})

    class AtomicCheckpointIO(TorchCheckpointIO):
        def save_checkpoint(self, checkpoint, path, storage_options=None):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            torch.save(checkpoint, tmp)
            checksum = sha256(tmp)
            os.replace(tmp, path)
            check = path.with_suffix(path.suffix + ".sha256")
            check_tmp = check.with_name(check.name + ".part")
            check_tmp.write_text(checksum + "\n", encoding="utf-8")
            os.replace(check_tmp, check)
            write_json(path.with_suffix(".ckpt.meta.json"), {
                "global_step": checkpoint.get("global_step", 0), "epoch": checkpoint.get("epoch", 0),
            })
            for callback_state in checkpoint.get("callbacks", {}).values():
                best_path = callback_state.get("best_model_path") if isinstance(callback_state, dict) else None
                if best_path and Path(best_path).parent == run / "checkpoints":
                    score = callback_state.get("best_model_score")
                    write_json(run / "checkpoint_index.json", {
                        "best": str(Path(best_path).relative_to(run)),
                        "monitor": parameters.get("monitor", "val_loss"),
                        "score": float(score) if score is not None else None,
                    })

        def remove_checkpoint(self, path):
            super().remove_checkpoint(path)
            Path(str(path) + ".sha256").unlink(missing_ok=True)
            Path(str(path) + ".meta.json").unlink(missing_ok=True)

    best = ModelCheckpoint(dirpath=run / "checkpoints", filename="best-{epoch:04d}-{step}",
                           monitor=parameters.get("monitor", "val_loss"), mode=parameters.get("monitor_mode", "min"),
                           save_top_k=parameters.get("keep_best", 3), save_last=True,
                           auto_insert_metric_name=False)
    periodic = ModelCheckpoint(dirpath=run / "checkpoints/periodic", filename="step-{step:09d}",
                               monitor="checkpoint_step", mode="max",
                               every_n_train_steps=parameters["checkpoint_every_steps"],
                               save_top_k=parameters.get("keep_periodic", 3), save_last=True,
                               auto_insert_metric_name=False, save_on_train_epoch_end=False)

    class StateCallback(Callback):
        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            update_state(run, "running", global_step=trainer.global_step, epoch=trainer.current_epoch)
            update_current(end_global_step=trainer.global_step)
            model.log("checkpoint_step", float(trainer.global_step), on_step=True, on_epoch=False, logger=False)

        def on_validation_end(self, trainer, model):
            write_json(run / "checkpoint_index.json", {
                "best": str(Path(best.best_model_path).relative_to(run)) if best.best_model_path else None,
                "monitor": best.monitor,
                "score": float(best.best_model_score) if best.best_model_score is not None else None,
            })

        def on_exception(self, trainer, model, exception):
            # At a clean Python exception boundary, retain full optimizer and loop state.
            if trainer.global_step:
                try:
                    trainer.save_checkpoint(run / "checkpoints/last.ckpt")
                except Exception as save_error:
                    print(f"Не удалось сохранить аварийный checkpoint: {save_error}", file=sys.stderr)

    callbacks = [StateCallback(), best, periodic, LearningRateMonitor(logging_interval="step")]
    options = {k: parameters[k] for k in ("limit_train_batches", "limit_val_batches", "num_sanity_val_steps")
               if k in parameters}
    device = config["device"]
    if device == "auto":
        device = "gpu" if torch.cuda.is_available() else "cpu"
    logger = TensorBoardLogger(save_dir=str(run / "logs"), name="", version="events")
    trainer = Trainer(accelerator=device, devices=1, max_epochs=parameters["max_epochs"],
                      max_steps=parameters.get("max_steps", -1), default_root_dir=str(run),
                      callbacks=callbacks, logger=logger, plugins=[AtomicCheckpointIO()],
                      log_every_n_steps=1, deterministic=False, **options)
    # Full restore uses the immutable checkpoint of THIS run, never the base counters.
    trainer.fit(model, datamodule=data, ckpt_path=str(checkpoint) if resume else None)
    trainer.save_checkpoint(run / "checkpoints/last.ckpt")
    write_json(run / "checkpoint_index.json", {
        "best": str(Path(best.best_model_path).relative_to(run)) if best.best_model_path else None,
        "monitor": best.monitor,
        "score": float(best.best_model_score) if best.best_model_score is not None else None,
    })
    update_state(run, "interrupted" if trainer.interrupted else "completed",
                 global_step=trainer.global_step, epoch=trainer.current_epoch)
    update_current(end_global_step=trainer.global_step)
    if trainer.interrupted:
        finish_current("interrupted", exit_code=130)


def execute(settings: Settings, run: Path, config: dict, checkpoint: Path, *, resume: bool) -> None:
    update_current(run_id=run.name, experiment_id=config["experiment_id"],
                   dataset_id=Path(config["dataset_path"]).name,
                   dataset_fingerprint=config["dataset_fingerprint"])
    lock = run / ".running"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise PipelineError(f"Запуск уже занят или оставил lock: {lock}. Проверьте PID в файле; --clear-stale-lock снимает только неактивный lock.")
    with os.fdopen(descriptor, "w") as out:
        out.write(str(os.getpid()))
    class Tee:
        def __init__(self, stream, log): self.stream, self.log = stream, log
        def write(self, text): self.stream.write(text); self.log.write(text); self.log.flush()
        def flush(self): self.stream.flush(); self.log.flush()
        def isatty(self): return False
        @property
        def encoding(self): return "utf-8"
    original_out, original_err = sys.stdout, sys.stderr
    log = (run / "logs/train.log").open("a", encoding="utf-8")
    try:
        sys.stdout, sys.stderr = Tee(original_out, log), Tee(original_err, log)
        update_state(run, "starting", pid=os.getpid())
        if config["parameters"].get("tensorboard", True):
            url = start_dashboard(settings, run)
            update_state(run, "starting", tensorboard_url=url)
            print(f"TensorBoard: {url}", flush=True)
        print(f"RUN: {run}\nRESUME: python scripts/06_resume.py --run \"{run}\" --checkpoint last", flush=True)
        update_state(run, "running")
        _fit(run, config, checkpoint, resume=resume)
    except KeyboardInterrupt:
        update_state(run, "interrupted")
        raise
    except Exception as exc:
        update_state(run, "failed", error=str(exc))
        raise
    finally:
        sys.stdout, sys.stderr = original_out, original_err
        log.close()
        lock.unlink(missing_ok=True)


@timed_cli("train")
def main_train() -> None:
    parser = argparse.ArgumentParser(description="Новый Piper fine-tune + TensorBoard; счётчики начинаются с нуля")
    parser.add_argument("--dataset")
    parser.add_argument("--voice")
    parser.add_argument("--experiment")
    parser.add_argument("--run-id")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--base", choices=["irina", "ruslan", "dmitri"], default=None,
                        help="базовый русский чекпоинт: irina (жен., по умолчанию), ruslan или dmitri (муж.)")
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    from .models import piper_paths
    dataset = settings.dataset(args.dataset or settings.get("DEFAULT_DATASET", "my_voice-ru-v1"))
    _report, fingerprint = validated_dataset(dataset)
    manifest = read_json(dataset / "manifest.json")
    voice = safe_id(args.voice or manifest.get("voice_id") or dataset.name)
    if manifest.get("voice_id") and voice != manifest["voice_id"]:
        raise PipelineError("Выбранный voice_id отличается от manifest датасета.")
    experiment = safe_id(args.experiment or settings.get("DEFAULT_EXPERIMENT", "default"))
    parameters = load_config(settings.root / "configs/experiments" / f"{experiment}.yaml")
    for key in ("max_steps", "max_epochs", "batch_size"):
        if getattr(args, key) is not None: parameters[key] = getattr(args, key)
    if parameters["batch_size"] < 1 or parameters["checkpoint_every_steps"] < 1:
        raise PipelineError("batch_size и checkpoint_every_steps должны быть положительными.")
    if args.no_dashboard: parameters["tensorboard"] = False
    base, base_config = piper_paths(settings, download=(not args.dry_run and settings.boolean("AUTO_DOWNLOAD_MODELS", True)),
                                    base_name=args.base)
    config = {"voice_id": voice, "experiment_id": experiment, "dataset_path": str(dataset),
              "dataset_fingerprint": fingerprint, "split_signature": split_signature(dataset),
              "parameters": parameters, "base_checkpoint": str(base), "base_checkpoint_sha256": sha256(base),
              "base_config": str(base_config), "base_config_sha256": sha256(base_config),
              "device": args.device or settings.get("TRAIN_DEVICE", "auto"),
              "cache_path": str(settings.path("CACHE_DIR", "cache") / "piper" / fingerprint / hashlib.sha256(json.dumps(parameters,sort_keys=True).encode()).hexdigest()[:12])}
    run_id = safe_id(args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    run = settings.path("RUNS_DIR", "runs") / voice / experiment / run_id
    if run.exists(): raise PipelineError(f"Run уже существует: {run}. Для продолжения используйте 06_resume.py.")
    if args.dry_run:
        print(json.dumps({"run_path": str(run), **config}, indent=2, ensure_ascii=False))
        return
    run.mkdir(parents=True)
    (run / "logs").mkdir()
    write_json(run / "resolved_config.yaml", config)  # JSON is a YAML subset, readable without PyYAML.
    write_json(run / "run.json", {"schema_version": 1, "run_id": run_id, "voice_id": voice,
                                  "experiment_id": experiment, "dataset_fingerprint": fingerprint,
                                  "state": "created", "created_at": utc_now(),
                                  "resolved_config_sha256": sha256(run / "resolved_config.yaml"),
                                  "versions": {name: importlib.metadata.version(name) for name in ("piper-tts", "torch", "lightning")}})
    execute(settings, run, config, base, resume=False)


@timed_cli("resume")
def main_resume() -> None:
    parser = argparse.ArgumentParser(description="Восстановить полное состояние выбранного Piper run")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", default="last")
    parser.add_argument("--max-steps", type=int, help="Новый общий предел global_step, не число дополнительных шагов")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--checkpoint-every-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-dashboard", action="store_true")
    parser.add_argument("--clear-stale-lock", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    run = args.run if args.run.is_absolute() else settings.root / args.run
    run = run.resolve()
    if args.stop_dashboard:
        stop_dashboard(run)
        return
    meta = read_json(run / "run.json")
    if sha256(run / "resolved_config.yaml") != meta["resolved_config_sha256"]:
        raise PipelineError("Сохранённая конфигурация run изменена. Создайте новый fine-tune.")
    config = read_json(run / "resolved_config.yaml")
    if read_json(Path(config["dataset_path"]) / "manifest.json").get("voice_id") != config["voice_id"]:
        raise PipelineError("voice_id в manifest датасета изменён; требуется новый run.")
    _report, fingerprint = validated_dataset(Path(config["dataset_path"]))
    if fingerprint != config["dataset_fingerprint"] or split_signature(Path(config["dataset_path"])) != config["split_signature"]:
        raise PipelineError("Данные или split изменились; продолжение этого run запрещено.")
    if args.clear_stale_lock and (run / ".running").exists():
        pid = int((run / ".running").read_text())
        if process_command(pid): raise PipelineError(f"Процесс {pid} ещё существует; lock сохранён.")
        (run / ".running").unlink()
    checkpoint = resolve_checkpoint(run, args.checkpoint)
    for key in ("max_steps", "max_epochs", "num_workers", "checkpoint_every_steps"):
        if getattr(args, key) is not None: config["parameters"][key] = getattr(args, key)
    if config["parameters"]["num_workers"] < 0 or config["parameters"]["checkpoint_every_steps"] < 1:
        raise PipelineError("num_workers должен быть >= 0, а checkpoint_every_steps >= 1.")
    if args.dry_run:
        print(json.dumps({"run_path": str(run), "checkpoint": str(checkpoint), "config": config}, indent=2, ensure_ascii=False))
        return
    if any(getattr(args, k) is not None for k in ("max_steps", "max_epochs", "num_workers", "checkpoint_every_steps")):
        history = read_json(run / "resume_history.json") if (run / "resume_history.json").exists() else []
        history.append({"at": utc_now(), "checkpoint": str(checkpoint), "max_steps": config["parameters"]["max_steps"],
                        "max_epochs": config["parameters"]["max_epochs"],
                        "num_workers": config["parameters"]["num_workers"],
                        "checkpoint_every_steps": config["parameters"]["checkpoint_every_steps"]})
        write_json(run / "resume_history.json", history)
    execute(settings, run, config, checkpoint, resume=True)
