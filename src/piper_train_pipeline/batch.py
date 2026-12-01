"""Sequential queue of independent voices, with resumable item statuses."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

from .common import PipelineError, read_json, safe_id, utc_now, write_json
from .settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Очередь отдельных голосов: генерация, проверка и обучение")
    parser.add_argument("--voices", required=True, help="voice_id через запятую")
    parser.add_argument("--experiment", default="default")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dataset-suffix", default="ru-v1")
    parser.add_argument("--state-file", type=Path, default=Path(".work/batch-state.json"))
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.jobs != 1: raise PipelineError("MVP выполняет очередь последовательно: --jobs 1.")
    voices = [safe_id(item.strip()) for item in args.voices.split(",")]
    if len(set(voices)) != len(voices): raise PipelineError("Повторяющиеся voice_id в очереди.")
    settings = Settings()
    state_file = args.state_file if args.state_file.is_absolute() else settings.root / args.state_file
    experiment = safe_id(args.experiment)
    suffix = safe_id(args.dataset_suffix)
    signature = {"voices": voices, "experiment": experiment, "dataset_suffix": suffix}
    state = read_json(state_file) if state_file.exists() else {"signature": signature, "items": {}}
    if state.get("signature") != signature:
        raise PipelineError("Параметры очереди отличаются от state-file. Выберите новый --state-file.")
    failed = False
    for voice in voices:
        dataset = f"{voice}-{suffix}"
        item = state["items"].setdefault(voice, {"completed_stages": []})
        if item.get("status") == "completed":
            print(f"Готово ранее: {voice}")
            continue
        if args.retry_failed and item.get("status") not in ("failed", "running"):
            continue
        commands = [
            ("prepare", ["03_prepare_dataset.py", "--source", "generate", "--voice", voice, "--dataset", dataset]),
            ("validate", ["04_validate_dataset.py", "--dataset", dataset]),
            ("train", ["05_train.py", "--voice", voice, "--dataset", dataset, "--experiment", experiment]),
        ]
        for stage, argv in commands:
            if stage in item["completed_stages"]: continue
            if stage == "train":
                run_path = Path(item["run_path"]) if item.get("run_path") else None
                if run_path and (run_path / "run.json").exists():
                    run_info = read_json(run_path / "run.json")
                    if run_info.get("state") == "completed":
                        item["completed_stages"].append(stage)
                        continue
                    if any((run_path / relative).is_file() for relative in ("checkpoints/last.ckpt", "checkpoints/periodic/last.ckpt")):
                        argv = ["06_resume.py", "--run", str(run_path), "--checkpoint", "last", "--clear-stale-lock"]
                    else:
                        item.setdefault("previous_runs", []).append(str(run_path))
                        run_path = None
                if run_path is None:
                    run_id = "batch-" + uuid.uuid4().hex[:12]
                    run_path = settings.path("RUNS_DIR", "runs") / voice / experiment / run_id
                    item["run_path"] = str(run_path)
                    argv = [*argv, "--run-id", run_id]
            command = [sys.executable, str(settings.root / "scripts" / argv[0]), *argv[1:]]
            print(subprocess.list2cmdline(command), flush=True)
            if args.dry_run: continue
            item.update(status="running", stage=stage, updated_at=utc_now())
            write_json(state_file, state)
            environment = dict(os.environ)
            environment.pop("PIPER_PIPELINE_INNER", None)
            result = subprocess.run(command, cwd=settings.root, env=environment)
            if result.returncode:
                item.update(status="failed", exit_code=result.returncode, updated_at=utc_now())
                write_json(state_file, state)
                failed = True
                break
            item["completed_stages"].append(stage)
            write_json(state_file, state)
        else:
            if not args.dry_run:
                item.update(status="completed", updated_at=utc_now())
                write_json(state_file, state)
    if failed: raise PipelineError(f"Есть неуспешные элементы. Статус: {state_file}; повторите с --retry-failed.")
