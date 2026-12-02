"""Export a trained Piper run to ONNX / sherpa-onnx packages and synthesize.

``export_run`` publishes an export atomically: everything is built inside
``<EXPORTS_DIR>/<voice>/<export_id>.incomplete`` (staging) and renamed to the
final directory only after

* the ONNX graph passes ``onnx.checker`` and an ONNX Runtime smoke run,
* a real synthesis smoke test through the public ``piper.PiperVoice`` API
  produced non-empty WAV controls from ``resources/corpora/ru/eval.txt``.

If anything fails, staging stays behind with a ``manifest.json`` of
``"status": "failed"``; no final directory is ever published incomplete.
Source run artifacts (checkpoint, ``config.json``, ``resolved_config.yaml``)
are only read (hashed for provenance), never modified.

Heavy dependencies (``torch``, ``onnx``, ``onnxruntime``, ``piper``) are
imported lazily so ``--help`` and ``--dry-run`` work without them.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Optional, Sequence

from .common import (
    PipelineError,
    load_config,
    read_json,
    safe_id,
    sha256,
    utc_now,
    write_json,
)
from .compat import load_vits_model
from .settings import Settings
from .timing_integration import timed_cli, update_current
from .training import resolve_checkpoint

MANIFEST_SCHEMA = "piper-train-pipeline/export-manifest/1"
MANIFEST_NAME = "manifest.json"
CONFIG_NAME = "config.json"
MODEL_NAME = "model.onnx"
RUN_CONFIG_NAME = "resolved_config.yaml"
SHERPA_DIR_NAME = "sherpa"
SAMPLES_DIR_NAME = "samples"
STAGING_SUFFIX = ".incomplete"

OPSET_VERSION = 15
# noise_scale, length_scale, noise_scale_w -- matches piper's exporter defaults.
SCALES = (0.667, 1.0, 0.8)
SMOKE_WAV_LIMIT = 3
DUMMY_INPUT_LENGTH = 50

# Phrases for export smoke synthesis; relative to the repository root.
EVAL_TEXT_REL = Path("resources") / "corpora" / "ru" / "eval.txt"
# Same file relative to RESOURCES_DIR (which defaults to <root>/resources).
EVAL_TEXT_SUB = EVAL_TEXT_REL.relative_to(Path("resources"))
# Layout before the corpora consolidation; explicit user paths still accepted.
LEGACY_EVAL_TEXT_REL = Path("resources") / "texts" / "eval.txt"

# Best-effort espeak voice code -> human readable language name. Only used
# when the voice config carries no language of its own; the config always wins.
ESPEAK_LANGUAGE_NAMES = {
    "ru": "Russian",
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "uk": "Ukrainian",
    "pl": "Polish",
    "cs": "Czech",
    "nl": "Dutch",
    "hu": "Hungarian",
    "sv": "Swedish",
    "fi": "Finnish",
    "kk": "Kazakh",
    "tt": "Tatar",
    "be": "Belarusian",
}


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


@timed_cli("export")
def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI: export a trained run to an ONNX or sherpa-onnx package."""
    parser = argparse.ArgumentParser(
        prog="07_export",
        description="Export a trained Piper run to ONNX or a sherpa-onnx package.",
    )
    parser.add_argument("--run", required=True, type=Path, help="Training run directory")
    parser.add_argument(
        "--checkpoint",
        default="best",
        help="Checkpoint selector: best | last | explicit path relative to the "
        "run (e.g. checkpoints/epoch-100.ckpt); default: best",
    )
    parser.add_argument(
        "--format",
        choices=("onnx", "sherpa"),
        default="onnx",
        help="Export plain ONNX (+config) or additionally package for sherpa-onnx",
    )
    parser.add_argument(
        "--export-id",
        default=None,
        help="Explicit export id (default: unique <timestamp>-<suffix> per run)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan (run, checkpoint, target dir) without exporting",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    args.run = settings.resolve(args.run)
    if args.dry_run:
        plan = plan_export(
            run=args.run,
            settings=settings,
            checkpoint=args.checkpoint,
            fmt=args.format,
            export_id=args.export_id,
        )
        _print_json(plan)
        return
    final_dir = export_run(
        run=args.run,
        settings=settings,
        checkpoint=args.checkpoint,
        fmt=args.format,
        export_id=args.export_id,
    )
    print(f"export ready: {final_dir}")


@timed_cli("synthesize")
def main_synthesize(argv: Optional[Sequence[str]] = None) -> None:
    """CLI: synthesize WAVs from a published export, after integrity checks."""
    parser = argparse.ArgumentParser(
        prog="08_synthesize",
        description="Synthesize Russian eval phrases with a published export.",
    )
    parser.add_argument(
        "--export", required=True, type=Path, help="Published export directory"
    )
    parser.add_argument(
        "--text-file",
        default=None,
        help="One phrase per line (default: resources/corpora/ru/eval.txt)",
    )
    parser.add_argument(
        "--text", default=None, help="Synthesize this text instead of a file"
    )
    parser.add_argument(
        "--speaker",
        default=None,
        type=int,
        help="Speaker id (multi-speaker voices only)",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    args.export = settings.resolve(args.export)
    text_file = _eval_text_path(settings, args.text_file)

    out_dir = synthesize(
        export=args.export,
        text=args.text,
        text_file=None if args.text is not None else settings.resolve(text_file),
        speaker=args.speaker,
    )
    print(f"synthesized wavs: {out_dir}")


# ---------------------------------------------------------------------------
# planning (dry-run)
# ---------------------------------------------------------------------------


def plan_export(
    *,
    run: Path,
    settings: Settings,
    checkpoint: str = "best",
    fmt: str = "onnx",
    export_id: Optional[str] = None,
) -> dict:
    """Resolve everything ``export_run`` would use, without side effects."""
    run = Path(run)
    run_json = _read_run_json(run)
    voice = safe_id(run_json.get("voice_id") or run.name)
    checkpoint_path = resolve_checkpoint(run, checkpoint)
    final_dir = _final_export_dir(settings, voice, export_id)
    return {
        "run": str(run),
        "voice": voice,
        "checkpoint": {"selector": checkpoint, "path": str(checkpoint_path)},
        "format": fmt,
        "export_id": final_dir.name,
        "output": str(final_dir),
        "exists": final_dir.exists(),
    }


# ---------------------------------------------------------------------------
# export pipeline
# ---------------------------------------------------------------------------


def export_run(
    run: Path,
    *,
    settings: Settings,
    checkpoint: str = "best",
    fmt: str = "onnx",
    export_id: Optional[str] = None,
    eval_text_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Optional[Path]:
    """Export ``run``'s checkpoint into a versioned, self-describing package.

    Returns the published export directory (``None`` only for ``dry_run``).
    Raises :class:`PipelineError` on any validation failure; in that case the
    staging directory remains with ``manifest.json`` ``"status": "failed"``.
    """
    if fmt not in ("onnx", "sherpa"):
        raise PipelineError(f"Unknown export format: {fmt!r}")

    run = Path(run)
    run_json = _read_run_json(run)
    voice = safe_id(run_json.get("voice_id") or run.name)

    # Resolve and hash sources before creating anything: these failures leave
    # no directories behind.
    checkpoint_path = resolve_checkpoint(run, checkpoint)
    if not checkpoint_path.is_file():
        raise PipelineError(f"Checkpoint is not a file: {checkpoint_path}")
    run_config_path = run / "config.json"
    resolved_config_path = run / RUN_CONFIG_NAME
    for required in (run_config_path, resolved_config_path):
        if not required.is_file():
            raise PipelineError(f"Run artifact missing: {required}")

    final_dir = _final_export_dir(settings, voice, export_id)
    if final_dir.exists():
        raise PipelineError(
            f"Refusing to overwrite existing export: {final_dir} "
            "(exports are immutable; pass a new --export-id)"
        )

    if dry_run:
        print(
            f"[dry-run] would export {checkpoint_path}\n"
            f"[dry-run]   format {fmt} -> {final_dir}",
            file=sys.stderr,
        )
        return None

    staging = final_dir.parent / f"{final_dir.name}{STAGING_SUFFIX}"
    update_current(export_id=final_dir.name)
    if staging.exists():
        raise PipelineError(
            f"Stale staging directory exists: {staging}\n"
            "Remove it (it holds no published export) and retry."
        )

    voice_dir = final_dir.parent
    voice_dir.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    created_utc = utc_now()

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "status": "incomplete",
        "export_id": final_dir.name,
        "format": fmt,
        "voice_id": voice,
        "created_utc": created_utc,
    }
    try:
        _write_manifest(staging, manifest)
        manifest = _build_export(
            staging=staging,
            final_dir=final_dir,
            run=run,
            run_json=run_json,
            voice=voice,
            checkpoint_selector=checkpoint,
            checkpoint_path=checkpoint_path,
            run_config_path=run_config_path,
            resolved_config_path=resolved_config_path,
            fmt=fmt,
            settings=settings,
            eval_text_path=eval_text_path,
            created_utc=created_utc,
        )
    except BaseException as exc:
        try:
            _write_manifest(
                staging,
                {
                    **manifest,
                    "status": "failed",
                    "failed_utc": utc_now(),
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "stage": "export",
                    },
                },
            )
        except OSError:
            pass  # keep the original failure, the failed manifest is best-effort
        raise
    result = _publish(staging, final_dir, manifest)
    update_current(completed_items=1)
    return result


def _build_export(
    *,
    staging: Path,
    final_dir: Path,
    run: Path,
    run_json: dict,
    voice: str,
    checkpoint_selector: str,
    checkpoint_path: Path,
    run_config_path: Path,
    resolved_config_path: Path,
    fmt: str,
    settings: Settings,
    eval_text_path: Optional[Path],
    created_utc: str,
) -> dict:
    """Fill the staging directory and return the ready manifest."""
    limitations: list[str] = []

    # --- source config (copied, source untouched) -------------------------
    config = read_json(run_config_path)
    shutil.copy2(run_config_path, staging / CONFIG_NAME)
    shutil.copy2(run_config_path, staging / "model.onnx.json")
    # Validate the resolved config parses (its hash goes into the manifest).
    load_config(resolved_config_path)

    # --- model load + ONNX export -----------------------------------------
    model, load_info = load_vits_model(checkpoint_path, map_location="cpu")
    model_g = model.model_g
    num_symbols = int(model_g.n_vocab)
    num_speakers = int(model_g.n_speakers)
    config_num_speakers = int(config.get("num_speakers", num_speakers))
    if config_num_speakers != num_speakers:
        limitations.append(
            f"config num_speakers ({config_num_speakers}) != model n_speakers "
            f"({num_speakers}); the exported graph follows the model"
        )

    onnx_info = _export_onnx_graph(model_g, staging / MODEL_NAME, num_speakers)
    validation = _validate_onnx(staging / MODEL_NAME, num_symbols, num_speakers)

    # --- smoke synthesis (public piper API, real WAV controls) ------------
    eval_text_path = _eval_text_path(settings, eval_text_path)
    eval_lines = _eval_lines(eval_text_path)
    smoke_dir = staging / SAMPLES_DIR_NAME
    smoke_dir.mkdir()
    smoke_wavs = _smoke_synthesize(
        model_path=staging / MODEL_NAME,
        config_path=staging / CONFIG_NAME,
        out_dir=smoke_dir,
        texts=eval_lines,
        speaker_id=0 if num_speakers > 1 else None,
    )

    # --- optional sherpa-onnx packaging ------------------------------------
    sherpa_info = None
    if fmt == "sherpa":
        sherpa_info, sherpa_limits = _build_sherpa(
            model_path=staging / MODEL_NAME,
            config=config,
            out_dir=staging / SHERPA_DIR_NAME,
            settings=settings,
        )
        limitations.extend(sherpa_limits)

    # --- manifest with full provenance -------------------------------------
    model_hash = sha256(staging / MODEL_NAME)
    return {
        "schema": MANIFEST_SCHEMA,
        "status": "ready",
        "export_id": final_dir.name,
        "format": fmt,
        "created_utc": created_utc,
        "published_utc": utc_now(),
        "voice_id": voice,
        "run": {
            "dir": str(run),
            "run_id": run_json.get("run_id"),
            "experiment_id": run_json.get("experiment_id"),
            "state": run_json.get("state"),
            "dataset_fingerprint": run_json.get("dataset_fingerprint"),
            "resolved_config_sha256": sha256(resolved_config_path),
        },
        "checkpoint": {
            "selector": checkpoint_selector,
            "path": str(checkpoint_path),
            "sha256": sha256(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
            "load_mode": load_info.get("mode"),
            "hparams_filtered_out": load_info.get("filtered_out", []),
            **(
                {
                    "hparams_paths_normalized": load_info[
                        "path_values_normalized"
                    ]
                }
                if "path_values_normalized" in load_info
                else {}
            ),
            **(
                {
                    "load_from_checkpoint_error": load_info[
                        "load_from_checkpoint_error"
                    ]
                }
                if "load_from_checkpoint_error" in load_info
                else {}
            ),
        },
        "model": {
            "file": MODEL_NAME,
            "sha256": model_hash,
            "size_bytes": (staging / MODEL_NAME).stat().st_size,
            "opset": onnx_info["opset"],
            "inputs": onnx_info["input_names"],
            "outputs": onnx_info["output_names"],
            "num_symbols": num_symbols,
            "num_speakers": num_speakers,
            "checker": "ok",
            "onnxruntime": validation,
        },
        "config": {
            "file": CONFIG_NAME,
            "sha256": sha256(staging / CONFIG_NAME),
            "sample_rate": int((config.get("audio") or {}).get("sample_rate", 0)),
        },
        "smoke": {
            "eval_text": {
                "path": str(eval_text_path),
                "sha256": sha256(eval_text_path),
            },
            "wavs": smoke_wavs,
        },
        **({"sherpa": sherpa_info} if sherpa_info is not None else {}),
        "limitations": limitations,
        "versions": _versions(),
    }


def _publish(staging: Path, final_dir: Path, manifest: dict) -> Path:
    """Atomically publish staging -> final (same directory, plain rename)."""
    write_json(staging / MANIFEST_NAME, manifest)
    try:
        os.rename(staging, final_dir)
    except OSError as exc:
        raise PipelineError(
            f"Could not publish export to {final_dir}: {exc}\n"
            "Target may have appeared concurrently; exports are never overwritten."
        ) from exc
    return final_dir


def _write_manifest(staging: Path, manifest: dict) -> None:
    write_json(staging / MANIFEST_NAME, manifest)


# ---------------------------------------------------------------------------
# ONNX export + validation
# ---------------------------------------------------------------------------


def _export_onnx_graph(
    model_g: Any,
    output_path: Path,
    num_speakers: int,
    opset: int = OPSET_VERSION,
) -> dict:
    """Trace the generator's ``infer`` and write ``model.onnx``.

    Mirrors ``piper.train.export_onnx``: eval mode, ``dec.remove_weight_norm()``,
    a patched ``forward`` that exposes only (text, lengths, scales[, sid]).
    ``sid`` is exported **only** for multi-speaker models. Uses the legacy
    TorchScript exporter (``dynamo=False``) which is required on torch >= 2.9
    where ``dynamo`` defaults to True.
    """
    import inspect as _inspect

    import torch

    # Matches piper's exporter: deterministic trace.
    torch.manual_seed(1234)
    model_g.eval()
    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    def infer_forward(text, text_lengths, scales, sid=None):
        audio = model_g.infer(
            text,
            text_lengths,
            noise_scale=scales[0],
            length_scale=scales[1],
            noise_scale_w=scales[2],
            sid=sid,
        )[0].unsqueeze(1)
        return audio

    model_g.forward = infer_forward  # type: ignore[method-assign]

    num_symbols = int(model_g.n_vocab)
    sequences = torch.randint(
        low=0, high=num_symbols, size=(1, DUMMY_INPUT_LENGTH), dtype=torch.long
    )
    sequence_lengths = torch.LongTensor([sequences.size(1)])
    scales = torch.FloatTensor(SCALES)

    input_names = ["input", "input_lengths", "scales"]
    dummy_args: list = [sequences, sequence_lengths, scales]
    dynamic_axes = {
        "input": {0: "batch_size", 1: "phonemes"},
        "input_lengths": {0: "batch_size"},
        "output": {0: "batch_size", 2: "time"},
    }
    if num_speakers > 1:
        input_names.append("sid")
        dummy_args.append(torch.LongTensor([0]))

    export_kwargs = dict(
        model=model_g,
        args=tuple(dummy_args),
        f=str(output_path),
        verbose=False,
        opset_version=opset,
        input_names=input_names,
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )
    if "dynamo" in _inspect.signature(torch.onnx.export).parameters:
        # torch >= 2.9 defaults to the dynamo exporter; piper graphs need the
        # legacy TorchScript tracer.
        export_kwargs["dynamo"] = False
    torch.onnx.export(**export_kwargs)

    output_names = ["output"]
    return {
        "opset": opset,
        "input_names": input_names,
        "output_names": output_names,
    }


def _validate_onnx(
    onnx_path: Path,
    num_symbols: int,
    num_speakers: int,
) -> dict:
    """Structural check (onnx.checker) + runtime check (ONNX Runtime)."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(onnx_path))

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    graph_inputs = [i.name for i in session.get_inputs()]
    feed: dict[str, np.ndarray] = {
        "input": np.random.randint(
            low=0, high=num_symbols, size=(1, 20), dtype=np.int64
        ),
        "input_lengths": np.array([20], dtype=np.int64),
        "scales": np.array(SCALES, dtype=np.float32),
    }
    if num_speakers > 1 and "sid" in graph_inputs:
        feed["sid"] = np.array([0], dtype=np.int64)

    output = session.run(None, feed)[0]
    if not np.isfinite(output).all():
        raise PipelineError("ONNX Runtime smoke run produced non-finite audio")
    if output.size == 0:
        raise PipelineError("ONNX Runtime smoke run produced empty audio")

    return {
        "status": "ok",
        "graph_inputs": graph_inputs,
        "output_shape": [int(d) for d in output.shape],
        "provider": session.get_providers()[0],
    }


# ---------------------------------------------------------------------------
# smoke synthesis (public piper API)
# ---------------------------------------------------------------------------


def _smoke_synthesize(
    *,
    model_path: Path,
    config_path: Path,
    out_dir: Path,
    texts: Sequence[str],
    speaker_id: Optional[int] = None,
) -> list[dict]:
    """Synthesize ``texts`` through ``piper.PiperVoice`` into WAV controls."""
    from piper import PiperVoice, SynthesisConfig  # lazy, needs onnxruntime

    voice = PiperVoice.load(model_path=model_path, config_path=config_path)
    syn_config = (
        SynthesisConfig(speaker_id=speaker_id) if speaker_id is not None else None
    )

    records: list[dict] = []
    for index, text in enumerate(texts, start=1):
        wav_path = out_dir / f"smoke-{index:03d}.wav"
        with wave.open(str(wav_path), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file, syn_config=syn_config)
        with wave.open(str(wav_path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
        if frames <= 0:
            raise PipelineError(
                f"Smoke synthesis produced empty audio for {text!r} "
                f"({wav_path.name})"
            )
        records.append(
            {
                "file": f"{SAMPLES_DIR_NAME}/{wav_path.name}",
                "text": text,
                "sha256": sha256(wav_path),
                "frames": frames,
                "sample_rate": rate,
                "seconds": round(frames / rate, 3) if rate else None,
            }
        )
    return records


def _eval_text_path(settings: Settings, value: Optional[Path]) -> Path:
    """Default eval phrases location, or an explicit user path.

    An explicit legacy ``resources/texts/eval.txt`` whose file is missing falls
    back to the consolidated ``resources/corpora/ru/eval.txt``.
    """
    if value is None:
        return settings.path("RESOURCES_DIR", settings.root / "resources") / EVAL_TEXT_SUB
    path = Path(value)
    if not path.is_file() and \
            str(path).replace("\\", "/").endswith(LEGACY_EVAL_TEXT_REL.as_posix()):
        candidate = settings.resolve(EVAL_TEXT_REL)
        if candidate.is_file():
            return candidate
    return path


def _eval_lines(eval_text_path: Path, limit: int = SMOKE_WAV_LIMIT) -> list[str]:
    """First ``limit`` non-empty lines of the eval phrases file."""
    if not eval_text_path.is_file():
        raise PipelineError(
            f"Eval phrases file missing: {eval_text_path}\n"
            "Smoke synthesis needs at least one phrase; create it "
            "(one Russian phrase per line) or pass a custom path."
        )
    lines = [
        line.strip()
        for line in eval_text_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise PipelineError(f"Eval phrases file has no phrases: {eval_text_path}")
    return lines[:limit]


# ---------------------------------------------------------------------------
# sherpa-onnx packaging
# ---------------------------------------------------------------------------


def _build_sherpa(
    *,
    model_path: Path,
    config: dict,
    out_dir: Path,
    settings: Settings,
) -> tuple[dict, list[str]]:
    """Assemble the sherpa-onnx package next to the plain ONNX export.

    Layout: ``sherpa/{model.onnx, tokens.txt, espeak-ng-data/}``. The root
    ``manifest.json`` / ``config.json`` stay at the export root. This built-in
    converter reimplements the classic piper → sherpa-onnx conversion
    **without** the fake-token padding hack: only real symbols with their real
    ids are written, so no id can ever point past the embedding table.
    """
    import onnx  # lazy

    out_dir.mkdir()
    limitations: list[str] = []

    espeak_voice = str(((config.get("espeak") or {}).get("voice")) or "")
    if not espeak_voice:
        raise PipelineError("Voice config has no espeak.voice; cannot build sherpa metadata")
    language = _sherpa_language(config, espeak_voice)
    num_speakers = int(config.get("num_speakers", 1))
    sample_rate = int((config.get("audio") or {}).get("sample_rate", 0))
    phoneme_type = str(config.get("phoneme_type", "espeak"))

    # 1. model copy with embedded metadata
    sherpa_model = out_dir / "model.onnx"
    shutil.copy2(model_path, sherpa_model)
    model = onnx.load(str(sherpa_model))
    for key, value in {
        "model_type": "vits",
        "comment": "piper",
        "language": language,
        "voice": espeak_voice,
        "has_espeak": 1 if phoneme_type == "espeak" else 0,
        "n_speakers": num_speakers,
        "sample_rate": sample_rate,
        "add_blank": 1,
    }.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    onnx.save(model, str(sherpa_model))

    # 2. tokens.txt -- single-char symbols only, real ids, never padded
    tokens_text, skipped, token_notes = _sherpa_tokens(config)
    limitations.extend(token_notes)
    if skipped:
        if not espeak_voice.lower().startswith("ru"):
            raise PipelineError(
                "Sherpa tokens cannot represent some phoneme keys (multi-char "
                f"or whitespace) {skipped!r} and the espeak voice {espeak_voice!r} "
                "is not ru, for which skipping is a documented limitation. "
                "Refusing to export."
            )
        limitations.append(
            "sherpa tokens.txt skipped unrepresentable phoneme keys (multi-char "
            f"or whitespace) {skipped!r}: unreachable for the ru espeak voice; "
            "their ids stay unused in the embedding table"
        )
    (out_dir / "tokens.txt").write_text(tokens_text, encoding="utf-8")

    # 3. espeak-ng-data
    espeak_src = _locate_espeak_data(settings)
    shutil.copytree(espeak_src, out_dir / "espeak-ng-data")

    info = {
        "dir": SHERPA_DIR_NAME,
        "model": f"{SHERPA_DIR_NAME}/model.onnx",
        "model_sha256": sha256(sherpa_model),
        "tokens": f"{SHERPA_DIR_NAME}/tokens.txt",
        "tokens_count": tokens_text.count("\n"),
        "espeak_ng_data": f"{SHERPA_DIR_NAME}/espeak-ng-data",
        "espeak_ng_data_source": str(espeak_src),
        "metadata": {
            "language": language,
            "voice": espeak_voice,
            "has_espeak": 1 if phoneme_type == "espeak" else 0,
            "n_speakers": num_speakers,
            "sample_rate": sample_rate,
        },
    }
    return info, limitations


def _sherpa_tokens(config: dict) -> tuple[str, list[str], list[str]]:
    """Render tokens.txt from ``phoneme_id_map``.

    Returns ``(text, skipped_multi_char, notes)``. One ``symbol id`` line per
    single-char symbol, id taken from the map (real ids only -- the old
    converter padded ids past ``num_symbols`` to reach a 210-line heuristic
    threshold; that fabricated ids outside the embedding table and is gone).
    A literal space is represented by a line containing only its numeric ID,
    as supported by sherpa-onnx v1.x ReadTokens. Other whitespace is rejected.
    """
    id_map = config.get("phoneme_id_map") or {}
    num_symbols = int(config.get("num_symbols", 0))
    lines: list[str] = []
    skipped: list[str] = []
    notes: list[str] = []
    for symbol, ids in id_map.items():
        if len(symbol) != 1:
            skipped.append(symbol)
            continue
        if symbol.isspace() and symbol != " ":
            raise PipelineError(f"Unsupported whitespace phoneme: {symbol!r}")
        token_id = int(ids[0] if isinstance(ids, (list, tuple)) else ids)
        if token_id < 0 or (num_symbols and token_id >= num_symbols):
            raise PipelineError(
                f"phoneme_id_map id {token_id} for {symbol!r} is outside the "
                f"model embedding table (num_symbols={num_symbols})"
            )
        lines.append(str(token_id) if symbol == " " else f"{symbol} {token_id}")
    if skipped:
        notes.append(
            f"sherpa tokens.txt covers {len(lines)} single-char symbols; "
            f"{len(skipped)} multi-char keys skipped"
        )
    return "\n".join(lines) + ("\n" if lines else ""), sorted(skipped), notes


def _sherpa_language(config: dict, espeak_voice: str) -> str:
    """Language metadata from the config when possible, never a global hardcode."""
    language = config.get("language")
    if isinstance(language, dict):
        language = language.get("name") or language.get("code")
    if isinstance(language, str) and language.strip():
        return language.strip()
    base = espeak_voice.split("_")[0].lower()
    return ESPEAK_LANGUAGE_NAMES.get(base, espeak_voice)


def _locate_espeak_data(settings: Settings) -> Path:
    """``$ESPEAK_DATA_PATH`` or the data dir shipped inside the piper package."""
    env_path = settings.get("ESPEAK_DATA_PATH", None)
    if env_path:
        candidate = Path(env_path)
        if candidate.is_dir():
            return candidate
        raise PipelineError(
            f"ESPEAK_DATA_PATH points at a missing directory: {candidate}"
        )
    try:
        import piper  # lazy
    except ImportError as exc:
        raise PipelineError(
            "Cannot locate espeak-ng-data: piper package not importable and "
            "ESPEAK_DATA_PATH not set"
        ) from exc
    candidate = Path(piper.__file__).parent / "espeak-ng-data"
    if not candidate.is_dir():
        raise PipelineError(f"piper package ships no espeak-ng-data at: {candidate}")
    return candidate


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _read_run_json(run: Path) -> dict:
    run_json_path = run / "run.json"
    if not run_json_path.is_file():
        raise PipelineError(f"Not a training run directory (no run.json): {run}")
    run_json = read_json(run_json_path)
    if not isinstance(run_json, dict):
        raise PipelineError(f"run.json is not an object: {run_json_path}")
    return run_json


def _final_export_dir(
    settings: Settings,
    voice: str,
    export_id: Optional[str],
) -> Path:
    """``EXPORTS_DIR/<voice>/<unique id>``; supplied ids must be valid ids."""
    if export_id:
        # safe_id validates (letters/digits/._-, no traversal) and returns as-is
        final_id = safe_id(export_id)
    else:
        # Timestamp + random suffix: two exports of the same run in the same
        # second still get distinct, immutable directories.
        final_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    exports_dir = Path(settings.path("EXPORTS_DIR", "exports"))
    return exports_dir / voice / final_id


def _versions() -> dict:
    import platform
    from importlib import metadata

    def dist_version(*names: str) -> Optional[str]:
        for name in names:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
        return None

    return {
        "python": platform.python_version(),
        "torch": dist_version("torch"),
        "onnx": dist_version("onnx"),
        "onnxruntime": dist_version("onnxruntime"),
        "piper": dist_version("piper-tts", "piper"),
        "lightning": dist_version("lightning", "pytorch-lightning"),
    }


def _print_json(data: dict) -> None:
    import json

    print(json.dumps(data, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# synthesis of a published export
# ---------------------------------------------------------------------------


def synthesize(
    export: Path,
    *,
    text: Optional[str] = None,
    text_file: Optional[Path] = None,
    speaker: Optional[int] = None,
) -> Path:
    """Verify a published export, synthesize phrases, write ``samples/synth-*``.

    Integrity is checked before any model is loaded: the export manifest must
    say ``status=ready`` and the model/config hashes must still match it.
    Returns the created output directory (one WAV per phrase plus a summary).
    """
    export = Path(export)
    manifest = read_json(export / MANIFEST_NAME)
    if manifest.get("status") != "ready":
        status = manifest.get("status", "<missing>")
        raise PipelineError(
            f"Export {export} is not ready (manifest status: {status!r}); "
            "only published exports can be synthesized"
        )
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise PipelineError(
            f"Export {export} has unknown manifest schema "
            f"{manifest.get('schema')!r}; regenerate the export"
        )

    model_info = manifest.get("model") or {}
    config_info = manifest.get("config") or {}
    for info, default_name, label in (
        (model_info, MODEL_NAME, "model"),
        (config_info, CONFIG_NAME, "config"),
    ):
        file_name = str(info.get("file", default_name))
        path = export / file_name
        if Path(file_name).name != file_name or path.parent != export:
            # manifest "file" fields must be plain names inside the export dir
            raise PipelineError(
                f"Manifest points outside the export for {label}: {file_name}"
            )
        if not path.is_file():
            raise PipelineError(f"Export {label} missing: {path}")
        expected = info.get("sha256")
        if expected:
            actual = sha256(path)
            if actual != expected:
                raise PipelineError(
                    f"Export {label} integrity check failed for {path}:\n"
                    f"  manifest sha256: {expected}\n  actual sha256:   {actual}"
                )
    model_path = export / str(model_info.get("file", MODEL_NAME))
    config_path = export / str(config_info.get("file", CONFIG_NAME))

    phrases = _synth_phrases(text, text_file)

    config = read_json(config_path)
    num_speakers = int(config.get("num_speakers", 1))
    if speaker is not None and speaker < 0:
        raise PipelineError(f"--speaker must be >= 0, got {speaker}")
    if speaker is not None and num_speakers <= 1:
        raise PipelineError(
            f"Voice has num_speakers={num_speakers}; --speaker is not applicable"
        )

    out_dir = export / SAMPLES_DIR_NAME / _unique_id("synth")
    out_dir.mkdir(parents=True)

    from piper import PiperVoice, SynthesisConfig  # lazy, needs onnxruntime

    voice = PiperVoice.load(model_path=model_path, config_path=config_path)
    syn_config = SynthesisConfig(speaker_id=speaker) if speaker is not None else None

    files: list[dict] = []
    for index, phrase in enumerate(phrases, start=1):
        wav_path = out_dir / f"{index:03d}.wav"
        with wave.open(str(wav_path), "wb") as wav_file:
            voice.synthesize_wav(phrase, wav_file, syn_config=syn_config)
        with wave.open(str(wav_path), "rb") as wav_file:
            frames, rate = wav_file.getnframes(), wav_file.getframerate()
        files.append(
            {
                "file": wav_path.name,
                "text": phrase,
                "sha256": sha256(wav_path),
                "frames": frames,
                "seconds": round(frames / rate, 3) if rate else None,
            }
        )

    write_json(
        out_dir / "synthesis.json",
        {
            "export": str(export),
            "export_id": manifest.get("export_id"),
            "voice_id": manifest.get("voice_id"),
            "speaker": speaker,
            "model_sha256": model_info.get("sha256"),
            "created_utc": utc_now(),
            "files": files,
        },
    )
    update_current(completed_items=len(files), audio_seconds=sum(item["seconds"] or 0 for item in files))
    return out_dir


def _synth_phrases(
    text: Optional[str],
    text_file: Optional[Path],
) -> list[str]:
    if text is not None and text.strip():
        return [text.strip()]
    if text_file is None:
        raise PipelineError("Nothing to synthesize: pass --text or --text-file")
    text_file = Path(text_file)
    if not text_file.is_file():
        raise PipelineError(f"Text file missing: {text_file}")
    phrases = [
        line.strip()
        for line in text_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not phrases:
        raise PipelineError(f"Text file has no phrases: {text_file}")
    return phrases


def _unique_id(prefix: str) -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


if __name__ == "__main__":  # pragma: no cover
    _main_command = sys.argv[1] if len(sys.argv) > 1 else "export"
    if _main_command == "synthesize":
        main_synthesize(sys.argv[2:])
    else:
        main(sys.argv[1:])
