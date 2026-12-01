"""Tests for ``piper_train_pipeline.exporting`` (export + inference).

The tests run the *real* package code from ``src/`` (``common``, ``settings``,
``training``, ``compat``, ``exporting``) with only the heavy pieces mocked:
torch tracing, ONNX Runtime validation and the real ``piper`` backend are
replaced; the fake piper backend writes real WAV bytes through real ``wave``
handles so frame counts and hashes are genuine. Checkpoint resolution uses the
real ``training.resolve_checkpoint``, so fixtures build proper ``.sha256``
sidecars and ``checkpoint_index.json``. No large models are used anywhere.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

_DIR_ENV_KEYS = (
    "EXPORTS_DIR",
    "RESOURCES_DIR",
    "RUNS_DIR",
    "VOICES_DIR",
    "MODELS_DIR",
    "DATASETS_DIR",
    "CACHE_DIR",
    "VENV_PATH",
    "ESPEAK_DATA_PATH",
)


# ---------------------------------------------------------------------------
# stdlib helpers for building/inspecting fixtures
# ---------------------------------------------------------------------------


def _read_json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json_file(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pipe(monkeypatch):
    """Real package modules with an isolated environment per test."""
    monkeypatch.syspath_prepend(str(SRC_ROOT))
    for key in _DIR_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    common = importlib.import_module("piper_train_pipeline.common")
    settings_module = importlib.import_module("piper_train_pipeline.settings")
    training = importlib.import_module("piper_train_pipeline.training")
    exporting = importlib.import_module("piper_train_pipeline.exporting")
    return SimpleNamespace(
        common=common,
        settings_module=settings_module,
        training=training,
        exporting=exporting,
        PipelineError=common.PipelineError,
        Settings=settings_module.Settings,
    )


@pytest.fixture
def make_settings(pipe):
    """Settings factory rooted at a temp dir with no .env / env overrides."""
    def factory(tmp_path):
        return pipe.Settings(root=tmp_path, env_file=tmp_path / ".env.absent")

    return factory


@dataclass
class FakeSynthConfig:
    speaker_id: int | None = None


class FakePiperVoice:
    """Stands in for piper.PiperVoice; writes real WAV bytes."""

    instances: list["FakePiperVoice"] = []

    def __init__(self, model_path, config_path):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.texts: list[str] = []
        self.syn_configs: list[FakeSynthConfig | None] = []
        FakePiperVoice.instances.append(self)

    @classmethod
    def load(cls, model_path, config_path=None, **kwargs):
        assert Path(model_path).is_file(), f"model missing: {model_path}"
        assert config_path is not None and Path(config_path).is_file()
        return cls(model_path, config_path)

    def synthesize_wav(self, text, wav_file, syn_config=None):
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x0a\x01" * (40 * len(text)))
        self.texts.append(text)
        self.syn_configs.append(syn_config)


@pytest.fixture
def fake_piper(monkeypatch):
    module = types.ModuleType("piper")
    module.PiperVoice = FakePiperVoice
    module.SynthesisConfig = FakeSynthConfig
    monkeypatch.setitem(sys.modules, "piper", module)
    FakePiperVoice.instances.clear()
    yield module
    FakePiperVoice.instances.clear()


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------


def make_config(num_speakers=1, voice="ru", phoneme_id_map=None):
    if phoneme_id_map is None:
        phoneme_id_map = {"^": [1], "_": [2], "а": [3], "б": [4]}
    return {
        "audio": {"sample_rate": 22050},
        "espeak": {"voice": voice},
        "inference": {"noise_scale": 0.667, "noise_w": 0.8, "length_scale": 1.0},
        "num_speakers": num_speakers,
        "num_symbols": 256,
        "phoneme_type": "espeak",
        "phoneme_id_map": phoneme_id_map,
        "speaker_id_map": {},
    }


def make_run(tmp_path, num_speakers=1, voice_id="irina-cloned"):
    """A run dir shaped like the real training stage's output.

    The real ``resolve_checkpoint`` requires ``.sha256`` sidecars for every
    checkpoint, ``last.ckpt.meta.json`` for ``last`` and
    ``checkpoint_index.json`` with a ``best`` entry for ``best``.
    """
    run = tmp_path / "runs" / "run-20261201"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ("best.ckpt", "last.ckpt", "epoch-100.ckpt"):
        ckpt = run / "checkpoints" / name
        ckpt.write_bytes(b"ckpt-bytes:" + name.encode())
        ckpt.with_suffix(ckpt.suffix + ".sha256").write_text(
            _sha256_file(ckpt), encoding="utf-8"
        )
    _write_json_file(run / "checkpoints" / "last.ckpt.meta.json", {"global_step": 100})
    _write_json_file(
        run / "checkpoint_index.json", {"best": "checkpoints/best.ckpt"}
    )
    _write_json_file(
        run / "run.json",
        {
            "schema_version": 1,
            "run_id": "run-20261201",
            "voice_id": voice_id,
            "experiment_id": "exp-42",
            "dataset_fingerprint": "ds-fingerprint-abc",
            "state": "completed",
        },
    )
    _write_json_file(run / "config.json", make_config(num_speakers=num_speakers))
    _write_json_file(
        run / "resolved_config.yaml",
        {"num_symbols": 256, "num_speakers": num_speakers, "sample_rate": 22050},
    )
    (run / "eval.txt").write_text(
        "Привет, мир!\nСегодня хорошая погода.\nПроверка синтеза речи.\n",
        encoding="utf-8",
    )
    return run


def install_export_mocks(monkeypatch, pipe, *, num_speakers=1, graph_fail=None, real_onnx=False):
    """Replace torch/ORT-dependent pieces; wave + manifest logic runs for real."""

    def fake_load_vits_model(path, map_location="cpu"):
        assert Path(path).is_file(), f"checkpoint missing: {path}"
        model_g = types.SimpleNamespace(n_vocab=256, n_speakers=num_speakers)
        return types.SimpleNamespace(model_g=model_g), {
            "mode": "load_from_checkpoint",
            "filtered_out": [],
        }

    def fake_export_onnx_graph(model_g, output_path, speakers, opset=15):
        if graph_fail is not None:
            raise graph_fail
        if real_onnx:
            onnx = pytest.importorskip("onnx")
            node = onnx.helper.make_node("Identity", ["x"], ["y"])
            graph = onnx.helper.make_graph(
                [node],
                "tiny",
                [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
                [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
            )
            onnx.save(onnx.helper.make_model(graph), str(output_path))
        else:
            output_path.write_bytes(b"fake-onnx-graph-bytes")
        names = ["input", "input_lengths", "scales"]
        if speakers > 1:
            names.append("sid")
        return {"opset": opset, "input_names": names, "output_names": ["output"]}

    def fake_validate_onnx(onnx_path, num_symbols, speakers):
        return {
            "status": "ok",
            "graph_inputs": ["input", "input_lengths", "scales"],
            "output_shape": [1, 1, 777],
            "provider": "CPUExecutionProvider",
        }

    monkeypatch.setattr(pipe.exporting, "load_vits_model", fake_load_vits_model)
    monkeypatch.setattr(pipe.exporting, "_export_onnx_graph", fake_export_onnx_graph)
    monkeypatch.setattr(pipe.exporting, "_validate_onnx", fake_validate_onnx)


def do_export(
    tmp_path,
    monkeypatch,
    pipe,
    make_settings,
    *,
    export_id=None,
    fmt="onnx",
    num_speakers=1,
    checkpoint="best",
    graph_fail=None,
    real_onnx=False,
):
    """Happy-path helper: build a run + mocks, export, return paths."""
    run = make_run(tmp_path, num_speakers=num_speakers)
    install_export_mocks(
        monkeypatch, pipe, num_speakers=num_speakers, graph_fail=graph_fail, real_onnx=real_onnx
    )
    settings = make_settings(tmp_path)
    final_dir = pipe.exporting.export_run(
        run,
        settings=settings,
        checkpoint=checkpoint,
        fmt=fmt,
        export_id=export_id,
        eval_text_path=run / "eval.txt",
    )
    return {"run": run, "settings": settings, "final": final_dir}


# ---------------------------------------------------------------------------
# export pipeline tests
# ---------------------------------------------------------------------------


def test_export_ready_manifest_and_layout(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-1")
    final_dir = result["final"]
    assert final_dir == tmp_path / "exports" / "irina-cloned" / "exp-1"
    assert final_dir.is_dir()
    assert not list((tmp_path / "exports").rglob("*.incomplete"))

    manifest = _read_json_file(final_dir / "manifest.json")
    assert manifest["status"] == "ready"
    assert manifest["schema"] == pipe.exporting.MANIFEST_SCHEMA
    assert manifest["export_id"] == "exp-1"
    assert manifest["format"] == "onnx"
    assert manifest["voice_id"] == "irina-cloned"
    assert manifest["run"]["run_id"] == "run-20261201"
    assert manifest["run"]["experiment_id"] == "exp-42"
    assert manifest["run"]["state"] == "completed"
    assert manifest["run"]["dataset_fingerprint"] == "ds-fingerprint-abc"
    assert manifest["checkpoint"]["selector"] == "best"
    assert manifest["checkpoint"]["load_mode"] == "load_from_checkpoint"
    assert manifest["model"]["num_symbols"] == 256
    assert manifest["model"]["num_speakers"] == 1
    assert manifest["model"]["inputs"] == ["input", "input_lengths", "scales"]
    assert manifest["config"]["sample_rate"] == 22050
    assert manifest["versions"]["python"]

    # config copied verbatim into the export; the source run stays untouched
    assert _read_json_file(final_dir / "config.json") == make_config()
    assert (result["run"] / "config.json").is_file()

    # smoke controls: real WAVs recorded in the manifest with hashes
    wavs = sorted((final_dir / "samples").glob("smoke-*.wav"))
    assert len(wavs) == 3
    for record, wav in zip(manifest["smoke"]["wavs"], wavs):
        assert record["file"] == f"samples/{wav.name}"
        assert record["frames"] > 0
        assert record["sample_rate"] == 22050
        assert record["sha256"] == _sha256_file(wav)
        assert record["text"]


def test_export_hash_provenance(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-2")
    manifest = _read_json_file(result["final"] / "manifest.json")
    ckpt = result["run"] / "checkpoints" / "best.ckpt"
    assert manifest["checkpoint"]["sha256"] == _sha256_file(ckpt)
    assert manifest["model"]["sha256"] == _sha256_file(result["final"] / "model.onnx")
    assert manifest["config"]["sha256"] == _sha256_file(result["run"] / "config.json")
    assert manifest["run"]["resolved_config_sha256"] == _sha256_file(
        result["run"] / "resolved_config.yaml"
    )


def test_export_id_collision_rejected(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    first = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="same-id")["final"]
    with pytest.raises(pipe.PipelineError):
        do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="same-id")
    assert _read_json_file(first / "manifest.json")["status"] == "ready"
    assert [p.name for p in first.parent.iterdir()] == ["same-id"]


def test_export_default_ids_unique(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    a = do_export(tmp_path, monkeypatch, pipe, make_settings)["final"]
    b = do_export(tmp_path, monkeypatch, pipe, make_settings)["final"]
    assert a != b and a.parent == b.parent
    assert _read_json_file(a / "manifest.json")["status"] == "ready"
    assert _read_json_file(b / "manifest.json")["status"] == "ready"


def test_export_id_invalid_rejected(tmp_path, monkeypatch, pipe, make_settings):
    make_run(tmp_path)
    install_export_mocks(monkeypatch, pipe)
    settings = make_settings(tmp_path)
    with pytest.raises(pipe.PipelineError):
        pipe.exporting.export_run(
            tmp_path / "runs" / "run-20261201",
            settings=settings,
            export_id="my export/id!",  # invalid id: safe_id rejects, no sanitizing
        )
    assert not (tmp_path / "exports").exists()


def test_export_stale_staging_rejected(tmp_path, monkeypatch, pipe, make_settings):
    run = make_run(tmp_path)
    (tmp_path / "exports" / "irina-cloned" / "blocked.incomplete").mkdir(parents=True)
    settings = make_settings(tmp_path)
    with pytest.raises(pipe.PipelineError, match="Stale staging"):
        pipe.exporting.export_run(run, settings=settings, export_id="blocked")
    assert not (tmp_path / "exports" / "irina-cloned" / "blocked").exists()


def test_export_failure_keeps_failed_staging_no_final(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    run = make_run(tmp_path)
    install_export_mocks(monkeypatch, pipe, graph_fail=RuntimeError("trace failed badly"))
    settings = make_settings(tmp_path)
    with pytest.raises(RuntimeError, match="trace failed badly"):
        pipe.exporting.export_run(
            run, settings=settings, export_id="broken", eval_text_path=run / "eval.txt"
        )
    staging = tmp_path / "exports" / "irina-cloned" / "broken.incomplete"
    assert staging.is_dir()
    manifest = _read_json_file(staging / "manifest.json")
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "RuntimeError"
    assert "trace failed badly" in manifest["error"]["message"]
    assert not (tmp_path / "exports" / "irina-cloned" / "broken").exists()


def test_export_missing_checkpoint_leaves_nothing(tmp_path, monkeypatch, pipe, make_settings):
    make_run(tmp_path)
    settings = make_settings(tmp_path)
    with pytest.raises(pipe.PipelineError):
        pipe.exporting.export_run(
            tmp_path / "runs" / "run-20261201",
            settings=settings,
            checkpoint="nope.ckpt",  # outside checkpoints/ -> rejected
        )
    assert not (tmp_path / "exports").exists() or not any((tmp_path / "exports").iterdir())


@pytest.mark.parametrize(
    ("selector", "file_name"),
    [
        ("best", "best.ckpt"),
        ("last", "last.ckpt"),
        ("checkpoints/epoch-100.ckpt", "epoch-100.ckpt"),
    ],
)
def test_checkpoint_selector_resolution(
    tmp_path, monkeypatch, pipe, make_settings, fake_piper, selector, file_name
):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, checkpoint=selector)
    manifest = _read_json_file(result["final"] / "manifest.json")
    assert manifest["checkpoint"]["selector"] == selector
    assert Path(manifest["checkpoint"]["path"]).name == file_name


def test_checkpoint_selector_traversal_rejected(tmp_path, monkeypatch, pipe, make_settings):
    make_run(tmp_path)
    settings = make_settings(tmp_path)
    with pytest.raises(pipe.PipelineError):
        pipe.exporting.export_run(
            tmp_path / "runs" / "run-20261201",
            settings=settings,
            checkpoint="../../secrets.ckpt",
        )


def test_dry_run_side_effect_free(tmp_path, monkeypatch, pipe, make_settings):
    run = make_run(tmp_path)
    settings = make_settings(tmp_path)
    before_modules = set(sys.modules)
    returned = pipe.exporting.export_run(
        run, settings=settings, checkpoint="best", dry_run=True
    )
    assert returned is None
    assert not (tmp_path / "exports").exists()  # nothing was created anywhere
    assert "torch" not in set(sys.modules) - before_modules


def test_main_dry_run_cli(tmp_path, monkeypatch, pipe, capsys):
    run = make_run(tmp_path)
    pipe.exporting.main(["--run", str(run), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["voice"] == "irina-cloned"
    assert plan["checkpoint"]["selector"] == "best"
    assert plan["format"] == "onnx"
    assert plan["exists"] is False
    assert "torch" not in sys.modules  # --dry-run stays light


def test_export_multispeaker_includes_sid(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, num_speakers=2)
    manifest = _read_json_file(result["final"] / "manifest.json")
    assert manifest["model"]["inputs"] == ["input", "input_lengths", "scales", "sid"]


def test_export_format_validated(tmp_path, monkeypatch, pipe, make_settings):
    run = make_run(tmp_path)
    settings = make_settings(tmp_path)
    with pytest.raises(pipe.PipelineError, match="Unknown export format"):
        pipe.exporting.export_run(run, settings=settings, fmt="gguf")


# ---------------------------------------------------------------------------
# sherpa packaging tests
# ---------------------------------------------------------------------------


def test_sherpa_tokens_real_ids_only(pipe):
    """tokens.txt: single-char symbols with their real ids; never padded."""
    config = make_config(
        phoneme_id_map={"^": [1], "а": [3], " ": [5], "aɪ": [40], "oʊ": [41]}
    )
    text, skipped, notes = pipe.exporting._sherpa_tokens(config)
    lines = text.splitlines()
    assert len(lines) == 3
    ids = [int(line.split()[-1]) for line in lines]
    assert ids == [1, 3, 5]  # the literal space uses sherpa's numeric-only line
    assert max(ids) < config["num_symbols"]
    assert skipped == ["aɪ", "oʊ"]
    assert notes


def test_sherpa_tokens_rejects_id_outside_embedding(pipe):
    config = make_config(phoneme_id_map={"^": [9999]})
    with pytest.raises(pipe.PipelineError, match="outside the model embedding"):
        pipe.exporting._sherpa_tokens(config)


def test_sherpa_language_derivation(pipe):
    lang = pipe.exporting._sherpa_language
    assert lang({"language": {"code": "ru_RU", "name": "Russian"}}, "ru") == "Russian"
    assert lang({"language": "de-DE"}, "de") == "de-DE"
    assert lang({}, "ru") == "Russian"  # espeak voice -> known name
    assert lang({}, "de") == "German"
    assert lang({}, "xx") == "xx"  # unknown voice falls back to the voice code


def test_sherpa_package_layout(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    pytest.importorskip("onnx")
    import onnx

    run = make_run(tmp_path)
    # add multi-char keys to the run config to exercise the ru skip path
    _write_json_file(
        run / "config.json",
        make_config(phoneme_id_map={"^": [1], "а": [3], "aɪ": [40]}),
    )

    install_export_mocks(monkeypatch, pipe, real_onnx=True)
    fake_espeak = tmp_path / "fake-espeak-ng-data"
    fake_espeak.mkdir()
    (fake_espeak / "ru_dict").write_text("espeak", encoding="utf-8")
    monkeypatch.setattr(
        pipe.exporting, "_locate_espeak_data", lambda settings: fake_espeak
    )

    settings = make_settings(tmp_path)
    final_dir = pipe.exporting.export_run(
        run,
        settings=settings,
        fmt="sherpa",
        export_id="sherpa-1",
        eval_text_path=run / "eval.txt",
    )

    assert (final_dir / "manifest.json").is_file()  # manifest stays at root
    assert (final_dir / "config.json").is_file()  # config stays at root
    assert (final_dir / "model.onnx").is_file()  # plain onnx stays at root

    sherpa = final_dir / "sherpa"
    assert (sherpa / "model.onnx").is_file()
    assert (sherpa / "espeak-ng-data" / "ru_dict").is_file()

    model = onnx.load(str(sherpa / "model.onnx"))
    metadata = {p.key: p.value for p in model.metadata_props}
    assert metadata["model_type"] == "vits"
    assert metadata["comment"] == "piper"
    assert metadata["voice"] == "ru"
    assert metadata["language"] == "Russian"  # derived from espeak voice
    assert metadata["n_speakers"] == "1"
    assert metadata["sample_rate"] == "22050"
    assert metadata["has_espeak"] == "1"

    tokens = (sherpa / "tokens.txt").read_text(encoding="utf-8").splitlines()
    assert tokens == ["^ 1", "а 3"]  # aɪ skipped (ru), no fabricated ids

    manifest = _read_json_file(final_dir / "manifest.json")
    assert manifest["sherpa"]["tokens_count"] == 2
    assert manifest["sherpa"]["metadata"]["language"] == "Russian"
    assert any("multi-char" in note for note in manifest["limitations"])


def test_sherpa_rejects_multichar_for_non_ru(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    pytest.importorskip("onnx")
    run = make_run(tmp_path)
    _write_json_file(
        run / "config.json",
        make_config(voice="en_US", phoneme_id_map={"^": [1], "aɪ": [40]}),
    )
    install_export_mocks(monkeypatch, pipe, real_onnx=True)
    fake_espeak = tmp_path / "fake-espeak-ng-data"
    fake_espeak.mkdir()
    monkeypatch.setattr(
        pipe.exporting, "_locate_espeak_data", lambda settings: fake_espeak
    )
    settings = make_settings(tmp_path)
    with pytest.raises(pipe.PipelineError, match="multi-char"):
        pipe.exporting.export_run(
            run,
            settings=settings,
            fmt="sherpa",
            export_id="en-1",
            eval_text_path=run / "eval.txt",
        )
    staging = tmp_path / "exports" / "irina-cloned" / "en-1.incomplete"
    assert _read_json_file(staging / "manifest.json")["status"] == "failed"


# ---------------------------------------------------------------------------
# compat tests
# ---------------------------------------------------------------------------


def test_compat_public_api(pipe):
    compat = importlib.import_module("piper_train_pipeline.compat")
    for name in ("load_checkpoint", "load_vits_model", "filter_legacy_hparams"):
        assert callable(getattr(compat, name))


def test_filter_legacy_hparams_keeps_compatible_drops_legacy(pipe):
    compat = importlib.import_module("piper_train_pipeline.compat")

    class DummyVits:
        def __init__(
            self,
            num_symbols=256,
            num_speakers=1,
            hidden_channels=192,
            dataset=None,
            **kwargs,
        ):
            pass

    hparams = {
        "num_symbols": 300,          # compatible -> preserved verbatim
        "dataset": {"path": "x"},    # named param -> preserved
        "max_epochs": 10_000,        # legacy CLI key -> dropped
        "precision": "16-mixed",     # legacy CLI key -> dropped
    }
    kept, dropped = compat.filter_legacy_hparams(hparams, model_cls=DummyVits)
    assert kept == {"num_symbols": 300, "dataset": {"path": "x"}}
    assert dropped == ["max_epochs", "precision"]


def test_unpickler_remaps_pathlib_globals(pipe):
    import io
    import pathlib

    checkpoints = importlib.import_module("piper_train_pipeline.compat.checkpoints")
    unpickler = checkpoints._CrossPlatformUnpickler(io.BytesIO(b""))
    # PosixPath pickles from the Linux training box must construct on Windows
    assert unpickler.find_class("pathlib", "PosixPath") is pathlib.PurePosixPath
    assert unpickler.find_class("pathlib", "PurePosixPath") is pathlib.PurePosixPath
    assert unpickler.find_class("pathlib", "WindowsPath") is pathlib.PureWindowsPath
    # untouched globals pass through
    assert unpickler.find_class("builtins", "dict") is dict


def test_pickle_proxy_roundtrip_cross_platform_paths(pipe):
    import io
    import pathlib

    checkpoints = importlib.import_module("piper_train_pipeline.compat.checkpoints")
    payload = {
        "dataset": pathlib.PurePosixPath("/data/wavs"),
        "nested": [pathlib.PurePosixPath("/a/b"), (pathlib.PurePosixPath("/c"),)],
    }
    buffer = io.BytesIO()
    import pickle

    pickle.dump(payload, buffer)
    unpickler = checkpoints._CrossPlatformUnpickler(io.BytesIO(buffer.getvalue()))
    assert unpickler.load() == payload  # Pure*Path compare equal by value


def test_normalize_hparam_values_paths_become_strings(pipe):
    import pathlib

    checkpoints = importlib.import_module("piper_train_pipeline.compat.checkpoints")
    value, changed = checkpoints._normalize_hparam_values(
        {
            "dataset": pathlib.PurePosixPath("/data/wavs"),
            "warmstart_ckpt": pathlib.PurePosixPath("/ckpt/last.ckpt"),
            "betas": (0.8, 0.99),
            "resblock_dilation_sizes": ((1, 2), (2, 6)),
            "num_symbols": 256,
        }
    )
    assert changed is True
    assert value["dataset"] == "/data/wavs"
    assert value["warmstart_ckpt"] == "/ckpt/last.ckpt"
    assert value["betas"] == (0.8, 0.99)  # tuples preserved
    assert value["resblock_dilation_sizes"] == ((1, 2), (2, 6))
    assert value["num_symbols"] == 256

    untouched, changed = checkpoints._normalize_hparam_values({"a": 1})
    assert untouched == {"a": 1} and changed is False


# ---------------------------------------------------------------------------
# synthesis (inference) tests
# ---------------------------------------------------------------------------


def test_synthesize_happy_path(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s1")
    final = result["final"]
    out_dir = pipe.exporting.synthesize(
        export=final, text="Привет, мир!", text_file=None, speaker=None
    )
    assert out_dir.parent == final / "samples"
    assert out_dir.name.startswith("synth-")

    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 1
    with wave.open(str(wavs[0]), "rb") as wav_file:
        assert wav_file.getnframes() > 0
        assert wav_file.getframerate() == 22050

    summary = _read_json_file(out_dir / "synthesis.json")
    assert summary["export_id"] == "exp-s1"
    assert summary["voice_id"] == "irina-cloned"
    assert summary["speaker"] is None
    assert summary["files"][0]["text"] == "Привет, мир!"
    assert summary["files"][0]["sha256"] == _sha256_file(wavs[0])

    voice = FakePiperVoice.instances[-1]
    assert voice.texts == ["Привет, мир!"]
    assert voice.syn_configs == [None]  # single speaker -> no SynthesisConfig


def test_synthesize_text_file_one_wav_per_line(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s2")
    text_file = tmp_path / "phrases.txt"
    text_file.write_text("Первая фраза.\n\nВторая фраза.\n", encoding="utf-8")
    out_dir = pipe.exporting.synthesize(
        export=result["final"], text=None, text_file=text_file, speaker=None
    )
    wavs = sorted(out_dir.glob("*.wav"))
    assert [w.name for w in wavs] == ["001.wav", "002.wav"]  # blank line skipped


def test_synthesize_multispeaker_speaker_selection(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s3", num_speakers=2)
    FakePiperVoice.instances.clear()
    out_dir = pipe.exporting.synthesize(
        export=result["final"], text="Проверка", text_file=None, speaker=1
    )
    assert out_dir.is_dir()
    voice = FakePiperVoice.instances[-1]
    assert voice.syn_configs[0].speaker_id == 1


def test_synthesize_rejects_speaker_on_single_speaker(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s4")
    with pytest.raises(pipe.PipelineError, match="num_speakers=1"):
        pipe.exporting.synthesize(
            export=result["final"], text="Проверка", text_file=None, speaker=0
        )


def test_synthesize_negative_speaker_rejected(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s5")
    with pytest.raises(pipe.PipelineError, match=">= 0"):
        pipe.exporting.synthesize(
            export=result["final"], text="Проверка", text_file=None, speaker=-2
        )


def test_synthesize_tampered_model_fails_integrity(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s6")
    (result["final"] / "model.onnx").write_bytes(b"tampered!")
    with pytest.raises(pipe.PipelineError, match="integrity"):
        pipe.exporting.synthesize(
            export=result["final"], text="Проверка", text_file=None, speaker=None
        )
    assert not any((result["final"] / "samples").glob("synth-*"))


def test_synthesize_rejects_unpublished_export(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s7")
    manifest = _read_json_file(result["final"] / "manifest.json")
    manifest["status"] = "failed"
    _write_json_file(result["final"] / "manifest.json", manifest)
    with pytest.raises(pipe.PipelineError, match="not ready"):
        pipe.exporting.synthesize(
            export=result["final"], text="Проверка", text_file=None, speaker=None
        )


def test_synthesize_missing_manifest_rejected(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s8")
    (result["final"] / "manifest.json").unlink()
    with pytest.raises((pipe.PipelineError, FileNotFoundError)):
        pipe.exporting.synthesize(
            export=result["final"], text="Проверка", text_file=None, speaker=None
        )


def test_synthesize_manifest_traversal_rejected(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s9")
    manifest = _read_json_file(result["final"] / "manifest.json")
    manifest["model"]["file"] = "../evil.onnx"
    _write_json_file(result["final"] / "manifest.json", manifest)
    with pytest.raises(pipe.PipelineError, match="outside the export"):
        pipe.exporting.synthesize(
            export=result["final"], text="Проверка", text_file=None, speaker=None
        )


def test_synthesize_missing_text_sources(tmp_path, monkeypatch, pipe, make_settings, fake_piper):
    result = do_export(tmp_path, monkeypatch, pipe, make_settings, export_id="exp-s10")
    with pytest.raises(pipe.PipelineError, match="--text or --text-file"):
        pipe.exporting.synthesize(
            export=result["final"], text=None, text_file=None, speaker=None
        )
    with pytest.raises(pipe.PipelineError, match="Text file missing"):
        pipe.exporting.synthesize(
            export=result["final"], text=None, text_file=tmp_path / "nope.txt"
        )


def test_eval_lines_missing_file_hint(tmp_path, pipe):
    with pytest.raises(pipe.PipelineError, match="Eval phrases file missing"):
        pipe.exporting._eval_lines(tmp_path / "absent.txt")
    file = tmp_path / "eval.txt"
    file.write_text("\n  \nПервая.\nВторая.\nТретья.\nЧетвёртая.\n", encoding="utf-8")
    assert pipe.exporting._eval_lines(file) == ["Первая.", "Вторая.", "Третья."]
