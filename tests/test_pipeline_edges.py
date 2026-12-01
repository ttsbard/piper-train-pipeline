"""Regressions found while exercising the complete pipeline."""
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from piper_train_pipeline.common import write_json
from piper_train_pipeline.datasets import compute_split, import_dataset, validate_dataset
from piper_train_pipeline.common import PipelineError, read_json
from piper_train_pipeline.settings import Settings


class DatasetEdgeTests(unittest.TestCase):
    def test_large_text_groups_keep_all_splits_nonempty(self):
        rows = [(f"a{i}", "one repeated phrase") for i in range(90)]
        rows += [("b", "second"), ("c", "third")]
        parts = compute_split(rows, seed=7, val_ratio=.4, test_ratio=.4)
        self.assertTrue(all(parts.values()))
        self.assertEqual(sum(map(len, parts.values())), len(rows))

    def test_truncated_wav_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "wavs").mkdir()
            (root / "metadata.csv").write_text("a|first\nb|second\nc|third\n")
            for name in ("a", "b", "c"):
                with wave.open(str(root / "wavs" / f"{name}.wav"), "wb") as handle:
                    handle.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                    handle.writeframes(struct.pack("<2205h", *([200] * 2205)))
            target = root / "wavs/a.wav"
            target.write_bytes(target.read_bytes()[:-1000])
            self.assertFalse(validate_dataset(root)["valid"])

    def test_partial_generation_cannot_be_promoted_to_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "manifest.json", {"schema_version": 1, "status": "partial", "expected_files": 100})
            (root / "metadata.csv").write_text("")
            result = validate_dataset(root)
            self.assertFalse(result["valid"])
            self.assertEqual(json.loads((root / "manifest.json").read_text())["status"], "partial")

    def test_import_repairs_corrupted_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "wavs").mkdir(parents=True)
            (source / "metadata.csv").write_text("a|first\n")
            (source / "wavs/a.wav").write_bytes(b"original audio")
            target = root / "target"
            import_dataset(source, target, dataset_id="demo", voice_id="speaker")
            (target / "wavs/a.wav").write_bytes(b"corrupt")
            import_dataset(source, target, dataset_id="demo", voice_id="speaker")
            self.assertEqual((target / "wavs/a.wav").read_bytes(), b"original audio")


class GeneratorRateTests(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "soundfile")), "optional generator dependencies")
    def test_bare_array_uses_model_sample_rate_before_resampling(self):
        import numpy as np
        from piper_train_pipeline.generators.voxcpm import VoxCPMGenerator
        generator = VoxCPMGenerator()
        generator._model = SimpleNamespace(tts_model=SimpleNamespace(sample_rate=48000),
                                            generate=lambda **kwargs: np.zeros(4800))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.wav"
            generator.generate(text="test", prompt_wav_path="unused.wav", prompt_text="test", out_path=path)
            with wave.open(str(path)) as handle:
                self.assertEqual(handle.getframerate(), 22050)
                self.assertEqual(handle.getnframes(), 2205)


class BatchRecoveryTests(unittest.TestCase):
    def test_two_voices_and_retry_only_failed_run(self):
        from piper_train_pipeline import batch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            def execute(command, **kwargs):
                calls.append(command)
                if Path(command[1]).name == "05_train.py" and "alice" in command:
                    run_id = command[command.index("--run-id") + 1]
                    run = root / "runs/alice/smoke" / run_id
                    write_json(run / "run.json", {"state": "failed"})
                    (run / "checkpoints").mkdir()
                    (run / "checkpoints/last.ckpt").write_bytes(b"complete fixture")
                    return SimpleNamespace(returncode=1)
                return SimpleNamespace(returncode=0)
            argv = ["batch", "--voices", "alice,bob", "--experiment", "smoke"]
            with patch.object(batch, "Settings", return_value=Settings(root=root)), patch.object(batch.subprocess, "run", side_effect=execute):
                with patch.object(sys, "argv", argv), self.assertRaises(PipelineError):
                    batch.main()
                self.assertEqual(len(calls), 6)
                calls.clear()
                with patch.object(sys, "argv", [*argv, "--retry-failed"]):
                    batch.main()
                self.assertEqual(len(calls), 1)
                self.assertEqual(Path(calls[0][1]).name, "06_resume.py")
                state = read_json(root / ".work/batch-state.json")
                self.assertTrue(all(item["status"] == "completed" for item in state["items"].values()))


if __name__ == "__main__": unittest.main()
