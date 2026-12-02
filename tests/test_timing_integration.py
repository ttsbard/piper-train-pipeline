"""Timing integration uses only isolated fixtures; no models or user artifacts."""
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from piper_train_pipeline import datasets, training
from piper_train_pipeline.common import read_json, write_json, sha256
from piper_train_pipeline.settings import Settings
from piper_train_pipeline.timing_integration import timed_cli, update_current
from piper_train_pipeline import timing_integration


class TimingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.settings = Settings(root=self.root)
        environment = patch.dict(os.environ, {"TIMING_DIR": str(self.root / "timing")})
        environment.start()
        self.addCleanup(environment.stop)
        settings_patch = patch("piper_train_pipeline.timing_integration.Settings", return_value=self.settings)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)

    def sessions(self):
        return [read_json(path) for path in (self.root / "timing").rglob("*.json")]

    @staticmethod
    def wav(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x01\x00" * 2205)

    def test_real_generation_cli_resume_counts_only_new_audio(self):
        voice = self.root / "voices/alice"
        self.wav(voice / "references/ref.wav")
        (voice / "references/ref.txt").write_text("Reference", encoding="utf-8")
        (self.root / "corpus.txt").write_text("First phrase.\nSecond phrase.\nThird phrase.\n", encoding="utf-8")
        write_json(voice / "voice.yaml", {"voice_id": "alice", "corpus": "corpus.txt", "references": [
            {"audio": "references/ref.wav", "text_file": "references/ref.txt"}]})
        owner = self
        class FakeGenerator:
            calls = 0
            def generate(self, **kwargs):
                self.calls += 1
                owner.wav(kwargs["out_path"])
        adapter = FakeGenerator()
        argv = ["--source", "generate", "--voice", "alice"]
        with patch.object(datasets, "Settings", return_value=self.settings), \
             patch("piper_train_pipeline.models.generator_path", return_value=self.root / "model"), \
             patch.object(datasets, "get_generator", return_value=adapter):
            self.assertEqual(datasets.main_prepare(argv), 0)
            self.assertEqual(datasets.main_prepare(argv), 0)
            self.assertEqual(datasets.main_validate(["--dataset", "alice-ru-v1"]), 0)
        self.assertEqual(adapter.calls, 3)
        generated = sorted([s for s in self.sessions() if s["stage"] == "generate"], key=lambda s: s.get("completed_items", 0), reverse=True)
        self.assertEqual(len(generated), 2)
        self.assertEqual(generated[0]["completed_items"], 3)
        self.assertAlmostEqual(generated[0]["audio_seconds"], .3)
        self.assertEqual(generated[1].get("completed_items", 0), 0)
        self.assertEqual(generated[1]["skipped_items"], 3)
        self.assertEqual(generated[1].get("audio_seconds", 0), 0)
        self.assertTrue(all(s["voice_id"] == "alice" for s in self.sessions()))
        self.assertEqual(len([s for s in self.sessions() if s["stage"] == "validate"]), 1)

    def test_returned_failure_and_nested_calls_are_not_completed_or_double_counted(self):
        @timed_cli("validate")
        def inner(argv=None):
            return 1
        @timed_cli("prepare")
        def outer(argv=None):
            return inner(argv)
        self.assertEqual(outer(["--source", "import", "--voice", "alice"]), 1)
        sessions = self.sessions()
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["status"], "failed")
        self.assertEqual(sessions[0]["exit_code"], 1)

    def test_dry_run_and_help_do_not_write_sessions(self):
        @timed_cli("train")
        def noop(argv=None): return 0
        noop(["--help"])
        noop(["--dry-run"])
        self.assertEqual(self.sessions(), [])

    def test_existing_run_resume_links_to_same_run_without_gpu(self):
        dataset = self.root / "datasets/alice-v1"
        write_json(dataset / "manifest.json", {"voice_id": "alice"})
        run = self.root / "runs/alice/test/run-one"
        config = {"voice_id": "alice", "dataset_path": str(dataset), "dataset_fingerprint": "abc",
                  "split_signature": "split",
                  "parameters": {"max_steps": 20, "max_epochs": 10, "num_workers": 0,
                                 "checkpoint_every_steps": 100}}
        write_json(run / "resolved_config.yaml", config)
        write_json(run / "run.json", {"voice_id": "alice", "run_id": "run-one", "experiment_id": "test",
                                      "resolved_config_sha256": sha256(run / "resolved_config.yaml")})
        def fake_execute(settings, selected_run, cfg, checkpoint, *, resume):
            self.assertTrue(resume)
            update_current(run_id=selected_run.name, start_global_step=4, end_global_step=8)
        with patch.object(training, "Settings", return_value=self.settings), \
             patch.object(training, "validated_dataset", return_value=({}, "abc")), \
             patch.object(training, "split_signature", return_value="split"), \
             patch.object(training, "resolve_checkpoint", return_value=run / "checkpoints/last.ckpt"), \
             patch.object(training, "execute", side_effect=fake_execute), \
             patch.object(sys, "argv", ["resume", "--run", str(run)]):
            training.main_resume()
        session, = self.sessions()
        self.assertEqual((session["stage"], session["voice_id"], session["run_id"]), ("train", "alice", "run-one"))
        self.assertEqual((session["start_global_step"], session["end_global_step"]), (4, 8))

    def test_telemetry_counter_error_does_not_break_operation(self):
        class BrokenTelemetry:
            def increment(self, **fields): raise OSError("read-only journal")
        token = timing_integration._CURRENT.set(BrokenTelemetry())
        try:
            timing_integration.increment_current(completed_items=1)
        finally:
            timing_integration._CURRENT.reset(token)

    def test_telemetry_exit_failure_preserves_original_stage_exception(self):
        class BrokenExit:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *exc): raise OSError("cannot finish journal")
        @timed_cli("validate")
        def broken(argv=None): raise ValueError("original application error")
        with patch("piper_train_pipeline.timing.TimingSession", BrokenExit):
            with self.assertRaisesRegex(ValueError, "original application error"):
                broken(["--dataset", "missing"])


if __name__ == "__main__": unittest.main()
