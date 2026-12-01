"""Monotonic session timing and persistence lifecycle, without user artifacts."""
import io
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from piper_train_pipeline import timing
from piper_train_pipeline.common import read_json
from piper_train_pipeline.settings import Settings


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.settings = Settings(root=self.root)
        self.env = patch.dict(os.environ, {"TIMING_DIR": str(self.root / "timing")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_monotonic_durations_resume_pause_and_idempotent_finish(self):
        clock = [0.0]
        with patch.object(timing.time, "monotonic", side_effect=lambda: clock[0]):
            with timing.TimingSession("train", "Alice", settings=self.settings, run_id="run-1") as first:
                first.update(token="must not persist", completed_items=1)
                clock[0] = 5
            clock[0] = 100
            with timing.TimingSession("train", "Alice", settings=self.settings, run_id="run-1") as second:
                clock[0] = 107
            clock[0] = 999
            second.finish()
            second.update(run_id="wrong")
        one, two = read_json(first.path), read_json(second.path)
        self.assertEqual(one["status"], "completed")
        self.assertEqual(one["elapsed_seconds"] + two["elapsed_seconds"], 12)
        self.assertEqual(two["run_id"], "run-1")
        self.assertNotIn("token", one)
        self.assertEqual(first.path.parent.name, "Alice")
        self.assertFalse(first._thread.is_alive())
        self.assertFalse(second._thread.is_alive())

    def test_errors_and_keyboard_interrupt_preserve_exception(self):
        for error, state, code in ((ValueError("bad"), "failed", 1),
                                   (KeyboardInterrupt(), "interrupted", 130),
                                   (SystemExit(2), "failed", 2)):
            with self.subTest(state=state, code=code):
                session = timing.TimingSession("generate", "alice", settings=self.settings)
                with self.assertRaises(type(error)):
                    with session: raise error
                item = read_json(session.path)
                self.assertEqual((item["status"], item["exit_code"]), (state, code))

    def test_settings_dotenv_path_relative_to_repo_root(self):
        (self.root / ".env").write_text("TIMING_DIR=custom/times\n", encoding="utf-8")
        with patch.dict(os.environ, {key: value for key, value in os.environ.items() if key != "TIMING_DIR"}, clear=True):
            with timing.TimingSession("validate", settings=Settings(root=self.root)) as session:
                pass
        self.assertEqual(session.path.parent, self.root / "custom/times/project")

    def test_storage_failure_is_best_effort_and_flagged(self):
        with patch.object(timing, "write_json", side_effect=OSError("readonly")), redirect_stderr(io.StringIO()) as stderr:
            with timing.TimingSession("train", "alice", settings=self.settings) as session:
                session.increment(completed_items=1)
            self.assertFalse(session.data["measured"])
            self.assertEqual(session.data["status"], "completed")
            self.assertEqual(stderr.getvalue().count("readonly"), 1)

    def test_concurrent_sessions_and_counters_are_independent(self):
        with timing.TimingSession("generate", "alice", settings=self.settings) as first, \
             timing.TimingSession("train", "bob", settings=self.settings) as second:
            workers = [threading.Thread(target=lambda: [first.increment(completed_items=1) for _ in range(50)]) for _ in range(4)]
            for worker in workers: worker.start()
            for worker in workers: worker.join()
            second.increment(completed_items=2)
        self.assertEqual(read_json(first.path)["completed_items"], 200)
        self.assertEqual(read_json(second.path)["completed_items"], 2)
        self.assertNotEqual(first.path, second.path)

    def test_independent_heartbeat_persists_while_stage_idle(self):
        written = threading.Event()
        real_writer = timing.write_json
        writes = []
        def capture(path, value):
            real_writer(path, value)
            writes.append(value["elapsed_seconds"])
            if len(writes) >= 2: written.set()
        with patch.object(timing, "write_json", side_effect=capture):
            with timing.TimingSession("generate", "alice", settings=self.settings, heartbeat_seconds=1) as session:
                self.assertTrue(written.wait(timeout=3), "heartbeat must not depend on progress callbacks")
                self.assertGreater(read_json(session.path)["elapsed_seconds"], 0)
        self.assertFalse(session._thread.is_alive())

    def test_process_identity_is_stable_when_available(self):
        first = timing.process_identity(os.getpid())
        second = timing.process_identity(os.getpid())
        if first is not None:
            self.assertEqual(first, second)


if __name__ == "__main__": unittest.main()
