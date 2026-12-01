import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from piper_train_pipeline.training import resolve_checkpoint, split_signature
from piper_train_pipeline.common import PipelineError, sha256, write_json


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        (self.run / "checkpoints").mkdir()

    def checkpoint(self, name):
        path = self.run / "checkpoints" / name
        path.write_bytes(b"complete checkpoint")
        path.with_suffix(".ckpt.sha256").write_text(sha256(path))
        return path

    def test_scoped_last_and_best(self):
        path = self.checkpoint("last.ckpt")
        write_json(self.run / "checkpoint_index.json", {"best": "checkpoints/last.ckpt"})
        self.assertEqual(resolve_checkpoint(self.run, "best"), path)
        self.assertEqual(resolve_checkpoint(self.run, "last"), path)

    def test_no_fallback_to_base_or_foreign(self):
        with self.assertRaises(PipelineError): resolve_checkpoint(self.run, "last")
        foreign = self.run / "foreign.ckpt"
        foreign.write_bytes(b"weights")
        with self.assertRaises(PipelineError): resolve_checkpoint(self.run, str(foreign))

    def test_corruption_and_missing_best(self):
        path = self.checkpoint("last.ckpt")
        path.write_bytes(b"broken")
        with self.assertRaises(PipelineError): resolve_checkpoint(self.run, "last")
        with self.assertRaises(PipelineError): resolve_checkpoint(self.run, "best")

    def test_split_tamper(self):
        (self.run / "splits").mkdir()
        for name in ("train", "val", "test"):
            (self.run / "splits" / f"{name}.txt").write_text(name)
        initial = split_signature(self.run)
        (self.run / "splits/train.txt").write_text("changed")
        self.assertNotEqual(split_signature(self.run), initial)


if __name__ == "__main__": unittest.main()
