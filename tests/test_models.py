import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from piper_train_pipeline.models import ensure_model, piper_paths, resolve_piper_base_key
from piper_train_pipeline.settings import Settings
from piper_train_pipeline.common import PipelineError, sha256, write_json


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.settings = Settings(root=self.root)
        fixture = self.root / "source.bin"
        fixture.write_bytes(b"valid model")
        self.entries = {"sample": {"directory": "sample", "files": [
            {"path": "model.bin", "url": fixture.as_uri(), "size": fixture.stat().st_size, "sha256": sha256(fixture)}]}}

    def test_atomic_local_download_and_idempotence(self):
        with patch("piper_train_pipeline.models.registry", return_value=self.entries):
            path = ensure_model(self.settings, "sample", download=True)
            self.assertTrue((path / "model.bin").exists())
            with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                ensure_model(self.settings, "sample", download=True)
            (path / "model.bin").write_bytes(b"broken")
            with self.assertRaises(PipelineError): ensure_model(self.settings, "sample", download=True)

    def test_offline_never_downloads(self):
        with patch.dict("os.environ", {"OFFLINE": "true"}), patch("piper_train_pipeline.models.registry", return_value=self.entries):
            with patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                with self.assertRaises(PipelineError): ensure_model(Settings(root=self.root), "sample", download=True)

    def test_explicit_pair_must_exist(self):
        with patch.dict("os.environ", {"PIPER_BASE_CHECKPOINT": "missing.ckpt", "PIPER_BASE_CONFIG": "missing.json"}):
            with self.assertRaises(PipelineError): piper_paths(Settings(root=self.root))

    def test_resolve_piper_base_key(self):
        self.assertEqual(resolve_piper_base_key(None), "piper-base")
        self.assertEqual(resolve_piper_base_key("irina"), "piper-base")
        self.assertEqual(resolve_piper_base_key("ruslan"), "piper-base-ruslan")
        self.assertEqual(resolve_piper_base_key("dmitri"), "piper-base-dmitri")
        with self.assertRaises(PipelineError):
            resolve_piper_base_key("unknown")


if __name__ == "__main__": unittest.main()
