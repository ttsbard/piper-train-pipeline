#!/usr/bin/env python3
"""Export a trained Piper run to ONNX or a sherpa-onnx package (07).

Thin wrapper; the implementation lives in
``piper_train_pipeline.exporting``. See ``--help`` for flags
(--run, --checkpoint, --format, --export-id, --dry-run).
"""
from _entry import main

if __name__ == "__main__":
    main("export")
