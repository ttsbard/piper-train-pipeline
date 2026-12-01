#!/usr/bin/env python3
"""Synthesize Russian eval phrases from a published export (08).

Thin wrapper; the implementation lives in
``piper_train_pipeline.exporting.main_synthesize``. See ``--help``
for flags (--export, --text-file, --text, --speaker).
"""
from _entry import main

if __name__ == "__main__":
    main("synthesize")
