"""Portable loading of explicitly selected, trusted Lightning checkpoints."""
from __future__ import annotations

import pathlib
import pickle
import types


class PortableUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "pathlib" and name in ("PosixPath", "WindowsPath"):
            return pathlib.Path
        return super().find_class(module, name)


def load_checkpoint(path, map_location="cpu"):
    import torch
    portable = types.ModuleType("piper_portable_pickle")
    portable.__dict__.update(pickle.__dict__)
    portable.Unpickler = PortableUnpickler
    return torch.load(str(path), map_location=map_location, weights_only=False, pickle_module=portable)
