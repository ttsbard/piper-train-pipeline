"""Compatibility helpers for loading Piper training checkpoints.

Checkpoints produced by ``piper.train`` (PyTorch Lightning) are pickle files:
``torch.load`` on them must run with ``weights_only=False``, which executes
arbitrary pickle payloads. Only ever pass files produced by this pipeline's own
training runs (resolved through :func:`piper_train_pipeline.training.resolve_checkpoint`)
or otherwise explicitly trusted sources.

Heavy dependencies (``torch``, ``piper``) are imported lazily inside the
functions so that ``--help`` / ``--dry-run`` code paths stay fast.
"""

from .checkpoints import (
    filter_legacy_hparams,
    load_checkpoint,
    load_vits_model,
)

__all__ = [
    "filter_legacy_hparams",
    "load_checkpoint",
    "load_vits_model",
]
