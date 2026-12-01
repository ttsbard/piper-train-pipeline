"""Trusted loading of Piper/Lightning training checkpoints.

Why ``weights_only=False``
-------------------------
Piper checkpoints (``piper.train.vits.lightning.VitsModel``) are PyTorch
Lightning pickles. Besides tensors they embed ``hyper_parameters`` with plain
Python objects (tuples, optional dataset payloads) that the strict
``weights_only=True`` unpickler added in torch >= 2.6 rejects outright.
Loading them therefore requires ``torch.load(..., weights_only=False)``,
which executes the pickle payload. This is a deliberate trust decision:

* only call :func:`load_checkpoint` on checkpoints produced by this
  pipeline's own training runs (paths come from
  :func:`piper_train_pipeline.training.resolve_checkpoint`, scoped inside the
  run directory) or files a human has explicitly marked as trusted;
* never point it at downloads, user uploads, or random files from the
  internet.
"""

from __future__ import annotations

import inspect
import logging
import pathlib
import pickle
from pathlib import Path, PurePath
from typing import Any, Mapping, Optional, Union

from ..common import PipelineError

_LOGGER = logging.getLogger(__name__)

PathLike = Union[str, Path]


class _CrossPlatformUnpickler(pickle.Unpickler):
    """Unpickle pathlib classes safely regardless of where the file was written.

    Checkpoints trained on Linux embed ``pathlib.PosixPath`` in
    ``hyper_parameters``; instantiating that class on Windows raises
    ``NotImplementedError`` mid-unpickle. The pure flavors construct on every
    OS, so all four pathlib names are remapped to them (values survive with
    identical text; :func:`_normalize_hparam_values` turns them into ``str``).
    """

    _REMAP = {
        ("pathlib", "PosixPath"): pathlib.PurePosixPath,
        ("pathlib", "PurePosixPath"): pathlib.PurePosixPath,
        ("pathlib", "WindowsPath"): pathlib.PureWindowsPath,
        ("pathlib", "PureWindowsPath"): pathlib.PureWindowsPath,
    }

    def find_class(self, module: str, name: str):
        remapped = self._REMAP.get((module, name))
        if remapped is not None:
            return remapped
        return super().find_class(module, name)


class _PickleProxy:
    """``pickle`` module shim for ``torch.load(pickle_module=...)``."""

    Unpickler = _CrossPlatformUnpickler

    def __getattr__(self, name: str) -> Any:
        return getattr(pickle, name)


_PICKLE_PROXY = _PickleProxy()


def load_checkpoint(path: PathLike, map_location: Any = "cpu") -> Any:
    """``torch.load`` a *trusted* Piper training checkpoint.

    Documented consequence: the checkpoint is a Lightning pickle, so this runs
    with ``weights_only=False`` and will execute code embedded in the file.
    See the module docstring for the trust contract. Path objects pickled on
    another OS are remapped to portable pure-path flavors.
    """
    import torch  # lazy: keeps --help/--dry-run light

    return torch.load(
        str(path),
        map_location=map_location,
        weights_only=False,
        pickle_module=_PICKLE_PROXY,
    )


def _normalize_hparam_values(value: Any) -> tuple[Any, bool]:
    """Recursively turn PurePath instances into plain strings.

    Returns ``(normalized_value, changed)``. Everything else is preserved
    verbatim (tuples stay tuples, dicts stay dicts).
    """
    if isinstance(value, PurePath):
        return str(value), True
    if isinstance(value, dict):
        changed = False
        normalized = {}
        for key, item in value.items():
            normalized[key], item_changed = _normalize_hparam_values(item)
            changed = changed or item_changed
        return normalized, changed
    if isinstance(value, (list, tuple)):
        changed = False
        normalized = []
        for item in value:
            new_item, item_changed = _normalize_hparam_values(item)
            normalized.append(new_item)
            changed = changed or item_changed
        if isinstance(value, tuple):
            return tuple(normalized), changed
        return normalized, changed
    return value, False


def filter_legacy_hparams(
    hparams: Mapping[str, Any],
    *,
    model_cls: Optional[type] = None,
) -> tuple[dict, list[str]]:
    """Keep hyperparams the target ``__init__`` accepts; report the rest.

    Older Piper checkpoints carry keys from long-gone training CLIs
    (``precision``, ``max_epochs``, ...). They are dropped *by name* against
    ``inspect.signature(model_cls.__init__)``; every compatible key is
    preserved verbatim -- nothing is "sanitized" blindly. The dropped keys are
    returned so callers can record them in provenance metadata.

    ``model_cls`` defaults to the installed
    ``piper.train.vits.lightning.VitsModel`` (imported lazily, pulling in
    torch). Tests may pass any lightweight stand-in class.
    """
    if model_cls is None:
        from piper.train.vits.lightning import (  # noqa: N813  (lazy, torch)
            VitsModel as model_cls,
        )

    signature = inspect.signature(model_cls.__init__)
    accepted = {
        name
        for name, param in signature.parameters.items()
        if name != "self"
        and param.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    }

    kept: dict = {}
    dropped: list[str] = []
    for key, value in dict(hparams).items():
        if key in accepted:
            kept[key] = value
        else:
            dropped.append(key)
    return kept, sorted(dropped)


def load_vits_model(
    path: PathLike,
    map_location: Any = "cpu",
) -> tuple[Any, dict]:
    """Load a Piper ``VitsModel`` from ``.ckpt`` for inference.

    Strategy:

    1. Preferred: ``VitsModel.load_from_checkpoint`` (exact upstream behavior,
       Lightning handles hparams + state dict).
    2. Fallback for legacy/foreign Lightning checkpoints that fail there:
       manual load -- filter hyperparams via :func:`filter_legacy_hparams`,
       build ``VitsModel(**filtered)``, then ``load_state_dict(strict=True)``.

    Returns ``(model, info)`` where ``info`` records ``mode``
    (``load_from_checkpoint`` / ``manual``) and ``filtered_out`` hparam keys.
    Callers must call ``model.eval()`` before inference/export.
    """
    from piper.train.vits.lightning import VitsModel  # lazy, torch

    checkpoint_path = str(path)
    info: dict = {"mode": None, "filtered_out": []}

    try:
        model = VitsModel.load_from_checkpoint(checkpoint_path, map_location=map_location)
        info["mode"] = "load_from_checkpoint"
        return model, info
    except Exception as exc:  # noqa: BLE001  (any failure -> documented fallback)
        _LOGGER.warning(
            "load_from_checkpoint failed (%s: %s); falling back to manual "
            "load with filtered hyperparams",
            type(exc).__name__,
            exc,
        )
        info["load_from_checkpoint_error"] = f"{type(exc).__name__}: {exc}"

    checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, dict):
        raise PipelineError(
            f"Unrecognized checkpoint payload in {checkpoint_path}: expected a "
            f"dict, got {type(checkpoint).__name__}"
        )

    raw_hparams = checkpoint.get("hyper_parameters") or {}
    if not isinstance(raw_hparams, Mapping):
        raise PipelineError(
            f"Checkpoint {checkpoint_path}: hyper_parameters is "
            f"{type(raw_hparams).__name__}, expected a mapping"
        )
    kept, dropped = filter_legacy_hparams(raw_hparams, model_cls=VitsModel)
    info["mode"] = "manual"
    info["filtered_out"] = dropped

    # Cross-platform fixup: PosixPath values pickled on the training box come
    # back as Pure*Path; the model code expects plain strings.
    for key in list(kept):
        kept[key], changed = _normalize_hparam_values(kept[key])
        if changed:
            info.setdefault("path_values_normalized", []).append(key)

    state_dict = checkpoint.get("state_dict")
    if state_dict is None:
        raise PipelineError(
            f"Checkpoint {checkpoint_path} has no state_dict; cannot load model"
        )

    try:
        model = VitsModel(**kept)
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise PipelineError(
            f"Strict state_dict load from {checkpoint_path} failed "
            f"(incompatible architecture or partially trained checkpoint): {exc}"
        ) from exc
    return model, info
