"""Compatibility helpers for NumPy-backed pickle archives.

NumPy 2 writes array reconstruction references below ``numpy._core``. NumPy
1 uses the equivalent public module path ``numpy.core`` and otherwise cannot
open those archives. The fallback unpickler below remaps only that module
prefix; all other pickle globals retain the standard loading behavior.
"""

from __future__ import annotations

import pickle
from typing import Any, BinaryIO


class _Numpy1CompatUnpickler(pickle.Unpickler):
    """Load NumPy 2 array pickles under NumPy 1."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_numpy_pickle(handle: BinaryIO) -> Any:
    """Load a pickle, retrying NumPy 2 module paths under NumPy 1 if needed."""

    position = handle.tell()
    try:
        return pickle.load(handle)
    except ModuleNotFoundError as error:
        if error.name != "numpy._core" and not (
            error.name and error.name.startswith("numpy._core.")
        ):
            raise
        handle.seek(position)
        return _Numpy1CompatUnpickler(handle).load()
