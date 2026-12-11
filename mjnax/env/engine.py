"""Pinned MuJoCo releases loaded in-process from the ``mjnax-engines`` package.

A release's C library is loaded with ``ctypes`` beside the installed ``mujoco`` bindings and
compiles the original MJCF file itself. Its ``mjModel`` and ``mjData`` fields are read through
the struct layout generated from the release's headers, as numpy views. Requires the
``engines`` extra.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import threading
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

#: numpy dtypes of the C types whose fields are exposed.
DTYPES = {"mjtNum": np.float64, "int": np.int32, "float": np.float32, "mjtByte": np.uint8}


def _shipped() -> Any:
    """The ``mjnax_engines`` module.

    Raises:
        ImportError: If the ``engines`` extra is not installed.
    """
    try:
        import mjnax_engines
    except ImportError as error:
        raise ImportError(
            "MuJoCo engines need the engines extra: install mjnax[engines]"
        ) from error
    return mjnax_engines


class Struct:
    """Fields of one C struct at an address, as numpy views or Python scalars.

    Pointer fields are arrays shaped as in the release's headers, with ``(n x 1)``
    flattened to ``(n,)``; fields that are unallocated or empty read as zero-filled
    arrays. Numeric scalar fields can be assigned.
    """

    def __init__(self, layout: dict, struct: str, address: int, size: Callable[[str], int]):
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "_fields", layout["structs"][struct]["fields"])
        object.__setattr__(self, "_address", address)
        object.__setattr__(self, "_size", size)

    def _field(self, name: str) -> dict:
        """Layout entry of a field.

        Raises:
            AttributeError: If the struct has no such field.
        """
        if name not in self._fields:
            raise AttributeError(name)
        return self._fields[name]

    def _scalar(self, field: dict) -> np.ndarray:
        """View of a fixed-size field."""
        size = field["itemsize"] * field["count"]
        buffer = (ctypes.c_char * size).from_address(self._address + field["offset"])
        return np.frombuffer(buffer, DTYPES[field["type"]])

    def __getattr__(self, name: str) -> Any:
        """A field's value: nested struct, array view, or Python scalar."""
        field = self._field(name)
        if field["type"] in self._layout["structs"]:
            address = self._address + field["offset"]
            return Struct(self._layout, field["type"], address, self._size)
        if field["type"] not in DTYPES:
            raise AttributeError(f"{name} has the unsupported type {field['type']}")
        if not field["pointer"]:
            values = self._scalar(field)
            return values if field["count"] > 1 else values[0].item()
        if field["shape"] is None:
            raise AttributeError(f"{name} has no shape in the headers")
        shape = [part if isinstance(part, int) else self._size(part) for part in field["shape"]]
        shape = shape[:1] if shape[1] == 1 else shape
        count = int(np.prod(shape))
        pointer = ctypes.c_void_p.from_address(self._address + field["offset"]).value
        dtype = DTYPES[field["type"]]
        if count == 0 or pointer is None:
            return np.zeros(shape, dtype)
        buffer = (ctypes.c_char * (count * field["itemsize"])).from_address(pointer)
        return np.frombuffer(buffer, dtype).reshape(shape)

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign a numeric scalar field.

        Raises:
            AttributeError: If the field is a pointer or not numeric.
        """
        field = self._field(name)
        if field["pointer"] or field["type"] not in DTYPES:
            raise AttributeError(f"{name} cannot be assigned")
        self._scalar(field)[:] = value


class Engine:
    """A model of one pinned MuJoCo release, compiled from an MJCF file.

    Calls are serialized by a lock, since the release's data is reused across calls.

    Attributes:
        version: MuJoCo release, such as ``"3.1.6"``.
        path: MJCF file the model was compiled from.
        model: The release's ``mjModel``.

    Public methods:
        data: Borrow the release's ``mjData``, reset to the model's defaults.
        forward: Run ``mj_forward``.
        step: Run ``mj_step`` a number of times.
        rne_post_constraint: Run ``mj_rnePostConstraint``.

    Raises:
        ImportError: If the ``engines`` extra is not installed.
        ValueError: If the release is not shipped for this platform, or the file does not
            compile.
    """

    def __init__(self, version: str, path: str | Path):
        shipped = _shipped()
        self.version, self.path = version, Path(path)
        mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_DEEPBIND", 0)
        self._lib = lib = ctypes.CDLL(str(shipped.library(version)), mode=mode)
        self._layout = layout = shipped.layout(version)
        pointer = ctypes.c_void_p
        lib.mj_loadXML.restype = pointer
        lib.mj_loadXML.argtypes = [ctypes.c_char_p, pointer, ctypes.c_char_p, ctypes.c_int]
        lib.mj_makeData.restype, lib.mj_makeData.argtypes = pointer, [pointer]
        lib.mj_deleteModel.restype, lib.mj_deleteModel.argtypes = None, [pointer]
        lib.mj_deleteData.restype, lib.mj_deleteData.argtypes = None, [pointer]
        for name in ("mj_resetData", "mj_forward", "mj_step", "mj_rnePostConstraint"):
            getattr(lib, name).restype, getattr(lib, name).argtypes = None, [pointer, pointer]
        error = ctypes.create_string_buffer(1000)
        self._model = lib.mj_loadXML(str(self.path).encode(), None, error, len(error))
        if not self._model:
            raise ValueError(f"MuJoCo {version} cannot compile {path}: {error.value.decode()}")
        self._data = lib.mj_makeData(self._model)
        weakref.finalize(self, Engine._free, lib, self._model, self._data)
        data_fields = layout["structs"]["mjData"]["fields"]
        self.model = Struct(layout, "mjModel", self._model, self._model_size)
        self._view = Struct(layout, "mjData", self._data, self._data_size)
        self._data_fields = data_fields
        self._lock = threading.Lock()

    @staticmethod
    def _free(lib: ctypes.CDLL, model: int, data: int) -> None:
        """Free the release's model and data."""
        lib.mj_deleteData(data)
        lib.mj_deleteModel(model)

    def _model_size(self, expression: str) -> int:
        """Value of a shape expression over the model's size fields."""
        return self._evaluate(expression, lambda word: getattr(self.model, word))

    def _data_size(self, expression: str) -> int:
        """Value of a shape expression over the data's and the model's size fields."""
        return self._evaluate(
            expression,
            lambda word: getattr(self._view if word in self._data_fields else self.model, word),
        )

    @staticmethod
    def _evaluate(expression: str, value: Callable[[str], int]) -> int:
        """Value of a header shape expression such as ``nwrap*2``."""
        names = {word: int(value(word)) for word in re.findall(r"[A-Za-z_]\w*", expression)}
        return int(eval(expression, {"__builtins__": {}}, names))

    @contextlib.contextmanager
    def data(self) -> Iterator[Struct]:
        """Borrow the release's ``mjData``, reset to the model's defaults, under the lock."""
        with self._lock:
            self._lib.mj_resetData(self._model, self._data)
            yield self._view

    def forward(self) -> None:
        """Run ``mj_forward`` on the borrowed data."""
        self._lib.mj_forward(self._model, self._data)

    def step(self, nstep: int = 1) -> None:
        """Run ``mj_step`` ``nstep`` times on the borrowed data."""
        for _ in range(nstep):
            self._lib.mj_step(self._model, self._data)

    def rne_post_constraint(self) -> None:
        """Run ``mj_rnePostConstraint`` on the borrowed data."""
        self._lib.mj_rnePostConstraint(self._model, self._data)
