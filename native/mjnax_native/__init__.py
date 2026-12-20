"""Batched, threaded C MuJoCo steps for mjnax as a JAX FFI custom call on CPU.

The native library steps the worlds of a batch on a process-wide pool of native threads,
each on its own reused ``mjData``, and writes into XLA's buffers. Loading it turns off
MuJoCo's per-stage profiler (``mjcb_time``, which fills ``MjData.timer``) for the whole
process, since its clock reads cost more than the physics of small models; set
``MJNAX_TIMERS=1`` to keep it. Python owns the
lifetime of a model's native context: a :class:`Context` is held by its owner and by
every executable that calls it.

Public functions:
    available: Whether the native library is loaded for the installed MuJoCo.
    reason: Why it is not, if it is not.
    threads: Size of the native pool, fixed at its first use.
    call: Run the native op on a batch.

Public classes:
    Context: Native state of one model, shared by equal models.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import pathlib
import sys
import threading
import weakref
from collections.abc import Sequence
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import mujoco
import numpy as np
from jax._src import dispatch
from jax.extend.core import Primitive
from jax.interpreters import batching, mlir
from mujoco import _functions as functions
from mujoco import _structs as structs

INIT, STEP, STEP_OR_INIT = 0, 1, 2
OUTPUTS = (
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "time",
    "mocap_pos",
    "mocap_quat",
    "xpos",
    "xmat",
    "xipos",
    "xanchor",
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "subtree_com",
    "cinert",
    "cvel",
    "cfrc_ext",
    "qfrc_actuator",
    "qfrc_constraint",
    "sensordata",
    "qacc_warmstart",
)
FUNCTIONS = (
    "mj_copyModel",
    "mj_deleteModel",
    "mj_makeData",
    "mj_deleteData",
    "mj_resetData",
    "mj_forward",
    "mj_step",
    "mj_rnePostConstraint",
    "_mjPRIVATE_setTlsLogHandler",
    "mj_stateSize",
    "mj_getState",
    "mj_setState",
)
FIXED = (
    "mju_user_malloc",
    "mju_user_free",
    "mju_user_error",
    "mju_user_warning",
    "mjcb_passive",
    "mjcb_control",
    "mjcb_contactfilter",
    "mjcb_sensor",
    "mjcb_time",
    "mjcb_act_dyn",
    "mjcb_act_gain",
    "mjcb_act_bias",
)
TARGET = "mjnax_mujoco"
SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")


class _Native:
    """The loaded library, the MuJoCo library it calls, and the globals it guards."""

    def __init__(self) -> None:
        """Load both libraries, check that they match, and register the FFI target.

        Raises:
            RuntimeError: If the library is missing or does not match the installed MuJoCo.
        """
        if os.environ.get("MJNAX_NATIVE", "1") == "0":
            raise RuntimeError("disabled by MJNAX_NATIVE=0")
        path = pathlib.Path(__file__).parent / f"libmjnax_native{SUFFIX}"
        if not path.exists():
            raise RuntimeError(f"{path.name} is not built")
        lib = ctypes.CDLL(str(path))
        if lib.mjnax_version() != functions.mj_version():
            raise RuntimeError(
                f"built for MuJoCo {lib.mjnax_version()}, installed {functions.mj_version()}"
            )
        lib.mjnax_outputs.restype = ctypes.c_char_p
        if lib.mjnax_outputs().decode().split(",") != list(OUTPUTS):
            raise RuntimeError("outputs differ from mjnax_native.OUTPUTS")
        mj = self._mujoco()
        try:
            fns = [ctypes.cast(getattr(mj, name), ctypes.c_void_p).value for name in FUNCTIONS]
        except AttributeError as error:
            raise RuntimeError(f"MuJoCo does not export {error}") from error
        self.fixed = [ctypes.c_void_p.in_dll(mj, name) for name in FIXED]
        self.also = [value.value for value in self.fixed]
        if os.environ.get("MJNAX_TIMERS", "0") != "1":
            self.fixed[FIXED.index("mjcb_time")].value = None
        self.values = [value.value for value in self.fixed]
        array = ctypes.c_void_p * len(self.fixed)
        lib.mjnax_init(
            (ctypes.c_void_p * len(fns))(*fns),
            array(*[ctypes.addressof(value) for value in self.fixed]),
            array(*self.values),
            array(*self.also),
            len(self.fixed),
        )
        lib.mjnax_set_threads.restype = ctypes.c_int
        lib.mjnax_set_threads(_default_threads())
        lib.mjnax_acquire.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int]
        lib.mjnax_release.argtypes = [ctypes.c_int64, ctypes.c_int64]
        jax.ffi.register_ffi_target(TARGET, jax.ffi.pycapsule(lib.MjnaxMujoco), platform="cpu")
        self.lib = lib

    @staticmethod
    def _mujoco() -> ctypes.CDLL:
        """The MuJoCo library that the bindings loaded, never a second copy.

        Raises:
            RuntimeError: If the library is not the loaded one.
        """
        root = pathlib.Path(mujoco.__file__).parent
        found = sorted(root.glob("libmujoco*")) + sorted(root.glob("mujoco.dll"))
        if not found:
            raise RuntimeError("no MuJoCo library in the mujoco package")
        if sys.platform == "win32":
            return ctypes.CDLL(str(found[0]))
        try:
            return ctypes.CDLL(str(found[0]), mode=os.RTLD_NOLOAD)
        except OSError as error:
            raise RuntimeError("the mujoco package's library is not loaded") from error

    def callbacks_unset(self) -> bool:
        """Whether no user callback or handler is set in MuJoCo, through the bindings or not.

        The bindings' own defaults, such as the C++ timer in ``mjcb_time``, are allowed.
        """
        getters = [getattr(mujoco, f"get_{name}", None) for name in FIXED]
        if any(get is not None and get() is not None for get in getters):
            return False
        return all(
            value.value in (fixed, also)
            for value, fixed, also in zip(self.fixed, self.values, self.also, strict=True)
        )


def _default_threads() -> int:
    """``MJNAX_NTHREAD``, else the CPUs this process may use."""
    if "MJNAX_NTHREAD" in os.environ:
        return int(os.environ["MJNAX_NTHREAD"])
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return count or 1


@functools.cache
def _native() -> _Native | str:
    """The loaded library, or why it could not load."""
    try:
        return _Native()
    except (OSError, RuntimeError) as error:
        return str(error)


def available() -> bool:
    """Whether the native op can run now: loaded, and no Python-reaching callback set."""
    native = _native()
    return isinstance(native, _Native) and native.callbacks_unset()


def reason() -> str | None:
    """Why the native op cannot run, or ``None`` if it can."""
    native = _native()
    if isinstance(native, str):
        return native
    if not native.callbacks_unset():
        return "a MuJoCo callback or handler is set"
    return None


def threads() -> int:
    """Size of the native pool, fixed at its first use.

    Raises:
        RuntimeError: If the library is not loaded.
    """
    return _loaded().lib.mjnax_set_threads(0)


def _loaded() -> _Native:
    """The loaded library.

    Raises:
        RuntimeError: If it is not loaded.
    """
    native = _native()
    if isinstance(native, str):
        raise RuntimeError(f"mjnax-native is unavailable: {native}")
    return native


class Context:
    """Native state of one model, shared by models with equal bytes.

    The native side copies the model once; later changes to ``mj_model`` are not seen.
    The context lives while this object does; executables that call it keep it alive.

    Attributes:
        key: Fingerprint of the model and settings, as two signed 64-bit integers.
    """

    def __init__(self, mj_model: structs.MjModel, contact_forces: bool) -> None:
        """Fingerprint the model and acquire its native context.

        Raises:
            RuntimeError: If the library is not loaded or the model cannot be copied.
        """
        lib = _loaded().lib
        size = functions.mj_sizeModel(mj_model)
        buffer = np.zeros(size, np.uint8)
        functions.mj_saveModel(mj_model, None, buffer)
        digest = hashlib.sha256()
        digest.update(f"mjnax-native {functions.mj_version()} {int(contact_forces)} ".encode())
        digest.update(buffer.tobytes())
        raw = digest.digest()
        self.key = (
            int.from_bytes(raw[:8], "little", signed=True),
            int.from_bytes(raw[8:16], "little", signed=True),
        )
        status = lib.mjnax_acquire(*self.key, mj_model._address, int(contact_forces))
        if status != 0:
            raise RuntimeError(f"mjnax-native could not copy the model (status {status})")
        key_hi, key_lo = self.key
        weakref.finalize(self, lib.mjnax_release, key_hi, key_lo)


_contexts: weakref.WeakKeyDictionary[Any, Context] = weakref.WeakKeyDictionary()
_contexts_lock = threading.Lock()


def context(owner: Any, mj_model: structs.MjModel, contact_forces: bool) -> Context:
    """The context of ``owner``, created on first use and freed with it."""
    with _contexts_lock:
        found = _contexts.get(owner)
        if found is None:
            found = _contexts[owner] = Context(mj_model, contact_forces)
        return found


def call(
    ctx: Context,
    op: int,
    nstep: int,
    inputs: Sequence[jax.Array],
    shapes: Sequence[tuple[int, ...]],
) -> list[jax.Array]:
    """Run ``op`` on one world, or on a batch under ``vmap``.

    Args:
        ctx: Context of the model.
        op: ``INIT``, ``STEP``, or ``STEP_OR_INIT``.
        nstep: Physics steps per step.
        inputs: Float arrays of one world, all of one dtype.
        shapes: Shapes of the outputs of one world, in the order of ``OUTPUTS``.

    Returns:
        The outputs, of the inputs' dtype.
    """
    dtype = jnp.result_type(*inputs)
    outs = tuple((tuple(shape), np.dtype(dtype).name) for shape in shapes)
    _live[ctx.key] = ctx
    return _p.bind(*inputs, key=ctx.key, op=op, nstep=nstep, outs=outs)


# Live contexts by key. Primitive parameters hold only the key, since JAX caches keep
# parameters alive; executables hold the context through a keepalive instead.
_live: weakref.WeakValueDictionary[tuple[int, int], Context] = weakref.WeakValueDictionary()


_p = Primitive("mjnax_mujoco")
_p.multiple_results = True
dispatch.simple_impl(_p)


@_p.def_abstract_eval
def _abstract(*args: Any, key: tuple[int, int], op: int, nstep: int, outs: Any) -> list[Any]:
    """Output avals from the declared shapes."""
    return [jax.core.ShapedArray(shape, np.dtype(dtype)) for shape, dtype in outs]


def _batch(args: Sequence[Any], dims: Sequence[Any], **params: Any) -> tuple[Any, Any]:
    """Batch along a new leading axis of every input and output."""
    size = next(a.shape[d] for a, d in zip(args, dims, strict=True) if d is not None)
    args = [
        jnp.broadcast_to(a, (size, *a.shape)) if d is None else jnp.moveaxis(a, d, 0)
        for a, d in zip(args, dims, strict=True)
    ]
    outs = tuple(((size, *shape), dtype) for shape, dtype in params["outs"])
    results = _p.bind(*args, **{**params, "outs": outs})
    return results, [0] * len(results)


batching.primitive_batchers[_p] = _batch


def _lower(ctx: mlir.LoweringRuleContext, *operands: Any, **params: Any) -> Any:
    """Keep the context alive with the executable and lower to the FFI target.

    Raises:
        RuntimeError: If no context of the key is alive.
    """
    context = _live.get(params["key"])
    if context is None:
        raise RuntimeError("mjnax-native: the context of this call is gone")
    ctx.module_context.add_keepalive(context)
    rule = jax.ffi.ffi_lowering(TARGET)
    key_hi, key_lo = params["key"]
    return rule(
        ctx,
        *operands,
        op=np.int64(params["op"]),
        key_hi=np.int64(key_hi),
        key_lo=np.int64(key_lo),
        nstep=np.int64(params["nstep"]),
    )


mlir.register_lowering(_p, _lower, platform="cpu")
