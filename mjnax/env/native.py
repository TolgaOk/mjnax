"""Batched, threaded C MuJoCo programs as a JAX FFI custom call.

mjnax's ffi library, shipped by ``mjnax_engines`` once per MuJoCo release, runs a
:class:`Program` on the worlds of a batch on a process-wide pool of native threads, each on
its own reused ``mjData``, and writes into XLA's buffers. The library checks every program
and model, so that a world's outputs depend on its inputs and program alone.
``version=None`` selects the library of the installed ``mujoco`` bindings; a version, that
of a pinned engine. Loading the former turns
off MuJoCo's per-stage profiler (``mjcb_time``, which fills ``MjData.timer``) for the whole
process, since its clock reads cost more than the physics of small models; set
``MJNAX_TIMERS=1`` to keep it. Python owns the lifetime of a model's native context: a
:class:`Context` is held by its owner and by every executable that calls it. The op lowers
for the CPU and for NVIDIA GPUs. In a program compiled for a GPU the worlds still step on the
CPU: the library copies the batch to the host and back around them, without Python, and
compiling such a program warns once per process. Another platform raises, naming the fix.

Public functions:
    available: Whether the library of a MuJoCo release can step now.
    reason: Why it cannot, if it cannot.
    paused: Hold off the batches of a release's library within a block.
    threads: Size of a library's native pool, fixed at its first use.
    context: Native state of a model, created on first use.
    call: Run a program on a batch.

Public classes:
    Program: MuJoCo functions that a call runs on each world, after loading fields.
    Context: Native state of one model, shared by equal models.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import hashlib
import os
import pathlib
import sys
import threading
import warnings
import weakref
from collections.abc import Iterator, Sequence
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import mjnax_engines
import mujoco
import numpy as np
from jax.extend.core import Primitive
from jax.interpreters import batching, mlir
from mujoco import _functions as functions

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
    "xquat",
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
    "ncon",
    "qacc_warmstart",
)
#: Fields of ``mjModel`` that programs may load into the thread's own copy of the model;
#: nothing derived from them is recomputed. ``disableflags`` is ``opt.disableflags``.
MODEL_FIELDS = ("hfield_data", "wrap_prm", "disableflags")
FUNCTIONS = (
    "mj_copyModel",
    "mj_deleteModel",
    "mj_makeData",
    "mj_deleteData",
    "mj_resetData",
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


@dataclasses.dataclass(frozen=True)
class Program:
    """What a call runs on each world: load state fields, then call MuJoCo functions.

    A world resets, loads ``inputs``, and runs ``calls`` in order; a field the program
    neither loads nor computes keeps its value in a reset world. Every field of ``OUTPUTS``
    is returned. The library refuses a program that loads a derived field, runs a function
    zero times, or calls one before computing the stage it needs: ``mj_step``,
    ``mj_forward``, and ``mj_step1`` need only the state, while ``mj_rnePostConstraint``
    needs the accelerations and constraint forces that ``mj_step`` or ``mj_forward``
    compute, and that ``mj_step1`` leaves unsolved.

    Attributes:
        calls: MuJoCo functions of ``mjnax_functions()``, each with the times it runs,
            such as ``(("mj_step", 5), ("mj_step1", 1))``.
        inputs: State fields of ``OUTPUTS`` and fields of ``MODEL_FIELDS``, loaded from
            the input arrays in their order.
    """

    calls: tuple[tuple[str, int], ...]
    inputs: tuple[str, ...]


class _Native:
    """The ffi library of a MuJoCo release, the MuJoCo library it calls, and its guards.

    Attributes:
        version: The pinned engine release, or ``None`` for the installed bindings.
        target: Name of the library's FFI target.
        mj: The MuJoCo library.
        lib: The ffi library.
        functions: MuJoCo functions that programs may call, in the library's order.
    """

    def __init__(self, version: str | None) -> None:
        """Load both libraries, check that they match, and register the FFI target.

        Raises:
            RuntimeError: If the library is missing or does not match its MuJoCo.
        """
        if os.environ.get("MJNAX_NATIVE", "1") == "0":
            raise RuntimeError("disabled by MJNAX_NATIVE=0")
        try:
            path = mjnax_engines.ffi_library(version)
        except (FileNotFoundError, ValueError) as error:
            raise RuntimeError(str(error)) from error
        self.version = version
        lib = ctypes.CDLL(str(path))
        self.mj = mj = self._mujoco() if version is None else self._engine(version)
        if lib.mjnax_version() != mj.mj_version():
            raise RuntimeError(f"built for MuJoCo {lib.mjnax_version()}, loaded {mj.mj_version()}")
        lib.mjnax_outputs.restype = ctypes.c_char_p
        if lib.mjnax_outputs().decode().split(",") != list(OUTPUTS):
            raise RuntimeError("outputs differ from mjnax.env.native.OUTPUTS")
        lib.mjnax_model_fields.restype = ctypes.c_char_p
        if lib.mjnax_model_fields().decode().split(",") != list(MODEL_FIELDS):
            raise RuntimeError("model fields differ from mjnax.env.native.MODEL_FIELDS")
        found = [getattr(mj, name, None) for name in FUNCTIONS]
        fns = [None if fn is None else ctypes.cast(fn, ctypes.c_void_p).value for fn in found]
        lib.mjnax_functions.restype = ctypes.c_char_p
        self.functions = tuple(lib.mjnax_functions().decode().split(","))
        callable_ = [getattr(mj, name, None) for name in self.functions]
        pointers = [
            None if fn is None else ctypes.cast(fn, ctypes.c_void_p).value for fn in callable_
        ]
        self.fixed = [] if version is not None else [ctypes.c_void_p.in_dll(mj, n) for n in FIXED]
        self.also = [value.value for value in self.fixed]
        if self.fixed and os.environ.get("MJNAX_TIMERS", "0") != "1":
            self.fixed[FIXED.index("mjcb_time")].value = None
        self.values = [value.value for value in self.fixed]
        hook = None if version is None else ctypes.c_void_p.in_dll(mj, "mju_user_error")
        array = ctypes.c_void_p * len(self.fixed)
        status = lib.mjnax_init(
            (ctypes.c_void_p * len(fns))(*fns),
            (ctypes.c_void_p * len(pointers))(*pointers),
            len(pointers),
            array(*[ctypes.addressof(value) for value in self.fixed]),
            array(*self.values),
            array(*self.also),
            len(self.fixed),
            None if hook is None else ctypes.byref(hook),
        )
        if status != 0:
            raise RuntimeError(f"MuJoCo {lib.mjnax_version()} lacks a function the library needs")
        lib.mjnax_set_threads.restype = ctypes.c_int
        lib.mjnax_set_threads(_default_threads())
        i64, ptr, text = ctypes.c_int64, ctypes.c_void_p, ctypes.c_char_p
        lib.mjnax_acquire.argtypes = [i64, i64, ptr, text, i64]
        lib.mjnax_check.argtypes = [ptr, i64, ptr, i64, text, i64]
        if version is not None:
            mj.mj_sizeModel.restype = ctypes.c_int
            mj.mj_sizeModel.argtypes = [ctypes.c_void_p]
            mj.mj_saveModel.argtypes = (
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_int,
            )
        lib.mjnax_release.argtypes = [ctypes.c_int64, ctypes.c_int64]
        self.target = f"mjnax_mujoco_{lib.mjnax_version()}"
        for platform, handler in (("cpu", lib.MjnaxMujoco), ("CUDA", lib.MjnaxMujocoFromGpu)):
            jax.ffi.register_ffi_target(self.target, jax.ffi.pycapsule(handler), platform=platform)
        self.lib = lib

    @staticmethod
    def _engine(version: str) -> ctypes.CDLL:
        """The pinned release's library, opened as :class:`~mjnax.env.engine.Engine` does."""
        mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_DEEPBIND", 0)
        return ctypes.CDLL(str(mjnax_engines.library(version)), mode=mode)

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

        The bindings' own defaults, such as the C++ timer in ``mjcb_time``, are allowed. A
        pinned engine's library is mjnax's alone, so it has no such globals to check.
        """
        if self.version is not None:
            return True
        getters = [getattr(mujoco, f"get_{name}", None) for name in FIXED]
        if any(get is not None and get() is not None for get in getters):
            return False
        return all(
            value.value in (fixed, also)
            for value, fixed, also in zip(self.fixed, self.values, self.also, strict=True)
        )


# Root of the cgroup hierarchy; in a container, the container's own cgroup.
_CGROUP = pathlib.Path("/sys/fs/cgroup")


def _quota_cpus() -> int | None:
    """Whole CPUs of the cgroup's CPU quota, at least one, or ``None`` without a quota.

    Reads cgroup v2's ``cpu.max``, else cgroup v1's ``cpu.cfs_quota_us`` and
    ``cpu.cfs_period_us``. Containers often see every host CPU but may use only this many.
    """
    try:
        quota, period = (_CGROUP / "cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota = (_CGROUP / "cpu" / "cpu.cfs_quota_us").read_text()
            period = (_CGROUP / "cpu" / "cpu.cfs_period_us").read_text()
        except OSError:
            return None
    try:
        quota_us, period_us = int(quota), int(period)
    except ValueError:
        return None
    if quota_us <= 0 or period_us <= 0:
        return None
    return max(1, quota_us // period_us)


def _default_threads() -> int:
    """``MJNAX_NTHREAD``, else the CPUs this process may run on, within its CPU quota.

    More threads than the quota allows get throttled and slow every batch down.

    Raises:
        ValueError: If ``MJNAX_NTHREAD`` is not a positive integer.
    """
    if "MJNAX_NTHREAD" in os.environ:
        value = os.environ["MJNAX_NTHREAD"]
        if not value.isdigit() or int(value) < 1:
            raise ValueError(f"MJNAX_NTHREAD must be a positive integer, got {value!r}")
        return int(value)
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    quota = _quota_cpus()
    return count if quota is None else min(count, quota)


_natives: dict[str | None, _Native | str] = {}
_natives_lock = threading.Lock()


def _native(version: str | None = None) -> _Native | str:
    """The loaded library of a MuJoCo release, or why it could not load; loaded once."""
    with _natives_lock:
        if version not in _natives:
            try:
                _natives[version] = _Native(version)
            except (OSError, RuntimeError) as error:
                _natives[version] = str(error)
        return _natives[version]


def available(version: str | None = None) -> bool:
    """Whether a release's native op can run now: loaded, and no Python-reaching callback."""
    native = _native(version)
    return isinstance(native, _Native) and native.callbacks_unset()


def reason(version: str | None = None) -> str | None:
    """Why a release's native op cannot run, or ``None`` if it can."""
    native = _native(version)
    if isinstance(native, str):
        return native
    if not native.callbacks_unset():
        return "a MuJoCo callback or handler is set"
    return None


@contextlib.contextmanager
def paused(version: str | None = None) -> Iterator[None]:
    """Hold off the batches of a release's library, if it is loaded, within the block.

    For callers that swap the release's global error hook for a while, as the compiler of
    MuJoCo 2 does: an error in a batch would otherwise reach their handler.

    Raises:
        RuntimeError: If the batches cannot be held off.
    """
    native = _native(version)
    if isinstance(native, str):
        yield
        return
    if native.lib.mjnax_pause() != 0:
        raise RuntimeError("mjnax could not pause its batches")
    try:
        yield
    finally:
        native.lib.mjnax_resume()


def threads(version: str | None = None) -> int:
    """Size of a release's native pool, fixed at its first use.

    Raises:
        RuntimeError: If the library is not loaded.
    """
    return _loaded(version).lib.mjnax_set_threads(0)


def _loaded(version: str | None = None) -> _Native:
    """The loaded library of a MuJoCo release.

    Raises:
        RuntimeError: If it is not loaded.
    """
    native = _native(version)
    if isinstance(native, str):
        raise RuntimeError(f"mjnax's ffi library is unavailable: {native}")
    return native


class Context:
    """Native state of one model, shared by models with equal bytes.

    The native side copies the model once; later changes to the model are not seen.
    The context lives while this object does; executables that call it keep it alive.

    Attributes:
        key: Fingerprint of the model and library, as two signed 64-bit integers.
        target: FFI target of the library that steps the model.
        functions: MuJoCo functions that programs may call, in the library's order.
        owner: Weak reference to the object whose lifetime bounds the context's.
    """

    def __init__(self, model: Any, version: str | None, owner: Any = None) -> None:
        """Fingerprint the model and acquire its native context.

        Args:
            model: The bindings' ``MjModel``, or the pinned engine's ``Engine``.
            version: The engine's release, or ``None`` for the bindings.
            owner: Object whose lifetime bounds the context's, or ``None``.

        Raises:
            ValueError: If the model has state that programs do not carry between calls:
                plugin state, delay history, plastic state, sleep, or IPC.
            RuntimeError: If the library is not loaded or the model cannot be copied.
        """
        self.owner = None if owner is None else weakref.ref(owner)
        native = _loaded(version)
        if version is None:
            address = model._address
            buffer = np.zeros(functions.mj_sizeModel(model), np.uint8)
            functions.mj_saveModel(model, None, buffer)
            data = buffer.tobytes()
        else:
            address, mj = model._model, native.mj
            size = mj.mj_sizeModel(address)
            raw = ctypes.create_string_buffer(size)
            mj.mj_saveModel(address, None, raw, size)
            data = raw.raw
        digest = hashlib.sha256(f"mjnax {native.target} ".encode())
        digest.update(data)
        raw_digest = digest.digest()
        self.key = (
            int.from_bytes(raw_digest[:8], "little", signed=True),
            int.from_bytes(raw_digest[8:16], "little", signed=True),
        )
        self.target = native.target
        self.functions = native.functions
        self._lib = lib = native.lib
        error = ctypes.create_string_buffer(1024)
        status = lib.mjnax_acquire(*self.key, address, error, len(error))
        if status != 0:
            reason = error.value.decode()
            raise (ValueError if status == 2 else RuntimeError)(reason)
        with _live_lock:
            _live.setdefault(self.key, weakref.WeakSet()).add(self)
        weakref.finalize(self, _release, lib, self.key)


def _release(lib: ctypes.CDLL, key: tuple[int, int]) -> None:
    """Drop a context's native owner, and its key once no context of it is alive."""
    lib.mjnax_release(*key)
    with _live_lock:
        if key in _live and not list(_live[key]):
            del _live[key]


def _alive(key: tuple[int, int], owned: bool = False) -> Context | None:
    """A live context of ``key``, with a live owner if ``owned``, or ``None``."""
    with _live_lock:
        found = list(_live.get(key, ()))
    for context in found:
        if not owned or (context.owner is not None and context.owner() is not None):
            return context
    return None


_contexts: weakref.WeakKeyDictionary[Any, Context] = weakref.WeakKeyDictionary()
_contexts_lock = threading.Lock()


def context(owner: Any, model: Any, version: str | None = None) -> Context:
    """The context of ``owner``, created on first use and freed with it.

    Args:
        owner: Object whose lifetime bounds the context's.
        model: The bindings' ``MjModel``, or the pinned engine's ``Engine``.
        version: The engine's release, or ``None`` for the bindings.
    """
    with _contexts_lock:
        found = _contexts.get(owner)
        if found is None:
            found = _contexts[owner] = Context(model, version, owner)
        return found


def _encode(ctx: Context, program: Program) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """A program as function and field indices, ``(function, times, ...)`` and fields,
    checked by the library as every call checks it.

    Raises:
        ValueError: If a name is not one of the library's functions or fields, or the
            library refuses the program, naming why.
    """
    for name, _ in program.calls:
        if name not in ctx.functions:
            raise ValueError(f"programs call only {', '.join(ctx.functions)}, not {name}")
    inputs = (*OUTPUTS, *MODEL_FIELDS)
    for name in program.inputs:
        if name not in inputs:
            raise ValueError(f"{name} is not a field of OUTPUTS or MODEL_FIELDS")
    calls = tuple(
        n for name, times in program.calls for n in (ctx.functions.index(name), int(times))
    )
    fields = tuple(inputs.index(name) for name in program.inputs)
    error = ctypes.create_string_buffer(1024)
    status = ctx._lib.mjnax_check(
        (ctypes.c_int64 * len(calls))(*calls),
        len(calls),
        (ctypes.c_int64 * len(fields))(*fields),
        len(fields),
        error,
        len(error),
    )
    if status != 0:
        raise ValueError(error.value.decode().removeprefix("mjnax: "))
    return calls, fields


def call(
    ctx: Context,
    program: Program,
    inputs: Sequence[jax.Array],
    shapes: Sequence[tuple[int, ...]],
    alternative: tuple[jax.Array, Program, Sequence[jax.Array]] | None = None,
) -> list[jax.Array]:
    """Run ``program`` on one world, or on a batch under ``vmap``.

    Args:
        ctx: Context of the model.
        program: What to run on each world.
        inputs: Float arrays of one world, one per input field of the program, all of one
            dtype.
        shapes: Shapes of the outputs of one world, in the order of ``OUTPUTS``.
        alternative: ``(flag, program, inputs)``: run that program instead on a world whose
            scalar ``flag`` is nonzero.

    Returns:
        The outputs, of the inputs' dtype.

    Raises:
        ValueError: If a program is invalid or its inputs do not match its fields.
    """
    calls, fields = _encode(ctx, program)
    if len(inputs) != len(fields):
        raise ValueError(f"the program loads {len(fields)} fields, given {len(inputs)} arrays")
    other: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    arrays = list(inputs)
    if alternative is not None:
        flag, program_b, inputs_b = alternative
        other = _encode(ctx, program_b)
        if not other[0]:
            raise ValueError("an alternative program must call a function")
        if len(inputs_b) != len(other[1]):
            raise ValueError("the alternative program's inputs do not match its fields")
        arrays = [flag, *inputs_b, *inputs]
    dtype = jnp.result_type(*arrays)
    outs = tuple((tuple(shape), np.dtype(dtype).name) for shape in shapes)
    return _p.bind(
        *arrays,
        key=ctx.key,
        target=ctx.target,
        program=calls,
        inputs=fields,
        alternative=other[0],
        alternative_inputs=other[1],
        outs=outs,
    )


# Every live context by key; equal models share a key and one native context. Primitive
# parameters hold only the key, since JAX caches keep parameters alive; executables hold
# a context through a keepalive instead.
_live: dict[tuple[int, int], weakref.WeakSet[Context]] = {}
_live_lock = threading.Lock()


_p = Primitive("mjnax_mujoco")
_p.multiple_results = True
# Compiled calls outside ``jit``, by owner. JAX's own cache for them is global and keeps
# every compiled call, and through its keepalive the context, after the owner is gone.
_eager: weakref.WeakKeyDictionary[Any, dict[Any, Any]] = weakref.WeakKeyDictionary()
_eager_lock = threading.Lock()


@_p.def_impl
def _impl(*args: Any, **params: Any) -> Any:
    """Run the op outside ``jit``, compiled once per owner and parameters.

    Raises:
        RuntimeError: If the context or its owner is gone.
    """
    context = _alive(params["key"], owned=True)
    owner = None if context is None or context.owner is None else context.owner()
    if owner is None:
        raise RuntimeError("mjnax: the context of this call is gone")
    with _eager_lock:
        calls = _eager.setdefault(owner, {})
        name = tuple(sorted(params.items()))
        if name not in calls:
            calls[name] = jax.jit(functools.partial(_p.bind, **params))
        call = calls[name]
    with jax.disable_jit(False):
        return call(*args)


@_p.def_abstract_eval
def _abstract(*args: Any, outs: Any, **params: Any) -> list[Any]:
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
    context = _alive(params["key"])
    if context is None:
        raise RuntimeError("mjnax: the context of this call is gone")
    ctx.module_context.add_keepalive(context)
    rule = jax.ffi.ffi_lowering(params["target"])
    key_hi, key_lo = params["key"]
    ints = {
        name: np.asarray(params[name], np.int64)
        for name in ("program", "inputs", "alternative", "alternative_inputs")
    }
    return rule(ctx, *operands, key_hi=np.int64(key_hi), key_lo=np.int64(key_lo), **ints)


@functools.cache
def _warn_gpu(threads: int) -> None:
    """Warn, once per process, that a program compiled for a GPU steps on the CPU."""
    warnings.warn(
        f"mjnax's Mujoco backend runs on the CPU, also in this program compiled for the GPU: "
        f"its worlds step on {threads} CPU threads, copied from the GPU and back at every "
        "step. Results are the same, and the CPU's cores set the speed. To simulate on the "
        "GPU, use the MjxWarp or Mjx backend, for the tasks that run on them",
        stacklevel=2,
    )


def _lower_gpu(ctx: mlir.LoweringRuleContext, *operands: Any, **params: Any) -> Any:
    """Lower for an NVIDIA GPU, to the FFI target's handler there, and say where it steps."""
    lowered = _lower(ctx, *operands, **params)
    context = _alive(params["key"])
    if context is not None:
        _warn_gpu(context._lib.mjnax_set_threads(0))
    return lowered


def _refuse(ctx: mlir.LoweringRuleContext, *operands: Any, **params: Any) -> Any:
    """Refuse to lower for a platform other than the CPU and NVIDIA GPUs.

    Raises:
        RuntimeError: Always, naming how to place the steps on the CPU.
    """
    platforms = ", ".join(ctx.module_context.platforms)
    raise RuntimeError(
        f"mjnax's Mujoco backend runs in programs compiled for the CPU or an NVIDIA GPU, but "
        f"this one is compiled for {platforms}. Collect the steps in a program of their own on "
        "the CPU, inside `with jax.default_device(jax.devices('cpu')[0]):` or with every input "
        "put there by jax.device_put, and keep the training on the accelerator: put the "
        "parameters on the CPU and the collected batch back"
    )


mlir.register_lowering(_p, _refuse)
mlir.register_lowering(_p, _lower, platform="cpu")
mlir.register_lowering(_p, _lower_gpu, platform="cuda")
