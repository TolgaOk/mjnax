"""Physics backends that advance MuJoCo models.

Every backend returns :class:`Data`, a backend-independent view of the quantities
that tasks read, together with a ``native`` payload that only the backend uses.

- :class:`Mjx` steps MJX on its JAX implementation; differentiable and
  available on every accelerator.
- :class:`MjxWarp` steps MJX on its Warp implementation in float32, on CUDA GPUs
  or the CPU; requires the ``warp`` extra.
- :class:`Mujoco` steps C MuJoCo on the host through ``jax.pure_callback``, a batch
  of worlds per call on a pool of threads; it is the reference against which the
  other backends are compared. Given an
  :class:`~mjnax.env.engine.Engine`, it steps that pinned MuJoCo release instead of the
  installed one.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import threading
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, final

import chex
import jax
import jax.numpy as jnp
import numpy as np
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _specs as specs
from mujoco import _structs as structs
from mujoco import mjx

from mjnax.env import native as _ffi

if TYPE_CHECKING:
    from mjnax.env.engine import Engine

#: Quantities of C MuJoCo's ``mjData`` exposed to tasks, after the state fields.
DERIVED = (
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
)
STATE = ("qpos", "qvel", "act", "ctrl", "time", "mocap_pos", "mocap_quat")
#: Fields of C MuJoCo's integration state (``mjSTATE_INTEGRATION``): everything a step
#: reads; the other buffers of ``mjData`` are recomputed by the step.
INTEGRATION = (
    "time",
    "qpos",
    "qvel",
    "act",
    "history",
    "mocap_pos",
    "mocap_quat",
    "userdata",
    "plugin_state",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
)
#: Rotation matrices of ``DERIVED`` that C MuJoCo stores flat.
MATRICES = ("xmat", "geom_xmat", "site_xmat")
#: Model fields that tasks read from the installed MuJoCo's compile, required to be
#: identical in an engine's compile.
ENGINE_CONSTANTS = (
    "nq",
    "nv",
    "nu",
    "na",
    "nbody",
    "nsite",
    "njnt",
    "ngeom",
    "nmocap",
    "nsensordata",
    "qpos0",
    "actuator_ctrlrange",
)


@dataclasses.dataclass(frozen=True, eq=False)
class Data[N]:
    """Physics quantities of one world.

    Rotation matrices have shape ``(..., 3, 3)``. Other fields follow C MuJoCo's
    ``mjData`` names and shapes. As a pytree, a field that is the same array as the
    field of that name in ``native`` is not a separate leaf: it is read back from
    ``native``, so transformations see each buffer once.

    Type parameters:
        N: Backend payload needed to continue the simulation.

    Attributes:
        qpos: Generalized positions ``(nq,)``.
        qvel: Generalized velocities ``(nv,)``.
        act: Actuator activations ``(na,)``.
        ctrl: Controls of the last step ``(nu,)``.
        time: Simulation time.
        mocap_pos: Positions of mocap bodies ``(nmocap, 3)``.
        mocap_quat: Orientations of mocap bodies ``(nmocap, 4)``.
        xpos: Body frame positions ``(nbody, 3)``.
        xmat: Body frame orientations ``(nbody, 3, 3)``.
        xipos: Body centers of mass ``(nbody, 3)``.
        xanchor: Joint anchor positions ``(njnt, 3)``.
        geom_xpos: Geom positions ``(ngeom, 3)``.
        geom_xmat: Geom orientations ``(ngeom, 3, 3)``.
        site_xpos: Site positions ``(nsite, 3)``.
        site_xmat: Site orientations ``(nsite, 3, 3)``.
        subtree_com: Subtree centers of mass ``(nbody, 3)``.
        cinert: Body inertias in the center-of-mass frame ``(nbody, 10)``.
        cvel: Body velocities in the center-of-mass frame ``(nbody, 6)``.
        cfrc_ext: External body forces ``(nbody, 6)``; zero unless the backend
            computes contact forces.
        qfrc_actuator: Actuator forces ``(nv,)``.
        qfrc_constraint: Constraint forces ``(nv,)``.
        sensordata: Sensor readings ``(nsensordata,)``.
        native: Backend payload.
    """

    qpos: jax.Array
    qvel: jax.Array
    act: jax.Array
    ctrl: jax.Array
    time: jax.Array
    mocap_pos: jax.Array
    mocap_quat: jax.Array
    xpos: jax.Array
    xmat: jax.Array
    xipos: jax.Array
    xanchor: jax.Array
    geom_xpos: jax.Array
    geom_xmat: jax.Array
    site_xpos: jax.Array
    site_xmat: jax.Array
    subtree_com: jax.Array
    cinert: jax.Array
    cvel: jax.Array
    cfrc_ext: jax.Array
    qfrc_actuator: jax.Array
    qfrc_constraint: jax.Array
    sensordata: jax.Array
    native: N


@final
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, eq=False)
class Snapshot[N]:
    """State that ``where`` restarts a world from, without the buffers a step recomputes.

    It holds the fields of :class:`Data`, with the same names and shapes, and the
    backend's other integration buffers. Unlike :class:`Data`, it cannot be stepped, and
    it holds only arrays of one world.

    Type parameters:
        N: Integration buffers of the backend outside the fields of :class:`Data`.

    Attributes:
        native: Integration buffers of the backend outside the fields of :class:`Data`.
    """

    qpos: jax.Array
    qvel: jax.Array
    act: jax.Array
    ctrl: jax.Array
    time: jax.Array
    mocap_pos: jax.Array
    mocap_quat: jax.Array
    xpos: jax.Array
    xmat: jax.Array
    xipos: jax.Array
    xanchor: jax.Array
    geom_xpos: jax.Array
    geom_xmat: jax.Array
    site_xpos: jax.Array
    site_xmat: jax.Array
    subtree_com: jax.Array
    cinert: jax.Array
    cvel: jax.Array
    cfrc_ext: jax.Array
    qfrc_actuator: jax.Array
    qfrc_constraint: jax.Array
    sensordata: jax.Array
    native: N


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, eq=False)
class MjxIntegration:
    """Integration buffers of MJX data outside the fields of :class:`Data`.

    Attributes:
        history: Delay buffers of actuators and sensors.
        userdata: User data.
        plugin_state: Plugin states.
        qacc_warmstart: Accelerations that warm-start the constraint solver ``(nv,)``.
        qfrc_applied: Applied generalized forces ``(nv,)``.
        xfrc_applied: Applied Cartesian forces and torques ``(nbody, 6)``.
        eq_active: Whether each equality constraint is active ``(neq,)``.
    """

    history: jax.Array
    userdata: jax.Array
    plugin_state: jax.Array
    qacc_warmstart: jax.Array
    qfrc_applied: jax.Array
    xfrc_applied: jax.Array
    eq_active: jax.Array


#: Specification of every model that ``compile_model`` compiled, for ``spec_of``.
_SPECS: weakref.WeakKeyDictionary[structs.MjModel, specs.MjSpec] = weakref.WeakKeyDictionary()


def compile_model(spec: specs.MjSpec) -> structs.MjModel:
    """Compile a model specification and keep it for ``spec_of``."""
    mj_model = spec.compile()
    _SPECS[mj_model] = spec
    return mj_model


def spec_of(mj_model: structs.MjModel) -> specs.MjSpec:
    """A copy of the specification that ``compile_model`` compiled a model from.

    Raises:
        ValueError: If ``compile_model`` did not compile the model.
    """
    if mj_model not in _SPECS:
        raise ValueError("the model was not compiled by mjnax, so its specification is unknown")
    return _SPECS[mj_model].copy()


def _data_flatten(data: Data[Any]) -> tuple[list[tuple[Any, Any]], tuple[int, ...]]:
    """Children of ``data`` without the fields it shares with ``native``.

    The auxiliary data records where each field lives: 0 for its own leaf, 1 for the
    field of the same name in ``native``, 2 for that field in ``native._impl``.
    """
    native = data.native
    public = getattr(native, "__dataclass_fields__", {})
    impl = getattr(native, "_impl", None)
    private = getattr(impl, "__dataclass_fields__", {})
    children, places = [], []
    for name in STATE + DERIVED:
        value = getattr(data, name)
        if name in public and getattr(native, name) is value:
            places.append(1)
        elif name in private and getattr(impl, name) is value:
            places.append(2)
        else:
            places.append(0)
            children.append((jax.tree_util.GetAttrKey(name), value))
    children.append((jax.tree_util.GetAttrKey("native"), native))
    return children, tuple(places)


def _data_unflatten(places: tuple[int, ...], children: Any) -> Data[Any]:
    """Rebuild :class:`Data`, reading shared fields from ``native``."""
    *own, native = children
    values = iter(own)
    impl = getattr(native, "_impl", None)
    fields = {
        name: next(values) if place == 0 else getattr(native if place == 1 else impl, name)
        for name, place in zip(STATE + DERIVED, places, strict=True)
    }
    return Data(**fields, native=native)


jax.tree_util.register_pytree_with_keys(
    Data,
    _data_flatten,
    _data_unflatten,
    lambda data: (lambda c, a: ([v for _, v in c], a))(*_data_flatten(data)),
)


def load(path: str | Path) -> structs.MjModel:
    """Load an MJCF file into a host MuJoCo model."""
    return compile_model(specs.MjSpec.from_file(str(path)))


MJX_SOLVERS = frozenset({enums.mjtSolver.mjSOL_CG, enums.mjtSolver.mjSOL_NEWTON})


def _check_solver(mj_model: structs.MjModel, backend: Any) -> None:
    """Raise if ``backend`` does not implement the solver requested by ``mj_model``."""
    solver = enums.mjtSolver(mj_model.opt.solver)
    if solver not in backend.solvers:
        supported = ", ".join(sorted(s.name.removeprefix("mjSOL_") for s in backend.solvers))
        raise ValueError(
            f"{type(backend).__name__} does not implement the "
            f"{solver.name.removeprefix('mjSOL_')} solver requested by the model; "
            f"it implements {supported}."
        )


def _mjx_step(model: mjx.Model, native: mjx.Data, ctrl: chex.Array, nstep: int) -> mjx.Data:
    """Hold ``ctrl`` for ``nstep`` MJX steps.

    Writes ``ctrl`` into the buffer of ``native`` rather than replacing it, so that a
    donated buffer keeps its address and Warp reuses its recorded graph.
    """
    ctrl = jnp.asarray(ctrl, native.ctrl.dtype)
    native = native.replace(ctrl=jax.lax.dynamic_update_slice(native.ctrl, ctrl, (0,)))
    return jax.lax.fori_loop(0, nstep, lambda _, d: mjx.step(model, d), native)


def _mjx_replace(data: Data[mjx.Data], state: dict[str, chex.Array]) -> Data[mjx.Data]:
    """Write copies of state fields into MJX data without recomputing derived quantities."""
    native = data.native
    values = {k: jnp.array(v, getattr(native, k).dtype) for k, v in state.items()}
    return _mjx_view(native.replace(**values))


def _state(
    time: chex.Array | None, mocap_pos: chex.Array | None, mocap_quat: chex.Array | None
) -> dict[str, chex.Array]:
    """The given state fields by name."""
    state = {"time": time, "mocap_pos": mocap_pos, "mocap_quat": mocap_quat}
    return {name: value for name, value in state.items() if value is not None}


def _mjx_snapshot(data: Data[mjx.Data]) -> Snapshot[MjxIntegration]:
    """The fields of ``data`` and the integration buffers of MJX outside them."""
    native = data.native
    rest = {f.name: getattr(native, f.name) for f in dataclasses.fields(MjxIntegration)}
    fields = {name: getattr(data, name) for name in STATE + DERIVED}
    return Snapshot(**fields, native=MjxIntegration(**rest))


def _mjx_where(
    done: jax.Array,
    fresh: Data[mjx.Data] | Snapshot[MjxIntegration],
    data: Data[mjx.Data],
) -> Data[mjx.Data]:
    """Select the integration state and the view fields of ``fresh`` if ``done``.

    The other buffers keep the values of ``data``; the next step recomputes them before
    reading them, so stepping continues exactly as from ``fresh``.
    """
    if isinstance(fresh, Data):
        fresh = _mjx_snapshot(fresh)
    native = data.native
    public = native.__dataclass_fields__
    rest = {f.name: getattr(fresh.native, f.name) for f in dataclasses.fields(MjxIntegration)}
    values = {name: getattr(fresh, name) for name in STATE + DERIVED} | rest
    outer = {n: jnp.where(done, v, getattr(native, n)) for n, v in values.items() if n in public}
    inner = {
        n: jnp.where(done, v, getattr(native._impl, n))
        for n, v in values.items()
        if n not in public
    }
    return _mjx_view(native.replace(**outer, _impl=native._impl.replace(**inner)))


def _mjx_view(native: mjx.Data) -> Data[mjx.Data]:
    """Expose MJX data of any implementation through the common view."""
    public = native.__dataclass_fields__
    fields = {
        name: getattr(native if name in public else native._impl, name) for name in STATE + DERIVED
    }
    return Data(**fields, native=native)


@dataclasses.dataclass(frozen=True, eq=False)
class Mjx:
    """Step MJX with its JAX implementation.

    Attributes:
        solvers: Constraint solvers this backend implements; other models are rejected.
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step, as C MuJoCo's
            ``mj_rnePostConstraint`` does.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
        replace: Write state fields without recomputing derived quantities.
        where: Select between fresh and running data of one world.
        snapshot: Keep the state that ``where`` restarts a world from.
        detach: Drop the buffers that the worlds of a batch share.
        attach: Restore them for a step.
    """

    solvers: ClassVar[frozenset[enums.mjtSolver]] = MJX_SOLVERS
    mj_model: structs.MjModel
    contact_forces: bool = False

    def __post_init__(self) -> None:
        """Validate that the model's solver is implemented."""
        _check_solver(self.mj_model, self)

    @functools.cached_property
    def model(self) -> mjx.Model:
        """Device model, built eagerly even when first accessed inside a trace."""
        with jax.ensure_compile_time_eval():
            return mjx.put_model(self.mj_model, impl="jax")

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[mjx.Data]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``.

        Copies the inputs, so that donating the result never deletes the caller's arrays.
        """
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        native = mjx.make_data(self.model, impl="jax")
        native = native.replace(
            qpos=jnp.array(qpos, native.qpos.dtype), qvel=jnp.array(qvel, native.qvel.dtype)
        )
        return _mjx_view(mjx.forward(self.model, native))

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        native = _mjx_step(self.model, data.native, ctrl, nstep)
        if self.contact_forces:
            native = mjx.rne_postconstraint(self.model, native)
        return _mjx_view(native)

    def replace(
        self,
        data: Data[mjx.Data],
        *,
        time: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
    ) -> Data[mjx.Data]:
        """Write ``time``, ``mocap_pos: (nmocap, 3)``, or ``mocap_quat: (nmocap, 4)``.

        Derived quantities keep their values until the next step.
        """
        return _mjx_replace(data, _state(time, mocap_pos, mocap_quat))

    def where(
        self,
        done: jax.Array,
        fresh: Data[mjx.Data] | Snapshot[MjxIntegration],
        data: Data[mjx.Data],
    ) -> Data[mjx.Data]:
        """Take ``fresh`` if the scalar ``done`` is true, else ``data``.

        Selects the integration state and the view fields; scratch buffers that the next
        step recomputes are not copied.
        """
        return _mjx_where(done, fresh, data)

    def snapshot(self, data: Data[mjx.Data]) -> Snapshot[MjxIntegration]:
        """The state that ``where`` restarts a world from, without scratch buffers."""
        return _mjx_snapshot(data)

    def detach(self, data: Data[mjx.Data]) -> Data[mjx.Data]:
        """The data to carry between steps: all of it, since every buffer is of one world."""
        return data

    def attach(self, data: Data[mjx.Data]) -> Data[mjx.Data]:
        """Steppable data from carried data: the data itself."""
        return data


@dataclasses.dataclass(frozen=True, eq=False)
class MjxWarp:
    """Step MJX with its Warp implementation.

    Warp computes in float32 regardless of ``jax_enable_x64``; positions,
    velocities, and controls are cast on entry. Contact and constraint buffers are
    allocated once with sizes that have no defaults: ``naconmax`` bounds the contacts
    summed over all worlds of a batch, and ``njmax`` bounds the constraints of each
    world. Contacts beyond ``naconmax`` are dropped with a printed warning. Pass a
    configured backend with ``functools.partial(MjxWarp, naconmax=..., njmax=...)``.

    Attributes:
        solvers: Constraint solvers this backend implements; other models are rejected.
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` in each step, as C MuJoCo's
            ``mj_rnePostConstraint`` does.
        naconmax: Contact capacity across all worlds of a batch.
        njmax: Constraint capacity per world.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
        replace: Write state fields without recomputing derived quantities.
        where: Select between fresh and running data of one world.
        snapshot: Keep the state that ``where`` restarts a world from.
        detach: Drop the buffers that the worlds of a batch share.
        attach: Restore them for a step.
    """

    solvers: ClassVar[frozenset[enums.mjtSolver]] = MJX_SOLVERS
    mj_model: structs.MjModel
    contact_forces: bool = False
    _: dataclasses.KW_ONLY  # (just learned this cool trick)
    naconmax: int
    njmax: int

    def __post_init__(self) -> None:
        """Validate that the model's solver is implemented."""
        _check_solver(self.mj_model, self)

    @functools.cached_property
    def model(self) -> mjx.Model:
        """Device model, built eagerly even when first accessed inside a trace."""
        with jax.ensure_compile_time_eval(), jax.enable_x64(False):
            model = mjx.put_model(self.mj_model, impl="warp")
        opt = model.opt._impl.replace(run_rne_postconstraint=self.contact_forces)
        return model.replace(opt=model.opt.replace(_impl=opt))

    @functools.cached_property
    def _blank(self) -> mjx.Data:
        """Data with allocated buffers at the reference pose, built eagerly."""
        with jax.ensure_compile_time_eval(), jax.enable_x64(False):
            return mjx.make_data(
                self.mj_model, impl="warp", naconmax=self.naconmax, njmax=self.njmax
            )

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[mjx.Data]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``.

        Starts from a copy of the allocated buffers and of the inputs, so that donating
        the result never deletes them.
        """
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        native = jax.tree.map(jnp.copy, self._blank).replace(
            qpos=jnp.array(qpos, jnp.float32), qvel=jnp.array(qvel, jnp.float32)
        )
        return _mjx_view(mjx.forward(self.model, native))

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        ctrl = jnp.asarray(ctrl, jnp.float32)
        return _mjx_view(_mjx_step(self.model, data.native, ctrl, nstep))

    def replace(
        self,
        data: Data[mjx.Data],
        *,
        time: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
    ) -> Data[mjx.Data]:
        """Write ``time``, ``mocap_pos: (nmocap, 3)``, or ``mocap_quat: (nmocap, 4)``.

        Derived quantities keep their values until the next step.
        """
        return _mjx_replace(data, _state(time, mocap_pos, mocap_quat))

    def where(
        self,
        done: jax.Array,
        fresh: Data[mjx.Data] | Snapshot[MjxIntegration],
        data: Data[mjx.Data],
    ) -> Data[mjx.Data]:
        """Take ``fresh`` if the scalar ``done`` is true, else ``data``, keeping shared buffers.

        Selects the integration state and the view fields; scratch buffers that the next
        step recomputes are not copied.
        """
        return _mjx_where(done, fresh, data)

    def snapshot(self, data: Data[mjx.Data]) -> Snapshot[MjxIntegration]:
        """The state that ``where`` restarts a world from, without scratch buffers."""
        return _mjx_snapshot(data)

    def detach(self, data: Data[mjx.Data]) -> Data[mjx.Data]:
        """The data to carry between steps, without the buffers all worlds share.

        The shared buffers hold contacts and their counts, which the next step recomputes
        before reading. Without them, every leaf of a batch of data has the world axis.
        """
        outer, inner = self._shared
        native = data.native
        return _mjx_view(
            native.replace(
                **dict.fromkeys(outer), _impl=native._impl.replace(**dict.fromkeys(inner))
            )
        )

    def attach(self, data: Data[mjx.Data]) -> Data[mjx.Data]:
        """Steppable data from carried data, with the shared buffers of one allocation.

        The buffers are copies, unbatched under ``vmap`` as the worlds of a batch share them.
        """
        outer, inner = self._shared
        blank, native = self._blank, data.native
        values = {n: jnp.copy(getattr(blank, n)) for n in outer}
        impl = {n: jnp.copy(getattr(blank._impl, n)) for n in inner}
        return _mjx_view(native.replace(**values, _impl=native._impl.replace(**impl)))

    @functools.cached_property
    def _shared(self) -> tuple[frozenset[str], frozenset[str]]:
        """Fields of the native data and of its implementation that all worlds share.

        A shared buffer keeps its shape whatever the number of worlds of a batch.
        """

        def native(worlds: int) -> mjx.Data:
            qpos = jnp.zeros((worlds, self.mj_model.nq))
            qvel = jnp.zeros((worlds, self.mj_model.nv))
            return jax.eval_shape(jax.vmap(lambda q, v: self.init(q, v).native), qpos, qvel)

        two, three = native(2), native(3)

        def shared(a: Any, b: Any) -> frozenset[str]:
            names = (f.name for f in dataclasses.fields(a) if f.name != "_impl")
            return frozenset(
                name
                for name in names
                if (x := jax.tree.leaves(getattr(a, name)))
                and all(
                    isinstance(u, jax.ShapeDtypeStruct) and u.shape == v.shape
                    for u, v in zip(x, jax.tree.leaves(getattr(b, name)), strict=True)
                )
            )

        return shared(two, three), shared(two._impl, three._impl)


def _device_to_bits(value: chex.Array, dtype: np.dtype) -> jax.Array:
    """Bits of ``value`` at ``dtype`` as ``uint32`` words along a new last axis.

    Callbacks pass ``uint32`` unchanged, whereas floats are converted to the x64
    setting of the thread that runs the callback, which need not be the caller's.
    """
    bits = jax.lax.bitcast_convert_type(jnp.asarray(value, dtype), jnp.uint32)
    return bits if bits.ndim > jnp.ndim(value) else bits[..., None]


def _device_from_bits(bits: jax.Array, dtype: np.dtype) -> jax.Array:
    """Reinterpret ``uint32`` words as ``dtype`` values."""
    value = jax.lax.bitcast_convert_type(bits, dtype)
    return value[..., 0] if value.ndim == bits.ndim else value


def _host_to_bits(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Bits of ``value`` at ``dtype`` as ``uint32`` words along a new last axis."""
    words = np.dtype(dtype).itemsize // 4
    flat = np.ascontiguousarray(value, dtype=dtype).view(np.uint32)
    return flat.reshape(*np.shape(value), words)


def _host_from_bits(bits: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Reinterpret ``uint32`` words as ``dtype`` values."""
    return np.ascontiguousarray(bits).view(dtype).reshape(np.shape(bits)[:-1])


@dataclasses.dataclass(frozen=True, eq=False)
class Mujoco:
    """Step C MuJoCo on CPU through mjnax's ffi library.

    The simulation continues from the state fields and the solver warm start kept
    in ``native``. It runs under ``jit`` and ``vmap`` but is not differentiable. A
    batch of worlds steps on a pool of native threads through a JAX FFI call, each
    world restarted on a reused data; results are those of stepping the worlds one at
    a time. Without the ffi library (another default backend, ``native=False``, or a
    user callback set in MuJoCo) the batch steps instead in one ``jax.pure_callback``,
    with equal results.

    With an ``engine``, the steps run on that pinned MuJoCo release, compiled from the
    original MJCF file, through the ffi library built for it, and the solver of
    ``mj_model`` is copied to it. Tasks keep reading constants from ``mj_model``, so the
    constants they read must compile identically. Bit-exact results also need
    ``jax_enable_x64``, since the state crosses into JAX at its default precision.

    Attributes:
        solvers: Constraint solvers this backend implements; all of C MuJoCo's.
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step with
            ``mj_rnePostConstraint``.
        engine: Pinned MuJoCo release to step instead of the installed one; steps only
            through the ffi library.
        native: Step through the ffi library when it is usable: a CPU default backend,
            and no user callback set in MuJoCo.

    Public methods:
        init: Create data at a generalized position and velocity.
        step: Advance a number of physics steps under constant control.
        step_or_init: Step a world, or create data at a start if it restarts.
        replace: Write state fields without recomputing derived quantities.
        where: Select between fresh and running data of one world.
        snapshot: Keep the state that ``where`` restarts a world from.
        detach: Drop the buffers that the worlds of a batch share.
        attach: Restore them for a step.

    Raises:
        ValueError: If the engine compiles a constant that tasks read differently, or
            already steps with another solver.
    """

    solvers: ClassVar[frozenset[enums.mjtSolver]] = frozenset(enums.mjtSolver.__members__.values())
    mj_model: structs.MjModel
    contact_forces: bool = False
    engine: Engine | None = None
    native: bool = True

    def __post_init__(self) -> None:
        """Copy the solver to the engine and check the constants it compiles."""
        if self.engine is None:
            return
        solver = int(self.mj_model.opt.solver)
        if self.engine.solver not in (None, solver):
            raise ValueError(
                f"this MuJoCo {self.engine.version} engine already steps with solver "
                f"{self.engine.solver}; give a model with solver {solver} its own engine"
            )
        self.engine.solver = solver
        self.engine.model.opt.solver = solver
        differ = [
            name
            for name in ENGINE_CONSTANTS
            if not np.array_equal(
                np.asarray(getattr(self.mj_model, name)),
                np.asarray(getattr(self.engine.model, name)),
            )
        ]
        if self.mj_model.opt.timestep != self.engine.model.opt.timestep:
            differ.append("opt.timestep")
        if differ:
            raise ValueError(
                f"MuJoCo {self.engine.version} compiles {self.engine.path.name} with other "
                f"{', '.join(differ)} than the installed MuJoCo"
            )

    def init(self, qpos: chex.Array, qvel: chex.Array) -> Data[jax.Array]:
        """Create forward-computed data at ``qpos: (nq,)`` and ``qvel: (nv,)``."""
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        if (native := self._native()) is not None:
            return self._native_call(native, native.INIT, 0, qpos, qvel)
        return self._call("_host_init", 0, qpos, qvel)

    def step(self, data: Data[jax.Array], ctrl: chex.Array, nstep: int) -> Data[jax.Array]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        state = (data.qpos, data.qvel, data.act, data.time, data.mocap_pos, data.mocap_quat)
        if (native := self._native()) is not None:
            return self._native_call(native, native.STEP, nstep, *state, data.native, ctrl)
        return self._call("_host_step", nstep, *state, data.native, ctrl)

    def step_or_init(
        self,
        data: Data[jax.Array],
        ctrl: chex.Array,
        nstep: int,
        done: jax.Array,
        qpos: chex.Array,
        qvel: chex.Array,
    ) -> Data[jax.Array]:
        """``init(qpos, qvel)`` if the scalar ``done`` is true, else ``step(data, ctrl, nstep)``.

        Runs only the branch taken, in one callback.
        """
        chex.assert_shape(done, ())
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        state = (data.qpos, data.qvel, data.act, data.time, data.mocap_pos, data.mocap_quat)
        flag = jnp.asarray(done, jnp.result_type(float))
        inputs = (flag, qpos, qvel, *state, data.native, ctrl)
        if (native := self._native()) is not None:
            return self._native_call(native, native.STEP_OR_INIT, nstep, *inputs)
        return self._call("_host_step_or_init", nstep, *inputs)

    def replace(
        self,
        data: Data[jax.Array],
        *,
        time: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
    ) -> Data[jax.Array]:
        """Write ``time``, ``mocap_pos: (nmocap, 3)``, or ``mocap_quat: (nmocap, 4)``.

        Derived quantities keep their values until the next step.
        """
        state = _state(time, mocap_pos, mocap_quat)
        return dataclasses.replace(
            data, **{k: jnp.array(v, getattr(data, k).dtype) for k, v in state.items()}
        )

    def where(
        self,
        done: jax.Array,
        fresh: Data[jax.Array] | Snapshot[jax.Array],
        data: Data[jax.Array],
    ) -> Data[jax.Array]:
        """Take ``fresh`` if the scalar ``done`` is true, else ``data``."""
        if isinstance(fresh, Data):
            fresh = self.snapshot(fresh)
        fields = {
            name: jnp.where(done, getattr(fresh, name), getattr(data, name))
            for name in STATE + DERIVED
        }
        return Data(**fields, native=jnp.where(done, fresh.native, data.native))

    def snapshot(self, data: Data[jax.Array]) -> Snapshot[jax.Array]:
        """The state that ``where`` restarts a world from: the fields and the warm start."""
        fields = {name: getattr(data, name) for name in STATE + DERIVED}
        return Snapshot(**fields, native=data.native)

    def _native(self) -> Any:
        """The ffi module if this backend steps through it now, else ``None``."""
        if not self.native or jax.default_backend() != "cpu":
            return None
        return _ffi if _ffi.available(self._version) else None

    @property
    def _version(self) -> str | None:
        """The pinned engine's release, or ``None`` for the installed MuJoCo."""
        return None if self.engine is None else self.engine.version

    def _native_call(self, native: Any, op: int, nstep: int, *args: chex.Array) -> Data[jax.Array]:
        """Run the native ``op`` on float ``args`` at JAX's default precision."""
        dtype = jnp.result_type(float)
        shapes = self._shapes(dtype)
        names = ["native" if name == "qacc_warmstart" else name for name in native.OUTPUTS]
        outs = native.call(
            native.context(
                self,
                self.mj_model if self.engine is None else self.engine,
                self.contact_forces,
                self._version,
            ),
            op,
            nstep,
            [jnp.asarray(arg, dtype) for arg in args],
            [getattr(shapes, name).shape[:-1] for name in names],
        )
        fields: dict[str, Any] = dict(zip(names, outs, strict=True))
        return Data(**fields)

    def _call(self, host: str, nstep: int, *args: chex.Array) -> Data[jax.Array]:
        """Run the method ``host`` per world on float ``args`` as one callback.

        Calls are compiled once per backend, host and precision, and freed with the
        backend: JAX's own cache of calls outside ``jit`` would keep the backend alive.

        Raises:
            RuntimeError: With an engine, which steps only through the ffi library.
        """
        if self.engine is not None:
            raise RuntimeError(
                f"MuJoCo engine {self.engine.version} steps only through mjnax's ffi library, "
                f"with native=True on a CPU default backend: {_ffi.reason(self._version)}"
            )
        key = (host, nstep, jnp.result_type(float).name)
        with _CALLS_LOCK:
            calls = _CALLS.setdefault(self, {})
            if key not in calls:
                calls[key] = jax.jit(functools.partial(_callback, weakref.ref(self), host, nstep))
            call = calls[key]
        with jax.disable_jit(False):
            return call(*args)

    def _shapes(self, dtype: np.dtype) -> Data[jax.ShapeDtypeStruct]:
        """Shapes of the bits of the data of one world at ``dtype``."""
        mj_data = structs.MjData(self.mj_model)
        fields = {name: np.asarray(getattr(mj_data, name)) for name in STATE + DERIVED}
        for name in MATRICES:
            fields[name] = fields[name].reshape(-1, 3, 3)
        words = np.dtype(dtype).itemsize // 4
        shapes: dict[str, Any] = {
            name: jax.ShapeDtypeStruct((*value.shape, words), np.uint32)
            for name, value in fields.items()
        }
        warmstart = jax.ShapeDtypeStruct((*mj_data.qacc_warmstart.shape, words), np.uint32)
        return Data(**shapes, native=warmstart)

    def _export(self, mj_data: Any, out: dict[str, np.ndarray], i: int) -> None:
        """Copy host data into row ``i`` of the batch arrays of the common view."""
        for name in STATE + DERIVED:
            value = getattr(mj_data, name)
            out[name][i] = value.reshape(-1, 3, 3) if name in MATRICES else value
        out["native"][i] = mj_data.qacc_warmstart

    def _host_init(
        self, scratch: Any, out: dict[str, np.ndarray], i: int, qpos: np.ndarray, qvel: np.ndarray
    ) -> None:
        """Set the state, run ``mj_forward`` on the host, and export world ``i``."""
        functions.mj_resetData(self.mj_model, scratch)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = qvel
        functions.mj_forward(self.mj_model, scratch)
        self._export(scratch, out, i)

    def _host_step(
        self,
        scratch: Any,
        out: dict[str, np.ndarray],
        i: int,
        qpos: np.ndarray,
        qvel: np.ndarray,
        act: np.ndarray,
        time: np.ndarray,
        mocap_pos: np.ndarray,
        mocap_quat: np.ndarray,
        warmstart: np.ndarray,
        ctrl: np.ndarray,
        *,
        nstep: int,
    ) -> None:
        """Restore the state, step C MuJoCo, and export world ``i``."""
        functions.mj_resetData(self.mj_model, scratch)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = qvel
        scratch.act[:] = act
        scratch.time = float(time)
        scratch.mocap_pos[:] = mocap_pos
        scratch.mocap_quat[:] = mocap_quat
        scratch.qacc_warmstart[:] = warmstart
        scratch.ctrl[:] = ctrl
        functions.mj_step(self.mj_model, scratch, nstep)
        if self.contact_forces:
            functions.mj_rnePostConstraint(self.mj_model, scratch)
        self._export(scratch, out, i)

    def _host_step_or_init(
        self,
        scratch: Any,
        out: dict[str, np.ndarray],
        i: int,
        done: np.ndarray,
        start_qpos: np.ndarray,
        start_qvel: np.ndarray,
        *state: np.ndarray,
        nstep: int,
    ) -> None:
        """Init world ``i`` at its start if ``done``, else step it."""
        if done:
            self._host_init(scratch, out, i, start_qpos, start_qvel)
        else:
            self._host_step(scratch, out, i, *state, nstep=nstep)

    def detach(self, data: Data[jax.Array]) -> Data[jax.Array]:
        """The data to carry between steps: all of it, since every buffer is of one world."""
        return data

    def attach(self, data: Data[jax.Array]) -> Data[jax.Array]:
        """Steppable data from carried data: the data itself."""
        return data


# Compiled Python-path calls by backend, freed with it.
_CALLS: weakref.WeakKeyDictionary[Mujoco, dict[Any, Any]] = weakref.WeakKeyDictionary()
_CALLS_LOCK = threading.Lock()


def _callback(owner: weakref.ref[Any], host: str, nstep: int, *args: chex.Array) -> Data[jax.Array]:
    """Run the method ``host`` of ``owner`` per world as one callback at JAX's precision.

    Inputs and outputs cross the callback as ``uint32`` bits, so their precision is fixed
    at trace time. Under ``vmap``, the callback receives every world of the batch and runs
    ``host(scratch, out, i, *args_i)`` on each, writing its fields into row ``i`` of the
    batch arrays ``out``. ``scratch`` is host data of this callback only. The callback
    holds ``owner`` weakly, so that compiled calls do not keep it alive.

    Raises:
        RuntimeError: If ``owner`` is gone.
    """
    self = owner()
    if self is None:
        raise RuntimeError("mjnax: the backend of this call is gone")
    dtype = jnp.result_type(float)
    bits = [_device_to_bits(arg, dtype) for arg in args]
    ranks = [b.ndim for b in bits]
    shapes = self._shapes(dtype)

    def batched(*bits: np.ndarray) -> Data[np.ndarray]:
        """Decode a batch, run ``host`` on each world, and encode the outputs."""
        batch = bits[0].shape[: bits[0].ndim - ranks[0]]
        size = math.prod(batch)
        values = [_host_from_bits(b, dtype).reshape(size, *b.shape[len(batch) : -1]) for b in bits]
        out = {
            name: np.empty((size, *getattr(shapes, name).shape[:-1]), dtype)
            for name in (*STATE, *DERIVED, "native")
        }
        backend = owner()
        if backend is None:
            raise RuntimeError("mjnax: the backend of this call is gone")
        run = getattr(backend, host)
        run = run if host == "_host_init" else functools.partial(run, nstep=nstep)
        scratch = structs.MjData(backend.mj_model)
        for i in range(size):
            run(scratch, out, i, *(value[i] for value in values))
        fields: dict[str, Any] = {
            name: _host_to_bits(value, dtype).reshape(*batch, *getattr(shapes, name).shape)
            for name, value in out.items()
        }
        return Data(**fields)

    out = jax.pure_callback(batched, shapes, *bits, vmap_method="broadcast_all")
    return jax.tree.map(lambda x: _device_from_bits(x, dtype), out)


def create(
    backend: Callable[..., Any] | None,
    mj_model: structs.MjModel,
    *,
    contact_forces: bool = False,
    engine: Engine | None = None,
) -> Any:
    """Construct the physics of a task from its backend and engine settings.

    Args:
        backend: Backend constructor, or ``None`` for :class:`Mjx`, or :class:`Mujoco`
            when an engine is given.
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step.
        engine: Pinned MuJoCo release, stepped by :class:`Mujoco`.

    Raises:
        ValueError: If an engine is given with a backend other than :class:`Mujoco`.
    """
    if engine is None:
        return (backend or Mjx)(mj_model, contact_forces=contact_forces)
    if backend not in (None, Mujoco):
        name = getattr(backend, "__name__", None) or getattr(
            getattr(backend, "func", None), "__name__", repr(backend)
        )
        raise ValueError(
            f"MuJoCo engine {engine.version} runs only on the Mujoco backend, not {name}"
        )
    return Mujoco(mj_model, contact_forces=contact_forces, engine=engine)
