"""Physics backends that advance MuJoCo models.

Every backend returns :class:`Data`, a backend-independent view of the quantities
that tasks read, together with a ``native`` payload that only the backend uses.

- :class:`Mjx` steps MJX on its JAX implementation; differentiable and
  available on every accelerator.
- :class:`MjxWarp` steps MJX on its Warp implementation in float32, on CUDA GPUs
  or the CPU; requires the ``warp`` extra.
- :class:`Mujoco` steps C MuJoCo on the CPU through mjnax's ffi library, a batch
  of worlds per call on a pool of native threads; it is the reference against which the
  other backends are compared. Given an
  :class:`~mjnax.env.engine.Engine`, it steps that pinned MuJoCo release instead of the
  installed one.

After a step, the derived quantities of :class:`Data` describe the state before the last
physics step, as after C MuJoCo's ``mj_step``. With ``step1=True``, every backend ends each
step with C MuJoCo's ``mj_step1``, as dm_control does: the fields of ``STEP1`` and the
position- and velocity-stage sensor readings then describe the new state, while
``cfrc_ext``, ``qfrc_actuator``, ``qfrc_constraint``, and acceleration-stage sensor
readings keep the values of the last physics step.
"""

from __future__ import annotations

import copy as copy_module
import dataclasses
import functools
import weakref
from collections.abc import Callable, Mapping, Sequence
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
#: Fields of ``DERIVED`` that ``mj_step1`` computes, besides the readings of position- and
#: velocity-stage sensors in ``sensordata``.
STEP1 = (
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
    "ncon",
)
#: Fields of ``DERIVED`` that ``mj_step1`` leaves at the last physics step, besides the
#: readings of acceleration-stage sensors in ``sensordata``.
_AFTER_STEP = tuple(name for name in DERIVED if name not in (*STEP1, "sensordata"))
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
        xquat: Body frame orientations as unit quaternions ``(nbody, 4)``.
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
        ncon: Number of contacts, MuJoCo's ``ncon``, an ``int32`` scalar.
        native: Backend payload.
        model_fields: This world's own values of fields of ``MODEL_FIELDS``, flat, which
            every step uses in place of the model's; empty for most worlds.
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
    xquat: jax.Array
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
    ncon: jax.Array
    native: N
    model_fields: dict[str, jax.Array] = dataclasses.field(default_factory=dict)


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
        model_fields: The world's own values of model fields, as in :class:`Data`.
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
    xquat: jax.Array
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
    ncon: jax.Array
    native: N
    model_fields: dict[str, jax.Array] = dataclasses.field(default_factory=dict)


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
    children.append((jax.tree_util.GetAttrKey("model_fields"), data.model_fields))
    children.append((jax.tree_util.GetAttrKey("native"), native))
    return children, tuple(places)


def _data_unflatten(places: tuple[int, ...], children: Any) -> Data[Any]:
    """Rebuild :class:`Data`, reading shared fields from ``native``."""
    *own, model_fields, native = children
    values = iter(own)
    impl = getattr(native, "_impl", None)
    fields = {
        name: next(values) if place == 0 else getattr(native if place == 1 else impl, name)
        for name, place in zip(STATE + DERIVED, places, strict=True)
    }
    return Data(**fields, native=native, model_fields=model_fields)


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


#: Matrix products at full precision for MJX's JAX implementation, applied as it is traced.
#: On GPUs, JAX computes float32 products in TF32 by default, keeping 10 mantissa bits,
#: which MuJoCo's physics does not survive: dmc/Swimmer15 turns NaN within a step.
_FULL_PRECISION = functools.partial(jax.default_matmul_precision, "highest")


def _mjx_fields(backend: Any, values: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """``values``, if MJX can give each world its own: those of its model's JAX arrays.

    Raises:
        ValueError: If MJX holds one as a static numpy array, the same for every world.
    """
    types = {f.name: f.type for f in dataclasses.fields(mjx.Model)}
    for name in values:
        if types.get(name) is not jax.Array:
            raise ValueError(
                f"{type(backend).__name__} cannot give each world its own {name}: MJX holds "
                "it as a static numpy array"
            )
    return values


def _disabled(model: mjx.Model, flags: int) -> mjx.Model:
    """``model`` with the disable flags ``flags`` set besides its own."""
    if not flags:
        return model
    opt = model.opt
    disabled = type(opt.disableflags)(int(opt.disableflags) | flags)
    return model.replace(opt=opt.replace(disableflags=disabled))


def _with_fields(model: mjx.Model, values: dict[str, jax.Array]) -> mjx.Model:
    """``model`` with a world's own values of model fields, at the model's dtypes."""
    if not values:
        return model
    return model.replace(
        **{k: jnp.asarray(v, jnp.asarray(getattr(model, k)).dtype) for k, v in values.items()}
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
    return _mjx_view(native.replace(**values), data.ncon, data.model_fields)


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
    return Snapshot(**fields, native=MjxIntegration(**rest), model_fields=data.model_fields)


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
    values = {name: getattr(fresh, name) for name in _VIEWED} | rest
    outer = {n: jnp.where(done, v, getattr(native, n)) for n, v in values.items() if n in public}
    inner = {
        n: jnp.where(done, v, getattr(native._impl, n))
        for n, v in values.items()
        if n not in public
    }
    native = native.replace(**outer, _impl=native._impl.replace(**inner))
    own = _where_fields(done, fresh.model_fields, data.model_fields)
    return _mjx_view(native, jnp.where(done, fresh.ncon, data.ncon), own)


#: Fields of the view that MJX data holds by name; ``ncon`` is counted from its contacts.
_VIEWED = tuple(name for name in STATE + DERIVED if name != "ncon")


def _mjx_view(
    native: mjx.Data,
    ncon: jax.Array | None = None,
    model_fields: dict[str, jax.Array] | None = None,
) -> Data[mjx.Data]:
    """Expose MJX data of any implementation through the common view.

    Args:
        native: MJX data.
        ncon: Its number of contacts, if known; counted from its contacts otherwise,
            which data without its shared buffers lacks.
        model_fields: The world's own values of model fields.
    """
    public = native.__dataclass_fields__
    fields = {name: getattr(native if name in public else native._impl, name) for name in _VIEWED}
    ncon = _mjx_ncon(native) if ncon is None else ncon
    return Data(**fields, ncon=ncon, native=native, model_fields=model_fields or {})


def _mjx_ncon(native: mjx.Data) -> jax.Array:
    """Number of contacts of MJX data, as MuJoCo's ``ncon`` counts them.

    The JAX implementation keeps a slot for every possible contact, and counts those within
    the margin, as its constraint solver does. The Warp implementation lists the contacts
    of all worlds of a batch in one buffer, each with its world's index.
    """
    impl = native._impl
    if isinstance(impl, mjx.DataJAX):
        contact = impl.contact
        return jnp.sum(contact.dist < contact.includemargin, dtype=jnp.int32)
    warp: Any = impl
    slot = jnp.arange(warp.contact__worldid.shape[0])
    world = _world_index(jnp.asarray(native.time))
    mine = (slot < warp.nacon[0]) & (warp.contact__worldid == world)
    return jnp.sum(mine, dtype=jnp.int32)


@jax.custom_batching.custom_vmap
def _world_index(time: jax.Array) -> jax.Array:
    """Index of a world in MJX Warp's batch, given one scalar of every world.

    MJX Warp flattens every vmapped axis of a batch into its worlds in row-major order. A
    world outside ``vmap`` is world 0.
    """
    return jnp.arange(time.size, dtype=jnp.int32).reshape(time.shape)


@_world_index.def_vmap
def _world_index_vmap(axis_size: int, in_batched: Sequence[bool], time: jax.Array) -> Any:
    """Batch the index: call it again on the batched scalars, so that an outer ``vmap``
    batches it further, and the flattened index counts every axis."""
    if not in_batched[0]:
        time = jnp.broadcast_to(time, (axis_size, *jnp.shape(time)))
    return _world_index(time), True


def _mjx_write(native: mjx.Data, values: dict[str, jax.Array]) -> mjx.Data:
    """MJX data of any implementation with fields of the common view replaced."""
    public = native.__dataclass_fields__
    outer = {name: value for name, value in values.items() if name in public}
    inner = {name: value for name, value in values.items() if name not in public}
    return native.replace(**outer, _impl=native._impl.replace(**inner))


def _mjx_step1(model: mjx.Model, native: mjx.Data) -> mjx.Data:
    """MJX data of the JAX implementation after ``mj_step1``.

    Runs the position stage, with collisions, and the velocity stage, each followed by its
    sensors, as ``mjx.forward`` begins; the sensors update only their own readings, so the
    acceleration stage keeps its values.
    """
    d = mjx.fwd_position(model, native)
    d = mjx.sensor_pos(model, d)
    d = mjx.fwd_velocity(model, d)
    return mjx.sensor_vel(model, d)


def _step1_sensors(mj_model: structs.MjModel) -> np.ndarray:
    """Mask of the sensor readings that ``mj_step1`` computes, ``(nsensordata,)``."""
    stages = np.asarray(mj_model.sensor_needstage) <= int(enums.mjtStage.mjSTAGE_VEL)
    return np.repeat(stages, np.asarray(mj_model.sensor_dim))


def start(
    mj_model: structs.MjModel,
    qpos: chex.Array,
    qvel: chex.Array,
    *,
    act: chex.Array | None = None,
    mocap_pos: chex.Array | None = None,
    mocap_quat: chex.Array | None = None,
) -> dict[str, chex.Array]:
    """The state that ``init`` writes into reset data before ``mj_forward``.

    A world starts at positions ``qpos: (nq,)``, velocities ``qvel: (nv,)``, and actuator
    activations ``act: (na,)``, with its mocap bodies at ``mocap_pos: (nmocap, 3)`` and
    ``mocap_quat: (nmocap, 4)``. A field not given takes its value after ``mj_resetData``:
    zero activations, and the mocap bodies' poses in the model.
    """
    chex.assert_shape(qpos, (mj_model.nq,))
    chex.assert_shape(qvel, (mj_model.nv,))
    if act is None:
        act = np.zeros(mj_model.na)
    chex.assert_shape(act, (mj_model.na,))
    bodies = np.flatnonzero(mj_model.body_mocapid >= 0)
    order = np.argsort(mj_model.body_mocapid[bodies])
    if mocap_pos is None:
        mocap_pos = np.array(mj_model.body_pos[bodies[order]]).reshape(mj_model.nmocap, 3)
    if mocap_quat is None:
        mocap_quat = np.array(mj_model.body_quat[bodies[order]]).reshape(mj_model.nmocap, 4)
    chex.assert_shape(mocap_pos, (mj_model.nmocap, 3))
    chex.assert_shape(mocap_quat, (mj_model.nmocap, 4))
    return {
        "qpos": qpos,
        "qvel": qvel,
        "act": act,
        "mocap_pos": mocap_pos,
        "mocap_quat": mocap_quat,
    }


#: Fields of ``mjModel`` that a world may carry its own values of: dm_control writes them each
#: episode, and nothing derived from them is recomputed when they change.
MODEL_FIELDS = ("hfield_data", "wrap_prm")


def own_fields(
    mj_model: structs.MjModel, values: Mapping[str, chex.Array] | None
) -> dict[str, jax.Array]:
    """A world's own values of model fields, checked, as float arrays shaped as the model's.

    Raises:
        ValueError: If a name is not one of ``MODEL_FIELDS``.
    """
    checked = {}
    for name, value in (values or {}).items():
        if name not in MODEL_FIELDS:
            raise ValueError(
                f"a world carries its own values of only {', '.join(MODEL_FIELDS)}, not {name}"
            )
        value = jnp.asarray(value, jnp.result_type(float))
        chex.assert_shape(value, np.shape(getattr(mj_model, name)))
        checked[name] = value
    return checked


def _where_fields(
    done: jax.Array, fresh: dict[str, jax.Array], data: dict[str, jax.Array]
) -> dict[str, jax.Array]:
    """The model fields ``fresh`` if ``done``, else ``data``.

    Raises:
        ValueError: If the two worlds carry different model fields.
    """
    if fresh.keys() != data.keys():
        raise ValueError(
            f"a restart carries the model fields {sorted(fresh)}, the running world {sorted(data)}"
        )
    return {k: jnp.where(done, fresh[k], v) for k, v in data.items()}


def _without_collisions(mj_model: structs.MjModel) -> structs.MjModel:
    """``mj_model``, or a copy whose geoms collide with nothing if it disables contacts or
    the constraint solver, under which C MuJoCo skips collisions."""
    off = int(enums.mjtDisableBit.mjDSBL_CONTACT) | int(enums.mjtDisableBit.mjDSBL_CONSTRAINT)
    if not mj_model.opt.disableflags & off or mj_model.npair:
        return mj_model
    copy = copy_module.deepcopy(mj_model)
    copy.geom_contype[:] = 0
    copy.geom_conaffinity[:] = 0
    return copy


@dataclasses.dataclass(frozen=True, eq=False)
class Mjx:
    """Step MJX with its JAX implementation.

    Attributes:
        solvers: Constraint solvers this backend implements; other models are rejected.
        mj_model: Host MuJoCo model.
        contact_forces: Compute ``cfrc_ext`` after each step, as C MuJoCo's
            ``mj_rnePostConstraint`` does.
        step1: End each step with ``mj_step1``, as dm_control does, on MJX's position and
            velocity stages and their sensors.
        init_disable: MuJoCo disable flags (``mjtDisableBit``) under which ``init`` runs
            its forward pass, besides the model's own; dm_control's resets disable
            actuation. Steps run with the model's flags.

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
    step1: bool = False
    init_disable: int = 0

    def __post_init__(self) -> None:
        """Validate that the model's solvers are implemented.

        Raises:
            ValueError: If the model asks for a constraint solver or the no-slip solver,
                which MJX's JAX implementation lacks and would otherwise skip silently.
        """
        _check_solver(self.mj_model, self)
        if (iterations := int(self.mj_model.opt.noslip_iterations)) > 0:
            raise ValueError(
                f"Mjx does not implement the no-slip solver that the model asks for "
                f"({iterations} iterations); MjxWarp and Mujoco do"
            )

    @functools.cached_property
    def model(self) -> mjx.Model:
        """Device model, built eagerly even when first accessed inside a trace.

        A model that disables contacts or the constraint solver collides nothing in C
        MuJoCo, so MJX gets a copy whose geoms collide with nothing: MJX checks every
        colliding pair of geoms whatever the flags, and its JAX implementation lacks some.
        """
        with jax.ensure_compile_time_eval():
            return mjx.put_model(_without_collisions(self.mj_model), impl="jax")

    def init(
        self,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data[mjx.Data]:
        """Create forward-computed data at a start; see :func:`start`. ``model_fields``
        gives the world its own values of fields of ``MODEL_FIELDS``.

        Copies the inputs, so that donating the result never deletes the caller's arrays.
        """
        native = mjx.make_data(self.model, impl="jax")
        fields = start(
            self.mj_model, qpos, qvel, act=act, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        )
        native = native.replace(
            **{name: jnp.array(value, native.qpos.dtype) for name, value in fields.items()}
        )
        own = _mjx_fields(self, own_fields(self.mj_model, model_fields))
        with _FULL_PRECISION():
            model = _disabled(_with_fields(self.model, own), self.init_disable)
            return _mjx_view(mjx.forward(model, native), None, own)

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        model = _with_fields(self.model, data.model_fields)
        with _FULL_PRECISION():
            native = _mjx_step(model, data.native, ctrl, nstep)
            if self.contact_forces:
                native = mjx.rne_postconstraint(model, native)
            if self.step1:
                native = _mjx_step1(model, native)
        return _mjx_view(native, None, data.model_fields)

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
        step1: End each step with ``mj_step1``, as dm_control does. The Warp
            implementation has no separate stages, so this runs its ``forward`` at the new
            state and keeps what ``mj_step1`` does not compute from the step; it costs
            about one more physics step per step.
        init_disable: MuJoCo disable flags (``mjtDisableBit``) under which ``init`` runs
            its forward pass, besides the model's own; dm_control's resets disable
            actuation. Steps run with the model's flags.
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
    step1: bool = False
    init_disable: int = 0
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
        # C MuJoCo collides two boxes with mjc_BoxBox, whatever this flag. MuJoCo Warp runs its
        # port of it only with the flag set, else a convex collider that misses the contacts of
        # boxes that barely overlap; the flag changes nothing else there.
        model = _disabled(model, int(enums.mjtDisableBit.mjDSBL_NATIVECCD))
        opt = model.opt._impl.replace(run_rne_postconstraint=self.contact_forces)
        return model.replace(opt=model.opt.replace(_impl=opt))

    @functools.cached_property
    def _blank(self) -> mjx.Data:
        """Data with allocated buffers at the reference pose, built eagerly."""
        with jax.ensure_compile_time_eval(), jax.enable_x64(False):
            return mjx.make_data(
                self.mj_model, impl="warp", naconmax=self.naconmax, njmax=self.njmax
            )

    def init(
        self,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data[mjx.Data]:
        """Create forward-computed data at a start; see :func:`start`. ``model_fields``
        gives the world its own values of fields of ``MODEL_FIELDS`` that mujoco_warp
        batches.

        Starts from a copy of the allocated buffers and of the inputs, so that donating
        the result never deletes them.

        Raises:
            ValueError: If mujoco_warp does not batch a field of ``model_fields``.
        """
        fields = start(
            self.mj_model, qpos, qvel, act=act, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        )
        native = jax.tree.map(jnp.copy, self._blank).replace(
            **{name: jnp.array(value, jnp.float32) for name, value in fields.items()}
        )
        from mujoco.mjx.warp import types as warp_types

        own = _mjx_fields(self, own_fields(self.mj_model, model_fields))
        for name in own:
            if not warp_types._BATCH_DIM["Model"].get(name, False):
                raise ValueError(
                    f"MjxWarp cannot give each world its own {name}: mujoco_warp does not batch it"
                )
        model = _disabled(_with_fields(self.model, own), self.init_disable)
        return _mjx_view(mjx.forward(model, native), None, own)

    def step(self, data: Data[mjx.Data], ctrl: chex.Array, nstep: int) -> Data[mjx.Data]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        ctrl = jnp.asarray(ctrl, jnp.float32)
        model = _with_fields(self.model, data.model_fields)
        native = _mjx_step(model, data.native, ctrl, nstep)
        native = self._step1(model, native) if self.step1 else native
        return _mjx_view(native, None, data.model_fields)

    def _step1(self, model: mjx.Model, native: mjx.Data) -> mjx.Data:
        """Data after ``mj_step1`` at the state of ``native``, which a step returned.

        Warp's ``forward`` recomputes every quantity at the state; the fields of
        ``_AFTER_STEP``, the acceleration-stage sensor readings, and the solver warm start
        of ``native`` are kept.
        """
        before, after = _mjx_view(native), _mjx_view(mjx.forward(model, native))
        values = {name: getattr(before, name) for name in _AFTER_STEP}
        mask = _step1_sensors(self.mj_model)
        values["sensordata"] = jnp.where(mask, after.sensordata, before.sensordata)
        values["qacc_warmstart"] = native.qacc_warmstart
        return _mjx_write(after.native, values)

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
            ),
            data.ncon,
            data.model_fields,
        )

    def attach(self, data: Data[mjx.Data]) -> Data[mjx.Data]:
        """Steppable data from carried data, with the shared buffers of one allocation.

        The buffers are copies, unbatched under ``vmap`` as the worlds of a batch share them.
        """
        outer, inner = self._shared
        blank, native = self._blank, data.native
        values = {n: jnp.copy(getattr(blank, n)) for n in outer}
        impl = {n: jnp.copy(getattr(blank._impl, n)) for n in inner}
        native = native.replace(**values, _impl=native._impl.replace(**impl))
        return _mjx_view(native, data.ncon, data.model_fields)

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


#: Program of ``Mujoco.init``: set the state and compute every quantity from it.
_INIT = _ffi.Program((("mj_forward", 1),), ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"))
#: Fields that a step of ``Mujoco`` loads: the integration state that the outputs hold.
_STEP_INPUTS = ("qpos", "qvel", "act", "time", "mocap_pos", "mocap_quat", "qacc_warmstart", "ctrl")


@dataclasses.dataclass(frozen=True, eq=False)
class Mujoco:
    """Step C MuJoCo on CPU through mjnax's ffi library.

    The simulation continues from the state fields and the solver warm start kept
    in ``native``. It runs under ``jit`` and ``vmap`` but is not differentiable. A
    batch of worlds steps on a pool of native threads through a JAX FFI call, each
    world restarted on a reused data; results are those of stepping the worlds one at
    a time.

    The worlds step on the CPU whatever the program is compiled for. In a program compiled
    for an NVIDIA GPU, such as a training step, the library copies the batch to the host and
    back around them, and compiling the program warns once per process; the physics is that
    of the CPU bit for bit, and the CPU's cores set its speed. Other accelerators are
    refused.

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
        step1: End each step with ``mj_step1``, as dm_control does, in the same ffi call.
        init_disable: MuJoCo disable flags (``mjtDisableBit``) under which ``init`` runs
            its forward pass, besides the model's own; dm_control's resets disable
            actuation. Steps run with the model's flags.
        engine: Pinned MuJoCo release to step instead of the installed one.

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
            already steps with another solver. When tracing a step if the model has state
            that the ffi library does not carry between calls: plugin state, delay
            history, plastic state, sleep, or IPC.
        RuntimeError: When tracing a step if the ffi library cannot run: it is not
            built, or a user callback or handler is set in MuJoCo. When lowering for a
            platform other than the CPU and NVIDIA GPUs.
        jax.errors.JaxRuntimeError: When a call runs, on a MuJoCo error in any world, or
            if MuJoCo warns in any world, naming the warning and the world: MuJoCo then
            changed the physics to carry on, resetting a world whose state went bad,
            dropping contacts or constraints, or ignoring a bad control.
    """

    solvers: ClassVar[frozenset[enums.mjtSolver]] = frozenset(enums.mjtSolver.__members__.values())
    mj_model: structs.MjModel
    contact_forces: bool = False
    step1: bool = False
    init_disable: int = 0
    engine: Engine | None = None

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

    def init(
        self,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data[jax.Array]:
        """Create forward-computed data at a start; see :func:`start`. ``model_fields``
        gives the world its own values of fields of ``MODEL_FIELDS``."""
        fresh = start(
            self.mj_model, qpos, qvel, act=act, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        )
        own = own_fields(self.mj_model, model_fields)
        program, inputs = self._init(fresh, own)
        return dataclasses.replace(self._call(program, inputs), model_fields=own)

    def _init(
        self, fresh: dict[str, chex.Array], own: dict[str, jax.Array]
    ) -> tuple[_ffi.Program, tuple[chex.Array, ...]]:
        """The program of ``init`` and its inputs: write the start, the world's model
        fields, and, if ``init_disable`` sets any, the model's disable flags and those, then
        compute every quantity."""
        inputs = (*fresh.values(), *own.values())
        if not self.init_disable:
            return _ffi.Program(_INIT.calls, (*_INIT.inputs, *own)), inputs
        flags = jnp.asarray([int(self.mj_model.opt.disableflags) | int(self.init_disable)])
        program = _ffi.Program(_INIT.calls, (*_INIT.inputs, *own, "disableflags"))
        return program, (*inputs, flags)

    def step(self, data: Data[jax.Array], ctrl: chex.Array, nstep: int) -> Data[jax.Array]:
        """Hold ``ctrl: (nu,)`` for ``nstep`` physics steps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        stepped = self._call(self._stepping(nstep, data), self._step_inputs(data, ctrl))
        return dataclasses.replace(stepped, model_fields=data.model_fields)

    def _stepping(self, nstep: int, data: Data[jax.Array]) -> _ffi.Program:
        """The program of a step of ``data``: ``nstep`` calls of ``mj_step``, then contact
        forces, then ``mj_step1``, as asked, loading the world's model fields."""
        calls = (("mj_step", nstep),)
        if self.contact_forces:
            calls += (("mj_rnePostConstraint", 1),)
        if self.step1:
            calls += (("mj_step1", 1),)
        return _ffi.Program(calls, (*_STEP_INPUTS, *data.model_fields))

    def _step_inputs(self, data: Data[jax.Array], ctrl: chex.Array) -> tuple[chex.Array, ...]:
        """Arrays of the fields that a step loads, in the order of its program."""
        state = (data.qpos, data.qvel, data.act, data.time, data.mocap_pos, data.mocap_quat)
        return (*state, data.native, ctrl, *data.model_fields.values())

    def step_or_init(
        self,
        data: Data[jax.Array],
        ctrl: chex.Array,
        nstep: int,
        done: jax.Array,
        qpos: chex.Array,
        qvel: chex.Array,
        *,
        act: chex.Array | None = None,
        mocap_pos: chex.Array | None = None,
        mocap_quat: chex.Array | None = None,
        model_fields: Mapping[str, chex.Array] | None = None,
    ) -> Data[jax.Array]:
        """``init`` at the start if the scalar ``done`` is true, else ``step(data, ctrl, nstep)``.

        Runs only the branch taken, in one ffi call.

        Raises:
            ValueError: If the start and ``data`` carry different model fields.
        """
        chex.assert_shape(done, ())
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        fresh = start(
            self.mj_model, qpos, qvel, act=act, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        )
        own = own_fields(self.mj_model, model_fields)
        carried = _where_fields(done, own, data.model_fields)
        restart = (done, *self._init(fresh, own))
        out = self._call(self._stepping(nstep, data), self._step_inputs(data, ctrl), restart)
        return dataclasses.replace(out, model_fields=carried)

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
        native = jnp.where(done, fresh.native, data.native)
        own = _where_fields(done, fresh.model_fields, data.model_fields)
        return Data(**fields, native=native, model_fields=own)

    def snapshot(self, data: Data[jax.Array]) -> Snapshot[jax.Array]:
        """The state that ``where`` restarts a world from: the fields and the warm start."""
        fields = {name: getattr(data, name) for name in STATE + DERIVED}
        return Snapshot(**fields, native=data.native, model_fields=data.model_fields)

    @property
    def _version(self) -> str | None:
        """The pinned engine's release, or ``None`` for the installed MuJoCo."""
        return None if self.engine is None else self.engine.version

    def _call(
        self,
        program: _ffi.Program,
        inputs: Sequence[chex.Array],
        alternative: tuple[chex.Array, _ffi.Program, Sequence[chex.Array]] | None = None,
    ) -> Data[jax.Array]:
        """Run ``program`` on float ``inputs`` at JAX's default precision.

        Args:
            program: What the ffi library runs on the world.
            inputs: Arrays of the program's input fields.
            alternative: ``(flag, program, inputs)`` to run instead if ``flag`` is true.

        Raises:
            RuntimeError: If the ffi library of this MuJoCo release cannot run.
        """
        if (reason := _ffi.reason(self._version)) is not None:
            version = self._version or functions.mj_versionString()
            raise RuntimeError(
                f"mjnax steps MuJoCo {version} only through its ffi library, which "
                f"cannot run: {reason}"
            )
        dtype = jnp.result_type(float)
        other = None
        if alternative is not None:
            flag, program_b, inputs_b = alternative
            other = (jnp.asarray(flag, dtype), program_b, [jnp.asarray(x, dtype) for x in inputs_b])
        outs = _ffi.call(
            _ffi.context(
                self, self.mj_model if self.engine is None else self.engine, self._version
            ),
            program,
            [jnp.asarray(x, dtype) for x in inputs],
            self._shapes(),
            other,
        )
        names = ["native" if name == "qacc_warmstart" else name for name in _ffi.OUTPUTS]
        fields: dict[str, Any] = dict(zip(names, outs, strict=True))
        fields["ncon"] = fields["ncon"].astype(jnp.int32)
        return Data(**fields)

    def _shapes(self) -> list[tuple[int, ...]]:
        """Shapes of the ffi outputs of one world, in the order of ``OUTPUTS``."""
        mj_data = structs.MjData(self.mj_model)
        shapes = []
        for name in _ffi.OUTPUTS:
            value = np.asarray(getattr(mj_data, name))
            shapes.append((value.size // 9, 3, 3) if name in MATRICES else value.shape)
        return shapes

    def detach(self, data: Data[jax.Array]) -> Data[jax.Array]:
        """The data to carry between steps: all of it, since every buffer is of one world."""
        return data

    def attach(self, data: Data[jax.Array]) -> Data[jax.Array]:
        """Steppable data from carried data: the data itself."""
        return data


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
