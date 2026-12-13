"""MuJoCo Playground's DeepMind Control Suite tasks, ported from playground 0.2.0.

Each task reproduces the observation, reward, termination, reset, and model of
``mujoco_playground/_src/dm_control_suite`` without vision. The models are
Playground's versions of the DeepMind Control Suite's, tuned for accelerators with
fewer solver iterations, disabled Euler damping, contact limits, and longer
timesteps for some tasks, so they are not the original ``dm_control`` tasks. Task
fields carry Playground's configuration: the physics backend, the control and
physics timesteps, and the episode length. The default backend is ``MjxWarp`` with
Playground's contact and constraint capacities, as in Playground's default
configuration; it needs the ``warp`` extra.

On the same backend and precision, observations, rewards, and terminations match
Playground bit for bit, including its quirks: targets placed through ``mocap_pos``
appear in the first observation only after the first step, Ball-in-cup and Humanoid
reset deterministically, Finger draws its joint angles from one key twice, and
Cheetah settles for 200 physics steps in its reset. The only termination is a NaN
in the state; episodes end after ``episode_length`` steps.
"""

from __future__ import annotations

import dataclasses
import functools
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Backend, Box, Env, Physics, Spec
from mjnax.env.rewards import tolerance

_ASSETS = Path(__file__).parents[1] / "assets" / "playground" / "dm_control_suite"
_EPISODE_LENGTH = 1000

type Data = physics.Data[Any]
type PlaygroundEnv = Env[Data, jax.Array, jax.Array]


def _warp(naconmax: int, njmax: int) -> Backend[Data]:
    """``MjxWarp`` with Playground's contact and constraint capacities."""
    return functools.partial(physics.MjxWarp, naconmax=naconmax, njmax=njmax)


@functools.cache
def _common() -> dict[str, bytes]:
    """Shared include files, keyed by file name as Playground passes them."""
    return {f.name: f.read_bytes() for f in sorted((_ASSETS / "common").glob("*.xml"))}


def _text(xml: str) -> str:
    """Text of a model file."""
    return (_ASSETS / xml).read_text()


def _compile(text: str, sim_dt: float) -> structs.MjModel:
    """Compile model text with the shared includes at the physics timestep."""
    mj_model = structs.MjModel.from_xml_string(text, _common())
    mj_model.opt.timestep = sim_dt
    return mj_model


def _compile_spec(spec: specs.MjSpec, sim_dt: float) -> structs.MjModel:
    """Compile an edited model specification at the physics timestep."""
    mj_model = spec.compile()
    mj_model.opt.timestep = sim_dt
    return mj_model


def _frame_skip(task: Any) -> int:
    """Physics steps per control step, as Playground rounds them."""
    return int(round(task.ctrl_dt / task.sim_dt))


def _build(task: Any) -> PlaygroundEnv:
    """Compose a task with its backend, deriving the observation shape from a reset."""
    phys = task.backend(task.mj_model)
    obs = jax.eval_shape(lambda: task.obs(task.reset(jrd.key(0), phys)))
    ctrlrange = task.mj_model.actuator_ctrlrange
    spec = Spec(
        name=task.name,
        obs=Box(shape=obs.shape),
        act=Box(shape=(task.mj_model.nu,), low=ctrlrange[:, 0].copy(), high=ctrlrange[:, 1].copy()),
        dt=task.ctrl_dt,
        max_eps_len=task.episode_length,
    )
    return Env(spec=spec, physics=phys, task=task)


def _init(phys: Physics[Data], qpos: jax.Array) -> Data:
    """Forward-computed data at ``qpos`` with zero velocity."""
    return phys.init(qpos, jnp.zeros(phys.mj_model.nv))


def _unstable(data: Data) -> jax.Array:
    """Whether the state holds a NaN."""
    return jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()


def _sensor(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Readings of a named sensor."""
    sensor = mj_model.sensor(name)
    adr, dim = mj_model.sensor_adr[sensor.id], mj_model.sensor_dim[sensor.id]
    return data.sensordata[adr : adr + dim]


def _small_control(act: jax.Array) -> jax.Array:
    """Mean quadratic tolerance of the action around zero."""
    return tolerance(act, margin=1, value_at_margin=0, sigmoid="quadratic").mean()


def _joint_reset(key: jax.Array, mj_model: structs.MjModel) -> jax.Array:
    """Planar root angle and limited joints drawn uniformly, as Hopper and Walker do."""
    _, key1, key2 = jrd.split(key, 3)
    nq = mj_model.nq
    qpos = jnp.zeros(nq)
    qpos = qpos.at[2].set(jrd.uniform(key1, (), minval=-jnp.pi, maxval=jnp.pi))
    return qpos.at[3:].set(
        jrd.uniform(
            key2, (nq - 3,), minval=mj_model.jnt_range[3:, 0], maxval=mj_model.jnt_range[3:, 1]
        )
    )


# Acrobot


def _acrobot_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Both joint angles drawn uniformly from ``[-pi, pi]``."""
    _, key1 = jrd.split(key, 2)
    qpos = jrd.uniform(key1, (phys.mj_model.nq,), minval=-jnp.pi, maxval=jnp.pi)
    return _init(phys, qpos)


def _acrobot_obs(task: Any, data: Data) -> jax.Array:
    """Horizontal and vertical components of both arms' z-axes, and velocities."""
    arms = [task.mj_model.body("upper_arm").id, task.mj_model.body("lower_arm").id]
    return jnp.concatenate(
        [jnp.concatenate([data.xmat[arms, 0, 2], data.xmat[arms, 2, 2]]), data.qvel]
    )


def _acrobot_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Tolerance of the tip's distance to the target."""
    mj_model = task.mj_model
    target, tip = mj_model.site("target").id, mj_model.site("tip").id
    distance = jnp.linalg.norm(data.site_xpos[target] - data.site_xpos[tip])
    margin = 0.0 if task.sparse else 1.0
    return tolerance(distance, bounds=(0.0, mj_model.site_size[target, 0]), margin=margin)


# Ball in cup


def _ball_in_cup_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """The model's reference pose; Playground does not randomize it."""
    return _init(phys, jnp.asarray(phys.mj_model.qpos0))


def _ball_in_cup_obs(task: Any, data: Data) -> jax.Array:
    """Positions and velocities."""
    return jnp.concatenate([data.qpos, data.qvel])


def _ball_in_cup_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """One while the ball is inside the cup."""
    mj_model = task.mj_model
    target_id = mj_model.site("target").id
    target_size = mj_model.site_size[target_id, [0, 2]]
    ball_size = mj_model.geom_size[mj_model.geom("ball").id, 0]
    target = data.site_xpos[target_id, [0, 2]]
    ball = data.xpos[mj_model.body("ball").id, [0, 2]]
    inside = jnp.where(jnp.abs(target - ball) < target_size - ball_size, 1.0, 0.0)
    return jnp.prod(inside, axis=-1)


# Cartpole


def _cartpole_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Pole near down for swing-up or near up for balance, with small velocities."""
    mj_model = phys.mj_model
    nq = mj_model.nq
    slider = mj_model.jnt_qposadr[mj_model.joint("slider").id]
    qpos = jnp.zeros(nq)
    if task.swing_up:
        _, key1, key2, key3 = jrd.split(key, 4)
        hinge = mj_model.jnt_qposadr[mj_model.joint("hinge_1").id]
        qpos = qpos.at[slider].set(0.01 * jrd.normal(key1))
        qpos = qpos.at[hinge].set(jnp.pi + 0.01 * jrd.normal(key2))
        qpos = qpos.at[2:].set(0.1 * jrd.uniform(key3, (nq - 2,)))
    else:
        key1, key2 = jrd.split(key, 2)
        qpos = qpos.at[slider].set(jrd.uniform(key1, (), minval=-0.1, maxval=0.1))
        qpos = qpos.at[1:].set(jrd.uniform(key2, (nq - 1,), minval=-0.034, maxval=0.034))
    _, key1 = jrd.split(key, 2)
    qvel = 0.01 * jrd.normal(key1, (mj_model.nv,))
    return phys.init(qpos, qvel)


def _cartpole_obs(task: Any, data: Data) -> jax.Array:
    """Cart position, pole angle cosines and sines, and velocities."""
    slider = task.mj_model.jnt_qposadr[task.mj_model.joint("slider").id]
    return jnp.concatenate(
        [data.qpos[slider].reshape(1), data.xmat[2:, 2, 2], data.xmat[2:, 0, 2], data.qvel]
    )


def _cartpole_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Upright, centered, small control and velocity; or both in bounds when sparse."""
    cart_position = data.qpos[task.mj_model.jnt_qposadr[task.mj_model.joint("slider").id]]
    pole_angle_cos = data.xmat[2, 2, 2]
    if task.sparse:
        cart_in_bounds = tolerance(cart_position, (-0.25, 0.25))
        angle_in_bounds = tolerance(pole_angle_cos, (0.995, 1)).prod()
        return cart_in_bounds * angle_in_bounds
    upright = (pole_angle_cos + 1) / 2
    centered = (1 + tolerance(cart_position, margin=2)) / 2
    small_control = tolerance(act[0], margin=1, value_at_margin=0, sigmoid="quadratic")
    small_control = (4 + small_control) / 5
    small_velocity = (1 + tolerance(data.qvel[1:], margin=5).min()) / 2
    return upright * centered * small_control * small_velocity


# Cheetah


def _cheetah_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Limited joints drawn uniformly, then 200 settling steps with the clock reset."""
    mj_model = phys.mj_model
    _, key1 = jrd.split(key, 2)
    qpos = jnp.zeros(mj_model.nq)
    qpos = qpos.at[3:].set(
        jrd.uniform(
            key1,
            (mj_model.nq - 3,),
            minval=mj_model.jnt_range[3:, 0],
            maxval=mj_model.jnt_range[3:, 1],
        )
    )
    data = phys.step(_init(phys, qpos), jnp.zeros(mj_model.nu), 200)
    return phys.replace(data, time=jnp.asarray(0.0))


def _cheetah_obs(task: Any, data: Data) -> jax.Array:
    """Positions without the horizontal one, and velocities."""
    return jnp.concatenate([data.qpos[1:], data.qvel])


def _cheetah_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Linear tolerance of the forward speed above 10."""
    speed = _sensor(task.mj_model, data, "torso_subtreelinvel")[0]
    return tolerance(
        speed, bounds=(10, float("inf")), margin=10, value_at_margin=0, sigmoid="linear"
    )


# Finger


def _finger_model(task: Any) -> structs.MjModel:
    """Spin hides the target and tip and damps the hinge; Turn sizes the target."""
    if task.target_radius is None:
        mj_model = _compile(_text("finger.xml"), task.sim_dt)
        mj_model.site_rgba[mj_model.site("target").id, 3] = 0
        mj_model.site_rgba[mj_model.site("tip").id, 3] = 0
        mj_model.dof_damping[mj_model.joint("hinge").id] = 0.03
        return mj_model
    spec = specs.MjSpec.from_string(_text("finger.xml"), _common())
    next(site for site in spec.sites if site.name == "target").size[0] = task.target_radius
    return _compile_spec(spec, task.sim_dt)


def _finger_qpos(key: jax.Array, mj_model: structs.MjModel) -> jax.Array:
    """Finger joints within their limits and the hinge angle, all from one key."""
    qpos = jnp.zeros(mj_model.nq)
    lowers, uppers = mj_model.jnt_range[:2, 0], mj_model.jnt_range[:2, 1]
    qpos = qpos.at[:2].set(jrd.uniform(key, (2,), minval=lowers, maxval=uppers))
    return qpos.at[2].set(jrd.uniform(key, minval=-jnp.pi, maxval=jnp.pi))


def _finger_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Random finger and hinge angles; Turn also places the target on the hinge circle."""
    mj_model = phys.mj_model
    if task.target_radius is None:
        _, key1 = jrd.split(key, 2)
        return _init(phys, _finger_qpos(key1, mj_model))
    _, key1, key2 = jrd.split(key, 3)
    data = _init(phys, _finger_qpos(key1, mj_model))
    target_angle = jrd.uniform(key2, minval=-jnp.pi, maxval=jnp.pi)
    hinge = mj_model.joint("hinge").id
    radius = mj_model.geom("cap1").size.sum()
    target_x = data.xanchor[hinge, 0] + radius * jnp.sin(target_angle)
    target_z = data.xanchor[hinge, 2] + radius * jnp.cos(target_angle)
    mocap = mj_model.body("target").mocapid[0]
    mocap_pos = data.mocap_pos.at[mocap, 0].set(target_x)
    return phys.replace(data, mocap_pos=mocap_pos.at[mocap, 2].set(target_z))


def _finger_xz(mj_model: structs.MjModel, data: Data, name: str) -> jax.Array:
    """Horizontal and vertical position of a sensor relative to the spinner."""
    xz = jnp.array([0, 2])
    return _sensor(mj_model, data, name)[xz] - _sensor(mj_model, data, "spinner")[xz]


def _finger_target_distance(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Signed distance from the tip to the target surface; negative inside."""
    to_target = _finger_xz(mj_model, data, "target") - _finger_xz(mj_model, data, "tip")
    return jnp.linalg.norm(to_target) - mj_model.site("target").size[0]


def _finger_obs(task: Any, data: Data) -> jax.Array:
    """Bounded positions, velocities, log touch; Turn adds the target and its distance."""
    mj_model = task.mj_model
    position = jnp.concatenate(
        [
            _sensor(mj_model, data, "proximal"),
            _sensor(mj_model, data, "distal"),
            _finger_xz(mj_model, data, "tip"),
        ]
    )
    touch = jnp.log1p(
        jnp.hstack([_sensor(mj_model, data, "touchtop"), _sensor(mj_model, data, "touchbottom")])
    )
    if task.target_radius is None:
        return jnp.concatenate([position, data.qvel, touch])
    return jnp.concatenate(
        [
            position,
            data.qvel,
            touch,
            _finger_xz(mj_model, data, "target"),
            _finger_target_distance(mj_model, data).reshape(1),
        ]
    )


def _finger_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Spin: hinge velocity at most -15; Turn: tip inside the target."""
    mj_model = task.mj_model
    if task.target_radius is None:
        return (_sensor(mj_model, data, "hinge_velocity")[0] <= -15.0).astype(float)
    return (_finger_target_distance(mj_model, data) <= 0.0).astype(float)


# Fish

_FISH_JOINTS = (
    "tail1",
    "tail_twist",
    "tail2",
    "finright_roll",
    "finright_pitch",
    "finleft_roll",
    "finleft_pitch",
)


def _fish_joints(mj_model: structs.MjModel) -> np.ndarray:
    """Position addresses of the fin and tail joints."""
    return np.array([mj_model.jnt_qposadr[mj_model.joint(j).id] for j in _FISH_JOINTS])


def _fish_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Random orientation and joint angles, and a target in a box above the floor."""
    mj_model = phys.mj_model
    _, key1, key2, key3 = jrd.split(key, 4)
    joints = _fish_joints(mj_model)
    qpos = jnp.zeros(mj_model.nq)
    quat = jrd.normal(key1, (4,))
    qpos = qpos.at[3:7].set(quat / jnp.linalg.norm(quat))
    qpos = qpos.at[joints].set(jrd.uniform(key2, (len(joints),), minval=-0.2, maxval=0.2))
    data = _init(phys, qpos)
    low, high = jnp.array([-0.4, -0.4, 0.1]), jnp.array([0.4, 0.4, 0.3])
    xyz = jrd.uniform(key3, (3,), minval=low, maxval=high)
    mocap = mj_model.body("target").mocapid[0]
    return phys.replace(data, mocap_pos=data.mocap_pos.at[mocap].set(xyz))


def _fish_mouth_to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Target position relative to the mouth, in the mouth frame."""
    mouth, target = mj_model.geom("mouth").id, mj_model.geom("target").id
    return (data.geom_xpos[target] - data.geom_xpos[mouth]) @ data.geom_xmat[mouth]


def _fish_obs(task: Any, data: Data) -> jax.Array:
    """Uprightness, joint angles, target in the mouth frame, and velocities."""
    mj_model = task.mj_model
    upright = data.xmat[mj_model.body("torso").id, 2, 2]
    return jnp.concatenate(
        [
            upright.reshape(1),
            data.qpos[_fish_joints(mj_model)],
            _fish_mouth_to_target(mj_model, data),
            data.qvel,
        ]
    )


def _fish_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Mostly the mouth reaching the target, partly staying upright."""
    mj_model = task.mj_model
    radii = mj_model.geom_size[[mj_model.geom("mouth").id, mj_model.geom("target").id], 0].sum()
    in_target = tolerance(
        jnp.linalg.norm(_fish_mouth_to_target(mj_model, data)),
        bounds=(0, radii),
        margin=2 * radii,
    )
    is_upright = 0.5 * (data.xmat[mj_model.body("torso").id, 2, 2] + 1)
    return (7 * in_target + is_upright) / 8


# Hopper


def _hopper_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Random root angle and joint angles within their limits."""
    return _init(phys, _joint_reset(key, phys.mj_model))


def _hopper_obs(task: Any, data: Data) -> jax.Array:
    """Positions without the horizontal one, velocities, and log touch of toe and heel."""
    mj_model = task.mj_model
    touch = jnp.hstack(
        [_sensor(mj_model, data, "touch_toe"), _sensor(mj_model, data, "touch_heel")]
    )
    return jnp.concatenate([data.qpos[1:], data.qvel, jnp.log1p(touch)])


def _hopper_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Standing tall times hopping forward, or times small control when standing."""
    mj_model = task.mj_model
    torso, foot = mj_model.body("torso").id, mj_model.body("foot").id
    height = data.xipos[torso, -1] - data.xipos[foot, -1]
    standing = tolerance(height, (0.6, 2))
    if not task.hopping:
        return standing * ((_small_control(act) + 4) / 5)
    hopping = tolerance(
        _sensor(mj_model, data, "torso_subtreelinvel")[0],
        bounds=(2.0, float("inf")),
        margin=2.0 / 2,
        value_at_margin=0.5,
        sigmoid="linear",
    )
    return standing * hopping


# Humanoid


def _humanoid_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """The model's reference pose; Playground does not randomize it."""
    return _init(phys, jnp.asarray(phys.mj_model.qpos0))


def _humanoid_obs(task: Any, data: Data) -> jax.Array:
    """Joint angles, head height, extremities, torso orientation, and velocities."""
    mj_model = task.mj_model
    torso, head = mj_model.body("torso").id, mj_model.body("head").id
    limbs = jnp.array(
        [mj_model.body(side + limb).id for side in ("left_", "right_") for limb in ("hand", "foot")]
    )
    extremities = (data.xpos[limbs] - data.xpos[torso]) @ data.xmat[torso]
    return jnp.concatenate(
        [
            data.qpos[7:],
            data.xpos[head, -1].reshape(1),
            extremities.ravel(),
            data.xmat[torso, 2],
            _sensor(mj_model, data, "torso_subtreelinvel"),
            data.qvel,
        ]
    )


def _humanoid_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Standing upright times moving at the target speed times small control."""
    mj_model = task.mj_model
    standing = tolerance(
        data.xpos[mj_model.body("head").id, -1], bounds=(1.4, float("inf")), margin=1.4 / 4
    )
    upright = tolerance(
        data.xmat[mj_model.body("torso").id, 2, 2],
        bounds=(0.9, float("inf")),
        sigmoid="linear",
        margin=1.9,
        value_at_margin=0,
    )
    stand_reward = standing * upright
    small_control = (4 + _small_control(act)) / 5
    velocity = _sensor(mj_model, data, "torso_subtreelinvel")[:2]
    if task.move_speed == 0.0:
        move_reward = tolerance(velocity, margin=2).mean()
    else:
        move = tolerance(
            jnp.linalg.norm(velocity),
            bounds=(task.move_speed, float("inf")),
            margin=task.move_speed,
            value_at_margin=0,
            sigmoid="linear",
        )
        move_reward = (5 * move + 1) / 6
    return stand_reward * move_reward * small_control


# Pendulum


def _pendulum_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Hinge angle drawn uniformly from ``[0, pi]``."""
    mj_model = phys.mj_model
    _, key1 = jrd.split(key)
    qpos = jnp.zeros(mj_model.nq)
    hinge = mj_model.jnt_qposadr[mj_model.joint("hinge").id]
    return _init(phys, qpos.at[hinge].set(jrd.uniform(key1) * jnp.pi))


def _pendulum_obs(task: Any, data: Data) -> jax.Array:
    """Pole orientation and angular velocity."""
    mj_model = task.mj_model
    pole = mj_model.body("pole").id
    velocity = data.qvel[mj_model.jnt_dofadr[mj_model.joint("hinge").id]]
    orientation = jnp.array([data.xmat[pole, 0, 2], data.xmat[pole, 2, 2]])
    return jnp.concatenate([orientation, velocity.reshape(1)])


def _pendulum_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """One while the pole is within 8 degrees of upright."""
    vertical = data.xmat[task.mj_model.body("pole").id, 2, 2]
    return tolerance(vertical, (np.cos(np.deg2rad(8)), 1))


# Point mass


def _point_mass_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Positions drawn uniformly within the joint limits."""
    mj_model = phys.mj_model
    _, key1 = jrd.split(key, 2)
    qpos = jrd.uniform(
        key1, (mj_model.nq,), minval=mj_model.jnt_range[:, 0], maxval=mj_model.jnt_range[:, 1]
    )
    return _init(phys, qpos)


def _point_mass_obs(task: Any, data: Data) -> jax.Array:
    """Positions and velocities."""
    return jnp.concatenate([data.qpos, data.qvel])


def _point_mass_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Being at the target times small control."""
    mj_model = task.mj_model
    target, mass = mj_model.geom("target").id, mj_model.geom("pointmass").id
    target_size = mj_model.geom_size[target, 0]
    near_target = tolerance(
        jnp.linalg.norm(data.geom_xpos[target] - data.geom_xpos[mass]),
        bounds=(0, target_size),
        margin=target_size,
    )
    return near_target * ((_small_control(act) + 4) / 5)


# Reacher


def _reacher_model(task: Any) -> structs.MjModel:
    """The model with the target sized for the task."""
    spec = specs.MjSpec.from_string(_text("reacher.xml"), _common())
    spec.body("target").first_geom().size[0] = task.target_size
    return _compile_spec(spec, task.sim_dt)


def _reacher_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Random arm angles and a target in an annulus around the base."""
    mj_model = phys.mj_model
    _, key1, key2, key3, key4 = jrd.split(key, 5)
    shoulder = mj_model.joint("shoulder").id
    wrist = mj_model.joint("wrist").id
    qpos = jnp.zeros(mj_model.nq)
    qpos = qpos.at[mj_model.jnt_qposadr[shoulder]].set(
        jrd.uniform(key1, (), minval=-jnp.pi, maxval=jnp.pi)
    )
    qpos = qpos.at[mj_model.jnt_qposadr[wrist]].set(
        jrd.uniform(
            key2, (), minval=mj_model.jnt_range[wrist, 0], maxval=mj_model.jnt_range[wrist, 1]
        )
    )
    data = _init(phys, qpos)
    angle = jrd.uniform(key3, ()) * 2 * jnp.pi
    radius = jrd.uniform(key4, (), minval=0.05, maxval=0.2)
    xy = radius * jnp.array([jnp.sin(angle), jnp.cos(angle)])
    mocap = mj_model.body("target").mocapid[0]
    return phys.replace(data, mocap_pos=data.mocap_pos.at[mocap, :2].set(xy))


def _reacher_to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Planar vector from the finger to the target."""
    target, finger = mj_model.geom("target").id, mj_model.geom("finger").id
    return data.geom_xpos[target, :2] - data.geom_xpos[finger, :2]


def _reacher_obs(task: Any, data: Data) -> jax.Array:
    """Positions, finger-to-target vector, and velocities."""
    return jnp.concatenate([data.qpos, _reacher_to_target(task.mj_model, data), data.qvel])


def _reacher_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """One while the finger touches the target."""
    mj_model = task.mj_model
    radii = mj_model.geom_size[[mj_model.geom("target").id, mj_model.geom("finger").id], 0].sum()
    return tolerance(jnp.linalg.norm(_reacher_to_target(mj_model, data)), (0, radii))


# Swimmer


def _swimmer_text(n_links: int) -> str:
    """Model text of a swimmer with ``n_links`` bodies, generated as Playground does."""
    mjcf = ElementTree.fromstring(_text("swimmer.xml"))
    head = mjcf.find("./worldbody/body")
    assert head is not None
    actuator = ElementTree.SubElement(mjcf, "actuator")
    sensor = ElementTree.SubElement(mjcf, "sensor")
    parent = head
    for index in range(n_links - 1):
        child = ElementTree.Element("body", name=f"segment_{index}")
        child.set("pos", "0 .1 0")
        ElementTree.SubElement(child, "geom", {"class": "visual", "name": f"visual_{index}"})
        ElementTree.SubElement(child, "geom", {"class": "inertial", "name": f"inertial_{index}"})
        child.append(ElementTree.Element("site", name=f"site_{index}"))
        limit = 360.0 / n_links
        child.append(
            ElementTree.Element("joint", {"name": f"joint_{index}", "range": f"{-limit} {limit}"})
        )
        actuator.append(ElementTree.Element("motor", name=f"motor_{index}", joint=f"joint_{index}"))
        sensor.append(
            ElementTree.Element("velocimeter", name=f"velocimeter_{index}", site=f"site_{index}")
        )
        sensor.append(ElementTree.Element("gyro", name=f"gyro_{index}", site=f"site_{index}"))
        parent.append(child)
        parent = child
    for camera in mjcf.findall("./worldbody/body/camera"):
        if camera.get("mode") == "trackcom":
            position = camera.get("pos", "").split(" ")
            camera.set("pos", " ".join(str(float(x) * n_links / 6.0) for x in position))
    return ElementTree.tostring(mjcf, encoding="unicode")


def _swimmer_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Random root angle and joints, and a target near or far from the origin."""
    mj_model = phys.mj_model
    _, key1, key2, key3, key4 = jrd.split(key, 5)
    nq = mj_model.nq
    qpos = jnp.zeros(nq)
    qpos = qpos.at[2].set(jrd.uniform(key1, (), minval=-jnp.pi, maxval=jnp.pi))
    qpos = qpos.at[3:].set(
        jrd.uniform(
            key2, (nq - 3,), minval=mj_model.jnt_range[3:, 0], maxval=mj_model.jnt_range[3:, 1]
        )
    )
    data = _init(phys, qpos)
    target_box = jnp.where(jrd.bernoulli(key3, 0.2), 0.3, 2.0)
    xy = jrd.uniform(key4, (2,), minval=-target_box, maxval=target_box)
    mocap = mj_model.body("target").mocapid[0]
    return phys.replace(data, mocap_pos=data.mocap_pos.at[mocap, :2].set(xy))


def _swimmer_to_target(mj_model: structs.MjModel, data: Data) -> jax.Array:
    """Planar vector from the nose to the target, in the head frame."""
    target, nose = mj_model.geom("target").id, mj_model.geom("nose").id
    to_target = data.geom_xpos[target] - data.geom_xpos[nose]
    return (to_target @ data.xmat[mj_model.body("head").id])[:2]


def _swimmer_obs(task: Any, data: Data) -> jax.Array:
    """Joint angles, nose-to-target vector, and local body velocities."""
    velocities = data.sensordata[12:].reshape((-1, 6))[:, [0, 1, 5]].ravel()
    return jnp.concatenate([data.qpos[3:], _swimmer_to_target(task.mj_model, data), velocities])


def _swimmer_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Long-tailed tolerance of the nose's distance to the target."""
    mj_model = task.mj_model
    target_size = mj_model.geom_size[mj_model.geom("target").id, 0]
    return tolerance(
        jnp.linalg.norm(_swimmer_to_target(mj_model, data)),
        bounds=(0, target_size),
        margin=5 * target_size,
        sigmoid="long_tail",
    )


# Walker


def _walker_reset(task: Any, key: jax.Array, phys: Physics[Data]) -> Data:
    """Random root angle and joint angles within their limits."""
    return _init(phys, _joint_reset(key, phys.mj_model))


def _walker_obs(task: Any, data: Data) -> jax.Array:
    """Body orientations, torso height, and velocities."""
    torso = task.mj_model.body("torso").id
    orientations = data.xmat[1:, [0, 0], [0, 2]].ravel()
    return jnp.concatenate([orientations, data.xmat[torso, 2, 2].reshape(1), data.qvel])


def _walker_reward(task: Any, act: jax.Array, data: Data) -> jax.Array:
    """Standing tall and upright, times moving at the target speed when moving."""
    mj_model = task.mj_model
    torso = mj_model.body("torso").id
    standing = tolerance(data.xpos[torso, -1], bounds=(1.2, float("inf")), margin=1.2 / 2)
    upright = (1 + data.xmat[torso, 2, 2]) / 2
    stand_reward = (3 * standing + upright) / 4
    if task.move_speed == 0.0:
        return stand_reward
    move_reward = tolerance(
        _sensor(mj_model, data, "torso_subtreelinvel")[0],
        bounds=(task.move_speed, float("inf")),
        margin=task.move_speed / 2,
        value_at_margin=0.5,
        sigmoid="linear",
    )
    return stand_reward * (5 * move_reward + 1) / 6


@dataclasses.dataclass(frozen=True)
class AcrobotSwingup:
    """Swing the acrobot's tip up to the target with a smooth reward; ``playground/AcrobotSwingup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/AcrobotSwingup"
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = _warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("acrobot.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _acrobot_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _acrobot_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _acrobot_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class AcrobotSwingupSparse:
    """Swing the acrobot's tip up to the target with a sparse reward; ``playground/AcrobotSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/AcrobotSwingupSparse"
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = _warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("acrobot.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _acrobot_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _acrobot_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _acrobot_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class BallInCup:
    """Swing a ball on a string into a cup; ``playground/BallInCup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/BallInCup"
    backend: Backend[Data] = _warp(naconmax=10_000, njmax=25)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.002
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("ball_in_cup.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _ball_in_cup_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _ball_in_cup_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _ball_in_cup_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class CartpoleBalance:
    """Balance an upright pole on a cart with a smooth reward; ``playground/CartpoleBalance``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleBalance"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = _warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("cartpole.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _cartpole_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class CartpoleBalanceSparse:
    """Balance an upright pole on a cart with a sparse reward; ``playground/CartpoleBalanceSparse``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleBalanceSparse"
    swing_up: ClassVar[bool] = False
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = _warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("cartpole.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _cartpole_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class CartpoleSwingup:
    """Swing a hanging pole up on a cart with a smooth reward; ``playground/CartpoleSwingup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleSwingup"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = False
    backend: Backend[Data] = _warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("cartpole.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _cartpole_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class CartpoleSwingupSparse:
    """Swing a hanging pole up on a cart with a sparse reward; ``playground/CartpoleSwingupSparse``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CartpoleSwingupSparse"
    swing_up: ClassVar[bool] = True
    sparse: ClassVar[bool] = True
    backend: Backend[Data] = _warp(naconmax=0, njmax=2)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("cartpole.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _cartpole_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _cartpole_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _cartpole_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class CheetahRun:
    """Run a planar cheetah forward; ``playground/CheetahRun``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/CheetahRun"
    backend: Backend[Data] = _warp(naconmax=100_000, njmax=100)
    ctrl_dt: float = 0.01
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("cheetah.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _cheetah_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _cheetah_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _cheetah_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class FingerSpin:
    """Spin a hinged body with a two-link finger; ``playground/FingerSpin``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FingerSpin"
    target_radius: ClassVar[float | None] = None
    backend: Backend[Data] = _warp(naconmax=25_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _finger_model(self)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _finger_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _finger_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _finger_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class FingerTurnEasy:
    """Turn a hinged body's tip into a large target; ``playground/FingerTurnEasy``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FingerTurnEasy"
    target_radius: ClassVar[float | None] = 0.07
    backend: Backend[Data] = _warp(naconmax=25_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _finger_model(self)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _finger_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _finger_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _finger_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class FingerTurnHard:
    """Turn a hinged body's tip into a small target; ``playground/FingerTurnHard``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FingerTurnHard"
    target_radius: ClassVar[float | None] = 0.03
    backend: Backend[Data] = _warp(naconmax=25_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _finger_model(self)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _finger_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _finger_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _finger_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class FishSwim:
    """Swim a fish's mouth to a target; ``playground/FishSwim``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/FishSwim"
    backend: Backend[Data] = _warp(naconmax=0, njmax=25)
    ctrl_dt: float = 0.04
    sim_dt: float = 0.002
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("fish.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _fish_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _fish_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _fish_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HopperHop:
    """Hop a planar one-legged body forward; ``playground/HopperHop``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HopperHop"
    hopping: ClassVar[bool] = True
    backend: Backend[Data] = _warp(naconmax=50_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("hopper.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _hopper_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _hopper_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _hopper_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HopperStand:
    """Stand a planar one-legged body up; ``playground/HopperStand``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HopperStand"
    hopping: ClassVar[bool] = False
    backend: Backend[Data] = _warp(naconmax=50_000, njmax=50)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("hopper.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _hopper_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _hopper_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _hopper_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HumanoidRun:
    """Run a humanoid at 10 m/s; ``playground/HumanoidRun``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HumanoidRun"
    move_speed: ClassVar[float] = 10.0
    backend: Backend[Data] = _warp(naconmax=200_000, njmax=250)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("humanoid.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _humanoid_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _humanoid_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _humanoid_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HumanoidStand:
    """Stand a humanoid still; ``playground/HumanoidStand``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HumanoidStand"
    move_speed: ClassVar[float] = 0.0
    backend: Backend[Data] = _warp(naconmax=200_000, njmax=250)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("humanoid.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _humanoid_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _humanoid_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _humanoid_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class HumanoidWalk:
    """Walk a humanoid at 1 m/s; ``playground/HumanoidWalk``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/HumanoidWalk"
    move_speed: ClassVar[float] = 1.0
    backend: Backend[Data] = _warp(naconmax=200_000, njmax=250)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("humanoid.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _humanoid_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _humanoid_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _humanoid_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class PendulumSwingup:
    """Swing a pendulum up and hold it; ``playground/PendulumSwingup``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/PendulumSwingup"
    backend: Backend[Data] = _warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.01
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("pendulum.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _pendulum_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _pendulum_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _pendulum_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class PointMass:
    """Move a point mass to the target; ``playground/PointMass``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/PointMass"
    backend: Backend[Data] = _warp(naconmax=0, njmax=5)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.02
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("point_mass.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _point_mass_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _point_mass_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _point_mass_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class ReacherEasy:
    """Reach a large target with a two-link arm; ``playground/ReacherEasy``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/ReacherEasy"
    target_size: ClassVar[float] = 0.05
    backend: Backend[Data] = _warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _reacher_model(self)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _reacher_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _reacher_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _reacher_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class ReacherHard:
    """Reach a small target with a two-link arm; ``playground/ReacherHard``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/ReacherHard"
    target_size: ClassVar[float] = 0.015
    backend: Backend[Data] = _warp(naconmax=0, njmax=0)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _reacher_model(self)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _reacher_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _reacher_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _reacher_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class SwimmerSwimmer6:
    """Swim a six-link swimmer's nose to a target; ``playground/SwimmerSwimmer6``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/SwimmerSwimmer6"
    n_links: ClassVar[int] = 6
    backend: Backend[Data] = _warp(naconmax=0, njmax=40)
    ctrl_dt: float = 0.03
    sim_dt: float = 0.003
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_swimmer_text(self.n_links), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _swimmer_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _swimmer_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _swimmer_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class WalkerRun:
    """Run a planar walker at 8 m/s; ``playground/WalkerRun``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/WalkerRun"
    move_speed: ClassVar[float] = 8
    backend: Backend[Data] = _warp(naconmax=50_000, njmax=100)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.0025
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("walker.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _walker_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _walker_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _walker_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class WalkerStand:
    """Stand a planar walker up; ``playground/WalkerStand``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/WalkerStand"
    move_speed: ClassVar[float] = 0.0
    backend: Backend[Data] = _warp(naconmax=50_000, njmax=100)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.0025
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("walker.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _walker_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _walker_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _walker_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


@dataclasses.dataclass(frozen=True)
class WalkerWalk:
    """Walk a planar walker at 1 m/s; ``playground/WalkerWalk``.

    Attributes:
        backend: Physics backend constructor.
        ctrl_dt: Control timestep.
        sim_dt: Physics timestep.
        episode_length: Steps per episode.
    """

    name: ClassVar[str] = "playground/WalkerWalk"
    move_speed: ClassVar[float] = 1
    backend: Backend[Data] = _warp(naconmax=50_000, njmax=100)
    ctrl_dt: float = 0.025
    sim_dt: float = 0.0025
    episode_length: int = _EPISODE_LENGTH

    @functools.cached_property
    def mj_model(self) -> structs.MjModel:
        """Playground's model at ``sim_dt``."""
        return _compile(_text("walker.xml"), self.sim_dt)

    @property
    def frame_skip(self) -> int:
        """Physics steps per control step."""
        return _frame_skip(self)

    def build(self) -> PlaygroundEnv:
        """Compose the task with its backend."""
        return _build(self)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Draw an initial state as Playground does."""
        return _walker_reset(self, key, phys)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the action as control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Playground's observation."""
        return _walker_obs(self, data)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Playground's reward after the step."""
        return _walker_reward(self, act, next_data)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Terminate on a NaN in the state."""
        return _unstable(next_data)


RECIPES = (
    AcrobotSwingup(),
    AcrobotSwingupSparse(),
    BallInCup(),
    CartpoleBalance(),
    CartpoleBalanceSparse(),
    CartpoleSwingup(),
    CartpoleSwingupSparse(),
    CheetahRun(),
    FingerSpin(),
    FingerTurnEasy(),
    FingerTurnHard(),
    FishSwim(),
    HopperHop(),
    HopperStand(),
    HumanoidRun(),
    HumanoidStand(),
    HumanoidWalk(),
    PendulumSwingup(),
    PointMass(),
    ReacherEasy(),
    ReacherHard(),
    SwimmerSwimmer6(),
    WalkerRun(),
    WalkerStand(),
    WalkerWalk(),
)
