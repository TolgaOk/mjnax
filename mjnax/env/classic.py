"""Pendulum and cart-pole tasks defined by mjnax.

Both tasks reward the vertical alignment of the pole, the ``zz`` entry of its body
orientation, which is ``1`` upright and ``-1`` hanging. The discretized variants
take one-hot actions over evenly spaced controls and emit one-hot observations of
a uniform grid over the wrapped angles, scaled velocities, and cart position.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from mujoco import _structs as structs

from mjnax.env import physics
from mjnax.env.env import Backend, Box, Env, Physics, Spec

_ASSETS = Path(__file__).parents[1] / "assets"

type Data = physics.Data[Any]
type ClassicEnv = Env[Data, jax.Array, jax.Array]


def _upright(data: Data, body: int) -> jax.Array:
    """Vertical alignment of a body's ``z`` axis, in ``[-1, 1]``."""
    return data.xmat[body, 2, 2]


def _wrap(angle: jax.Array) -> jax.Array:
    """Map an angle to ``[-1, 1)`` in units of ``pi``."""
    return (jnp.mod(angle + jnp.pi, 2 * jnp.pi) - jnp.pi) / jnp.pi


def _grid_index(values: jax.Array, bins: tuple[int, ...]) -> jax.Array:
    """Mixed-radix index of ``values: (D,)`` in ``[-1, 1]`` on a uniform grid of ``bins``."""
    sizes = jnp.asarray(bins)
    cells = jnp.clip(jnp.floor((values + 1) / 2 * sizes), 0, sizes - 1).astype(jnp.int32)
    strides = jnp.cumprod(jnp.concatenate([jnp.ones(1, jnp.int32), sizes[:-1]]))
    return jnp.sum(cells * strides)


def _reset(key: jax.Array, phys: Physics[Data], scale: float) -> Data:
    """Perturb the reference pose and zero velocity uniformly by ``scale``."""
    key_pos, key_vel = jrd.split(key)
    nq, nv = phys.mj_model.nq, phys.mj_model.nv
    qpos = jnp.asarray(phys.mj_model.qpos0) + jrd.uniform(
        key_pos, (nq,), minval=-scale, maxval=scale
    )
    qvel = jrd.uniform(key_vel, (nv,), minval=-scale, maxval=scale)
    return phys.init(qpos, qvel)


def _one_hot_ctrl(act: jax.Array, num_actions: int) -> jax.Array:
    """Control ``(1,)`` weighted by a one-hot action over evenly spaced values."""
    return (jnp.linspace(-1.0, 1.0, num_actions) @ act)[None]


@dataclasses.dataclass(frozen=True)
class Pendulum:
    """Swing up and balance a torque-limited pendulum.

    Observation ``(3,)``: sine and cosine of the hinge angle and its velocity divided
    by ``pi``. Reward: vertical alignment of the pole after the step.

    Attributes:
        pole: Body index of the pole.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
    """

    pole: int
    frame_skip: int
    reset_noise_scale: float

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Start near the reference pose."""
        return _reset(key, phys, self.reset_noise_scale)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply ``act: (1,)`` as the motor control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Sine and cosine of the angle and the scaled angular velocity."""
        angle = data.qpos[0]
        return jnp.stack([jnp.sin(angle), jnp.cos(angle), data.qvel[0] / jnp.pi])

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Vertical alignment of the pole after the step."""
        return _upright(next_data, self.pole)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class DiscretePendulum:
    """Pendulum with one-hot actions and one-hot grid observations.

    Observation ``(pos_bins * vel_bins,)``: one-hot cell of the wrapped angle and the
    clipped angular velocity divided by ``pi``. Action ``(num_actions,)``: one-hot
    weights over ``num_actions`` controls evenly spaced in ``[-1, 1]``.

    Attributes:
        pole: Body index of the pole.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
        pos_bins: Number of angle cells.
        vel_bins: Number of angular velocity cells.
        num_actions: Number of evenly spaced controls.
    """

    pole: int
    frame_skip: int
    reset_noise_scale: float
    pos_bins: int
    vel_bins: int
    num_actions: int

    @property
    def num_states(self) -> int:
        """Number of grid cells."""
        return self.pos_bins * self.vel_bins

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Start near the reference pose."""
        return _reset(key, phys, self.reset_noise_scale)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the one-hot weighted control."""
        return _one_hot_ctrl(act, self.num_actions)

    def obs(self, data: Data, /) -> jax.Array:
        """One-hot grid cell of the angle and angular velocity."""
        values = jnp.stack([_wrap(data.qpos[0]), jnp.clip(data.qvel[0] / jnp.pi, -1, 1)])
        index = _grid_index(values, (self.pos_bins, self.vel_bins))
        return jax.nn.one_hot(index, self.num_states)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Vertical alignment of the pole after the step."""
        return _upright(next_data, self.pole)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class CartPole:
    """Balance a pole on a cart driven along a rail.

    Observation ``(5,)``: sine and cosine of the pole angle, cart position, pole
    angular velocity divided by ``pi``, and cart velocity. Reward: vertical alignment
    of the pole after the step.

    Attributes:
        pole: Body index of the pole.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
    """

    pole: int
    frame_skip: int
    reset_noise_scale: float

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Start near the reference pose."""
        return _reset(key, phys, self.reset_noise_scale)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply ``act: (1,)`` as the cart motor control."""
        return act

    def obs(self, data: Data, /) -> jax.Array:
        """Pole angle features, cart position, and velocities."""
        angle = data.qpos[1]
        return jnp.stack(
            [jnp.sin(angle), jnp.cos(angle), data.qpos[0], data.qvel[1] / jnp.pi, data.qvel[0]]
        )

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Vertical alignment of the pole after the step."""
        return _upright(next_data, self.pole)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


@dataclasses.dataclass(frozen=True)
class DiscreteCartPole:
    """Cart-pole with one-hot actions and one-hot grid observations.

    Observation ``(prod(bins),)``: one-hot cell of the wrapped pole angle, the pole
    angular velocity divided by ``pi``, the cart position, and the cart velocity
    divided by ``3``, each clipped to ``[-1, 1]``. Action ``(num_actions,)``: one-hot
    weights over ``num_actions`` controls evenly spaced in ``[-1, 1]``.

    Attributes:
        pole: Body index of the pole.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
        bins: Cells per observed quantity, in the order above.
        num_actions: Number of evenly spaced controls.
    """

    pole: int
    frame_skip: int
    reset_noise_scale: float
    bins: tuple[int, int, int, int]
    num_actions: int

    @property
    def num_states(self) -> int:
        """Number of grid cells."""
        return math.prod(self.bins)

    def reset(self, key: jax.Array, phys: Physics[Data], /) -> Data:
        """Start near the reference pose."""
        return _reset(key, phys, self.reset_noise_scale)

    def ctrl(self, act: jax.Array, /) -> jax.Array:
        """Apply the one-hot weighted control."""
        return _one_hot_ctrl(act, self.num_actions)

    def obs(self, data: Data, /) -> jax.Array:
        """One-hot grid cell of the pole and cart state."""
        values = jnp.stack(
            [
                _wrap(data.qpos[1]),
                jnp.clip(data.qvel[1] / jnp.pi, -1, 1),
                jnp.clip(data.qpos[0], -1, 1),
                jnp.clip(data.qvel[0] / 3, -1, 1),
            ]
        )
        return jax.nn.one_hot(_grid_index(values, self.bins), self.num_states)

    def reward(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Vertical alignment of the pole after the step."""
        return _upright(next_data, self.pole)

    def term(self, data: Data, act: jax.Array, next_data: Data, /) -> jax.Array:
        """Never terminate."""
        return jnp.bool_(False)


def _spec(name: str, mj_model: structs.MjModel, frame_skip: int, obs: Box, act: Box) -> Spec:
    """Spec of an infinite-horizon classic task."""
    dt = float(mj_model.opt.timestep) * frame_skip
    return Spec(name=name, obs=obs, act=act, dt=dt, max_eps_len=None)


def _ctrl_box(mj_model: structs.MjModel) -> Box:
    """Action space of the motor control range."""
    ctrlrange = mj_model.actuator_ctrlrange
    return Box(shape=(mj_model.nu,), low=ctrlrange[:, 0].copy(), high=ctrlrange[:, 1].copy())


def _one_hot_box(size: int) -> Box:
    """Space of one-hot vectors of ``size``."""
    return Box(shape=(size,), low=0.0, high=1.0)


@dataclasses.dataclass(frozen=True)
class PendulumRecipe:
    """Configuration of ``classic/Pendulum-v0``.

    Attributes:
        backend: Physics backend constructor.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
    """

    name: ClassVar[str] = "classic/Pendulum-v0"
    backend: Backend[Data] = physics.MjxJax
    frame_skip: int = 4
    reset_noise_scale: float = 0.0

    def build(self) -> ClassicEnv:
        """Build the environment."""
        mj_model = physics.load(_ASSETS / "pendulum.xml")
        task = Pendulum(
            pole=mj_model.body("pole").id,
            frame_skip=self.frame_skip,
            reset_noise_scale=self.reset_noise_scale,
        )
        obs = Box(
            shape=(3,), low=np.array([-1.0, -1.0, -np.inf]), high=np.array([1.0, 1.0, np.inf])
        )
        spec = _spec(self.name, mj_model, self.frame_skip, obs, _ctrl_box(mj_model))
        return Env(spec=spec, physics=self.backend(mj_model), task=task)


@dataclasses.dataclass(frozen=True)
class DiscretePendulumRecipe:
    """Configuration of ``classic/DiscretePendulum-v0``.

    Attributes:
        backend: Physics backend constructor.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
        pos_bins: Number of angle cells.
        vel_bins: Number of angular velocity cells.
        num_actions: Number of evenly spaced controls.
    """

    name: ClassVar[str] = "classic/DiscretePendulum-v0"
    backend: Backend[Data] = physics.MjxJax
    frame_skip: int = 4
    reset_noise_scale: float = 0.0
    pos_bins: int = 31
    vel_bins: int = 11
    num_actions: int = 3

    def build(self) -> ClassicEnv:
        """Build the environment."""
        mj_model = physics.load(_ASSETS / "pendulum.xml")
        task = DiscretePendulum(
            pole=mj_model.body("pole").id,
            frame_skip=self.frame_skip,
            reset_noise_scale=self.reset_noise_scale,
            pos_bins=self.pos_bins,
            vel_bins=self.vel_bins,
            num_actions=self.num_actions,
        )
        obs, act = _one_hot_box(task.num_states), _one_hot_box(task.num_actions)
        spec = _spec(self.name, mj_model, self.frame_skip, obs, act)
        return Env(spec=spec, physics=self.backend(mj_model), task=task)


@dataclasses.dataclass(frozen=True)
class CartPoleRecipe:
    """Configuration of ``classic/CartPole-v0``.

    Attributes:
        backend: Physics backend constructor.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
    """

    name: ClassVar[str] = "classic/CartPole-v0"
    backend: Backend[Data] = physics.MjxJax
    frame_skip: int = 4
    reset_noise_scale: float = 0.0

    def build(self) -> ClassicEnv:
        """Build the environment."""
        mj_model = physics.load(_ASSETS / "cartpole.xml")
        task = CartPole(
            pole=mj_model.body("pole").id,
            frame_skip=self.frame_skip,
            reset_noise_scale=self.reset_noise_scale,
        )
        bound = np.array([1.0, 1.0, 1.0, np.inf, np.inf])
        obs = Box(shape=(5,), low=-bound, high=bound)
        spec = _spec(self.name, mj_model, self.frame_skip, obs, _ctrl_box(mj_model))
        return Env(spec=spec, physics=self.backend(mj_model), task=task)


@dataclasses.dataclass(frozen=True)
class DiscreteCartPoleRecipe:
    """Configuration of ``classic/DiscreteCartPole-v0``.

    Attributes:
        backend: Physics backend constructor.
        frame_skip: Physics steps per control step.
        reset_noise_scale: Half-width of the uniform reset perturbation.
        bins: Cells per observed quantity.
        num_actions: Number of evenly spaced controls.
    """

    name: ClassVar[str] = "classic/DiscreteCartPole-v0"
    backend: Backend[Data] = physics.MjxJax
    frame_skip: int = 4
    reset_noise_scale: float = 0.0
    bins: tuple[int, int, int, int] = (7, 11, 11, 11)
    num_actions: int = 3

    def build(self) -> ClassicEnv:
        """Build the environment."""
        mj_model = physics.load(_ASSETS / "cartpole.xml")
        task = DiscreteCartPole(
            pole=mj_model.body("pole").id,
            frame_skip=self.frame_skip,
            reset_noise_scale=self.reset_noise_scale,
            bins=self.bins,
            num_actions=self.num_actions,
        )
        obs, act = _one_hot_box(task.num_states), _one_hot_box(task.num_actions)
        spec = _spec(self.name, mj_model, self.frame_skip, obs, act)
        return Env(spec=spec, physics=self.backend(mj_model), task=task)


RECIPES = (PendulumRecipe(), DiscretePendulumRecipe(), CartPoleRecipe(), DiscreteCartPoleRecipe())
