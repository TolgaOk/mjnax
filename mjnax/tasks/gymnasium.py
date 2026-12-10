"""Gymnasium MuJoCo v5 tasks on MJX.

The tasks are implemented by ``gymnasium-mjx``, which uses Gymnasium's model files
and translates its task code. One step from the same physics state reproduces
Gymnasium's observation, reward, and termination to ``1e-8`` in float64. Humanoid
and HumanoidStandup use MJX's Newton solver in place of Gymnasium's PGS solver,
which MJX does not implement; their observations after one step differ by up to
``1.2e-4`` relative to the largest observation entry.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import gymnasium_mjx
import jax
import numpy as np
from mujoco import mjx

from mjnax.env import Box, Env, Spec
from mjnax.physics import Physics

_INF = float("inf")


@dataclasses.dataclass(frozen=True, eq=False)
class GymnasiumTask:
    """Adapt a ``gymnasium-mjx`` task to the environment's task protocol.

    ``advance`` steps physics with ``gymnasium-mjx``, which applies C MuJoCo's
    capsule contact rules while tracing; ``Physics.step`` uses MJX's own rules.

    Attributes:
        native: ``gymnasium-mjx`` task providing the reset draw, physics step,
            observation, and outcome.
    """

    native: gymnasium_mjx.GymnasiumTask

    def reset(self, key: jax.Array, physics: Physics, /) -> mjx.Data:
        """Draw the initial state from Gymnasium's reset distribution."""
        return self.native.set_state(*self.native.initial_state(key))

    def advance(
        self, key: jax.Array, act: jax.Array, data: mjx.Data, physics: Physics, /
    ) -> mjx.Data:
        """Hold the action as control for the task's frame skip."""
        return self.native.physics_step(data, act)

    def obs(self, data: mjx.Data, /) -> jax.Array:
        """Gymnasium's observation."""
        return self.native.observe(data)

    def reward(self, data: mjx.Data, act: jax.Array, next_data: mjx.Data, /) -> jax.Array:
        """Gymnasium's reward of the transition."""
        return self.native.outcome(data, next_data, act)[0]

    def term(self, data: mjx.Data, act: jax.Array, next_data: mjx.Data, /) -> jax.Array:
        """Gymnasium's termination of the transition."""
        return self.native.outcome(data, next_data, act)[1]


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """Shared build of a Gymnasium recipe whose fields are the task's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]]
    name: ClassVar[str]
    impl: str = "jax"

    def build(self) -> Env[mjx.Data, jax.Array, jax.Array]:
        """Build the environment."""
        options = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        native = self.native(physics=options.pop("impl"), **options)
        physics = Physics(
            mj_model=native.mj_model,
            model=native.mjx_model,
            frame_skip=native.frame_skip,
            impl=self.impl,
        )
        low, high = native.action_bounds
        obs_shape = jax.eval_shape(native.reset, jax.random.key(0)).obs.shape
        spec = Spec(
            name=self.name,
            obs=Box(shape=obs_shape),
            act=Box(shape=(native.action_size,), low=np.asarray(low), high=np.asarray(high)),
            dt=physics.dt,
            max_eps_len=native.episode_length,
        )
        return Env(spec=spec, physics=physics, task=GymnasiumTask(native=native))


@dataclasses.dataclass(frozen=True)
class AntRecipe(_Recipe):
    """Configuration of ``gymnasium/Ant-v5``; fields follow Gymnasium's ``Ant-v5`` options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.tasks.Ant
    name: ClassVar[str] = "gymnasium/Ant-v5"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 0.5
    contact_cost_weight: float = 5e-4
    healthy_reward: float = 1.0
    main_body: int = 1
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (0.2, 1.0)
    contact_force_range: tuple[float, float] = (-1.0, 1.0)
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True
    include_cfrc_ext_in_observation: bool = True


@dataclasses.dataclass(frozen=True)
class HalfCheetahRecipe(_Recipe):
    """Configuration of ``gymnasium/HalfCheetah-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.HalfCheetah
    name: ClassVar[str] = "gymnasium/HalfCheetah-v5"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 0.1
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True


@dataclasses.dataclass(frozen=True)
class HopperRecipe(_Recipe):
    """Configuration of ``gymnasium/Hopper-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.Hopper
    name: ClassVar[str] = "gymnasium/Hopper-v5"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-3
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_state_range: tuple[float, float] = (-100.0, 100.0)
    healthy_z_range: tuple[float, float] = (0.7, _INF)
    healthy_angle_range: tuple[float, float] = (-0.2, 0.2)
    reset_noise_scale: float = 5e-3
    exclude_current_positions_from_observation: bool = True


@dataclasses.dataclass(frozen=True)
class HumanoidRecipe(_Recipe):
    """Configuration of ``gymnasium/Humanoid-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.tasks.Humanoid
    name: ClassVar[str] = "gymnasium/Humanoid-v5"
    forward_reward_weight: float = 1.25
    ctrl_cost_weight: float = 0.1
    contact_cost_weight: float = 5e-7
    contact_cost_range: tuple[float, float] = (-_INF, 10.0)
    healthy_reward: float = 5.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (1.0, 2.0)
    reset_noise_scale: float = 1e-2
    exclude_current_positions_from_observation: bool = True
    include_cinert_in_observation: bool = True
    include_cvel_in_observation: bool = True
    include_qfrc_actuator_in_observation: bool = True
    include_cfrc_ext_in_observation: bool = True


@dataclasses.dataclass(frozen=True)
class HumanoidStandupRecipe(_Recipe):
    """Configuration of ``gymnasium/HumanoidStandup-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.tasks.HumanoidStandup
    name: ClassVar[str] = "gymnasium/HumanoidStandup-v5"
    uph_cost_weight: float = 1.0
    ctrl_cost_weight: float = 0.1
    impact_cost_weight: float = 5e-7
    impact_cost_range: tuple[float, float] = (-_INF, 10.0)
    reset_noise_scale: float = 1e-2
    exclude_current_positions_from_observation: bool = True
    include_cinert_in_observation: bool = True
    include_cvel_in_observation: bool = True
    include_qfrc_actuator_in_observation: bool = True
    include_cfrc_ext_in_observation: bool = True


@dataclasses.dataclass(frozen=True)
class InvertedDoublePendulumRecipe(_Recipe):
    """Configuration of ``gymnasium/InvertedDoublePendulum-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.InvertedDoublePendulum
    name: ClassVar[str] = "gymnasium/InvertedDoublePendulum-v5"
    healthy_reward: float = 10.0
    reset_noise_scale: float = 0.1


@dataclasses.dataclass(frozen=True)
class InvertedPendulumRecipe(_Recipe):
    """Configuration of ``gymnasium/InvertedPendulum-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.InvertedPendulum
    name: ClassVar[str] = "gymnasium/InvertedPendulum-v5"
    reset_noise_scale: float = 1e-2


@dataclasses.dataclass(frozen=True)
class PusherRecipe(_Recipe):
    """Configuration of ``gymnasium/Pusher-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.Pusher
    name: ClassVar[str] = "gymnasium/Pusher-v5"
    reward_near_weight: float = 0.5
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 0.1


@dataclasses.dataclass(frozen=True)
class ReacherRecipe(_Recipe):
    """Configuration of ``gymnasium/Reacher-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.Reacher
    name: ClassVar[str] = "gymnasium/Reacher-v5"
    reward_dist_weight: float = 1.0
    reward_control_weight: float = 1.0


@dataclasses.dataclass(frozen=True)
class SwimmerRecipe(_Recipe):
    """Configuration of ``gymnasium/Swimmer-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.Swimmer
    name: ClassVar[str] = "gymnasium/Swimmer-v5"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-4
    reset_noise_scale: float = 0.1
    exclude_current_positions_from_observation: bool = True


@dataclasses.dataclass(frozen=True)
class Walker2dRecipe(_Recipe):
    """Configuration of ``gymnasium/Walker2d-v5``; fields follow Gymnasium's options."""

    native: ClassVar[type[gymnasium_mjx.GymnasiumTask]] = gymnasium_mjx.Walker2d
    name: ClassVar[str] = "gymnasium/Walker2d-v5"
    forward_reward_weight: float = 1.0
    ctrl_cost_weight: float = 1e-3
    healthy_reward: float = 1.0
    terminate_when_unhealthy: bool = True
    healthy_z_range: tuple[float, float] = (0.8, 2.0)
    healthy_angle_range: tuple[float, float] = (-1.0, 1.0)
    reset_noise_scale: float = 5e-3
    exclude_current_positions_from_observation: bool = True


RECIPES = (
    AntRecipe(),
    HalfCheetahRecipe(),
    HopperRecipe(),
    HumanoidRecipe(),
    HumanoidStandupRecipe(),
    InvertedDoublePendulumRecipe(),
    InvertedPendulumRecipe(),
    PusherRecipe(),
    ReacherRecipe(),
    SwimmerRecipe(),
    Walker2dRecipe(),
)
