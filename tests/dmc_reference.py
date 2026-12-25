"""dm_control rollouts and resets, recorded in the process that calls them.

Importing dm_control sets MuJoCo's warning handler, which keeps mjnax's ffi library from
running in that process, so the tests call these functions in a spawned process.
"""

from __future__ import annotations

import numpy as np


def rollout(domain: str, task: str, seed: int, steps: int) -> dict[str, np.ndarray]:
    """A rollout of uniformly random actions from a reset, with the start's full state.

    Returns:
        The start's ``qpos``, ``qvel``, and solver ``warmstart``; the first observation
        ``obs0``; the actions ``act``, observations ``obs``, rewards ``rew``, and discounts
        ``discount`` of each step; the action bounds ``low`` and ``high``; the control
        timestep ``dt``; and the step limit ``limit``.
    """
    from dm_control import suite

    env = suite.load(
        domain,
        task,
        task_kwargs={"random": seed},
        environment_kwargs={"flat_observation": True},
    )
    first = env.reset()
    data = env.physics.data
    spec = env.action_spec()
    acts = np.random.default_rng(seed).uniform(spec.minimum, spec.maximum, (steps, *spec.shape))
    out: dict[str, np.ndarray] = {
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "warmstart": data.qacc_warmstart.copy(),
        "obs0": first.observation["observations"].copy(),
        "act": acts,
        "low": np.asarray(spec.minimum, float),
        "high": np.asarray(spec.maximum, float),
        "dt": np.asarray(env.control_timestep()),
        "limit": np.asarray(env._step_limit),
    }
    obs, rew, discount = [], [], []
    for act in acts:
        step = env.step(act)
        obs.append(step.observation["observations"].copy())
        rew.append(step.reward)
        discount.append(step.discount)
    return out | {"obs": np.asarray(obs), "rew": np.asarray(rew), "discount": np.asarray(discount)}


def resets(domain: str, task: str, count: int) -> np.ndarray:
    """Positions and velocities after resets with seeds ``0`` to ``count - 1``, ``(count, nq + nv)``.

    One environment is loaded and its task reseeded before each reset, which restarts the
    simulation as loading it anew does.
    """
    from dm_control import suite

    env = suite.load(domain, task)
    states = []
    for seed in range(count):
        env.task._random = np.random.RandomState(seed)
        env.reset()
        states.append(np.concatenate([env.physics.data.qpos, env.physics.data.qvel]))
    return np.asarray(states)
