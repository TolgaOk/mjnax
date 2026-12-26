"""dm_control rollouts and resets, recorded in the process that calls them.

Importing dm_control sets MuJoCo's warning handler, which keeps mjnax's ffi library from
running in that process, so the tests call these functions in a spawned process.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _suite() -> Any:
    """dm_control's suite, rendering nothing: Quadruped escape re-uploads its terrain to
    rendering contexts, which the references neither need nor have."""
    from dm_control import suite
    from dm_control.mujoco import engine

    setattr(engine.Physics, "contexts", property(lambda self: None))  # noqa: B010
    return suite


def rollout(
    domain: str,
    task: str,
    seed: int,
    steps: int,
    hold: int = 1,
    time_limit: float | None = None,
    mocap: tuple[str, ...] = (),
    model_fields: tuple[str, ...] = (),
) -> dict[str, np.ndarray]:
    """A rollout of uniformly random actions from a reset, with the full state of every step.

    Args:
        domain: dm_control domain.
        task: Task of the domain.
        seed: Seed of the task and of the actions.
        steps: Control steps.
        hold: Control steps that each drawn action is held for.
        time_limit: Episode duration in seconds, or ``None`` for the task's own.
        mocap: Names of the world bodies, geoms, or sites that the port carries in mocap
            bodies, in the order of its mocap bodies.
        model_fields: Model fields that the task writes each episode.

    Returns:
        The start's ``qpos``, ``qvel``, activations ``act0``, solver ``warmstart``, and the
        poses of ``mocap``
        in ``mocap_pos`` and ``mocap_quat``, and the values of ``model_fields`` after the
        reset under their names; the first observation
        ``obs0``; the actions ``act``, observations ``obs``, rewards ``rew``, discounts
        ``discount``, and states after each step (``qpos_t``, ``qvel_t``, ``act_t``,
        ``time_t``, ``warmstart_t``); the action bounds ``low`` and ``high``; the control
        timestep ``dt``; and the step limit ``limit``.
    """
    suite = _suite()

    task_kwargs: dict[str, object] = {"random": seed}
    if time_limit is not None:
        task_kwargs["time_limit"] = time_limit
    env = suite.load(
        domain, task, task_kwargs=task_kwargs, environment_kwargs={"flat_observation": True}
    )
    first = env.reset()
    data = env.physics.data
    spec = env.action_spec()
    draws = -(-steps // hold)
    # Within [-1, 1] where the actions are unbounded, as LQR's are; every other task's are.
    low, high = np.maximum(spec.minimum, -1), np.minimum(spec.maximum, 1)
    acts = np.random.default_rng(seed).uniform(low, high, (draws, *spec.shape))
    acts = np.repeat(acts, hold, axis=0)[:steps]
    out: dict[str, np.ndarray] = {
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "act0": data.act.copy(),
        "warmstart": data.qacc_warmstart.copy(),
        **_poses(env.physics, mocap),
        **{name: getattr(env.physics.model, name).copy() for name in model_fields},
        "obs0": first.observation["observations"].copy(),
        "act": acts,
        "low": np.asarray(spec.minimum, float),
        "high": np.asarray(spec.maximum, float),
        "dt": np.asarray(env.control_timestep()),
        "limit": np.asarray(env._step_limit),
    }
    names = ("obs", "rew", "discount", "qpos_t", "qvel_t", "act_t", "time_t", "warmstart_t")
    records: dict[str, list] = {name: [] for name in names}
    for act in acts:
        step = env.step(act)
        records["obs"].append(step.observation["observations"].copy())
        records["rew"].append(step.reward)
        records["discount"].append(step.discount)
        records["qpos_t"].append(data.qpos.copy())
        records["qvel_t"].append(data.qvel.copy())
        records["act_t"].append(data.act.copy())
        records["time_t"].append(data.time)
        records["warmstart_t"].append(data.qacc_warmstart.copy())
    return out | {name: np.asarray(values) for name, values in records.items()}


def _poses(physics: object, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """World poses of the world bodies, geoms, or sites ``names`` that tasks move each
    episode: ``mocap_pos (len(names), 3)`` and ``mocap_quat (len(names), 4)``. A geom or
    site keeps its orientation within the body the port moves it into, whose own is the
    identity."""
    from mujoco import _enums as enums
    from mujoco import _functions as functions

    model = physics.model  # ty: ignore[unresolved-attribute]
    pos, quat = np.zeros((len(names), 3)), np.tile([1.0, 0.0, 0.0, 0.0], (len(names), 1))
    for k, name in enumerate(names):
        body = functions.mj_name2id(model.ptr, enums.mjtObj.mjOBJ_BODY, name)
        if body >= 0 and model.body_parentid[body] == 0:
            pos[k], quat[k] = model.body_pos[body], model.body_quat[body]
            continue
        kinds = (
            (enums.mjtObj.mjOBJ_GEOM, model.geom_pos, model.geom_bodyid),
            (enums.mjtObj.mjOBJ_SITE, model.site_pos, model.site_bodyid),
        )
        found = [
            positions[index]
            for kind, positions, bodies in kinds
            if (index := functions.mj_name2id(model.ptr, kind, name)) >= 0 and bodies[index] == 0
        ]
        assert found, f"the world has no body, geom, or site named {name!r}"
        pos[k] = found[0]
    return {"mocap_pos": pos, "mocap_quat": quat}


def resets(domain: str, task: str, count: int) -> np.ndarray:
    """Positions, velocities, and activations after resets with seeds ``0`` to ``count - 1``,
    ``(count, nq + nv + na)``.

    One environment is loaded and its task reseeded before each reset, which restarts the
    simulation as loading it anew does.
    """
    suite = _suite()

    env = suite.load(domain, task)
    states = []
    for seed in range(count):
        env.task._random = np.random.RandomState(seed)
        env.reset()
        data = env.physics.data
        states.append(np.concatenate([data.qpos, data.qvel, data.act]))
    return np.asarray(states)


def model(domain: str, task: str) -> bytes:
    """dm_control's model as ``mj_saveModel`` writes it, without the energy flag that the
    ports clear, made with seed 0 where its making draws."""
    suite = _suite()
    from mujoco import _enums as enums

    mj_model = suite.load(domain, task, task_kwargs={"random": 0}).physics.model.ptr
    mj_model.opt.enableflags &= ~int(enums.mjtEnableBit.mjENBL_ENERGY)
    return saved(mj_model)


def saved(mj_model: object) -> bytes:
    """``mj_model`` as ``mj_saveModel`` writes it."""
    from mujoco import _functions as functions

    buffer = np.zeros(functions.mj_sizeModel(mj_model), np.uint8)
    functions.mj_saveModel(mj_model, None, buffer)
    return buffer.tobytes()
