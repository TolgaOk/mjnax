"""MuJoCo dynamics advanced on device by MJX."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import chex
import jax
from mujoco import _structs as structs
from mujoco import mjx


@dataclasses.dataclass(frozen=True, eq=False)
class Physics:
    """Advance MJX physics under piecewise-constant control.

    Attributes:
        mj_model: Host MuJoCo model, used for rendering and reference comparisons.
        model: Device MJX model placed with the selected backend.
        frame_skip: Physics substeps per control step.
        impl: MJX backend, ``"jax"`` or ``"warp"``.
        naconmax: Maximum number of contacts per world on the Warp backend.
        njmax: Maximum number of constraints per world on the Warp backend.

    Public methods:
        init: Create forward-computed data at a generalized position and velocity.
        step: Advance one control step.
        forward: Recompute derived quantities of data without advancing time.
    """

    mj_model: structs.MjModel
    model: mjx.Model
    frame_skip: int = 1
    impl: str = "jax"
    naconmax: int | None = None
    njmax: int | None = None

    def __post_init__(self) -> None:
        """Validate the control discretization."""
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be positive")

    @property
    def dt(self) -> float:
        """Control timestep in seconds."""
        return float(self.mj_model.opt.timestep) * self.frame_skip

    def init(self, qpos: chex.Array, qvel: chex.Array) -> mjx.Data:
        """Create data at ``qpos: (nq,)`` and ``qvel: (nv,)`` with derived quantities computed."""
        chex.assert_shape(qpos, (self.mj_model.nq,))
        chex.assert_shape(qvel, (self.mj_model.nv,))
        data = mjx.make_data(self.model, impl=self.impl, naconmax=self.naconmax, njmax=self.njmax)
        return self.forward(data.replace(qpos=qpos, qvel=qvel))

    def step(self, data: mjx.Data, ctrl: chex.Array) -> mjx.Data:
        """Hold ``ctrl: (nu,)`` for ``frame_skip`` substeps."""
        chex.assert_shape(ctrl, (self.mj_model.nu,))
        data = data.replace(ctrl=ctrl)
        return jax.lax.fori_loop(0, self.frame_skip, lambda _, d: mjx.step(self.model, d), data)

    def forward(self, data: mjx.Data) -> mjx.Data:
        """Recompute positions, velocities, and forces derived from ``qpos`` and ``qvel``."""
        return mjx.forward(self.model, data)


def load(
    path: str | Path,
    frame_skip: int = 1,
    impl: str = "jax",
    naconmax: int | None = None,
    njmax: int | None = None,
) -> Physics:
    """Load an MJCF file and place its model on device.

    Args:
        path: MJCF file path.
        frame_skip: Physics substeps per control step.
        impl: MJX backend, ``"jax"`` or ``"warp"``.
        naconmax: Maximum number of contacts per world on the Warp backend.
        njmax: Maximum number of constraints per world on the Warp backend.

    Returns:
        Physics for the loaded model.
    """
    mj_model = structs.MjModel.from_xml_path(str(path))
    return Physics(
        mj_model=mj_model,
        model=mjx.put_model(mj_model, impl=impl),
        frame_skip=frame_skip,
        impl=impl,
        naconmax=naconmax,
        njmax=njmax,
    )
