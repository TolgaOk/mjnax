"""Visual components that add static scenery to a model: lights.

They add lights and keep bodies, joints, mocap bodies, cameras, and the model's centre
and extent, so that every state of the original poses the model, for rendering and
viewing.
"""

from __future__ import annotations

import dataclasses
from typing import Protocol

import numpy as np
from mujoco import _enums as enums
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env.physics import compile_model, spec_of


class Component(Protocol):
    """A visual part of a scene, which holds its settings and adds them to a model."""

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        """A copy of a model compiled by mjnax with the component; ``mj_model`` is not
        modified."""
        ...


@dataclasses.dataclass(frozen=True, eq=False)
class KeyLight:
    """The light of a theme, which every light of a themed model takes.

    Attributes:
        type: Light type, such as directional.
        mode: How the light follows the model, such as tracking its centre of mass.
        castshadow: Whether the light casts shadows.
        direction: Unit direction in which the light shines.
        diffuse: Diffuse colour.
        ambient: Ambient colour.
        specular: Specular colour.
    """

    type: enums.mjtLightType
    mode: enums.mjtCamLight
    castshadow: bool
    direction: np.ndarray
    diffuse: np.ndarray
    ambient: np.ndarray
    specular: np.ndarray

    @classmethod
    def from_spec(cls, light: specs.MjsLight) -> KeyLight:
        """The key light that a theme's light specifies."""
        return cls(
            type=light.type,
            mode=light.mode,
            castshadow=bool(light.castshadow),
            direction=light.dir / np.linalg.norm(light.dir),
            diffuse=light.diffuse.copy(),
            ambient=light.ambient.copy(),
            specular=light.specular.copy(),
        )

    def position(self, center: np.ndarray, extent: float) -> np.ndarray:
        """Position one ``extent`` from ``center`` against the direction, so that the
        shadow volume covers a model with that centre and extent."""
        return center - self.direction * extent

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        """A copy of a model compiled by mjnax with the light added to the world, placed
        by ``position``, if the model has no lights; ``mj_model`` is not modified."""
        spec = spec_of(mj_model)
        if spec.lights:
            return compile_model(spec)
        center, extent = _pin_statistics(spec, mj_model)
        added = spec.worldbody.add_light()
        added.type, added.castshadow = self.type, self.castshadow
        added.pos = self.position(center, extent)
        added.dir = self.direction
        added.diffuse, added.ambient, added.specular = self.diffuse, self.ambient, self.specular
        return compile_model(spec)


def _pin_statistics(spec: specs.MjSpec, mj_model: structs.MjModel) -> tuple[np.ndarray, float]:
    """Fix the centre and extent of the specification of a model to those of the model
    before scenery is added, so that default cameras and light placement do not change;
    return them."""
    if not np.isfinite(spec.stat.extent):
        spec.stat.center, spec.stat.extent = mj_model.stat.center.copy(), mj_model.stat.extent
    return np.asarray(spec.stat.center, dtype=float), float(spec.stat.extent)
