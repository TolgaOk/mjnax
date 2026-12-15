"""Visual components that add static scenery to a model: lights and ground.

They add static geoms and lights that collide with nothing and keep bodies, joints,
mocap bodies, cameras, and the model's centre and extent, so that every state of the
original poses the model, for rendering and viewing.
"""

from __future__ import annotations

import dataclasses
from typing import Protocol

import numpy as np
from mujoco import _enums as enums
from mujoco import _functions as functions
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


@dataclasses.dataclass(frozen=True)
class Horizon:
    """The ground drawn to the horizon: its planes become infinite.

    Attributes:
        material: Material of the ground planes.
    """

    material: str = "theme/ground"

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        """A copy of a model compiled by mjnax whose upward planes of the ground material
        are infinite; ``mj_model`` is not modified."""
        spec = spec_of(mj_model)
        _pin_statistics(spec, mj_model)
        for index in _grounds(mj_model, self.material)[0]:
            spec.geoms[index].size[:2] = 0.0
        return compile_model(spec)


@dataclasses.dataclass(frozen=True)
class Floor:
    """An infinite floor plane under a model without ground.

    Attributes:
        height: Height of the floor, such as the lowest point of a trajectory; the
            lowest point of the reference pose if ``None``.
        material: Material of the floor, and of the ground that makes it unneeded.
    """

    height: float | None = None
    material: str = "theme/ground"

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        """A copy of a model compiled by mjnax with the floor added to the world if the
        model has no ground; ``mj_model`` is not modified."""
        spec = spec_of(mj_model)
        center, extent = _pin_statistics(spec, mj_model)
        if _grounds(mj_model, self.material)[0]:
            return compile_model(spec)
        height = self.height
        if height is None:
            mj_data = structs.MjData(mj_model)
            functions.mj_forward(mj_model, mj_data)
            height = _lowest(mj_model, mj_data)
        size = np.array([0.0, 0.0, 0.1 * extent])
        pos = np.array([*center[:2], height])
        _add_static_geom(spec, enums.mjtGeom.mjGEOM_PLANE, size, pos, self.material)
        return compile_model(spec)


def _pin_statistics(spec: specs.MjSpec, mj_model: structs.MjModel) -> tuple[np.ndarray, float]:
    """Fix the centre and extent of the specification of a model to those of the model
    before scenery is added, so that default cameras and light placement do not change;
    return them."""
    if not np.isfinite(spec.stat.extent):
        spec.stat.center, spec.stat.extent = mj_model.stat.center.copy(), mj_model.stat.extent
    return np.asarray(spec.stat.center, dtype=float), float(spec.stat.extent)


def _grounds(mj_model: structs.MjModel, material: str) -> tuple[list[int], list[float]]:
    """Indices and heights of the upward planes of a material at the reference pose."""
    mj_data = structs.MjData(mj_model)
    functions.mj_forward(mj_model, mj_data)
    indices, heights = [], []
    for geom in range(mj_model.ngeom):
        matid = mj_model.geom_matid[geom]
        if (
            mj_model.geom_type[geom] == enums.mjtGeom.mjGEOM_PLANE
            and matid >= 0
            and mj_model.material(matid).name == material
            and abs(mj_data.geom_xmat[geom, 8]) > 0.99
        ):
            indices.append(geom)
            heights.append(float(mj_data.geom_xpos[geom, 2]))
    return indices, heights


def _lowest(mj_model: structs.MjModel, mj_data: structs.MjData) -> float:
    """Height of the lowest point of the bounding boxes of the geoms other than planes."""
    solid = mj_model.geom_type != enums.mjtGeom.mjGEOM_PLANE
    up = mj_data.geom_xmat.reshape(-1, 3, 3)[solid, 2]
    center, half = mj_model.geom_aabb[solid, :3], mj_model.geom_aabb[solid, 3:]
    bottom = mj_data.geom_xpos[solid, 2] + np.sum(up * center, -1) - np.sum(np.abs(up) * half, -1)
    return float(bottom.min(initial=np.inf))


def _add_static_geom(
    spec: specs.MjSpec,
    kind: enums.mjtGeom,
    size: np.ndarray,
    pos: np.ndarray,
    material: str,
    quat: np.ndarray | None = None,
) -> None:
    """Add a geom to the world that renders with a material, whatever the model's
    default colour, and collides with nothing."""
    geom = spec.worldbody.add_geom()
    geom.type, geom.size, geom.pos = kind, size, pos
    if quat is not None:
        geom.quat = quat
    geom.material, geom.rgba = material, (0.5, 0.5, 0.5, 1.0)
    geom.contype = geom.conaffinity = 0
