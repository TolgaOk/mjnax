"""Themes: one material per role, the sky, the ground, and a key light."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _specs as specs
from mujoco import _structs as structs

from mjnax.env.physics import compile_model, spec_of
from mjnax.viz.roles import RoleRules, roles
from mjnax.viz.scenery import KeyLight


@dataclasses.dataclass(frozen=True, eq=False)
class Theme:
    """A theme: its file of assets, ``visual`` settings, and at most one light, and how
    it is applied.

    Attributes:
        path: MJCF file of the theme.
        light: Its key light, if it has one.
        prefix: Prefix of the theme's assets in a themed model.
        rules: How geoms get their roles.
    """

    path: Path
    light: KeyLight | None
    prefix: str = "theme/"
    rules: RoleRules = RoleRules()

    @staticmethod
    def bundled() -> Path:
        """The theme file that ships with mjnax, ``mjnax/assets/theme.xml``."""
        return Path(__file__).parents[1] / "assets" / "theme.xml"

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        prefix: str = "theme/",
        rules: RoleRules | None = None,
    ) -> Theme:
        """The theme of a file.

        Args:
            path: MJCF file of the theme; the bundled one if ``None``.
            prefix: Prefix of the theme's assets in a themed model.
            rules: How geoms get their roles; the defaults if ``None``.

        Raises:
            ValueError: If the theme has more than one light.
        """
        path = cls.bundled() if path is None else Path(path)
        lights = specs.MjSpec.from_file(str(path)).lights
        if len(lights) > 1:
            raise ValueError(f"{path} has {len(lights)} lights; a theme has at most one")
        light = KeyLight.from_spec(lights[0]) if lights else None
        return cls(path, light, prefix, RoleRules() if rules is None else rules)

    def spec(self) -> specs.MjSpec:
        """A fresh specification of the theme without its light."""
        spec = specs.MjSpec.from_file(str(self.path))
        for light in list(spec.lights):
            spec.delete(light)
        return spec

    def material(self, role: str) -> str:
        """Name of a role's material in a themed model."""
        return f"{self.prefix}{role}"

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        """A restyled copy of a model compiled by mjnax; ``mj_model`` is not modified.

        Replaces the skybox, attaches the theme's assets under ``prefix``, points every
        geom to the material of its role, restyles the lights after the key light, and
        copies the headlight, haze, constraint colour, and shadow size. Bodies, geoms,
        sites, lights, and cameras are neither added nor removed.
        """
        spec = spec_of(mj_model)
        assets = self.spec()
        for texture in list(spec.textures):
            if texture.type == enums.mjtTexture.mjTEXTURE_SKYBOX:
                spec.delete(texture)
        spec.attach(assets, prefix=self.prefix, frame=spec.worldbody.add_frame())
        _assign_materials(spec, mj_model, self)
        if self.light is not None:
            _restyle_lights(spec, mj_model, self.light)
        _copy_visual(spec, assets)
        return compile_model(spec)


def _assign_materials(spec: specs.MjSpec, mj_model: structs.MjModel, look: Theme) -> None:
    """Point every geom to the material of its role and every target site to the
    target material."""
    for geom, role in zip(spec.geoms, roles(mj_model, look.rules), strict=True):
        geom.material = look.material(role)
        geom.rgba = (0.5, 0.5, 0.5, 1.0)
    for site in spec.sites:
        if site.material in look.rules.target_materials:
            site.material = look.material("target")


def _restyle_lights(spec: specs.MjSpec, mj_model: structs.MjModel, light: KeyLight) -> None:
    """Give every light the key light's type, mode, and shadow and an equal share of its
    colours, placed by ``KeyLight.position`` at the reference pose in its body's frame."""
    pose = structs.MjData(mj_model)
    functions.mj_forward(mj_model, pose)
    share = 1 / max(len(spec.lights), 1)
    position = light.position(mj_model.stat.center, mj_model.stat.extent)
    for each in spec.lights:
        body = mj_model.light_bodyid[each.id]
        frame = pose.xmat[body].reshape(3, 3)
        each.pos = frame.T @ (position - pose.xpos[body])
        each.dir = frame.T @ light.direction
        each.type, each.mode = light.type, light.mode
        each.castshadow = light.castshadow
        each.diffuse = light.diffuse * share
        each.ambient = light.ambient * share
        each.specular = light.specular * share


def _copy_visual(spec: specs.MjSpec, look: specs.MjSpec) -> None:
    """Copy the theme's headlight, haze, constraint colour, and shadow size."""
    headlight, source = spec.visual.headlight, look.visual.headlight
    headlight.ambient, headlight.diffuse = source.ambient, source.diffuse
    headlight.specular, headlight.active = source.specular, source.active
    spec.visual.rgba.haze = look.visual.rgba.haze
    spec.visual.rgba.constraint = look.visual.rgba.constraint
    spec.visual.quality.shadowsize = look.visual.quality.shadowsize


def themed(mj_model: structs.MjModel, theme: Theme | None = None) -> structs.MjModel:
    """A copy of a model compiled by mjnax with a theme's look and its own structure.

    Applies the theme alone, so that the themed model simulates exactly like the
    original; in a model without lights, the headlight also takes the key light's
    diffuse colour, since no ``KeyLight`` is added.

    Args:
        mj_model: Model compiled by mjnax, such as ``mjnax.env.recipe(name).mj_model``;
            not modified.
        theme: The theme, ``Theme.load()`` if ``None``.

    Returns:
        The themed model.

    Raises:
        ValueError: If mjnax did not compile the model.
    """
    look = Theme.load() if theme is None else theme
    restyled = look.apply(mj_model)
    if look.light is None or restyled.nlight:
        return restyled
    spec = spec_of(restyled)
    spec.visual.headlight.diffuse = spec.visual.headlight.diffuse + look.light.diffuse
    return compile_model(spec)
