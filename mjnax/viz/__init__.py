"""Visual scenes for human-facing renders of mjnax models, with an optional visual theme.

The theme is for videos and viewers only, never for training from pixels. A scene is
built from visual components, dataclasses that hold their settings and whose ``apply``
returns a new model with them, leaving the given one as it is:

>>> mj_model = env.physics.mj_model  # an ant, which has ground and a light
>>> theme = Theme.load()  # the bundled theme, which has a key light
>>> lanes, view = Lanes.fit(xy, 2.2, 0.0), Orbit("torso", distance=4.0, elevation=-25.0)
>>> for component in (theme, Horizon(), lanes, view):
...     mj_model = component.apply(mj_model)

1. ``Theme`` reads ``mjnax/assets/theme.xml``, one material per role, the sky, the
   ground, and a ``KeyLight``, and restyles a model by the ``roles`` of its geoms and the
   ``skin_roles`` of its skins.
2. ``Horizon`` draws the ground planes, those of the theme's ground material, to the
   horizon; ``Floor`` adds a floor, ``KeyLight`` a light, and ``Lanes`` dashed lane
   markers along a locomotion path.
3. ``Orbit`` adds the view camera, which looks at a point or follows a body.

Components do what they say to any model: which ones suit a model, such as a floor
for one without ground or a light for one without lights, is the caller's choice, and
so is whatever they depend on in the motion, such as the lanes' path or a camera's
target. Only ``Theme`` keeps the structure, so that the model simulates like the
original. The others add static geoms and lights that collide with nothing, and a
camera, and keep bodies, joints, mocap bodies, and the names of cameras, so that every
state of the original poses the model, for rendering and viewing.
"""

from mjnax.viz.camera import Orbit
from mjnax.viz.roles import Role, roles, skin_roles
from mjnax.viz.scenery import Component, Floor, Horizon, KeyLight, Lanes
from mjnax.viz.theme import Theme

__all__ = [
    "Component",
    "Floor",
    "Horizon",
    "KeyLight",
    "Lanes",
    "Orbit",
    "Role",
    "Theme",
    "roles",
    "skin_roles",
]
