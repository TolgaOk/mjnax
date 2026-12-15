"""Visual scenes for human-facing renders of mjnax models, with an optional visual theme.

The theme is for videos and viewers only, never for training from pixels. A scene is
built from visual components, dataclasses that hold their settings and whose ``apply``
returns a new model with them, leaving the given one as it is:

>>> mj_model = env.physics.mj_model
>>> theme = Theme.load()  # the bundled theme, which has a key light
>>> for component in (theme, Horizon(), Floor(), theme.light, Lanes.fit(xy, 2.2, 0.0)):
...     mj_model = component.apply(mj_model)

1. ``Theme`` reads ``mjnax/assets/theme.xml``, one material per role, the sky, the
   ground, and a ``KeyLight``, and restyles a model by the ``roles`` of its geoms. It
   comes first: the other components find the ground by its material.
2. ``Horizon`` draws the ground to the horizon, ``Floor`` adds a floor under a model
   without ground, ``KeyLight`` lights a model without lights, and ``Lanes`` draws
   dashed lane markers along a locomotion path.

Only ``Theme`` keeps the structure, so that the model simulates like the original;
``themed`` applies it alone. The others add static geoms and lights that collide with
nothing and keep bodies, joints, mocap bodies, and cameras, so that every state of the
original poses the model, for rendering and viewing. Whatever a component depends on
in the motion, such as the lanes' path, is computed outside and passed in.
"""

from mjnax.viz.roles import Role, RoleRules, roles
from mjnax.viz.scenery import Component, Floor, Horizon, KeyLight, Lanes
from mjnax.viz.theme import Theme, themed

__all__ = [
    "Component",
    "Floor",
    "Horizon",
    "KeyLight",
    "Lanes",
    "Role",
    "RoleRules",
    "Theme",
    "roles",
    "themed",
]
