"""Visual scenes for human-facing renders of mjnax models, with an optional visual theme.

The theme is for videos and viewers only, never for training from pixels. A scene is
built from visual components, dataclasses that hold their settings and whose ``apply``
returns a new model with them, leaving the given one as it is:

>>> mj_model = env.physics.mj_model
>>> theme = Theme.load()  # the bundled theme, which has a key light
>>> for component in (theme, theme.light):
...     mj_model = component.apply(mj_model)

1. ``Theme`` reads ``mjnax/assets/theme.xml``, one material per role, the sky, the
   ground, and a ``KeyLight``, and restyles a model by the ``roles`` of its geoms.
2. ``KeyLight`` lights a model without lights.

Only ``Theme`` keeps the structure, so that the model simulates like the original;
``themed`` applies it alone. ``KeyLight`` adds a light and keeps bodies, joints, mocap
bodies, and cameras, so that every state of the original poses the model, for rendering
and viewing.
"""

from mjnax.viz.roles import Role, RoleRules, roles
from mjnax.viz.scenery import Component, KeyLight
from mjnax.viz.theme import Theme, themed

__all__ = [
    "Component",
    "KeyLight",
    "Role",
    "RoleRules",
    "Theme",
    "roles",
    "themed",
]
