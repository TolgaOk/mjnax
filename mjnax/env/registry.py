"""Registered environment recipes by qualified name."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Protocol

from mujoco import _structs as structs

from mjnax.env import classic, dmc, gym, gymnasium, playground
from mjnax.env.env import AutoReset, Env, Restart


class Recipe(Protocol):
    """Frozen dataclass configuration that builds one environment."""

    __dataclass_fields__: ClassVar[dict[str, Any]]
    name: ClassVar[str]

    @property
    def mj_model(self) -> structs.MjModel: ...

    def build(self) -> Env[Any, Any, Any]: ...


_REGISTRY: dict[str, Recipe] = {
    recipe.name: recipe
    for recipe in (
        *classic.RECIPES,
        *dmc.RECIPES,
        *gym.RECIPES,
        *gymnasium.RECIPES,
        *playground.RECIPES,
    )
}


def names() -> list[str]:
    """Return the sorted names of the registered environments."""
    return sorted(_REGISTRY)


def recipe(name: str) -> Recipe:
    """Return the default recipe of a registered environment.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown environment {name!r}; available: {names()}")
    return _REGISTRY[name]


def make(
    name: str, autoreset: AutoReset = "off", restart: Restart = "fresh", **overrides: Any
) -> Env[Any, Any, Any]:
    """Build a registered environment with recipe fields overridden.

    Args:
        name: Qualified name such as ``"mjnax/Pendulum-v0"``.
        autoreset: ``"off"``, ``"sync"``, or ``"nosync"``; see :class:`Env`.
        restart: ``"fresh"`` or ``"cached"``; see :class:`Env`.
        **overrides: Recipe fields to replace, such as ``reset_noise_scale``.

    Returns:
        The environment.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    env = dataclasses.replace(recipe(name), **overrides).build()
    return dataclasses.replace(env, autoreset=autoreset, restart=restart)
