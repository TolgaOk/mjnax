"""Registered dataset recipes by qualified name."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from mjnax.data import d4rl, minari
from mjnax.data.dataset import Dataset
from mjnax.download import cache_dir


class Recipe(Protocol):
    """Frozen dataclass that downloads and reads one dataset."""

    @property
    def name(self) -> str: ...

    def load(self, root: Path) -> Dataset[Any]: ...


_REGISTRY: dict[str, Recipe] = {
    recipe.name: recipe for recipe in d4rl.RELEASE.recipes() + minari.RELEASE.recipes()
}


def names() -> list[str]:
    """Return the sorted names of the registered datasets."""
    return sorted(_REGISTRY)


def recipe(name: str) -> Recipe:
    """Return the recipe of a registered dataset.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset {name!r}; available: {names()}")
    return _REGISTRY[name]


def load(name: str, root: Path | None = None) -> Dataset[Any]:
    """Download a registered dataset if needed and read it.

    Args:
        name: Qualified name such as ``"d4rl/hopper-medium-v2"``.
        root: Download directory; ``cache_dir()`` if ``None``.

    Returns:
        The dataset.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    return recipe(name).load(cache_dir() if root is None else root)
