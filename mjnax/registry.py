"""Qualified names of the registered environments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mjnax.env import Env
from mjnax.tasks import classic

_REGISTRY: dict[str, Callable[..., Env[Any]]] = {**classic.REGISTRY}


def names() -> list[str]:
    """Return the sorted names of the registered environments."""
    return sorted(_REGISTRY)


def make(name: str, **kwargs: Any) -> Env[Any]:
    """Build a registered environment.

    Args:
        name: Qualified name such as ``"classic/Pendulum-v0"``.
        **kwargs: Options accepted by the environment's builder.

    Returns:
        The environment.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown environment {name!r}; available: {names()}")
    return _REGISTRY[name](**kwargs)
