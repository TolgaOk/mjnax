"""Smooth reward shaping of the DeepMind Control Suite, in JAX.

The operations follow MuJoCo Playground's port of ``dm_control.utils.rewards`` in
order, so rewards match it bit for bit at either precision.
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp

type Sigmoid = Literal[
    "gaussian",
    "hyperbolic",
    "long_tail",
    "reciprocal",
    "cosine",
    "linear",
    "quadratic",
    "tanh_squared",
]


def _sigmoid(x: jax.Array, value_at_1: float, sigmoid: Sigmoid) -> jax.Array:
    """A function of ``x`` that is 1 at 0 and ``value_at_1`` at 1.

    Raises:
        ValueError: If ``value_at_1`` lies outside the sigmoid's valid range.
    """
    if sigmoid in ("cosine", "linear", "quadratic"):
        if not 0 <= value_at_1 < 1:
            raise ValueError(f"value_at_1 must be in [0, 1) for {sigmoid}, got {value_at_1}")
    elif not 0 < value_at_1 < 1:
        raise ValueError(f"value_at_1 must be in (0, 1) for {sigmoid}, got {value_at_1}")
    match sigmoid:
        case "gaussian":
            scale = jnp.sqrt(-2 * jnp.log(value_at_1))
            return jnp.exp(-0.5 * (x * scale) ** 2)
        case "hyperbolic":
            scale = jnp.arccosh(1 / value_at_1)
            return 1 / jnp.cosh(x * scale)
        case "long_tail":
            scale = jnp.sqrt(1 / value_at_1 - 1)
            return 1 / ((x * scale) ** 2 + 1)
        case "reciprocal":
            scale = 1 / value_at_1 - 1
            return 1 / (abs(x) * scale + 1)
        case "cosine":
            scaled = x * (jnp.arccos(2 * value_at_1 - 1) / jnp.pi)
            return jnp.where(abs(scaled) < 1, (1 + jnp.cos(jnp.pi * scaled)) / 2, 0.0)
        case "linear":
            scaled = x * (1 - value_at_1)
            return jnp.where(abs(scaled) < 1, 1 - scaled, 0.0)
        case "quadratic":
            scaled = x * jnp.sqrt(1 - value_at_1)
            return jnp.where(abs(scaled) < 1, 1 - scaled**2, 0.0)
        case "tanh_squared":
            scale = jnp.arctanh(jnp.sqrt(1 - value_at_1))
            return 1 - jnp.tanh(x * scale) ** 2


def tolerance(
    x: jax.Array,
    bounds: tuple[float, float] = (0.0, 0.0),
    margin: float = 0.0,
    sigmoid: Sigmoid = "gaussian",
    value_at_margin: float = 0.1,
) -> jax.Array:
    """1 inside ``bounds`` and a sigmoid of the distance to them outside.

    Args:
        x: Values to score.
        bounds: Inclusive ``(lower, upper)`` bounds; either may be infinite.
        margin: Distance at which the sigmoid reaches ``value_at_margin``; with 0,
            values outside the bounds score 0.
        sigmoid: Shape of the decrease outside the bounds.
        value_at_margin: Score at distance ``margin`` from the bounds.

    Returns:
        Scores in ``[0, 1]`` shaped like ``x``.

    Raises:
        ValueError: If ``lower > upper`` or ``margin < 0``.
    """
    lower, upper = bounds
    if lower > upper:
        raise ValueError(f"Lower bound {lower} exceeds upper bound {upper}")
    if margin < 0:
        raise ValueError(f"margin must be nonnegative, got {margin}")
    in_bounds = jnp.logical_and(lower <= x, x <= upper)
    if margin == 0:
        return jnp.where(in_bounds, 1.0, 0.0)
    distance = jnp.where(x < lower, lower - x, x - upper) / margin
    return jnp.where(in_bounds, 1.0, _sigmoid(distance, value_at_margin, sigmoid))
