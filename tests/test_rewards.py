"""Tests of the DeepMind Control Suite reward shaping against MuJoCo Playground's."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mjnax.env import rewards

reference = pytest.importorskip("mujoco_playground._src.reward")

SIGMOIDS = [
    "gaussian",
    "hyperbolic",
    "long_tail",
    "reciprocal",
    "cosine",
    "linear",
    "quadratic",
    "tanh_squared",
]


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("sigmoid", SIGMOIDS)
@pytest.mark.parametrize(
    ("bounds", "margin", "value_at_margin"),
    [((0.0, 0.0), 1.0, 0.1), ((-0.25, 0.5), 2.0, 0.3), ((1.0, np.inf), 0.7, 0.0), ((0, 0), 0, 0.1)],
)
def test_tolerance_matches_playground_bit_for_bit(x64, sigmoid, bounds, margin, value_at_margin):
    if value_at_margin == 0 and sigmoid not in ("cosine", "linear", "quadratic"):
        pytest.skip("value_at_margin 0 is only valid for cosine, linear, and quadratic")
    with jax.enable_x64(x64):
        x = jnp.linspace(-4.0, 4.0, 257)
        kwargs = {"bounds": bounds, "margin": margin, "sigmoid": sigmoid}
        kwargs["value_at_margin"] = value_at_margin
        ours = jax.jit(lambda x: rewards.tolerance(x, **kwargs))(x)
        theirs = jax.jit(lambda x: reference.tolerance(x, **kwargs))(x)
        assert ours.dtype == theirs.dtype
        np.testing.assert_array_equal(ours, theirs)
        np.testing.assert_array_equal(
            rewards.tolerance(x, **kwargs), reference.tolerance(x, **kwargs)
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"bounds": (1.0, 0.0)}, "exceeds upper"),
        ({"margin": -1.0}, "nonnegative"),
        ({"margin": 1.0, "value_at_margin": 0.0}, "in \\(0, 1\\)"),
        ({"margin": 1.0, "sigmoid": "linear", "value_at_margin": 1.0}, "in \\[0, 1\\)"),
    ],
)
def test_tolerance_rejects_invalid_shapes(kwargs, match):
    with pytest.raises(ValueError, match=match):
        rewards.tolerance(jnp.zeros(3), **kwargs)
