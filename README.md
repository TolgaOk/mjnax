# mjnax

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![JAX](https://img.shields.io/badge/jax-0.12.1-orange)](https://github.com/jax-ml/jax)
[![MuJoCo](https://img.shields.io/badge/mujoco-3.15.0-green)](https://github.com/google-deepmind/mujoco)
[![Version](https://img.shields.io/github/v/tag/TolgaOk/mjnax?label=version)](https://github.com/TolgaOk/mjnax/tags)

MuJoCo environments and offline datasets as JAX components. Environments run on [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) inside `jit`, `vmap`, and `scan`.

## Installation

```bash
git clone https://github.com/TolgaOk/mjnax.git
cd mjnax
uv sync
```

## Quickstart

```python
import jax
import jax.numpy as jnp
import mjnax.env

pendulum = mjnax.env.make("classic/Pendulum-v0", reset_noise_scale=0.1)
key = jax.random.key(0)
obs, state = pendulum.reset(key, pendulum.init(key))
step, state = jax.jit(pendulum.step)(key, jnp.zeros(1), state)
step.nobs, step.rew, step.term, step.trun
```

Environments never reset or truncate on their own; `spec.max_eps_len` gives the episode limit. Observation and action spaces in `spec` are pytrees of `Box` leaves.

Every method acts on one world; batch worlds with `jax.vmap`. To reset some worlds of a batch, merge states with `env.where` rather than `jax.tree.map`, since a backend may share buffers across worlds:

```python
keys = jax.random.split(key, 64)
step, state = jax.vmap(pendulum.step)(keys, jnp.zeros((64, 1)), state)
obs, fresh = jax.vmap(pendulum.reset)(keys, state)
state = jax.vmap(pendulum.where)(step.term, fresh, state)
```

Every environment accepts a physics backend; tasks are unchanged across backends.

| Backend | Engine | Precision | Notes |
|---|---|---|---|
| `physics.Mjx` (default) | MJX, JAX implementation | float32 or float64 | Differentiable; any JAX device. |
| `physics.MjxWarp` | MJX, Warp implementation | float32 | CUDA GPU or CPU; install with `uv sync --extra warp`. Contact buffers are allocated once. |
| `physics.Mujoco` | C MuJoCo via `jax.pure_callback` | float64 or float32 output | Reference for parity checks; not differentiable; batched worlds run sequentially. |

```python
import functools
from mjnax.env import physics

reference = mjnax.env.make("classic/Pendulum-v0", backend=physics.Mujoco)
warp = mjnax.env.make(
    "classic/Pendulum-v0", backend=functools.partial(physics.MjxWarp, naconmax=4096)
)
```

`MjxWarp`'s `naconmax` bounds the contacts summed over every world of a batch; contacts beyond it are dropped with a printed warning.

Render a trajectory of generalized positions:

```python
from mjnax.render import render

frames = render(pendulum.physics.mj_model, qpos)  # qpos: (T, nq) -> frames: (T, H, W, 3)
```

On machines without a display, set `MUJOCO_GL=egl`.

## Environments

| Name | Observation | Action |
| --- | --- | --- |
| `classic/Pendulum-v0` | `(3,)` | `(1,)` in `[-1, 1]` |
| `classic/DiscretePendulum-v0` | one-hot `(341,)` | one-hot `(3,)` |
| `classic/CartPole-v0` | `(5,)` | `(1,)` in `[-1, 1]` |
| `classic/DiscreteCartPole-v0` | one-hot `(9317,)` | one-hot `(3,)` |

`mjnax.env.names()` lists the registered environments.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
uv run ty check
```
