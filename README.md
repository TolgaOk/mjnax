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
from mjnax import registry

env = registry.make("classic/Pendulum-v0", reset_noise_scale=0.1)
key = jax.random.key(0)
obs, state = env.reset(key, env.init(key))
step, state = jax.jit(env.step)(key, jnp.zeros(1), state)
step.nobs, step.rew, step.term, step.trun
```

Environments never reset or truncate on their own; `env.spec.max_eps_len` gives the episode limit. Observation and action spaces in `env.spec` are pytrees of `Box` leaves.

Render a trajectory of generalized positions:

```python
from mjnax.render import render

frames = render(env.physics.mj_model, qpos)  # qpos: (T, nq) -> frames: (T, H, W, 3)
```

## Environments

| Name | Observation | Action |
| --- | --- | --- |
| `classic/Pendulum-v0` | `(3,)` | `(1,)` in `[-1, 1]` |
| `classic/DiscretePendulum-v0` | one-hot `(341,)` | one-hot `(3,)` |
| `classic/CartPole-v0` | `(5,)` | `(1,)` in `[-1, 1]` |
| `classic/DiscreteCartPole-v0` | one-hot `(9317,)` | one-hot `(3,)` |
| `gymnasium/{Ant,HalfCheetah,Hopper,Humanoid,HumanoidStandup}-v5` | as Gymnasium v5 | as Gymnasium v5 |
| `gymnasium/{InvertedPendulum,InvertedDoublePendulum,Pusher,Reacher,Swimmer,Walker2d}-v5` | as Gymnasium v5 | as Gymnasium v5 |

The `gymnasium/` tasks are implemented by [gymnasium-mjx](https://github.com/YannBerthelot/gymnasium-mjx) and match Gymnasium 1.4.0 in float64 after one step. Humanoid and HumanoidStandup use MJX's Newton solver instead of Gymnasium's PGS solver.

`registry.names()` lists the registered environments. The [design document](docs/wiki/Design.md) describes the components and the planned environment and dataset families.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
uv run ty check
```
