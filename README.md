# MuJoCo Gymnax

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![JAX](https://img.shields.io/badge/jax-0.4.35-orange)](https://github.com/jax-ml/jax)
[![Version](https://img.shields.io/github/v/tag/TolgaOk/mjnax?label=version)](https://github.com/TolgaOk/mjnax/tags)

MuJoCo-based control environments compatible with [gymnax](https://github.com/RobertTLange/gymnax).

## How to use

**Interactively render a scene**

```bash
python -m mujoco.viewer --mjcf=./mjnax/assets/cartpole.xml
```

**Passive rendering**

This is only possible on Linux and macOS (with mjpython). See the [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/python.html) for details.


**Video rendering**

Make a video of a recorded episode.

```Python
import os
import jax
import jax.random as jrd
import jax.numpy as jnp
import mediapy as media

from mjnax.pendulum import Pendulum
from mjnax.render import render_images


env = Pendulum()
params = env.default_params

# Run an episode with random control actions
key, reset_key = jrd.split(jrd.PRNGKey(42), 2)
obs, state = env.reset(key, params)
states = [state]
for _ in range(100):
    key, step_key, act_key = jrd.split(key, 3)
    act = jrd.uniform(act_key, 1, minval=-1, maxval=1)
    next_obs, state, *_ = env.step(step_key, state, act, params)
    states.append(state)
state_seq = jax.tree_map(lambda *s: jnp.concatenate(s), *states)

# Render images and make a video
images = render_images(env, state_seq)
os.makedirs("./videos", exist_ok=True)
delta_step = params.opt.timestep.item()
media.write_video("./videos/pendulum.mp4", images, fps=int(1 / delta_step), qp=1, codec="h264")
```

## Environments

Currently supported environments.

|Name                |Observation Space |Action Space      |
|:------------------:|:----------------:|:----------------:|
|  Pendulum          |Continuous [3]    |Continuous [1]    |
|  DiscretePendulum  |Discrete [121]    |Discrete [3]      |
|  CartPole          |Continuous [5]    |Continuous [1]    |
|  DiscreteCartPole  |Discrete [2401]   |Discrete [3]      |
|  Swimmer           |:x:               |:x:               |
|  Pusher            |:x:               |:x:               |
|  Reacher           |:x:               |:x:               |

## Benchmarks

:warning: Ongoing ...

## Installation

Requires Python 3.13+.

Clone the repository and install dependencies via:

```bash
# Using uv (recommended)
uv sync

# Add new dependencies
uv add <package-name>

# Add dev dependencies
uv add --dev <package-name>
```
