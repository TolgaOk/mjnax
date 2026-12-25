<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/logo.png" align="left" width="96" alt="">

# mjnax

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![JAX](https://img.shields.io/badge/jax-0.12.1-orange)](https://github.com/jax-ml/jax)
[![MuJoCo](https://img.shields.io/badge/mujoco-4.1.0-green)](https://github.com/google-deepmind/mujoco)
[![PyPI](https://img.shields.io/pypi/v/mjnax)](https://pypi.org/project/mjnax/)
<br clear="left">

A **unified JAX interface** for MuJoCo environments and offline RL datasets, built for exact parity with the original papers.
It provides a C++ CPU backend built on `jax.ffi`, plus the [`mjx`](https://mujoco.readthedocs.io/en/stable/mjx.html) and `mjx-warp` backends, all compatible with `jit`, `vmap`, and `scan`.

<p align="center">
<a href="https://tolgaok.github.io/mjnax/minari_humanoid-expert-v0.html"><img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/minari_humanoid-expert-v0.gif" width="120" alt="minari/humanoid-expert-v0"></a>
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/d4rl_ant-expert-v2.gif" width="120" alt="d4rl/ant-expert-v2">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/playground_FingerTurnHard.gif" width="120" alt="playground/FingerTurnHard">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/gymnasium_InvertedDoublePendulum-v5.gif" width="120" alt="gymnasium/InvertedDoublePendulum-v5">
<br>
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/minari_pusher-expert-v0.gif" width="120" alt="minari/pusher-expert-v0">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/d4rl_halfcheetah-expert-v2.gif" width="120" alt="d4rl/halfcheetah-expert-v2">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/playground_BallInCup.gif" width="120" alt="playground/BallInCup">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/gymnasium_Swimmer-v5.gif" width="120" alt="gymnasium/Swimmer-v5">
<br>
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/minari_hopper-expert-v0.gif" width="120" alt="minari/hopper-expert-v0">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/d4rl_walker2d-expert-v2.gif" width="120" alt="d4rl/walker2d-expert-v2">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/playground_FishSwim.gif" width="120" alt="playground/FishSwim">
<img src="https://raw.githubusercontent.com/TolgaOk/mjnax/main/docs/clips/gymnasium_HumanoidStandup-v5.gif" width="120" alt="gymnasium/HumanoidStandup-v5">
</p>

`mjnax` comes with [`mjweb`](https://github.com/TolgaOk/mjnax/blob/main/mjweb/README.md), a *web renderer* that gives all environments a unified look for "human" visualization (GIFs above are rendered with `mjweb`). Try the [Humanoid live](https://tolgaok.github.io/mjnax/minari_humanoid-expert-v0.html) in your browser.


## Quickstart

Shared [gymnax](https://github.com/RobertTLange/gymnax)-style API across MuJoCo environments, including [Gymnasium](https://gymnasium.farama.org), [Gym](https://github.com/openai/gym), and [Playground](https://playground.mujoco.org):

```python
import mjnax.env

env = mjnax.env.make("gymnasium/Hopper-v5")
state = env.init(key)

init_obs, init_state = env.reset(key, state)
out, state = env.step(key, act, init_state)
# out.nobs, out.rew, out.term, out.trun
```

You can load a dataset from [D4RL](https://github.com/Farama-Foundation/D4RL) or [Minari](https://minari.farama.org) and build the *exact* environment it was recorded on.
It runs on the MuJoCo release the dataset was recorded with, on the CPU backend.

```python
import mjnax.data

dataset = mjnax.data.load("minari/hopper-expert-v0")
step_data = (dataset.data.obs, dataset.data.act, dataset.data.rew)
env = dataset.make()  # initiate the exact same environment
```

Run many episodes in parallel via `vmap` as one compiled function, even on the CPU backend:

```python
def step(carry, key):
    obs, state = carry
    out, state = env.step(key, policy(obs), state)
    return (out.nobs, state), out.rew


@jax.vmap
def episode(keys):
    return jax.lax.scan(step, (init_obs, init_state), keys)


_, rewards = jax.jit(episode)(keys)
```

On CPU, all worlds of a `vmap` step in one C++ call on a native thread pool; `MJNAX_NTHREAD` sets its size.

## Datasets and platforms

Each dataset runs on the MuJoCo release it was recorded with.

| Datasets | MuJoCo | Linux x86_64 | Windows x64 | macOS arm64 | Linux aarch64 |
|---|---|---|---|---|---|
| `d4rl/*-v2` (24) | 2.1.0 | exact | < 1e-11 | not available | not available |
| `minari/*-v0` (27) | 3.1.6 | exact | < 1e-9 | < 1e-9 | < 1e-9 |
| `minari/ant-expert-v0` | 3.2.3 | exact | < 1e-9 | < 1e-9 | < 1e-9 |

Rounding differences grow over an episode; these bounds hold over the first 30 to 50 steps, in our tests.
D4RL is exact to gym and mujoco-py on MuJoCo 2.1.0, which recorded it; its files store float32 observations, so replays match them to float32 precision.
Recorded MuJoCo releases ship in `mjnax-engines` and run only on the CPU backend.

## Installation

```bash
# pip
pip install mjnax
pip install "mjnax[warp]"   # MJX-Warp backend, NVIDIA GPU
pip install "mjnax[mjweb]"  # web renderer
# uv
uv add mjnax
uv add "mjnax[warp,mjweb]"
```

From source:

```bash
git clone https://github.com/TolgaOk/mjnax.git
cd mjnax
uv sync --extra mjweb
uv run python engines/build.py --inplace  # MuJoCo releases and the ffi library
```


## Acknowledgements

`mjnax` is what [gymnax](https://github.com/RobertTLange/gymnax) is but for MuJoCo.
