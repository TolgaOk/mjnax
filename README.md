# mjnax

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![JAX](https://img.shields.io/badge/jax-0.12.1-orange)](https://github.com/jax-ml/jax)
[![MuJoCo](https://img.shields.io/badge/mujoco-4.1.0-green)](https://github.com/google-deepmind/mujoco)
[![Version](https://img.shields.io/github/v/tag/TolgaOk/mjnax?label=version)](https://github.com/TolgaOk/mjnax/tags)

A unified JAX interface for MuJoCo environments and offline RL datasets, built for exact parity with the original papers.
Supports `cpu-mujoco`, [`mjx`](https://mujoco.readthedocs.io/en/stable/mjx.html), and `mjx-warp` backends, with full compatibility for `jit`, `vmap`, and `scan` in all three backends.


<p align="center">
<a href="https://tolgaok.github.io/mjnax/minari_humanoid-expert-v0.html"><img src="docs/clips/minari_humanoid-expert-v0.gif" width="120" alt="minari/humanoid-expert-v0"></a>
<img src="docs/clips/d4rl_ant-expert-v2.gif" width="120" alt="d4rl/ant-expert-v2">
<img src="docs/clips/playground_FingerTurnHard.gif" width="120" alt="playground/FingerTurnHard">
<img src="docs/clips/gymnasium_InvertedDoublePendulum-v5.gif" width="120" alt="gymnasium/InvertedDoublePendulum-v5">
<br>
<img src="docs/clips/minari_pusher-expert-v0.gif" width="120" alt="minari/pusher-expert-v0">
<img src="docs/clips/d4rl_halfcheetah-expert-v2.gif" width="120" alt="d4rl/halfcheetah-expert-v2">
<img src="docs/clips/playground_BallInCup.gif" width="120" alt="playground/BallInCup">
<img src="docs/clips/gymnasium_Swimmer-v5.gif" width="120" alt="gymnasium/Swimmer-v5">
<br>
<img src="docs/clips/minari_hopper-expert-v0.gif" width="120" alt="minari/hopper-expert-v0">
<img src="docs/clips/d4rl_walker2d-expert-v2.gif" width="120" alt="d4rl/walker2d-expert-v2">
<img src="docs/clips/playground_FishSwim.gif" width="120" alt="playground/FishSwim">
<img src="docs/clips/gymnasium_HumanoidStandup-v5.gif" width="120" alt="gymnasium/HumanoidStandup-v5">
</p>

`mjnax` comes with [`mjweb`](mjweb/README.md), a *web renderer* that gives all environments a unified look for "human" visualization (GIFs above are rendered with `mjweb`). Try the [Humanoid live](https://tolgaok.github.io/mjnax/minari_humanoid-expert-v0.html) in your browser.


## Quickstart

Shared [gymnax](https://github.com/RobertTLange/gymnax)-style API across MuJoCo environments, including [Gymnasium](https://gymnasium.farama.org), [Gym](https://github.com/openai/gym), and [Playground](https://playground.mujoco.org):

```python
import mjnax.env

env = mjnax.env.make("gymnasium/Hopper-v5")
state = env.init(key)

init_obs, init_state = env.reset(key, state)
obs, state, reward, term, trun = env.step(key, init_state, act)
```

Load a dataset from [D4RL](https://github.com/Farama-Foundation/D4RL) or [Minari](https://minari.farama.org) and build the *exact* environment it was recorded on:

```python
import mjnax.data

dataset = mjnax.data.load("minari/hopper-expert-v0")
obs, act, rew = dataset.data.obs, dataset.data.act, dataset.data.rew
env = dataset.make()
```

Run many episodes in parallel via `vmap` as one compiled function, even on the `cpu-mujoco` backend:

```python
def step(carry, key):
    obs, state = carry
    obs, state, reward, _, _ = env.step(key, state, policy(obs))
    return (obs, state), reward


@jax.vmap
def episode(keys):
    return jax.lax.scan(step, (init_obs, init_state), keys)


_, rewards = jax.jit(episode)(keys)
```


## Installation

```bash
pip install "mjnax @ git+https://github.com/TolgaOk/mjnax.git"
pip install "mjnax[engines,warp] @ git+https://github.com/TolgaOk/mjnax.git"
```
or
```bash
git clone https://github.com/TolgaOk/mjnax.git
cd mjnax
uv sync --extra mjweb
```


## Acknowledgements

The environment API follows [gymnax](https://github.com/RobertTLange/gymnax).
