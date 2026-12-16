# mjnax

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![JAX](https://img.shields.io/badge/jax-0.12.1-orange)](https://github.com/jax-ml/jax)
[![MuJoCo](https://img.shields.io/badge/mujoco-3.15.0-green)](https://github.com/google-deepmind/mujoco)
[![Version](https://img.shields.io/github/v/tag/TolgaOk/mjnax?label=version)](https://github.com/TolgaOk/mjnax/tags)

A unified JAX interface for MuJoCo environments and offline RL datasets, built for exact parity with the original papers.
Supports `cpu-mujoco`, [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html), and `mjx-warp` backends, with full compatibility for `jit`, `vmap`, and `scan` including on the CPU backend.


<p align="center">
<img src="docs/clips/minari_humanoid-expert-v0.gif" width="240" alt="minari/humanoid-expert-v0">
<img src="docs/clips/minari_pusher-expert-v0.gif" width="240" alt="minari/pusher-expert-v0">
<img src="docs/clips/minari_hopper-expert-v0.gif" width="240" alt="minari/hopper-expert-v0">
<br>
<img src="docs/clips/d4rl_ant-expert-v2.gif" width="240" alt="d4rl/ant-expert-v2">
<img src="docs/clips/d4rl_halfcheetah-expert-v2.gif" width="240" alt="d4rl/halfcheetah-expert-v2">
<img src="docs/clips/d4rl_walker2d-expert-v2.gif" width="240" alt="d4rl/walker2d-expert-v2">
<br>
<img src="docs/clips/playground_FingerTurnHard.gif" width="240" alt="playground/FingerTurnHard">
<img src="docs/clips/playground_BallInCup.gif" width="240" alt="playground/BallInCup">
<img src="docs/clips/playground_FishSwim.gif" width="240" alt="playground/FishSwim">
<br>
<img src="docs/clips/gymnasium_InvertedDoublePendulum-v5.gif" width="240" alt="gymnasium/InvertedDoublePendulum-v5">
<img src="docs/clips/gymnasium_Swimmer-v5.gif" width="240" alt="gymnasium/Swimmer-v5">
<img src="docs/clips/gymnasium_HumanoidStandup-v5.gif" width="240" alt="gymnasium/HumanoidStandup-v5">
</p>


## Quickstart

```python
import jax
import jax.numpy as jnp
import mjnax.env
```


## Installation

```bash
```

