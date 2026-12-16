# mjnax web renderer

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![MuJoCo](https://img.shields.io/badge/mujoco-4.1.0-green)](https://github.com/google-deepmind/mujoco)
[![three.js](https://img.shields.io/badge/three.js-0.187.0-black)](https://threejs.org)

## Installation

mjweb can be installed with mjnax

```bash
uv sync --extra mjweb
```

## quick start

```bash
uv run --group scripts python scripts/clips.py all --out dev/clips
uv run mjweb dev/clips/* --out pages --open
```
