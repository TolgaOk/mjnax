# mjnax web renderer

A browser-based renderer for recorded [mjnax](https://github.com/tolgaok/mjnax) scenes, powered by [three.js](https://threejs.org).

[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![MuJoCo](https://img.shields.io/badge/mujoco-4.1.0-green)](https://github.com/google-deepmind/mujoco)
[![three.js](https://img.shields.io/badge/three.js-0.187.0-black)](https://threejs.org)

## Installation

`mjweb` can be installed in `mjnax` installation

```bash
uv sync --extra mjweb
```

## quick start

Generate a scene with `mjnax` and render it

```bash
uv run mjweb <scene-path> --out <html-output-path> --open
```
