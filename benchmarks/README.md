# Benchmarks

Scripts that produce published numbers, run on a RunPod GPU pod through nextask, which ships
a git snapshot of the working tree (ignored folders such as `dev/` do not ship).

| Script | What it measures | Runner |
|---|---|---|
| `fair_speed.py` | Throughput of `Mujoco` (CPU, x64) and `MjxWarp` (GPU) on the dmc tasks at the same world counts on one machine (issue #59) | `runpod_fair.sh` |
| `dmc_parity.py` | `MjxWarp`'s trajectory and single-step error against dm_control, with a C MuJoCo chaos baseline; dm_control's own speed | `runpod_parity.sh` |
| `runpod_tests.sh` | The full test suite on a pod's CPU, every engine, and the engine tests | itself |
| `colab_slow.sh` | The slow tests (`pytest -m slow`: MJX compiled for every dmc task), sharded over Colab high-RAM CPU sessions | itself |

`warp_sizes.json` holds `MjxWarp`'s contact and constraint capacities per task.
`setup_gpu.txt` and `setup_cpu.txt` are the pod setups:

```bash
task --tag run=fair --save outputs --setup "$(cat benchmarks/setup_gpu.txt)" -- bash benchmarks/runpod_fair.sh
```
