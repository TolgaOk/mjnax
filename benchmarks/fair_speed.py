"""Throughput of Mujoco (CPU, x64) and MjxWarp (GPU) on the same pod at the same world counts.

Each run: WORLDS worlds stepped STEPS control steps under uniformly random actions in one jitted
scan, checking every observation and reward stays finite; the median of ROUNDS timed runs after
one untimed run. The tasks are the dmc tasks both backends run.

  compile FAMILY I K  compile runs of tasks I, I+K, ... at every world count into the cache
  cpu                 time every Mujoco run in this process, interleaved over ROUNDS rounds;
                      outputs/fair_mujoco.csv
  warp                time every MjxWarp run, each task in its own process (several MjxWarp
                      environments in one process fail some first calls); outputs/fair_warp.csv
  warp_one TASK [N]   the MjxWarp runs of one task, printing ROW lines

MjxWarp's buffers come from dm_control rollouts (benchmarks/warp_sizes.json): 4 times the most
contacts per world, at least 8, and twice the most constraint rows, at least 256.
"""

import csv
import functools
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import mjnax.env
from mjnax.env import dmc, physics
from mjnax.env.env import Box

COUNTS = [int(n) for n in os.environ.get("COUNTS", "1024,4096").split(",")]
STEPS = int(os.environ.get("STEPS", 50))
ROUNDS = int(os.environ.get("ROUNDS", 3))
SIZES = json.loads((Path(__file__).parent / "warp_sizes.json").read_text())
TASKS = [r.name for r in dmc.RECIPES if r.name in SIZES]
if os.environ.get("TASKS"):
    TASKS = os.environ["TASKS"].split(",")
OUT = Path("outputs")
FIELDS = ["task", "backend", "worlds", "steps", "threads", "load_s", "ms_per_step",
          "env_steps_per_s", "rounds", "note"]  # fmt: skip


@functools.cache
def runner(name: str, family: str, worlds: int):
    """The jitted init and rollout of a run."""
    if family == "Mujoco":
        backend = physics.Mujoco
    else:
        size = SIZES[name]
        backend = functools.partial(
            physics.MjxWarp, naconmax=worlds * max(8, 4 * size["ncon"]), njmax=size["njmax"]
        )
    env = mjnax.env.make(name, backend=backend)
    space = env.spec.act
    assert isinstance(space, Box)
    shape, low, high = space.shape, np.maximum(space.low, -1.0), np.minimum(space.high, 1.0)

    def init(key):
        return jax.vmap(env.init)(jax.random.split(key, worlds))

    def rollout(key, state):
        def body(state, k):
            ka, ks = jax.random.split(k)
            act = jax.random.uniform(ka, (worlds, *shape), minval=low, maxval=high)
            out, state = jax.vmap(env.step)(jax.random.split(ks, worlds), act, state)
            return state, jnp.isfinite(out.nobs).all() & jnp.isfinite(out.rew).all()

        state, finite = jax.lax.scan(body, state, jax.random.split(key, STEPS))
        return state, finite.all()

    return jax.jit(init), jax.jit(rollout, donate_argnums=1)


def compile_shard(family: str, index: int, count: int) -> None:
    key = jax.random.key(0)
    for name in TASKS[index::count]:
        for worlds in COUNTS:
            start = time.perf_counter()
            try:
                init, rollout = runner(name, family, worlds)
                rollout.lower(key, jax.eval_shape(init, key)).compile()
                init.lower(key).compile()
                print(
                    f"compiled {name} {worlds} in {time.perf_counter() - start:.0f} s", flush=True
                )
            except Exception as error:  # noqa: BLE001
                print(f"failed {name} {worlds}: {type(error).__name__}: {error}"[:300], flush=True)


def row(name: str, family: str, worlds: int, load: float, samples: list[float], ok: bool,
        threads: int | str = "") -> dict:  # fmt: skip
    median = statistics.median(samples)
    return {
        "task": name, "backend": family, "worlds": worlds, "steps": STEPS, "threads": threads,
        "load_s": f"{load:.1f}", "ms_per_step": f"{1000 * median / STEPS:.3f}",
        "env_steps_per_s": f"{worlds * STEPS / median:.0f}", "rounds": len(samples),
        "note": "finite" if ok else "NOT FINITE",
    }  # fmt: skip


def failure(name: str, family: str, worlds: int, error: BaseException | str) -> dict:
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    return {"task": name, "backend": family, "worlds": worlds, "steps": STEPS,
            "note": text.replace("\n", " ")[:200]}  # fmt: skip


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def cpu() -> None:
    from mjnax.env import native

    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    key = jax.random.key(0)
    runs = [(name, worlds) for name in TASKS for worlds in COUNTS]
    loads, failed = {}, {}
    for run in runs:
        start = time.perf_counter()
        try:
            init, rollout = runner(run[0], "Mujoco", run[1])
            jax.block_until_ready(rollout(key, init(key)))
            loads[run] = time.perf_counter() - start
        except Exception as error:  # noqa: BLE001
            failed[run] = error
    threads = native.threads()
    cpus = len(os.sched_getaffinity(0))  # ty: ignore[unresolved-attribute]
    print(f"usable cpus {cpus} affinity, ffi threads {threads}", flush=True)
    samples: dict = {run: [] for run in loads}
    finite = dict.fromkeys(loads, True)
    for r in range(ROUNDS):
        for run in loads:
            init, rollout = runner(run[0], "Mujoco", run[1])
            state = jax.block_until_ready(init(key))
            start = time.perf_counter()
            _, ok = jax.block_until_ready(rollout(key, state))
            samples[run].append(time.perf_counter() - start)
            finite[run] &= bool(ok)
        rows = [
            row(run[0], "Mujoco", run[1], loads[run], samples[run], finite[run], threads)
            if run in loads
            else failure(run[0], "Mujoco", run[1], failed[run])
            for run in runs
        ]
        write(OUT / "fair_mujoco.csv", rows)
        print(f"round {r} done", flush=True)


def warp_one(name: str, counts: str | None = None) -> None:
    key = jax.random.key(0)
    for worlds in [int(n) for n in counts.split(",")] if counts else COUNTS:
        print(f"== {name} {worlds}", flush=True)
        start = time.perf_counter()
        try:
            init, rollout = runner(name, "MjxWarp", worlds)
            jax.block_until_ready(rollout(key, init(key)))
            load = time.perf_counter() - start
            samples, finite = [], True
            for _ in range(ROUNDS):
                state = jax.block_until_ready(init(key))
                start = time.perf_counter()
                _, ok = jax.block_until_ready(rollout(key, state))
                samples.append(time.perf_counter() - start)
                finite &= bool(ok)
            result = row(name, "MjxWarp", worlds, load, samples, finite)
        except Exception as error:  # noqa: BLE001
            result = failure(name, "MjxWarp", worlds, error)
        print("ROW " + json.dumps(result), flush=True)


def _overflowed(text: str) -> bool:
    """Whether mujoco_warp dropped contacts or constraints for want of capacity; reaching the
    solver's iteration limit, which C MuJoCo also does silently, is not an overflow."""
    return "overflow - please increase" in text


def warp() -> None:
    """Each run in a fresh process: a second MjxWarp environment in a process steps about
    five times slower, and some fail their first call."""
    logs = OUT / "warp_logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in TASKS:
        for worlds in COUNTS:
            result = failure(name, "MjxWarp", worlds, "no result")
            for attempt in range(2):
                log = logs / f"{name.replace('/', '_')}_{worlds}_{attempt}.txt"
                with log.open("w") as f:
                    args = [sys.executable, __file__, "warp_one", name, str(worlds)]
                    done = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
                text = log.read_text()
                found = [json.loads(x[4:]) for x in text.splitlines() if x.startswith("ROW ")]
                result = (
                    found[-1]
                    if found
                    else failure(name, "MjxWarp", worlds, f"exit code {done.returncode}")
                )
                if _overflowed(text):
                    result["note"] = f"{result['note']}; buffer overflow"
                if result.get("rounds"):
                    break
            rows.append(result)
            write(OUT / "fair_warp.csv", rows)
            print(f"{name} {worlds}: {result.get('env_steps_per_s') or result['note']}", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    command, *args = sys.argv[1:]
    if command == "compile":
        compile_shard(args[0], int(args[1]), int(args[2]))
    elif command == "cpu":
        cpu()
    elif command == "warp":
        warp()
    elif command == "warp_one":
        warp_one(*args)
