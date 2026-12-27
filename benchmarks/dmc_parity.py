"""dmc parity and speed on a RunPod GPU pod.

  refs             dm_control rollouts of SEEDS seeds x STEPS steps of every task MjxWarp runs,
                   with uniformly random actions and no time limit, in parallel over the usable
                   CPUs; saved to $REFS/<task>.npz
  warp I K         MjxWarp against those rollouts, tasks I, I+K, ...: open-loop trajectories
                   from dm_control's start, and single steps from each of dm_control's states;
                   rows to outputs/warp_error_I.csv
  dmc_speed        dm_control's env.step in one process, ROUNDS interleaved rounds of
                   DMC_SPEED_STEPS steps; outputs/dmc_speed.csv
  cpu_compile I K  mjnax Mujoco rollouts of WORLDS worlds x CPU_STEPS steps into the cache
  cpu_measure      time them in ROUNDS interleaved rounds; outputs/cpu_speed.csv

Errors are scaled per column by dm_control's standard deviation over all its states (at least
FLOOR) and maximized over the columns of qpos and qvel. TASKS=a,b limits every command.
"""

import csv
import functools
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

SEEDS = int(os.environ.get("SEEDS", 8))
STEPS = int(os.environ.get("STEPS", 1000))
ROUNDS = int(os.environ.get("ROUNDS", 3))
WORLDS = int(os.environ.get("WORLDS", 256))
CPU_STEPS = int(os.environ.get("CPU_STEPS", 100))
DMC_SPEED_STEPS = int(os.environ.get("DMC_SPEED_STEPS", 500))
CHUNK = int(os.environ.get("CHUNK", 500))
FLOOR = 1e-3
REFS = Path(os.environ.get("REFS", Path.home() / "refs"))
OUT = Path("outputs")


def tasks(family: str | None = None) -> list[tuple[str, str, str]]:
    """``(name, domain, task)`` of the chosen tasks, without those ``family`` refuses."""
    from test_dmc import MJX_REFUSED, SUITE  # ty: ignore[unresolved-import]

    chosen = os.environ.get("TASKS")
    names = chosen.split(",") if chosen else list(SUITE)
    return [(n, *SUITE[n]) for n in names if family is None or (n, family) not in MJX_REFUSED]


def usable_cpus() -> int:
    """The CPUs this process may run on, within its cgroup's CPU quota (v2 or v1)."""
    from mjnax.env import native

    count = len(os.sched_getaffinity(0))  # ty: ignore[unresolved-attribute]
    return min(count, native._quota_cpus() or count)


def append(path: Path, fields: list[str], row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fields, restval="", extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def file_of(name: str) -> Path:
    return REFS / f"{name.replace('/', '_')}.npz"


# dm_control references ---------------------------------------------------------------------


def reference(domain: str, task: str, seed: int, mocap: tuple[str, ...]) -> dict:
    """A dm_control rollout with every state, warm start, contact and constraint count."""
    import dmc_reference  # ty: ignore[unresolved-import]

    suite = dmc_reference._suite()
    env = suite.load(
        domain,
        task,
        task_kwargs={"random": seed, "time_limit": math.inf},
        environment_kwargs={"flat_observation": True},
    )
    env.reset()
    physics, data = env.physics, env.physics.data
    spec = env.action_spec()
    low, high = np.maximum(spec.minimum, -1), np.minimum(spec.maximum, 1)
    acts = np.random.default_rng(seed).uniform(low, high, (STEPS, *spec.shape))
    out = {
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "act0": data.act.copy(),
        "warmstart": data.qacc_warmstart.copy(),
        **dmc_reference._poses(physics, mocap),
        "act": acts,
    }
    names = ("rew", "obs", "qpos_t", "qvel_t", "act_t", "warmstart_t", "ncon", "nefc")
    records: dict[str, list] = {n: [] for n in names}
    for act in acts:
        step = env.step(act)
        records["rew"].append(step.reward)
        records["obs"].append(step.observation["observations"].copy())
        records["qpos_t"].append(data.qpos.copy())
        records["qvel_t"].append(data.qvel.copy())
        records["act_t"].append(data.act.copy())
        records["warmstart_t"].append(data.qacc_warmstart.copy())
        records["ncon"].append(data.ncon)
        records["nefc"].append(data.nefc)
    # Chaos baseline: C MuJoCo again, from the same start rounded to float32.
    env = suite.load(domain, task, task_kwargs={"random": seed, "time_limit": math.inf})
    env.reset()
    data = env.physics.data
    data.qpos[:] = data.qpos.astype(np.float32)
    data.qvel[:] = data.qvel.astype(np.float32)
    env.physics.forward()
    chaos_q, chaos_v = [], []
    for act in acts:
        env.step(act)
        chaos_q.append(data.qpos.copy())
        chaos_v.append(data.qvel.copy())
    records |= {"chaos_q": chaos_q, "chaos_v": chaos_v}
    return out | {n: np.asarray(v) for n, v in records.items()}


def refs() -> None:
    import concurrent.futures
    import multiprocessing

    from test_dmc import mocap_names  # ty: ignore[unresolved-import]

    import mjnax.env

    REFS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(usable_cpus(), mp_context=context) as pool:
        jobs = {}
        for name, domain, task in tasks("MjxWarp"):
            mocap = mocap_names(mjnax.env.registry.recipe(name).mj_model)
            jobs[name] = [pool.submit(reference, domain, task, s, mocap) for s in range(SEEDS)]
        for name, futures in jobs.items():
            try:
                runs = [f.result() for f in futures]
            except Exception as error:  # noqa: BLE001
                print(f"ref {name} failed: {type(error).__name__}: {error}"[:300], flush=True)
                continue
            stacked = {k: np.stack([r[k] for r in runs]) for k in runs[0]}
            np.savez(file_of(name), **stacked)  # ty: ignore[invalid-argument-type]
            ncon, nefc = runs[0]["ncon"].max(), runs[0]["nefc"].max()
            print(f"ref {name}: max ncon {ncon}, nefc {nefc}", flush=True)
    print(f"refs wall {time.perf_counter() - start:.0f} s", flush=True)


# MjxWarp error ------------------------------------------------------------------------------

WARP_FIELDS = [
    "task", "seeds", "steps", "f32_floor", "one_step_median", "one_step_max", "rew_one_step_max",
    "obs_one_step_max", "err_1", "err_10", "err_100", "err_1000", "steps_to_1pct", "ret_dmc",
    "ret_warp", "c64_err_100", "c64_err_1000", "c64_steps_to_1pct", "one_step_frac_1pct",
    "worst_at_step1", "worst_one_step", "ncon_dmc_max", "ncon_warp_max", "naconmax_per_world",
    "njmax", "finite", "wall_s", "note",
]  # fmt: skip


def warp_task(name: str) -> dict:
    import jax
    import jax.numpy as jnp

    import mjnax.env
    from mjnax.env import physics

    ref = dict(np.load(file_of(name)))
    if name.startswith("dmc/Lqr"):  # dm_control draws the system from the seed; ours is seed 0
        ref = {k: v[:1] for k, v in ref.items()}
    seeds, steps = ref["act"].shape[:2]
    per_world = max(64, 4 * int(ref["ncon"].max()))
    njmax = max(256, 2 * int(ref["nefc"].max()))
    key = jax.random.key(0)

    def env_for(worlds: int):
        backend = functools.partial(physics.MjxWarp, naconmax=worlds * per_world, njmax=njmax)
        return mjnax.env.make(name, backend=backend, time_limit=math.inf)

    def starter(env):
        """A world at dm_control's state and warm start."""

        def start(qpos, qvel, act, mocap_pos, mocap_quat, warm):
            data = env.physics.init(
                qpos,
                qvel,
                act=act if act.shape[-1] else None,
                mocap_pos=mocap_pos if mocap_pos.shape[0] else None,
                mocap_quat=mocap_quat if mocap_quat.shape[0] else None,
            )
            values = {"qacc_warmstart": jnp.asarray(warm, jnp.float32)}
            native = physics._mjx_write(data.native, values)
            data = physics._mjx_view(native, data.ncon, data.model_fields)
            return env.State(data=env.physics.detach(data))

        return jax.vmap(start)

    nq, nv = ref["qpos"].shape[-1], ref["qvel"].shape[-1]
    scale_q = np.maximum(ref["qpos_t"].reshape(-1, nq).std(0), FLOOR)
    scale_v = np.maximum(ref["qvel_t"].reshape(-1, nv).std(0), FLOOR)
    scale_o = np.maximum(ref["obs"].reshape(-1, ref["obs"].shape[-1]).std(0), FLOOR)

    def error(q, v, rq, rv):
        e = np.maximum(
            (np.abs(q - rq) / scale_q).max(-1, initial=0), (np.abs(v - rv) / scale_v).max(-1)
        )
        return np.where(np.isfinite(e), e, np.inf)

    # Open loop: every seed from dm_control's start under dm_control's actions.
    env = env_for(seeds)
    start, step = starter(env), jax.vmap(env.step, in_axes=(None, 0, 0))

    @jax.jit
    def trajectory(q, v, a, mp, mq, w, acts):
        def body(state, act):
            out, state = step(key, act, state)
            d = state.data
            return state, (d.qpos, d.qvel, out.rew, d.ncon)

        return jax.lax.scan(body, start(q, v, a, mp, mq, w), acts)[1]

    inputs = [ref[k] for k in ("qpos", "qvel", "act0", "mocap_pos", "mocap_quat", "warmstart")]
    records = trajectory(*inputs, np.swapaxes(ref["act"], 0, 1))
    qpos, qvel, rew, ncon = (np.swapaxes(np.asarray(x, float), 0, 1) for x in records)
    traj = error(qpos, qvel, ref["qpos_t"], ref["qvel_t"])
    crossed = traj > 0.01
    first = np.where(crossed.any(1), crossed.argmax(1) + 1, steps + 1)

    # Single steps: from each of dm_control's states with its warm start and action.
    def before(start_key: str, path_key: str) -> np.ndarray:
        prev = np.concatenate([ref[start_key][:, None], ref[path_key][:, :-1]], axis=1)
        return prev.reshape(seeds * steps, *prev.shape[2:])

    def tiled(k: str) -> np.ndarray:
        return np.repeat(ref[k], steps, axis=0)

    flat = [
        before("qpos", "qpos_t"),
        before("qvel", "qvel_t"),
        before("act0", "act_t"),
        tiled("mocap_pos"),
        tiled("mocap_quat"),
        before("warmstart", "warmstart_t"),
        ref["act"].reshape(seeds * steps, -1),
    ]
    count = seeds * steps
    chunk = min(CHUNK, count)
    env1 = env_for(chunk)
    start1, step1 = starter(env1), jax.vmap(env1.step, in_axes=(None, 0, 0))

    @jax.jit
    def one_step(q, v, a, mp, mq, w, act):
        out, state = step1(key, act, start1(q, v, a, mp, mq, w))
        return state.data.qpos, state.data.qvel, out.rew, out.nobs

    pieces = []
    for lo in range(0, count, chunk):
        index = np.minimum(np.arange(lo, lo + chunk), count - 1)
        pieces.append([np.asarray(x, float) for x in one_step(*(x[index] for x in flat))])
    q1, v1, r1, o1 = (np.concatenate(p)[:count] for p in zip(*pieces, strict=True))
    next_q = ref["qpos_t"].reshape(count, nq)
    next_v = ref["qvel_t"].reshape(count, nv)
    single = error(q1, v1, next_q, next_v)
    obs = (np.abs(o1 - ref["obs"].reshape(count, -1)) / scale_o).max(-1)
    floor = error(
        next_q.astype(np.float32).astype(float), next_v.astype(np.float32).astype(float),
        next_q, next_v,
    )  # fmt: skip
    finite = all(np.isfinite(x).all() for x in (qpos, qvel, rew, q1, v1, r1, o1))

    def at(t: int, err: np.ndarray = traj) -> str:
        return f"{np.median(err[:, t - 1]):.3g}" if t <= steps else ""

    chaos = error(ref["chaos_q"], ref["chaos_v"], ref["qpos_t"], ref["qvel_t"])
    crossed = chaos > 0.01
    chaos_first = np.where(crossed.any(1), crossed.argmax(1) + 1, steps + 1)
    mj_model = env.physics.mj_model

    def column(k: int) -> str:
        """Name of column ``k`` of qpos then qvel."""
        if k < nq:
            joint = int(np.searchsorted(mj_model.jnt_qposadr, k, side="right") - 1)
            return f"qpos[{k}] {mj_model.joint(joint).name}"
        joint = int(mj_model.dof_jntid[k - nq])
        return f"qvel[{k - nq}] {mj_model.joint(joint).name}"

    def per_column(q, v, rq, rv) -> np.ndarray:
        return np.concatenate([np.abs(q - rq) / scale_q, np.abs(v - rv) / scale_v], axis=-1)

    at_step1 = np.median(
        per_column(qpos[:, 0], qvel[:, 0], ref["qpos_t"][:, 0], ref["qvel_t"][:, 0]), 0
    )
    worst = int(np.argmax(single))
    cols = per_column(q1[worst], v1[worst], next_q[worst], next_v[worst])

    return {
        "task": name,
        "seeds": seeds,
        "steps": steps,
        "f32_floor": f"{floor.max():.3g}",
        "one_step_median": f"{np.median(single):.3g}",
        "one_step_max": f"{single.max():.3g}",
        "rew_one_step_max": f"{np.abs(r1 - ref['rew'].reshape(count)).max():.3g}",
        "obs_one_step_max": f"{np.max(obs):.3g}",
        "err_1": at(1),
        "err_10": at(10),
        "err_100": at(100),
        "err_1000": at(1000),
        "steps_to_1pct": f"{np.median(first):.0f}",
        "ret_dmc": f"{ref['rew'].sum(1).mean():.2f}",
        "ret_warp": f"{rew.sum(1).mean():.2f}",
        "c64_err_100": at(100, chaos),
        "c64_err_1000": at(1000, chaos),
        "c64_steps_to_1pct": f"{np.median(chaos_first):.0f}",
        "one_step_frac_1pct": f"{(single > 0.01).mean():.4f}",
        "worst_at_step1": f"{column(int(np.argmax(at_step1)))} {at_step1.max():.3g}",
        "worst_one_step": f"{column(int(np.argmax(cols)))} t={worst % steps} {cols.max():.3g}",
        "ncon_dmc_max": int(ref["ncon"].max()),
        "ncon_warp_max": int(ncon.max()),
        "naconmax_per_world": per_world,
        "njmax": njmax,
        "finite": finite,
    }


def warp_one(name: str, index: int) -> None:
    """One task in this process: running several MjxWarp environments one after another
    in a process fails some first calls with Warp's "unknown stream"."""
    start = time.perf_counter()
    try:
        row = warp_task(name)
    except Exception as error:  # noqa: BLE001
        row = {"task": name, "note": f"{type(error).__name__}: {error}"[:200]}
    row["note"] = str(row.get("note", "")).replace("\n", " ")
    row["wall_s"] = f"{time.perf_counter() - start:.0f}"
    append(OUT / f"warp_error_{index}.csv", WARP_FIELDS, row)
    print(row, flush=True)


def warp(index: int, count: int) -> None:
    import subprocess

    for name, _, _ in tasks("MjxWarp")[index::count]:
        if not file_of(name).exists():
            append(
                OUT / f"warp_error_{index}.csv", WARP_FIELDS, {"task": name, "note": "no reference"}
            )
            continue
        done = subprocess.run([sys.executable, __file__, "warp_one", name, str(index)])
        if done.returncode:
            row = {"task": name, "note": f"exit code {done.returncode}"}
            append(OUT / f"warp_error_{index}.csv", WARP_FIELDS, row)


# Speed --------------------------------------------------------------------------------------


def dmc_speed() -> None:
    import dmc_reference  # ty: ignore[unresolved-import]

    suite = dmc_reference._suite()
    envs = {}
    for name, domain, task in tasks():
        env = suite.load(domain, task, task_kwargs={"random": 0, "time_limit": math.inf})
        spec = env.action_spec()
        low, high = np.maximum(spec.minimum, -1), np.minimum(spec.maximum, 1)
        acts = np.random.default_rng(0).uniform(low, high, (DMC_SPEED_STEPS, *spec.shape))
        envs[name] = (env, acts)
    samples: dict[str, list[float]] = {n: [] for n in envs}
    fields = ["task", "steps", "ms_per_step", "env_steps_per_s", "rounds"]
    for r in range(ROUNDS):
        for name, (env, acts) in envs.items():
            env.reset()
            start = time.perf_counter()
            for act in acts:
                env.step(act)
            samples[name].append(time.perf_counter() - start)
        rows = []
        for name, times in samples.items():
            median = statistics.median(times)
            rows.append({
                "task": name,
                "steps": DMC_SPEED_STEPS,
                "ms_per_step": f"{1000 * median / DMC_SPEED_STEPS:.4f}",
                "env_steps_per_s": f"{DMC_SPEED_STEPS / median:.0f}",
                "rounds": len(times),
            })  # fmt: skip
        write(OUT / "dmc_speed.csv", fields, rows)
        print(f"round {r} done", flush=True)


@functools.cache
def cpu_runner(name: str):
    import jax
    import jax.numpy as jnp

    import mjnax.env
    from mjnax.env import physics
    from mjnax.env.env import Box

    env = mjnax.env.make(name, backend=physics.Mujoco)
    space = env.spec.act
    assert isinstance(space, Box)
    shape, low, high = space.shape, np.maximum(space.low, -1.0), np.minimum(space.high, 1.0)

    def init(key):
        return jax.vmap(env.init)(jax.random.split(key, WORLDS))

    def rollout(key, state):
        def body(state, k):
            ka, ks = jax.random.split(k)
            act = jax.random.uniform(ka, (WORLDS, *shape), minval=low, maxval=high)
            out, state = jax.vmap(env.step)(jax.random.split(ks, WORLDS), act, state)
            return state, jnp.isfinite(out.nobs).all() & jnp.isfinite(out.rew).all()

        state, finite = jax.lax.scan(body, state, jax.random.split(key, CPU_STEPS))
        return state, finite.all()

    return jax.jit(init), jax.jit(rollout, donate_argnums=1)


def cpu_compile(index: int, count: int) -> None:
    import jax

    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    key = jax.random.key(0)
    for name, _, _ in tasks()[index::count]:
        start = time.perf_counter()
        try:
            init, rollout = cpu_runner(name)
            rollout.lower(key, jax.eval_shape(init, key)).compile()
            init.lower(key).compile()
            print(f"compiled {name} in {time.perf_counter() - start:.0f} s", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"failed {name}: {type(error).__name__}: {error}"[:300], flush=True)


def cpu_measure() -> None:
    import jax

    from mjnax.env import native

    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    key = jax.random.key(0)
    loads: dict[str, float] = {}
    notes: dict[str, str] = {}
    for name, _, _ in tasks():
        start = time.perf_counter()
        try:
            init, rollout = cpu_runner(name)
            jax.block_until_ready(rollout(key, init(key)))
            loads[name] = time.perf_counter() - start
        except Exception as error:  # noqa: BLE001
            notes[name] = f"{type(error).__name__}: {error}"[:200].replace("\n", " ")
    threads = native.threads()  # fixed at the first call into the ffi
    print(f"usable cpus {usable_cpus()}, ffi threads {threads}, worlds {WORLDS}", flush=True)
    samples: dict[str, list[float]] = {n: [] for n in loads}
    finite: dict[str, bool] = dict.fromkeys(loads, True)
    fields = ["task", "worlds", "steps", "threads", "load_s", "ms_per_step", "env_steps_per_s",
              "rounds", "note"]  # fmt: skip
    for r in range(ROUNDS):
        for name in loads:
            init, rollout = cpu_runner(name)
            state = jax.block_until_ready(init(key))
            start = time.perf_counter()
            _, ok = jax.block_until_ready(rollout(key, state))
            samples[name].append(time.perf_counter() - start)
            finite[name] &= bool(ok)
        rows = []
        for name, _, _ in tasks():
            if name not in loads:
                rows.append({"task": name, "note": notes.get(name, "")})
                continue
            median = statistics.median(samples[name])
            rows.append({
                "task": name, "worlds": WORLDS, "steps": CPU_STEPS, "threads": threads,
                "load_s": f"{loads[name]:.1f}", "ms_per_step": f"{1000 * median / CPU_STEPS:.3f}",
                "env_steps_per_s": f"{WORLDS * CPU_STEPS / median:.0f}",
                "rounds": len(samples[name]), "note": "finite" if finite[name] else "NOT FINITE",
            })  # fmt: skip
        write(OUT / "cpu_speed.csv", fields, rows)
        print(f"round {r} done", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    command, *args = sys.argv[1:]
    commands = {
        "refs": refs,
        "warp": warp,
        "warp_one": warp_one,
        "dmc_speed": dmc_speed,
        "cpu_compile": cpu_compile,
        "cpu_measure": cpu_measure,
    }
    commands[command](*(int(a) if a.isdigit() else a for a in args))  # ty: ignore[invalid-argument-type]
