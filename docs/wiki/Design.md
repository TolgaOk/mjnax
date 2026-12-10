# Design

mjnax provides MuJoCo environments and offline datasets as JAX components. Every environment runs on MJX inside `jit`, `vmap`, and `scan`. Every dataset loads as JAX arrays and names the environment on which it was recorded.

## Principles

1. **A name is a parity claim.** The prefix of an environment or dataset name is the source whose published implementation it reproduces, such as `gymnasium/Hopper-v5` or `dmc/walker-walk`. A family receives its prefix only after float64 parity tests pass against the pinned reference.
2. **Backends and tasks are separate components.**
   - A physics backend advances a MuJoCo model and returns a backend-independent data view.
   - A task defines its control rate, action-to-control map, observations, rewards, terminations, and resets as functions of that view. Tasks never step physics.
   - `Env` composes a backend and a task behind `init`, `reset`, `step`, and `obs`.
3. **Episode boundaries belong to the caller.** Environments never reset automatically and never truncate. The `Spec` of each environment declares its episode limit.
4. **Datasets are arrays, not samplers.** A `Dataset` holds transitions, episode boundaries, and provenance. Sampling, replay, and relabeling strategies belong to the consuming library.
5. **Pinned references.** Runtime dependencies and reference implementations are pinned to exact versions. Datasets are pinned by URL and checksum.

## Components

| Component | Role |
| --- | --- |
| Physics backend | `init(qpos, qvel)` and `step(data, ctrl, nstep)` on a host `MjModel`. `Mjx` runs MJX's JAX implementation, `MjxWarp` its Warp implementation in float32, and `Mujoco` runs C MuJoCo through `jax.pure_callback` as the reference. Engine options, such as computing `cfrc_ext` after each step and buffer capacities, belong to the backend. |
| `physics.Data` | Backend-independent view of positions, velocities, frames, inertias, forces, and sensors, with a backend payload. |
| Task | Declares `frame_skip` and implements `reset`, `ctrl`, `obs`, `reward`, and `term` for one family of MDPs. |
| `Env` | Composes a backend and a task. Its `State` holds the physics data; its `Step` holds `nobs`, `rew`, `term`, and `trun`. |
| `Spec` | Host metadata: observation and action spaces as pytrees of `Box` leaves, control timestep, and episode limit. |
| Recipe | Frozen dataclass of an environment's configuration whose `build()` returns the `Env`. |
| `make` | Replaces fields of a registered recipe and builds it. |
| `Dataset` | Transitions, episode starts, the paired environment name, score normalization, and provenance. |

## Layout

Environment code lives in `mjnax/env/`: `env.py` defines the components and protocols, `physics.py` the backends, `registry.py` the names, and one module per family holds its tasks and recipes. Backends stay inside `mjnax/env/` until another part of the library needs them.

## Reference rule

For every family:

1. The **reference** is the implementation used by the source paper, pinned exactly.
2. A **candidate** is the most recent maintained JAX or MJX implementation, if one exists.
3. Parity tests compare the candidate with the reference in float64. A family uses the candidate only where the tests show the same observations, rewards, terminations, and reset distributions; otherwise it is ported from the reference.
4. Reference implementations run in isolated pinned environments under `scripts/reference/`. They record golden trajectories, and the test suite compares mjnax against these recordings.

MuJoCo is pinned to 3.15.0, the latest release in which MJX and C MuJoCo contacts agree for the supported families.

## Scope of 0.2.0

| Prefix | Reference | Content |
| --- | --- | --- |
| `classic/` | none | Pendulum and cart-pole tasks with continuous and discretized variants. |
| `gymnasium/` | Gymnasium MuJoCo v5 | The eleven v5 tasks. |
| `dmc/` | dm_control | Control Suite domains. |
| `urlb/` | URLB | Domains and tasks required by ExORL. |
| `ogbench/` | OGBench | Maze locomotion environments. |

| Dataset prefix | Content | Paired environments |
| --- | --- | --- |
| `minari/` | `mujoco/*` and `D4RL/*` namespaces | `gymnasium/` |
| `d4rl/` | Original Gym-MuJoCo locomotion datasets | Documented separately |
| `exorl/` | Reward-free exploratory data with physics states | `urlb/` |
| `ogbench/` | Goal-conditioned datasets | `ogbench/` |
| `rlu/` | RL Unplugged Control Suite | `dmc/` |

## Verification

Separating backends from tasks splits parity into two independent checks.

- **Task parity:** a task on the `Mujoco` backend reproduces the reference implementation, which runs on the same engine, to floating-point rounding. Any larger difference is an error in the task.
- **Backend fidelity:** the same task on an MJX backend and on the `Mujoco` backend differ only by the physics implementation. This difference is measured once per backend and model. On a box and a sphere dropped onto a plane for 40 steps, `Mjx` matches `Mujoco` to 5e-10 in float64 in positions and contact forces; `MjxWarp`, which is float32 only, matches to 1e-3, the same order as `Mjx` in float32.
- Reset noise matches the reference distribution.
- **Replay consistency:** replaying a dataset's actions from its recorded state reproduces its observations and rewards.
- **Throughput:** steps per second per environment on CPU and GPU for each MJX backend.
