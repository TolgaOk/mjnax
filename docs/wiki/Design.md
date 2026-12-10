# Design

mjnax provides MuJoCo environments and offline datasets as JAX components. Every environment runs on MJX inside `jit`, `vmap`, and `scan`. Every dataset loads as JAX arrays and names the environment on which it was recorded.

## Principles

1. **A name is a parity claim.** The prefix of an environment or dataset name is the source whose published implementation it reproduces, such as `gymnasium/Hopper-v5` or `dmc/walker-walk`. A family receives its prefix only after float64 parity tests pass against the pinned reference.
2. **Physics, task, and environment are separate components.**
   - `Physics` advances MJX dynamics under piecewise-constant control.
   - A task defines observations, rewards, terminations, and resets as functions of physics data.
   - `Env` composes a physics and a task behind `init`, `reset`, `step`, and `obs`.
3. **Episode boundaries belong to the caller.** Environments never reset automatically and never truncate. The `Spec` of each environment declares its episode limit.
4. **Datasets are arrays, not samplers.** A `Dataset` holds transitions, episode boundaries, and provenance. Sampling, replay, and relabeling strategies belong to the consuming library.
5. **Pinned references.** Runtime dependencies and reference implementations are pinned to exact versions. Datasets are pinned by URL and checksum.

## Components

| Component | Role |
| --- | --- |
| `Physics` | Holds the host `MjModel` and the device `mjx.Model`; `init`, `step`, and `forward` MJX data. |
| Task | Implements `reset`, `advance`, `obs`, `reward`, and `term` for one family of MDPs. |
| `Env` | Composes `Physics` and a task. Its `State` holds the task data; its `Step` holds `nobs`, `rew`, `term`, and `trun`. |
| `Spec` | Host metadata: observation and action spaces as pytrees of `Box` leaves, control timestep, and episode limit. |
| Recipe | Frozen dataclass of an environment's configuration whose `build()` returns the `Env`. |
| `make` | Replaces fields of a registered recipe and builds it. |
| `Dataset` | Transitions, episode starts, the paired environment name, score normalization, and provenance. |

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
| `gymnasium/` | Gymnasium 1.4.0 MuJoCo v5 | The eleven v5 tasks, implemented by `gymnasium-mjx` 0.3.0. |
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

- **Parity:** one step from the same physics state reproduces the reference observation, reward, and termination in float64. Reset noise matches the reference distribution.
- **Replay consistency:** replaying a dataset's actions from its recorded state reproduces its observations and rewards.
- **Throughput:** steps per second per environment on CPU and GPU for each MJX backend.

## Family notes

### `gymnasium/`

`gymnasium-mjx` uses Gymnasium's model files and translates its task code. One step from the same state matches Gymnasium 1.4.0 within `1e-8` in float64 for nine tasks. Humanoid and HumanoidStandup request the PGS solver, which MJX does not implement; with C MuJoCo also set to Newton they match within `1e-11`, and with PGS their observations differ by up to `1.2e-4` relative to the largest entry. Reset draws follow Gymnasium's distributions but not its random stream.
