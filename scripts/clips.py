"""Export the scene and motion of each clip in ``docs/clips``, for a renderer.

Each clip gets a directory with ``scene.xml``, the themed model with its scenery and
view camera, next to the files it was given, such as meshes; ``motion.parquet``, the time, positions, velocities, and mocap poses of
each control step; and ``meta.json``, the env, the motion's source, the camera, and a
label to show with the clip.

Examples:
    Export every clip::

        uv run --group scripts python scripts/clips.py all --out dev/clips

    Export the DeepMind Control Suite clips, or some of them::

        uv run --group scripts python scripts/clips.py dmc --tasks CartpoleSwingup DogRun

    Export one clip with a farther camera and a later start::

        uv run --group scripts python scripts/clips.py d4rl-ant --view.distance 5 --motion.start 900

    List the clips, with their descriptions::

        uv run --group scripts python scripts/clips.py --help
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Protocol

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro
from mujoco import _constants as constants
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _structs as structs

import mjnax.data
import mjnax.env
from mjnax.data import d4rl
from mjnax.env import dmc, physics
from mjnax.env import env as env_api
from mjnax.env.physics import spec_of
from mjnax.viz import Horizon, Lanes, Orbit, Theme


class Motion(Protocol):
    """Where the motion of a clip comes from."""

    @property
    def source(self) -> str:
        """Description of the source, for the clip's metadata."""
        ...

    def states(self, env: str, dt: float, steps: int) -> dict[str, np.ndarray]:
        """Arrays of up to ``steps`` control steps of ``dt`` of an env, such as ``qpos``,
        and the ``hfield_data`` of the episode where its env draws terrain."""
        ...


def _with_terrain(mj_model: structs.MjModel, hfield_data: np.ndarray) -> structs.MjModel:
    """A copy of a model compiled by mjnax whose height fields hold ``hfield_data``, the
    terrain of an episode, laid out as ``mjModel.hfield_data``."""
    spec = spec_of(mj_model)
    for index, hfield in enumerate(spec.hfields):
        start = mj_model.hfield_adr[index]
        size = mj_model.hfield_nrow[index] * mj_model.hfield_ncol[index]
        hfield.userdata = hfield_data[start : start + size].tolist()
    return physics.compile_model(spec)


@dataclasses.dataclass(frozen=True)
class D4rl:
    """Control steps of a D4RL episode from a step on, whose positions and velocities
    D4RL stores in ``infos``."""

    dataset: str
    episode: int = 0
    start: int = 0

    @property
    def source(self) -> str:
        return self.dataset

    def states(self, env: str, dt: float, steps: int) -> dict[str, np.ndarray]:
        begin, end = mjnax.data.load(self.dataset).traj[self.episode]
        window = slice(begin + self.start, min(begin + self.start + steps, end))
        recipe = mjnax.data.recipe(self.dataset)
        assert isinstance(recipe, d4rl.Recipe)
        with h5py.File(mjnax.data.cache_dir() / "d4rl" / recipe.url.rsplit("/", 1)[-1]) as f:
            return {"qpos": f["infos/qpos"][window], "qvel": f["infos/qvel"][window]}


@dataclasses.dataclass(frozen=True)
class Minari:
    """Control steps of a Minari episode from a step on, whose observations ``decode``
    turns into positions and velocities."""

    dataset: str
    episode: int = 0
    start: int = 0

    @property
    def source(self) -> str:
        return self.dataset

    def states(self, env: str, dt: float, steps: int) -> dict[str, np.ndarray]:
        dataset = mjnax.data.load(self.dataset)
        begin, end = dataset.traj[self.episode]
        obs = dataset.data.obs[begin + self.start : min(begin + self.start + steps, end)]
        mj_model = mjnax.env.recipe(env).mj_model
        qpos, qvel = np.zeros((len(obs), mj_model.nq)), np.zeros((len(obs), mj_model.nv))
        self.decode(obs, qpos, qvel, dt)
        return {"qpos": qpos, "qvel": qvel}

    def decode(self, obs: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, dt: float) -> None:
        """Fill positions and velocities from observations."""
        raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class MinariLocomotion(Minari):
    """Minari locomotion: observations hold the positions without the first ``hidden``
    root coordinates, then the velocities; the hidden positions integrate the velocity."""

    hidden: int = 1

    def decode(self, obs: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, dt: float) -> None:
        shown = qpos.shape[1] - self.hidden
        qpos[:, self.hidden :], qvel[:] = obs[:, :shown], obs[:, shown : shown + qvel.shape[1]]
        qpos[:, : self.hidden] = np.cumsum(qvel[:, : self.hidden], 0) * dt


@dataclasses.dataclass(frozen=True)
class PusherObs(Minari):
    """Minari Pusher: observations hold the arm's positions and velocities, then the
    fingertip's, cylinder's, and goal's positions; their slide joints start at ``base``."""

    base: tuple[float, float] = (-0.05, 0.45)

    def decode(self, obs: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, dt: float) -> None:
        qpos[:, :7], qvel[:, :7] = obs[:, :7], obs[:, 7:14]
        qpos[:, 7:9] = obs[:, [18, 17]] - np.asarray(self.base)
        qpos[:, 9:11] = obs[:, [21, 20]] - np.asarray(self.base)


@dataclasses.dataclass(frozen=True)
class Random:
    """Control steps of a rollout under smooth random actions, within [-1, 1] where the
    actions are unbounded."""

    seed: int = 0

    @property
    def source(self) -> str:
        return f"random actions, seed {self.seed}"

    def states(self, env: str, dt: float, steps: int) -> dict[str, np.ndarray]:
        environment = mjnax.env.make(env, backend=physics.Mujoco)
        step = jax.jit(environment.step)
        key = jax.random.key(self.seed)
        _, state = environment.reset(key, environment.init(key))
        space = environment.spec.act
        assert isinstance(space, env_api.Box)
        lo, hi = (np.broadcast_to(bound, space.shape) for bound in (space.low, space.high))
        # Within [-1, 1] where the actions are unbounded, as LQR's are.
        lo, hi = (
            np.where(lo <= -constants.mjMAXVAL, -1.0, lo),
            np.where(hi >= constants.mjMAXVAL, 1.0, hi),
        )
        rng = np.random.default_rng(self.seed)
        act, rows = np.zeros(space.shape), []
        for _ in range(steps):
            act = np.clip(0.9 * act + 0.3 * rng.uniform(lo, hi), lo, hi)
            _, state = step(key, jnp.asarray(act), state)
            data = state.data
            rows.append(
                [np.asarray(x) for x in (data.qpos, data.qvel, data.mocap_pos, data.mocap_quat)]
            )
        names = ("qpos", "qvel", "mocap_pos", "mocap_quat")
        states = {
            name: np.stack(column)
            for name, column in zip(names, zip(*rows, strict=True), strict=True)
        }
        if "hfield_data" in state.data.model_fields:  # terrain drawn for the episode
            states["hfield_data"] = np.asarray(state.data.model_fields["hfield_data"])
        return states


@dataclasses.dataclass(frozen=True)
class Named:
    """A camera of the model, by name."""

    name: str

    def apply(self, mj_model: structs.MjModel, /) -> structs.MjModel:
        return mj_model


@dataclasses.dataclass(frozen=True)
class Clip:
    """A clip in ``docs/clips``: its env, motion, view, label, and the width of lanes along
    +x, if any, and where and how long to export it.

    Attributes:
        name: Name of the clip's directory.
        env: Registered env.
        motion: Where the motion comes from.
        view: The camera to watch through: one added, or one of the model's.
        label: Text to show with the clip, such as its source.
        lanes: Width of lanes along +x, or ``None`` for no lanes.
        ground: Height of the ground, on which the lanes lie.
        key_light: Whether to add the theme's key light, for a model without lights.
        out: Directory of the clips' directories.
        seconds: Length of the clip.
        dt: Control step, for an env that cannot be built here; ``None`` builds the env
            to read it.
    """

    name: str
    env: str
    motion: Motion
    view: Orbit | Named
    label: str
    lanes: float | None = None
    ground: float = 0.0
    key_light: bool = False
    out: Path = Path("dev/clips")
    seconds: float = 5.0
    dt: float | None = None

    def export(self) -> Path:
        """Write the scene, motion, and metadata of the clip; return its directory."""
        dt = self.dt
        if dt is None:
            dt = mjnax.env.make(self.env, backend=physics.Mujoco).spec.dt
        mj_model = mjnax.env.recipe(self.env).mj_model
        steps = round(self.seconds / dt)
        motion = self.motion.states(self.env, dt, steps)
        if "hfield_data" in motion:
            mj_model = _with_terrain(mj_model, motion.pop("hfield_data"))
        theme = Theme.load()
        components = [theme, Horizon(), theme.light if self.key_light else None]
        if self.lanes is not None:
            mj_data, root = structs.MjData(mj_model), []
            for qpos in motion["qpos"]:
                mj_data.qpos[:] = qpos
                functions.mj_kinematics(mj_model, mj_data)
                root.append(mj_data.xpos[1, :2].copy())
            components.append(Lanes.fit(np.array(root), self.lanes, 0.0, height=self.ground))
        components.append(self.view)
        scene = mj_model
        for component in components:
            if component is not None:
                scene = component.apply(scene)
        folder = self.out / self.name
        folder.mkdir(parents=True, exist_ok=True)
        spec = spec_of(scene)
        (folder / "scene.xml").write_text(spec.to_xml())
        for asset, content in spec.assets.items():  # files the model was given, such as meshes
            (folder / asset).parent.mkdir(parents=True, exist_ok=True)
            (folder / asset).write_bytes(content)
        columns = {"time": pa.array(np.arange(len(motion["qpos"])) * dt)}
        for name, array in motion.items():
            if not np.size(array):
                continue
            flat = np.asarray(array, np.float32).reshape(len(array), -1)
            columns[name] = pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), flat.shape[1])
        pq.write_table(pa.table(columns), folder / "motion.parquet")
        meta = {
            "version": 1,
            "env": self.env,
            "source": self.motion.source,
            "dt": dt,
            "camera": self.view.name,
            "label": self.label,
            "joints": [
                {
                    "name": mj_model.joint(j).name,
                    "type": enums.mjtJoint(mj_model.jnt_type[j]).name,
                    "qposadr": int(mj_model.jnt_qposadr[j]),
                }
                for j in range(mj_model.njnt)
            ],
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return folder


@dataclasses.dataclass(frozen=True)
class MinariHumanoid(Clip):
    """Minari expert Humanoid, from step 150."""

    name: str = "minari_humanoid-expert-v0"
    env: str = "gymnasium/Humanoid-v5"
    motion: MinariLocomotion = MinariLocomotion("minari/humanoid-expert-v0", start=150, hidden=2)
    view: Orbit = Orbit("torso", distance=3.8, azimuth=90.0, elevation=-12.0)
    label: str = "Minari/humanoid-expert-v0"
    lanes: float = 1.0


@dataclasses.dataclass(frozen=True)
class MinariPusher(Clip):
    """Minari expert Pusher."""

    name: str = "minari_pusher-expert-v0"
    env: str = "gymnasium/Pusher-v5"
    motion: PusherObs = PusherObs("minari/pusher-expert-v0")
    view: Orbit = Orbit((0.2, -0.2, -0.25), distance=2.4, azimuth=160.0, elevation=-30.0)
    label: str = "Minari/pusher-expert-v0"


@dataclasses.dataclass(frozen=True)
class MinariHopper(Clip):
    """Minari expert Hopper, from step 150."""

    name: str = "minari_hopper-expert-v0"
    env: str = "gymnasium/Hopper-v5"
    motion: MinariLocomotion = MinariLocomotion("minari/hopper-expert-v0", start=150, hidden=1)
    view: Orbit = Orbit("torso", distance=3.2, azimuth=90.0, elevation=-12.0)
    label: str = "Minari/hopper-expert-v0"
    lanes: float = 0.6


@dataclasses.dataclass(frozen=True)
class D4rlAnt(Clip):
    """D4RL expert Ant, the straightest 5 s of episode 19. From MuJoCo 4.0 on, its env
    builds only on the MuJoCo 2.1.0 engine, so its control step is given."""

    name: str = "d4rl_ant-expert-v2"
    env: str = "gym/Ant-v2"
    motion: D4rl = D4rl("d4rl/ant-expert-v2", episode=19, start=800)
    view: Orbit = Orbit("torso", distance=4.0, azimuth=90.0, elevation=-25.0)
    label: str = "D4RL/ant-expert-v2"
    lanes: float = 2.2
    dt: float = 0.05


@dataclasses.dataclass(frozen=True)
class D4rlHalfCheetah(Clip):
    """D4RL expert HalfCheetah, from step 150."""

    name: str = "d4rl_halfcheetah-expert-v2"
    env: str = "gym/HalfCheetah-v2"
    motion: D4rl = D4rl("d4rl/halfcheetah-expert-v2", start=150)
    view: Orbit = Orbit("torso", distance=3.2, azimuth=90.0, elevation=-15.0)
    label: str = "D4RL/halfcheetah-expert-v2"
    lanes: float = 0.6


@dataclasses.dataclass(frozen=True)
class D4rlWalker2d(Clip):
    """D4RL expert Walker2d, from step 150."""

    name: str = "d4rl_walker2d-expert-v2"
    env: str = "gym/Walker2d-v2"
    motion: D4rl = D4rl("d4rl/walker2d-expert-v2", start=150)
    view: Orbit = Orbit("torso", distance=3.2, azimuth=90.0, elevation=-12.0)
    label: str = "D4RL/walker2d-expert-v2"
    lanes: float = 0.6


@dataclasses.dataclass(frozen=True)
class PlaygroundFingerTurnHard(Clip):
    """Playground FingerTurnHard under random actions."""

    name: str = "playground_FingerTurnHard"
    env: str = "playground/FingerTurnHard"
    motion: Random = Random(seed=0)
    view: Named = Named("cam0")
    label: str = "Playground/FingerTurnHard"


@dataclasses.dataclass(frozen=True)
class PlaygroundBallInCup(Clip):
    """Playground BallInCup under random actions."""

    name: str = "playground_BallInCup"
    env: str = "playground/BallInCup"
    motion: Random = Random(seed=0)
    view: Named = Named("cam0")
    label: str = "Playground/BallInCup"


@dataclasses.dataclass(frozen=True)
class PlaygroundFishSwim(Clip):
    """Playground FishSwim under random actions."""

    name: str = "playground_FishSwim"
    env: str = "playground/FishSwim"
    motion: Random = Random(seed=0)
    view: Orbit = Orbit("torso", distance=0.6, azimuth=120.0, elevation=-30.0)
    label: str = "Playground/FishSwim"


@dataclasses.dataclass(frozen=True)
class GymnasiumInvertedDoublePendulum(Clip):
    """Gymnasium InvertedDoublePendulum under random actions."""

    name: str = "gymnasium_InvertedDoublePendulum-v5"
    env: str = "gymnasium/InvertedDoublePendulum-v5"
    motion: Random = Random(seed=0)
    view: Orbit = Orbit((0.0, 0.0, 0.3), distance=3.0, azimuth=90.0, elevation=-25.0)
    label: str = "Gymnasium/InvertedDoublePendulum-v5"
    key_light: bool = True


@dataclasses.dataclass(frozen=True)
class GymnasiumSwimmer(Clip):
    """Gymnasium Swimmer under random actions."""

    name: str = "gymnasium_Swimmer-v5"
    env: str = "gymnasium/Swimmer-v5"
    motion: Random = Random(seed=0)
    view: Named = Named("track")
    label: str = "Gymnasium/Swimmer-v5"
    lanes: float = 2.6
    ground: float = -0.1


@dataclasses.dataclass(frozen=True)
class GymnasiumHumanoidStandup(Clip):
    """Gymnasium HumanoidStandup under random actions."""

    name: str = "gymnasium_HumanoidStandup-v5"
    env: str = "gymnasium/HumanoidStandup-v5"
    motion: Random = Random(seed=0)
    view: Orbit = Orbit("torso", distance=3.2, azimuth=90.0, elevation=-20.0)
    label: str = "Gymnasium/HumanoidStandup-v5"


@dataclasses.dataclass(frozen=True)
class DmcView:
    """The view of a DeepMind Control Suite clip, and its lanes, as ``Clip`` takes them."""

    view: Orbit
    lanes: float | None = None


#: The view of each DeepMind Control Suite domain, set as the other clips set theirs: planar
#: systems from the side and a little above, walkers from their torso with lanes, tabletop
#: scenes from above. Tasks whose scene differs from their domain's are in ``DMC_TASK_VIEWS``.
DMC_VIEWS: dict[str, DmcView] = {
    "Acrobot": DmcView(Orbit((0.0, 0.0, 2.0), distance=5.5, elevation=-8.0)),
    "BallInCup": DmcView(Orbit((0.0, 0.0, 0.35), distance=1.2, elevation=-20.0)),
    "Cartpole": DmcView(Orbit("cart", distance=4.0, elevation=-8.0)),
    "Cheetah": DmcView(Orbit("torso", distance=3.2, elevation=-15.0), lanes=0.6),
    "Dog": DmcView(Orbit("torso", distance=2.4, elevation=-15.0), lanes=0.6),
    "Finger": DmcView(Orbit((0.0, 0.0, 0.35), distance=1.4, elevation=-20.0)),
    "Fish": DmcView(Orbit("torso", distance=0.6, azimuth=120.0, elevation=-30.0)),
    "Hopper": DmcView(Orbit("torso", distance=3.2, elevation=-12.0), lanes=0.6),
    "Humanoid": DmcView(Orbit("torso", distance=3.8, elevation=-12.0), lanes=1.0),
    "HumanoidCMU": DmcView(Orbit("root", distance=3.8, elevation=-12.0), lanes=1.0),
    "Lqr": DmcView(Orbit("body_0", distance=4.0, elevation=-75.0)),
    "Manipulator": DmcView(Orbit((0.0, 0.0, 0.4), distance=1.8, elevation=-15.0)),
    "Pendulum": DmcView(Orbit((0.0, 0.0, 0.5), distance=2.0, elevation=-15.0)),
    "PointMass": DmcView(Orbit((0.0, 0.0, 0.0), distance=0.9, elevation=-55.0)),
    "Quadruped": DmcView(Orbit("torso", distance=4.0, elevation=-25.0), lanes=1.6),
    "Reacher": DmcView(Orbit((0.0, 0.0, 0.0), distance=0.9, elevation=-55.0)),
    "Stacker": DmcView(Orbit((0.0, 0.0, 0.4), distance=1.8, elevation=-15.0)),
    "Swimmer": DmcView(Orbit("head", distance=1.6, elevation=-45.0)),
    "Walker": DmcView(Orbit("torso", distance=3.2, elevation=-12.0), lanes=0.6),
}
DMC_TASK_VIEWS: dict[str, DmcView] = {
    "CartpoleTwoPoles": DmcView(Orbit("cart", distance=5.0, elevation=-8.0)),
    "CartpoleThreePoles": DmcView(Orbit("cart", distance=6.5, elevation=-8.0)),
    "QuadrupedEscape": DmcView(Orbit("torso", distance=4.5, elevation=-30.0)),
    "QuadrupedFetch": DmcView(Orbit("torso", distance=5.0, elevation=-35.0)),
    "Swimmer15": DmcView(Orbit("head", distance=2.6, elevation=-45.0)),
}


@dataclasses.dataclass(frozen=True)
class Dmc:
    """DeepMind Control Suite tasks under random actions, one clip each.

    Attributes:
        tasks: Tasks such as ``CartpoleSwingup``; every task if empty.
        out: Directory of the clips' directories.
        seconds: Length of each clip.
    """

    tasks: tuple[str, ...] = ()
    out: Path = Path("dev/clips")
    seconds: float = 5.0

    def clips(self) -> list[Clip]:
        """The clips of the tasks."""
        tasks = self.tasks or tuple(recipe.name.removeprefix("dmc/") for recipe in dmc.RECIPES)
        domains = sorted(DMC_VIEWS, key=len, reverse=True)
        clips = []
        for task in tasks:
            view = (
                DMC_TASK_VIEWS.get(task)
                or DMC_VIEWS[next(d for d in domains if task.startswith(d))]
            )
            clip = Clip(
                name=f"dmc_{task}",
                env=f"dmc/{task}",
                motion=Random(seed=0),
                view=view.view,
                label=f"DMC/{task}",
                lanes=view.lanes,
                out=self.out,
                seconds=self.seconds,
            )
            clips.append(clip)
        return clips

    def export(self) -> Path:
        """Export the clips; return the directory of their directories."""
        for clip in self.clips():
            print(clip.export(), flush=True)
        return self.out


@dataclasses.dataclass(frozen=True)
class All:
    """Every clip.

    Attributes:
        out: Directory of the clips' directories.
        seconds: Length of each clip.
    """

    out: Path = Path("dev/clips")
    seconds: float = 5.0

    def export(self) -> Path:
        """Export every clip; return the directory of their directories."""
        for kind in Clip.__subclasses__():
            print(kind(out=self.out, seconds=self.seconds).export(), flush=True)  # ty: ignore[missing-argument]
        Dmc(out=self.out, seconds=self.seconds).export()
        return self.out


def command(kind: type) -> str:
    """The subcommand of a clip class, such as ``d4rl-half-cheetah``."""
    return re.sub(r"(?<!^)(?=[A-Z])", "-", kind.__name__).lower()


if __name__ == "__main__":
    kinds = {command(kind): kind for kind in Clip.__subclasses__()}
    print(tyro.extras.subcommand_cli_from_dict({"all": All, "dmc": Dmc, **kinds}).export())
