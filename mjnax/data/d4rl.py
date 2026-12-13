"""D4RL locomotion datasets, read from the original D4RL release.

The ``gym_mujoco_v2`` files of D4RL hold one million or more transitions each,
collected on gym 0.23.1's v2 environments with mujoco-py 2.1.2.14 and MuJoCo 2.1.0;
each pairs with the matching ``gym/<Task>-v2`` environment on the MuJoCo 2.1.0 engine,
``env_kwargs={"engine": "2.1.0"}``, which needs the ``engines`` extra on Linux x86_64 or
Windows. On Linux x86_64 that environment reproduces mujoco-py's observations bit for
bit; other platforms match to about 1e-15 per step. Files are downloaded once and
pinned by SHA-256.

The files carry three properties of their own: Hopper and Walker2d record velocities
clipped to ``[-10, 10]`` like their observations, so states with a clipped velocity
cannot be restored exactly; positions are rounded to float32; and Ant's contact
force observations are zero, as mujoco-py 2.1 never computed them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from mjnax.data.dataset import Dataset, Transitions, fetch


@dataclasses.dataclass(frozen=True)
class Recipe:
    """A D4RL ``gym_mujoco_v2`` dataset.

    Attributes:
        name: Qualified name, such as ``"d4rl/hopper-medium-v2"``.
        env: Registered environment of the transitions.
        url: Source URL of the HDF5 file.
        sha256: Hex SHA-256 digest of the file.
        env_kwargs: Settings of ``env`` used in the recording.
    """

    name: str
    env: str
    url: str
    sha256: str
    env_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)

    def load(self, root: Path) -> Dataset[np.ndarray]:
        """Download the file into ``root / "d4rl"`` if needed and read it."""
        path = fetch(self.url, root / "d4rl" / self.url.rsplit("/", 1)[-1], self.sha256)
        with h5py.File(path, "r") as f:
            data = Transitions(
                obs=f["observations"][:],
                act=f["actions"][:],
                nobs=f["next_observations"][:],
                rew=f["rewards"][:],
                term=f["terminals"][:].astype(bool),
                trun=f["timeouts"][:].astype(bool),
            )
            qpos, qvel = f["infos/qpos"][:], f["infos/qvel"][:]
        return Dataset(
            name=self.name,
            env=self.env,
            data=data,
            env_kwargs=dict(self.env_kwargs),
            qpos=qpos,
            qvel=qvel,
        )


@dataclasses.dataclass(frozen=True)
class File:
    """A dataset file and the MuJoCo engine that recorded it.

    Attributes:
        sha256: Hex SHA-256 digest of the file.
        engine: MuJoCo release of the recording.
    """

    sha256: str
    engine: str = "2.1.0"


@dataclasses.dataclass(frozen=True)
class Task:
    """A gym task, its D4RL datasets, and the returns that bound its normalized score.

    Attributes:
        name: Task name in D4RL, such as ``"hopper"``.
        env: Registered environment of the recordings.
        random_return: Return of a random policy, a normalized score of 0.
        expert_return: Return of an expert policy, a normalized score of 100.
        random: File of the ``random-v2`` dataset.
        medium: File of the ``medium-v2`` dataset.
        expert: File of the ``expert-v2`` dataset.
        medium_replay: File of the ``medium-replay-v2`` dataset.
        full_replay: File of the ``full-replay-v2`` dataset.
        medium_expert: File of the ``medium-expert-v2`` dataset.
    """

    name: str
    env: str
    random_return: float
    expert_return: float
    random: File
    medium: File
    expert: File
    medium_replay: File
    full_replay: File
    medium_expert: File

    def files(self) -> tuple[tuple[str, File], ...]:
        """Kind and file of each dataset."""
        kinds = ("random", "medium", "expert", "medium_replay", "full_replay", "medium_expert")
        return tuple((kind.replace("_", "-"), getattr(self, kind)) for kind in kinds)

    def env_kwargs(self, file: File) -> dict[str, Any]:
        """Settings of ``env`` that reproduce a recording."""
        return {"engine": file.engine}


@dataclasses.dataclass(frozen=True)
class Release:
    """The ``gym_mujoco_v2`` release of D4RL.

    Attributes:
        url: Base URL of the files.
        tasks: Tasks of the release.
    """

    url: str
    tasks: tuple[Task, ...]

    def recipes(self) -> tuple[Recipe, ...]:
        """One recipe per dataset."""
        return tuple(
            Recipe(
                name=_name(task, kind),
                env=task.env,
                url=f"{self.url}{task.name}_{kind.replace('-', '_')}-v2.hdf5",
                sha256=file.sha256,
                env_kwargs=task.env_kwargs(file),
            )
            for task in self.tasks
            for kind, file in task.files()
        )

    def task(self, name: str) -> Task:
        """The task of a dataset or of an environment of the release.

        Args:
            name: A dataset, such as ``"d4rl/hopper-medium-v2"``, or an environment,
                such as ``"gym/Hopper-v2"``.

        Raises:
            ValueError: If ``name`` is neither a dataset nor an environment of the release.
        """
        for task in self.tasks:
            if name == task.env or any(name == _name(task, kind) for kind, _ in task.files()):
                return task
        envs = [task.env for task in self.tasks]
        raise ValueError(f"{name!r} is neither a D4RL dataset nor one of its environments {envs}")


def _name(task: Task, kind: str) -> str:
    """Qualified name of a task's dataset of a kind."""
    return f"d4rl/{task.name}-{kind}-v2"


RELEASE = Release(
    url="http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/",
    tasks=(
        Task(
            name="halfcheetah",
            env="gym/HalfCheetah-v2",
            random_return=-280.178953,
            expert_return=12135.0,
            random=File("25407aef85b5d16c0f36b4149341edb4acc6a9e88c1db529b2de19e7464874ba"),
            medium=File("41324e8487a9556d8cfa4538827f8937f4d63dae3030825ebc9f3a726ed08ca0"),
            expert=File("d9fe53bb994eb1e20a99b4fa3412cd76a1bb7966a7ff55e0fcbdd6081bd2965f"),
            medium_replay=File("48d494a4770c11f48260736dec090b78bdca8375647ed4d24bfa5b6610c7f683"),
            full_replay=File("27fdf7ea86e5a2cbd24d611ae9e703c86ec2e8e52823abc69dd9af6afb3a36c0"),
            medium_expert=File("015db75dae5bbe8e94029b71fa0bafc2073365df0c94744e71031189f3f79c06"),
        ),
        Task(
            name="hopper",
            env="gym/Hopper-v2",
            random_return=-20.272305,
            expert_return=3234.3,
            random=File("63103ef7059db4c0819bd054f4e83ff339030b50bcdb46bdbe50385f234b5054"),
            medium=File("5bdf1bc4a713c82941de44633df669b36c89850b652a25985166796d25cf71a0"),
            expert=File("01aa219a5f8eea5e639eccdc636ec2bf40e317159a95cf4bf6e985f16909941b"),
            medium_replay=File("e121c5f7c9857a307baa9edc6a2c3b48e85fedb9ac316ecddd0f48ca7ef4e39b"),
            full_replay=File("56baf95963c51c1e964049a974566c50ba80f289390565523e60c0ba83e0982e"),
            medium_expert=File("9d51ad87f8c905be3880d84c6140bcdb7fbf39a19e046a237f238ba34fec9e26"),
        ),
        Task(
            name="walker2d",
            env="gym/Walker2d-v2",
            random_return=1.629008,
            expert_return=4592.3,
            random=File("4e863bb6090cf4a461548bd470564b32f1ae5b32ef3085f816b2ede7f092e7fa"),
            medium=File("cf00f43add04c17fdfc2958dd581dea0851b2e5bedbe6fda073758a8f841aeda"),
            expert=File("2985dc3d436a8baa10e8f43f946fe1d7c6337a4e4fbc65def70618093b18c59a"),
            medium_replay=File("e75de96a4f77acf7d4e0d6fdf0d7ccb177c26c44bb4388e4fd99f543ccfa18db"),
            full_replay=File("f2720f9d27b2acef6ec9a7d9ad3b80b6c2078ad4467cee668a81e3b3c80bcf2a"),
            medium_expert=File("6b8d7f868c45bbaedf460be797fb7271b46dee6ebe45fe7a64319f2005b59a04"),
        ),
        Task(
            name="ant",
            env="gym/Ant-v2",
            random_return=-325.6,
            expert_return=3879.7,
            random=File("93cc10893eed2b8e17f81d1aa51dc23d27c5ca101a3804249f6bd038c6f06055"),
            medium=File("461c03b9f70f40d66b47608a92965e4ef3642bd9cdb1320d10acc92754167137"),
            expert=File("fa22531ca79ea051006fa48bb652120d2e12c813919c530369a03c2688311b0f"),
            medium_replay=File("844c4e5743ef51091f2106a3570b257fb149032c4743f8a5f02f40adc3b42a46"),
            full_replay=File("b95b0a7f34b1d5d1bedfded0f8e9cfc508b59de83cd4cbfb65b18dbd5056f26c"),
            medium_expert=File("8cfb64e62d8944b5d9dada5f0cfc13a295fafe0c6ba58b778e32ebf16c95aef1"),
        ),
    ),
)


def normalized_score(name: str, returns: np.ndarray | float) -> np.ndarray:
    """D4RL's normalized score: 0 for a random policy and 100 for an expert.

    Args:
        name: A D4RL dataset, such as ``"d4rl/hopper-medium-v2"``, or the environment
            of one, such as ``"gym/Hopper-v2"``.
        returns: Undiscounted episode returns.

    Returns:
        ``100 * (returns - random) / (expert - random)`` with D4RL's reference returns.

    Raises:
        ValueError: If ``name`` is neither a D4RL dataset nor the environment of one.
    """
    task = RELEASE.task(name)
    low, high = task.random_return, task.expert_return
    return 100 * (np.asarray(returns) - low) / (high - low)
