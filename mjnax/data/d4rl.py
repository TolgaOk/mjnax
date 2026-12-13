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
class Locomotion:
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
class Files:
    """SHA-256 digests of a task's six D4RL files.

    Attributes:
        random: Digest of the ``random-v2`` file.
        medium: Digest of the ``medium-v2`` file.
        expert: Digest of the ``expert-v2`` file.
        medium_replay: Digest of the ``medium-replay-v2`` file.
        full_replay: Digest of the ``full-replay-v2`` file.
        medium_expert: Digest of the ``medium-expert-v2`` file.
    """

    random: str
    medium: str
    expert: str
    medium_replay: str
    full_replay: str
    medium_expert: str


@dataclasses.dataclass(frozen=True)
class Task:
    """A gym task, its D4RL files, and the returns that bound its normalized score.

    Attributes:
        name: Task name in D4RL, such as ``"hopper"``.
        env: Registered environment of the recordings.
        random_return: Return of a random policy, a normalized score of 0.
        expert_return: Return of an expert policy, a normalized score of 100.
        files: The task's files.
    """

    name: str
    env: str
    random_return: float
    expert_return: float
    files: Files


@dataclasses.dataclass(frozen=True)
class Release:
    """The ``gym_mujoco_v2`` release of D4RL.

    Attributes:
        url: Base URL of the files.
        engine: MuJoCo release of the recordings.
        tasks: Tasks of the release.
    """

    url: str
    engine: str
    tasks: tuple[Task, ...]

    def recipes(self) -> tuple[Locomotion, ...]:
        """One recipe per dataset."""
        return tuple(
            Locomotion(
                name=f"d4rl/{task.name}-{kind.replace('_', '-')}-v2",
                env=task.env,
                url=f"{self.url}{task.name}_{kind}-v2.hdf5",
                sha256=getattr(task.files, kind),
                env_kwargs={"engine": self.engine},
            )
            for task in self.tasks
            for kind in (field.name for field in dataclasses.fields(task.files))
        )


RELEASE = Release(
    url="http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/",
    engine="2.1.0",
    tasks=(
        Task(
            name="halfcheetah",
            env="gym/HalfCheetah-v2",
            random_return=-280.178953,
            expert_return=12135.0,
            files=Files(
                random="25407aef85b5d16c0f36b4149341edb4acc6a9e88c1db529b2de19e7464874ba",
                medium="41324e8487a9556d8cfa4538827f8937f4d63dae3030825ebc9f3a726ed08ca0",
                expert="d9fe53bb994eb1e20a99b4fa3412cd76a1bb7966a7ff55e0fcbdd6081bd2965f",
                medium_replay="48d494a4770c11f48260736dec090b78bdca8375647ed4d24bfa5b6610c7f683",
                full_replay="27fdf7ea86e5a2cbd24d611ae9e703c86ec2e8e52823abc69dd9af6afb3a36c0",
                medium_expert="015db75dae5bbe8e94029b71fa0bafc2073365df0c94744e71031189f3f79c06",
            ),
        ),
        Task(
            name="hopper",
            env="gym/Hopper-v2",
            random_return=-20.272305,
            expert_return=3234.3,
            files=Files(
                random="63103ef7059db4c0819bd054f4e83ff339030b50bcdb46bdbe50385f234b5054",
                medium="5bdf1bc4a713c82941de44633df669b36c89850b652a25985166796d25cf71a0",
                expert="01aa219a5f8eea5e639eccdc636ec2bf40e317159a95cf4bf6e985f16909941b",
                medium_replay="e121c5f7c9857a307baa9edc6a2c3b48e85fedb9ac316ecddd0f48ca7ef4e39b",
                full_replay="56baf95963c51c1e964049a974566c50ba80f289390565523e60c0ba83e0982e",
                medium_expert="9d51ad87f8c905be3880d84c6140bcdb7fbf39a19e046a237f238ba34fec9e26",
            ),
        ),
        Task(
            name="walker2d",
            env="gym/Walker2d-v2",
            random_return=1.629008,
            expert_return=4592.3,
            files=Files(
                random="4e863bb6090cf4a461548bd470564b32f1ae5b32ef3085f816b2ede7f092e7fa",
                medium="cf00f43add04c17fdfc2958dd581dea0851b2e5bedbe6fda073758a8f841aeda",
                expert="2985dc3d436a8baa10e8f43f946fe1d7c6337a4e4fbc65def70618093b18c59a",
                medium_replay="e75de96a4f77acf7d4e0d6fdf0d7ccb177c26c44bb4388e4fd99f543ccfa18db",
                full_replay="f2720f9d27b2acef6ec9a7d9ad3b80b6c2078ad4467cee668a81e3b3c80bcf2a",
                medium_expert="6b8d7f868c45bbaedf460be797fb7271b46dee6ebe45fe7a64319f2005b59a04",
            ),
        ),
        Task(
            name="ant",
            env="gym/Ant-v2",
            random_return=-325.6,
            expert_return=3879.7,
            files=Files(
                random="93cc10893eed2b8e17f81d1aa51dc23d27c5ca101a3804249f6bd038c6f06055",
                medium="461c03b9f70f40d66b47608a92965e4ef3642bd9cdb1320d10acc92754167137",
                expert="fa22531ca79ea051006fa48bb652120d2e12c813919c530369a03c2688311b0f",
                medium_replay="844c4e5743ef51091f2106a3570b257fb149032c4743f8a5f02f40adc3b42a46",
                full_replay="b95b0a7f34b1d5d1bedfded0f8e9cfc508b59de83cd4cbfb65b18dbd5056f26c",
                medium_expert="8cfb64e62d8944b5d9dada5f0cfc13a295fafe0c6ba58b778e32ebf16c95aef1",
            ),
        ),
    ),
)


def normalized_score(name: str, returns: np.ndarray | float) -> np.ndarray:
    """D4RL's normalized score: 0 for a random policy and 100 for an expert.

    Args:
        name: Dataset or task name containing one of ``halfcheetah``, ``hopper``,
            ``walker2d``, or ``ant``, such as ``"d4rl/hopper-medium-v2"``.
        returns: Undiscounted episode returns.

    Returns:
        ``100 * (returns - random) / (expert - random)`` with D4RL's reference returns.

    Raises:
        ValueError: If ``name`` names none of the four tasks.
    """
    task = next((t for t in RELEASE.tasks if t.name in name.lower()), None)
    if task is None:
        raise ValueError(f"No D4RL reference returns for {name!r}")
    low, high = task.random_return, task.expert_return
    return 100 * (np.asarray(returns) - low) / (high - low)
