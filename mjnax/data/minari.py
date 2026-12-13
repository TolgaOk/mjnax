"""Minari MuJoCo datasets, read from Farama's ``farama-minari/mujoco`` release.

The 28 ``mujoco/<task>/<kind>-v0`` datasets were collected on Gymnasium 1.0.0's v5
environments by Stable Baselines 3 policies. Each pairs with the matching
``gymnasium/<Task>-v5`` environment on the MuJoCo engine that recorded it, given by
``env_kwargs``: MuJoCo 3.2.3 for ``ant/expert-v0`` and 3.1.6 for the others, although
the metadata of the files lists 3.2.3 for all. On Linux x86_64 those environments
reproduce the recorded observations, terminations, and truncations bit for bit; other
platforms match to about 1e-15 per step. Files are downloaded once from a pinned
revision and verified by SHA-256.

The files carry properties of their own:

* HumanoidStandup was recorded with ``ctrl_cost_weight=0`` and
  ``impact_cost_weight=0``, as in the generation scripts, while the stored environment
  specification lists no arguments; ``env_kwargs`` holds both.
* Rewards compute the control cost from float32 actions with numpy 1.26's type
  promotion, so recomputed rewards differ by up to about 1e-7 on HalfCheetah,
  Hopper, Walker2d, Swimmer, and Pusher.
* In ``ant/expert-v0``, the first observation of every episode after the first
  repeats the last observation of the previous episode instead of the reset
  observation; the following transitions are recorded correctly.
* The files store no simulator states, so ``qpos`` and ``qvel`` are ``None``. Episode
  ``i`` was reset with seed ``123 + i``, except in ``ant/expert-v0``, where only the
  first episode was seeded, with ``12345``.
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
    """A Minari ``mujoco/<task>/<kind>-v0`` dataset.

    Attributes:
        name: Qualified name, such as ``"minari/hopper-expert-v0"``.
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
        """Download the file into ``root / "minari"`` if needed and read it.

        Episodes are concatenated in the order of their identifiers; the first
        observation of an episode is ``obs`` of its first transition and the last is
        ``nobs`` of its last.
        """
        file = f"{self.name.rsplit('/', 1)[-1]}.hdf5"
        path = fetch(self.url, root / "minari" / file, self.sha256)
        with h5py.File(path, "r") as f:
            data = _concatenate([f[f"episode_{i}"] for i in range(len(f))])
        return Dataset(name=self.name, env=self.env, data=data, env_kwargs=dict(self.env_kwargs))


def _concatenate(episodes: list[h5py.Group]) -> Transitions[np.ndarray]:
    """Transitions of Minari episodes, in order, in their stored precision."""
    lengths = np.array([episode["actions"].shape[0] for episode in episodes])
    ends = np.cumsum(lengths)
    first = episodes[0]
    observations, actions = first["observations"], first["actions"]
    obs = np.empty((ends[-1], *observations.shape[1:]), observations.dtype)
    nobs = np.empty_like(obs)
    act = np.empty((ends[-1], *actions.shape[1:]), actions.dtype)
    rew = np.empty(ends[-1], first["rewards"].dtype)
    term, trun = np.empty(ends[-1], bool), np.empty(ends[-1], bool)
    for episode, start, end in zip(episodes, ends - lengths, ends, strict=True):
        observations = episode["observations"][:]
        obs[start:end], nobs[start:end] = observations[:-1], observations[1:]
        act[start:end] = episode["actions"][:]
        rew[start:end] = episode["rewards"][:]
        term[start:end] = episode["terminations"][:]
        trun[start:end] = episode["truncations"][:]
    return Transitions(obs=obs, act=act, nobs=nobs, rew=rew, term=term, trun=trun)


@dataclasses.dataclass(frozen=True)
class File:
    """A dataset file and the MuJoCo engine that recorded it.

    Attributes:
        sha256: Hex SHA-256 digest of the file.
        engine: MuJoCo release of the recording.
    """

    sha256: str
    engine: str = "3.1.6"


@dataclasses.dataclass(frozen=True)
class Task:
    """A Gymnasium task and its Minari datasets.

    Attributes:
        name: Task name in Minari, such as ``"hopper"``.
        env: Registered environment of the recordings.
        expert: File of the ``expert-v0`` dataset.
        medium: File of the ``medium-v0`` dataset.
        simple: File of the ``simple-v0`` dataset, if released.
        ctrl_cost_weight: Control cost weight of the recordings, if not the default.
        impact_cost_weight: Contact force cost weight of the recordings, if not the default.
    """

    name: str
    env: str
    expert: File
    medium: File
    simple: File | None = None
    ctrl_cost_weight: float | None = None
    impact_cost_weight: float | None = None

    def files(self) -> tuple[tuple[str, File], ...]:
        """Kind and file of each released dataset."""
        files = (("expert", self.expert), ("medium", self.medium), ("simple", self.simple))
        return tuple((kind, file) for kind, file in files if file is not None)

    def env_kwargs(self, file: File) -> dict[str, Any]:
        """Settings of ``env`` that reproduce a recording."""
        weights = {
            "ctrl_cost_weight": self.ctrl_cost_weight,
            "impact_cost_weight": self.impact_cost_weight,
        }
        return {"engine": file.engine, **{k: v for k, v in weights.items() if v is not None}}


@dataclasses.dataclass(frozen=True)
class Release:
    """Farama's ``farama-minari/mujoco`` release.

    Attributes:
        url: Base URL of the files.
        revision: Pinned commit of the repository.
        tasks: Tasks of the release.
    """

    url: str
    revision: str
    tasks: tuple[Task, ...]

    def recipes(self) -> tuple[Recipe, ...]:
        """One recipe per dataset."""
        return tuple(
            Recipe(
                name=f"minari/{task.name}-{kind}-v0",
                env=task.env,
                url=f"{self.url}{self.revision}/{task.name}/{kind}-v0/data/main_data.hdf5",
                sha256=file.sha256,
                env_kwargs=task.env_kwargs(file),
            )
            for task in self.tasks
            for kind, file in task.files()
        )


RELEASE = Release(
    url="https://huggingface.co/datasets/farama-minari/mujoco/resolve/",
    revision="8e62dc7f7fcb4a19f8f869c65402d4bb60049117",
    tasks=(
        Task(
            name="ant",
            env="gymnasium/Ant-v5",
            expert=File(
                "09d1e554388476ae0728b1f8ac0dc238cd0186fee44d289b81979f84b43628eb", engine="3.2.3"
            ),
            medium=File("c8b0b02ba2c04431dfc47e3519c47f8794800980edeaac4153b8e2d3c4ef2851"),
            simple=File("2741e0a00a8a41dc8e1cfcc3bc675ebca21ec05bb60d7e05c691af4611f5189e"),
        ),
        Task(
            name="halfcheetah",
            env="gymnasium/HalfCheetah-v5",
            expert=File("c31b4ee8420a6a4f6beebb974f7b6fb25a52ac6a041e442ee499a6243ecd52f6"),
            medium=File("db46045497395bc621f2b409089e495f0e51a1182e6257f2f319f7d6654f66c5"),
            simple=File("604e1937660a57d095ae37bbbcdc7355a69b9f113a0316be065117d1be49145a"),
        ),
        Task(
            name="hopper",
            env="gymnasium/Hopper-v5",
            expert=File("0859f299974a2ebb05d72e0935874773f412ba46a3275a3a13f7977b0caa0c5e"),
            medium=File("17c1b07d01ce461bb9b2866ad0356c542678b66b886b5ed6c066733a75c52c84"),
            simple=File("1c513a5e1e0b686190566ac12b5562016955b4863a991d8b1e4b866c31a474a1"),
        ),
        Task(
            name="humanoid",
            env="gymnasium/Humanoid-v5",
            expert=File("8253be693f06aeeac3cb62eeb349ad02d4ca0bcad02685b4b8ed390798d9aa1e"),
            medium=File("2acc7ce736e41f77f6ded9b50d88c652014d3195c1d38d6354897cdf0644d458"),
            simple=File("1073ed63b1f64f5b99e4da3cd3daed794cbbe701959900a4c4af3cc041c8f790"),
        ),
        Task(
            name="humanoidstandup",
            env="gymnasium/HumanoidStandup-v5",
            expert=File("0d74e3b33d0c038f82bd08622b57141cc13e617746c11e38caf7b21a9b174e30"),
            medium=File("a756684164159a3ce627476ef0629dd28cbd0d190608b57216e4268121fc00d3"),
            simple=File("a09ea87b7ff4e4e2c7469b62e78fe1d23f1c1eaacc99640c207d8b72ac75eade"),
            ctrl_cost_weight=0.0,
            impact_cost_weight=0.0,
        ),
        Task(
            name="inverteddoublependulum",
            env="gymnasium/InvertedDoublePendulum-v5",
            expert=File("2950eee03fa4ecc051eb0ccfc9eebe053733439fdcf10dc8721753b20c48f0a2"),
            medium=File("6039b0dfbac5a73880f312501abcf4369a7e0c8e5587a2533a47aabc81e53b9a"),
        ),
        Task(
            name="invertedpendulum",
            env="gymnasium/InvertedPendulum-v5",
            expert=File("951f1439f9d4eb626204722e6b72dfbf1ca42e2e91e999c75f5cd4d5fdbdbf53"),
            medium=File("b2a72725e8a005e9f2f51cc9ef7ed728a0ee8c26e3d02dd9c24a77982bd2554a"),
        ),
        Task(
            name="pusher",
            env="gymnasium/Pusher-v5",
            expert=File("9f60e87691da36de23b4412510394f5f9357ef51ba20b4cdff8b1110c202e898"),
            medium=File("b4e4eef72cc7f4700b27b24477d63679c23a268b36e9a67335848169da806bf4"),
        ),
        Task(
            name="reacher",
            env="gymnasium/Reacher-v5",
            expert=File("9fb9ea3642360712131a3a7cef7abc8d912c1c01799017fd0d26979246efe2cf"),
            medium=File("d3d1d02a60088c3ed47cf6fac3fe362a6b468d19b420f257a2a337f13a9ae0e6"),
        ),
        Task(
            name="swimmer",
            env="gymnasium/Swimmer-v5",
            expert=File("25110003ba015f59e0b1780919910a8c323731481431dd44955843cf6f482cdf"),
            medium=File("19b04163ca982ab9b4e01209791cf560df39a8c69d8deb5e92cc37c2c27c323e"),
        ),
        Task(
            name="walker2d",
            env="gymnasium/Walker2d-v5",
            expert=File("8efa97c5ab759d04ff807b438167644bdb94e255c649948bf1fc9b4f1a9436f5"),
            medium=File("f90c7cf09bb410713422b6e8a4bb554ffc295940491d0ecb8d1974cea2c68e10"),
            simple=File("7ebd7ae39171b0464ab7fe15f1ece188f04b2a87a1ace407f41510626083ac57"),
        ),
    ),
)
