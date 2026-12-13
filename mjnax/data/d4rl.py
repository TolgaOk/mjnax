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

import h5py
import numpy as np

from mjnax.data.dataset import Dataset, Transitions, fetch

ENGINE = "2.1.0"
URL = "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/"
TASKS = {"halfcheetah": "HalfCheetah", "hopper": "Hopper", "walker2d": "Walker2d", "ant": "Ant"}
REFERENCE_RETURNS = {
    "halfcheetah": (-280.178953, 12135.0),
    "hopper": (-20.272305, 3234.3),
    "walker2d": (1.629008, 4592.3),
    "ant": (-325.6, 3879.7),
}
SHA256 = {
    ("halfcheetah", "random"): "25407aef85b5d16c0f36b4149341edb4acc6a9e88c1db529b2de19e7464874ba",
    ("halfcheetah", "medium"): "41324e8487a9556d8cfa4538827f8937f4d63dae3030825ebc9f3a726ed08ca0",
    ("halfcheetah", "expert"): "d9fe53bb994eb1e20a99b4fa3412cd76a1bb7966a7ff55e0fcbdd6081bd2965f",
    (
        "halfcheetah",
        "medium-replay",
    ): "48d494a4770c11f48260736dec090b78bdca8375647ed4d24bfa5b6610c7f683",
    (
        "halfcheetah",
        "full-replay",
    ): "27fdf7ea86e5a2cbd24d611ae9e703c86ec2e8e52823abc69dd9af6afb3a36c0",
    (
        "halfcheetah",
        "medium-expert",
    ): "015db75dae5bbe8e94029b71fa0bafc2073365df0c94744e71031189f3f79c06",
    ("hopper", "random"): "63103ef7059db4c0819bd054f4e83ff339030b50bcdb46bdbe50385f234b5054",
    ("hopper", "medium"): "5bdf1bc4a713c82941de44633df669b36c89850b652a25985166796d25cf71a0",
    ("hopper", "expert"): "01aa219a5f8eea5e639eccdc636ec2bf40e317159a95cf4bf6e985f16909941b",
    ("hopper", "medium-replay"): "e121c5f7c9857a307baa9edc6a2c3b48e85fedb9ac316ecddd0f48ca7ef4e39b",
    ("hopper", "full-replay"): "56baf95963c51c1e964049a974566c50ba80f289390565523e60c0ba83e0982e",
    ("hopper", "medium-expert"): "9d51ad87f8c905be3880d84c6140bcdb7fbf39a19e046a237f238ba34fec9e26",
    ("walker2d", "random"): "4e863bb6090cf4a461548bd470564b32f1ae5b32ef3085f816b2ede7f092e7fa",
    ("walker2d", "medium"): "cf00f43add04c17fdfc2958dd581dea0851b2e5bedbe6fda073758a8f841aeda",
    ("walker2d", "expert"): "2985dc3d436a8baa10e8f43f946fe1d7c6337a4e4fbc65def70618093b18c59a",
    (
        "walker2d",
        "medium-replay",
    ): "e75de96a4f77acf7d4e0d6fdf0d7ccb177c26c44bb4388e4fd99f543ccfa18db",
    ("walker2d", "full-replay"): "f2720f9d27b2acef6ec9a7d9ad3b80b6c2078ad4467cee668a81e3b3c80bcf2a",
    (
        "walker2d",
        "medium-expert",
    ): "6b8d7f868c45bbaedf460be797fb7271b46dee6ebe45fe7a64319f2005b59a04",
    ("ant", "random"): "93cc10893eed2b8e17f81d1aa51dc23d27c5ca101a3804249f6bd038c6f06055",
    ("ant", "medium"): "461c03b9f70f40d66b47608a92965e4ef3642bd9cdb1320d10acc92754167137",
    ("ant", "expert"): "fa22531ca79ea051006fa48bb652120d2e12c813919c530369a03c2688311b0f",
    ("ant", "medium-replay"): "844c4e5743ef51091f2106a3570b257fb149032c4743f8a5f02f40adc3b42a46",
    ("ant", "full-replay"): "b95b0a7f34b1d5d1bedfded0f8e9cfc508b59de83cd4cbfb65b18dbd5056f26c",
    ("ant", "medium-expert"): "8cfb64e62d8944b5d9dada5f0cfc13a295fafe0c6ba58b778e32ebf16c95aef1",
}


@dataclasses.dataclass(frozen=True)
class Locomotion:
    """A D4RL ``gym_mujoco_v2`` dataset.

    Attributes:
        name: Qualified name, such as ``"d4rl/hopper-medium-v2"``.
        env: Registered environment of the transitions.
        url: Source URL of the HDF5 file.
        sha256: Hex SHA-256 digest of the file.
    """

    name: str
    env: str
    url: str
    sha256: str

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
            env_kwargs={"engine": ENGINE},
            qpos=qpos,
            qvel=qvel,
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
    task = next((t for t in REFERENCE_RETURNS if t in name.lower()), None)
    if task is None:
        raise ValueError(f"No D4RL reference returns for {name!r}")
    low, high = REFERENCE_RETURNS[task]
    return 100 * (np.asarray(returns) - low) / (high - low)


RECIPES = tuple(
    Locomotion(
        name=f"d4rl/{task}-{kind}-v2",
        env=f"gym/{TASKS[task]}-v2",
        url=f"{URL}{task}_{kind.replace('-', '_')}-v2.hdf5",
        sha256=SHA256[task, kind],
    )
    for task in TASKS
    for kind in ("random", "medium", "expert", "medium-replay", "full-replay", "medium-expert")
)
