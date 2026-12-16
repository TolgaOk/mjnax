"""Clip bundles: a scene, its recorded motion, and metadata."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from mujoco import _specs as specs


def _rows(table: pa.Table, name: str) -> np.ndarray:
    """A fixed-size list column as an array with one row per recorded state."""
    column = table[name].combine_chunks()
    return column.flatten().to_numpy().astype(np.float64).reshape(len(column), -1)


@dataclasses.dataclass(frozen=True, eq=False)
class Bundle:
    """A clip bundle, read from its directory.

    Attributes:
        path: The bundle's directory.
        meta: Its metadata, with at least ``version`` and ``camera``.
        time: Time of each recorded state, shape ``(T,)``.
        qpos: Generalized positions, shape ``(T, nq)``.
        mocap_pos: Positions of the mocap bodies, shape ``(T, nmocap, 3)``, if any.
        mocap_quat: Orientations of the mocap bodies, shape ``(T, nmocap, 4)``, if any.
    """

    VERSION: ClassVar[int] = 1

    path: Path
    meta: dict[str, Any]
    time: np.ndarray
    qpos: np.ndarray
    mocap_pos: np.ndarray | None = None
    mocap_quat: np.ndarray | None = None

    @classmethod
    def read(cls, path: str | Path) -> Bundle:
        """Read the bundle in a directory.

        Raises:
            ValueError: If the bundle has another format version.
        """
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("version") != cls.VERSION:
            raise ValueError(f"{path} has bundle version {meta.get('version')}, not {cls.VERSION}")
        table = pq.read_table(path / "motion.parquet")
        mocap = "mocap_pos" in table.column_names
        return cls(
            path=path,
            meta=meta,
            time=table["time"].to_numpy().astype(np.float64),
            qpos=_rows(table, "qpos"),
            mocap_pos=_rows(table, "mocap_pos").reshape(table.num_rows, -1, 3) if mocap else None,
            mocap_quat=_rows(table, "mocap_quat").reshape(table.num_rows, -1, 4) if mocap else None,
        )

    @property
    def camera(self) -> str:
        """Name of the camera to watch through."""
        return self.meta["camera"]

    @property
    def label(self) -> str | None:
        """Text to show with the clip, if any."""
        return self.meta.get("label")

    def spec(self) -> specs.MjSpec:
        """A fresh specification of the bundle's scene."""
        return specs.MjSpec.from_file(str(self.path / "scene.xml"))
