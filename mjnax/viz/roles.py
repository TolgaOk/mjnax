"""Roles of the geoms of a model, which decide their look in a theme."""

from __future__ import annotations

import dataclasses
from typing import Literal

from mujoco import _enums as enums
from mujoco import _structs as structs

type Role = Literal["ground", "fixture", "agent", "effector", "object", "target"]


@dataclasses.dataclass(frozen=True)
class RoleRules:
    """Names by which ``roles`` recognises targets and effectors.

    Attributes:
        target_materials: Materials that mark targets, such as the DeepMind Control
            Suite's.
        effector_materials: Materials that mark effectors.
        target_words: Words that mark a geom or its body as a target.
    """

    target_materials: frozenset[str] = frozenset({"target", "target_default"})
    effector_materials: frozenset[str] = frozenset({"effector", "effector_default", "eye"})
    target_words: tuple[str, ...] = ("target", "goal")


def _actuated_trees(mj_model: structs.MjModel) -> set[int]:
    """Root bodies of the kinematic trees that some actuator drives."""
    trn = enums.mjtTrn
    bodies = []
    for trntype, (obj, _) in zip(mj_model.actuator_trntype, mj_model.actuator_trnid, strict=True):
        kind = trn(int(trntype))
        if kind in (trn.mjTRN_JOINT, trn.mjTRN_JOINTINPARENT):
            bodies.append(mj_model.jnt_bodyid[obj])
        elif kind in (trn.mjTRN_SLIDERCRANK, trn.mjTRN_SITE):
            bodies.append(mj_model.site_bodyid[obj])
        elif kind == trn.mjTRN_BODY:
            bodies.append(obj)
        elif kind == trn.mjTRN_TENDON:
            start, count = mj_model.tendon_adr[obj], mj_model.tendon_num[obj]
            for wrap in range(start, start + count):
                wrap_type = enums.mjtWrap(int(mj_model.wrap_type[wrap]))
                if wrap_type == enums.mjtWrap.mjWRAP_JOINT:
                    bodies.append(mj_model.jnt_bodyid[mj_model.wrap_objid[wrap]])
                elif wrap_type == enums.mjtWrap.mjWRAP_SITE:
                    bodies.append(mj_model.site_bodyid[mj_model.wrap_objid[wrap]])
    return {int(mj_model.body_rootid[body]) for body in bodies}


def roles(mj_model: structs.MjModel, rules: RoleRules | None = None) -> list[Role]:
    """Role of every geom, by the first rule that holds; ``rules`` name the target and
    effector materials and the target words, the defaults if ``None``.

    1. ``target``: a target material, a target word in the geom's or body's name, or a
       body moved by mocap.
    2. ``ground``: a plane welded to the world.
    3. ``fixture``: any other geom welded to the world.
    4. ``object``: a geom of a kinematic tree that no actuator drives.
    5. ``effector``: an effector material.
    6. ``agent``: any other geom.
    """
    rules = RoleRules() if rules is None else rules
    actuated = _actuated_trees(mj_model)
    result: list[Role] = []
    for geom in range(mj_model.ngeom):
        body = int(mj_model.geom_bodyid[geom])
        root = int(mj_model.body_rootid[body])
        matid = mj_model.geom_matid[geom]
        material = mj_model.material(matid).name if matid >= 0 else ""
        names = f"{mj_model.geom(geom).name} {mj_model.body(body).name}"
        static = mj_model.body_weldid[body] == 0 and mj_model.body_mocapid[root] < 0
        if (
            material in rules.target_materials
            or any(word in names for word in rules.target_words)
            or mj_model.body_mocapid[root] >= 0
        ):
            result.append("target")
        elif static and mj_model.geom_type[geom] == enums.mjtGeom.mjGEOM_PLANE:
            result.append("ground")
        elif static:
            result.append("fixture")
        elif root not in actuated:
            result.append("object")
        elif material in rules.effector_materials:
            result.append("effector")
        else:
            result.append("agent")
    return result
