"""Roles of the geoms and skins of a model, which decide their look in a theme."""

from __future__ import annotations

from typing import Literal

from mujoco import _enums as enums
from mujoco import _structs as structs

type Role = Literal["ground", "fixture", "agent", "effector", "object", "target"]


def is_target_material(name: str) -> bool:
    """Whether a material marks a target, as the DeepMind Control Suite's do."""
    return name in ("target", "target_default")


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


#: Geom types that are ground when welded to the world.
_GROUND_TYPES = frozenset(int(t) for t in (enums.mjtGeom.mjGEOM_PLANE, enums.mjtGeom.mjGEOM_HFIELD))


def roles(mj_model: structs.MjModel) -> list[Role]:
    """Role of every geom, by the first rule that holds.

    1. ``target``: a target material, "target" or "goal" in the geom's or body's name, or
       a body moved by mocap.
    2. ``ground``: a plane or height field welded to the world.
    3. ``fixture``: any other geom welded to the world.
    4. ``object``: a geom of a kinematic tree that no actuator drives.
    5. ``effector``: an effector material, such as the DeepMind Control Suite's.
    6. ``agent``: any other geom.
    """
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
            is_target_material(material)
            or any(word in names for word in ("target", "goal"))
            or mj_model.body_mocapid[root] >= 0
        ):
            result.append("target")
        elif static and int(mj_model.geom_type[geom]) in _GROUND_TYPES:
            result.append("ground")
        elif static:
            result.append("fixture")
        elif root not in actuated:
            result.append("object")
        elif material in ("effector", "effector_default", "eye"):
            result.append("effector")
        else:
            result.append("agent")
    return result


def skin_roles(mj_model: structs.MjModel) -> list[Role]:
    """Role of every skin: ``agent`` if an actuator drives the tree of one of its bones'
    bodies, ``object`` otherwise, as for geoms."""
    actuated = _actuated_trees(mj_model)
    result: list[Role] = []
    for skin in range(mj_model.nskin):
        start = mj_model.skin_boneadr[skin]
        bodies = mj_model.skin_bonebodyid[start : start + mj_model.skin_bonenum[skin]]
        driven = any(int(mj_model.body_rootid[body]) in actuated for body in bodies)
        result.append("agent" if driven else "object")
    return result
