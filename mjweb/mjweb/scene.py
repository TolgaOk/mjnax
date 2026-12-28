"""What a viewer draws: the visible parts of a bundle's scene and how they move."""

from __future__ import annotations

import base64
import dataclasses
import functools
import io
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from mujoco import _enums as enums
from mujoco import _functions as functions
from mujoco import _specs as specs
from mujoco import _structs as structs
from PIL import Image

from mjweb.bundle import Bundle
from mjweb.motion import Frames

SHAPES = {
    int(enums.mjtGeom.mjGEOM_PLANE): "plane",
    int(enums.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(enums.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(enums.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(enums.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(enums.mjtGeom.mjGEOM_BOX): "box",
    int(enums.mjtGeom.mjGEOM_MESH): "mesh",
    int(enums.mjtGeom.mjGEOM_HFIELD): "mesh",
}
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0], np.float32)


@dataclasses.dataclass(frozen=True, eq=False)
class Mesh:
    """A triangle mesh in the frame of the geoms that use it.

    Attributes:
        position: Vertex positions, shape ``(V, 3)``.
        normal: Vertex normals, shape ``(V, 3)``.
        uv: Texture coordinates, shape ``(V, 2)``, if the mesh has any.
        index: Vertices of each triangle, shape ``(F, 3)``.
    """

    position: np.ndarray
    normal: np.ndarray
    uv: np.ndarray | None
    index: np.ndarray


@dataclasses.dataclass(frozen=True)
class Item:
    """A visible geom or site, fixed to a body.

    Attributes:
        name: Its name in the model, possibly empty.
        shape: ``plane``, ``sphere``, ``capsule``, ``ellipsoid``, ``cylinder``, ``box`` or
            ``mesh``, sized as in MuJoCo; height fields are meshes of their top surface.
        size: Its three size parameters.
        body: Index of its body in ``Scene.bodies``.
        pos: Position in the body's frame.
        quat: Orientation (w, x, y, z) in the body's frame.
        rgba: The colour MuJoCo draws it with.
        mesh: Index of its mesh in ``Scene.meshes``, for meshes.
        texture: Index of its texture in ``Scene.textures``, for textured planes and meshes
            with texture coordinates.
        repeat: Texture repeats along x and y: per metre on planes, per unit of texture
            coordinate on meshes.
    """

    name: str
    shape: str
    size: tuple[float, ...]
    body: int
    pos: tuple[float, ...]
    quat: tuple[float, ...]
    rgba: tuple[float, ...]
    mesh: int | None = None
    texture: int | None = None
    repeat: tuple[float, ...] = (1.0, 1.0)


@dataclasses.dataclass(frozen=True)
class Tendon:
    """A visible spatial tendon, drawn as straight segments between its path points.

    Attributes:
        name: Its name in the model, possibly empty.
        rgba: The colour MuJoCo draws it with.
        width: Radius of its segments.
        start: Index of its first segment in ``Scene.paths``.
        count: Number of its segments in ``Scene.paths``; unused ones have no length.
    """

    name: str
    rgba: tuple[float, ...]
    width: float
    start: int
    count: int


@dataclasses.dataclass(frozen=True, eq=False)
class Skin:
    """A visible skin: a mesh whose vertices follow bones.

    MuJoCo moves each vertex to the weighted sum, over its bones, of where each bone's motion
    since its bind pose takes it, then pushes it ``inflate`` along its normal; a normal sums
    the normals of the vertex's triangles, weighted by area.

    Attributes:
        name: Its name in the model, possibly empty.
        rgba: The colour MuJoCo draws it with.
        inflate: Distance each vertex moves along its normal.
        position: Vertex positions in the bind pose, shape ``(V, 3)``.
        index: Vertices of each triangle, shape ``(F, 3)``.
        bones: Index of each bone's body in ``Scene.bodies``, shape ``(B,)``.
        bind: Bind pose of each bone's body, position then orientation (w, x, y, z), shape
            ``(B, 7)``.
        count: Number of vertices each bone moves, shape ``(B,)``.
        vertex: The vertices the bones move, bone after bone, shape ``(sum(count),)``.
        weight: The weight of each of those, shape ``(sum(count),)``.
        uv: Texture coordinates of the vertices, shape ``(V, 2)``, if the skin has any.
        texture: Index of its texture in ``Scene.textures``, if it has texture coordinates
            and its material a 2D texture.
        repeat: Texture repeats per unit of texture coordinate.
    """

    name: str
    rgba: tuple[float, ...]
    inflate: float
    position: np.ndarray
    index: np.ndarray
    bones: np.ndarray
    bind: np.ndarray
    count: np.ndarray
    vertex: np.ndarray
    weight: np.ndarray
    uv: np.ndarray | None = None
    texture: int | None = None
    repeat: tuple[float, ...] = (1.0, 1.0)

    def deform(self, pose: np.ndarray) -> np.ndarray:
        """Vertex positions, shape ``(V, 3)``, with the bodies at ``pose``, shape ``(N, 7)``
        in the order of ``Scene.bodies``, as MuJoCo computes them."""
        out = np.zeros_like(self.position)
        ends = np.concatenate([[0], np.cumsum(self.count)])
        for b, body in enumerate(self.bones):
            back, turn, mat = np.zeros(4), np.zeros(4), np.zeros(9)
            functions.mju_negQuat(back, self.bind[b, 3:])
            functions.mju_mulQuat(turn, pose[body, 3:], back)
            functions.mju_quat2Mat(mat, turn)
            mat = mat.reshape(3, 3)
            shift = pose[body, :3] - mat @ self.bind[b, :3]
            moved = self.vertex[ends[b] : ends[b + 1]]
            weight = self.weight[ends[b] : ends[b + 1], None]
            np.add.at(out, moved, weight * (self.position[moved] @ mat.T + shift))
        if self.inflate:
            out += self.inflate * _normals(out, self.index)
        return out


@dataclasses.dataclass(frozen=True, eq=False)
class Scene:
    """The visible parts of a bundle's scene, posed at evenly spaced frame times.

    Attributes:
        name: Name of the bundle.
        label: Text to show with the clip, if any.
        time: Time of each frame, shape ``(F,)``.
        bodies: Names of the bodies that carry items.
        pose: Position and orientation (w, x, y, z) of each body, shape ``(F, B, 7)``.
        camera: Position and orientation of the bundle's camera, shape ``(F, 7)``; it looks
            along its ``-z`` axis with ``+y`` up.
        fovy: Vertical field of view of the camera, in degrees.
        focus: Centre of mass of the moving bodies, shape ``(F, 3)``.
        reach: Distance from the focus that holds every moving item at every frame.
        items: Visible geoms and sites.
        meshes: Meshes of the items.
        textures: Images of the textures of the items, shape ``(H, W, C)``, first row first.
        sky: Colours of the sky at the top and at the horizon.
        haze: Colour of the haze in the distance.
        ground: Average colour of the lowest plane.
        skipped: Names of visible geoms whose shapes can't be drawn.
        tendons: Visible spatial tendons.
        paths: Ends of the tendons' segments, shape ``(F, S, 2, 3)``.
        skins: Visible skins, whose bones are among the bodies.
    """

    name: str
    label: str | None
    time: np.ndarray
    bodies: tuple[str, ...]
    pose: np.ndarray
    camera: np.ndarray
    fovy: float
    focus: np.ndarray
    reach: float
    items: tuple[Item, ...]
    meshes: tuple[Mesh, ...]
    textures: tuple[np.ndarray, ...]
    sky: tuple[tuple[float, ...], tuple[float, ...]]
    haze: tuple[float, ...]
    ground: tuple[float, ...]
    skipped: tuple[str, ...] = ()
    tendons: tuple[Tendon, ...] = ()
    paths: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 0, 2, 3)))
    skins: tuple[Skin, ...] = ()

    @classmethod
    def of(cls, bundle: Bundle, fps: float = 50.0) -> Scene:
        """The scene of a bundle with its motion sampled every ``1 / fps``."""
        spec = bundle.spec()
        mj_model = spec.compile()
        found = _Found(mj_model)
        found.collect()
        bodies = sorted({body for body, _, _ in found.places} | found.bones())
        frames = Frames.sample(mj_model, bundle, fps)
        mj_data = structs.MjData(mj_model)
        cam = mj_model.camera(bundle.camera).id
        pose = np.zeros((len(frames), len(bodies), 7))
        camera = np.zeros((len(frames), 7))
        focus = np.zeros((len(frames), 3))
        where = np.zeros((len(frames), len(found.places), 3))
        shown = _tendons(mj_model)
        segments = []
        for frame in range(len(frames)):
            frames.pose(mj_model, mj_data, frame)
            pose[frame, :, :3] = mj_data.xpos[bodies]
            pose[frame, :, 3:] = mj_data.xquat[bodies]
            camera[frame, :3] = mj_data.cam_xpos[cam]
            functions.mju_mat2Quat(camera[frame, 3:], mj_data.cam_xmat[cam])
            focus[frame] = mj_data.subtree_com[0]
            for k, (_, kind, index) in enumerate(found.places):
                where[frame, k] = (mj_data.geom_xpos if kind == "geom" else mj_data.site_xpos)[
                    index
                ]
            segments.append([_segments(mj_data, t) for t in shown])
        tendons, paths = _paths(mj_model, shown, segments)
        haze = tuple(float(x) for x in mj_model.vis.rgba.haze[:3])
        skins = tuple(
            dataclasses.replace(skin, bones=np.array([bodies.index(b) for b in skin.bones]))
            for skin in found.skins
        )
        reach = _reach(
            found, [_moving(pose)[bodies.index(b)] for b, _, _ in found.places], where, focus
        )
        for skin in skins:
            for frame in range(len(frames)):
                distance = np.linalg.norm(skin.deform(pose[frame]) - focus[frame], axis=1)
                reach = max(reach, float(distance.max()))
        return cls(
            name=bundle.path.name,
            label=bundle.label,
            time=frames.time,
            bodies=tuple(mj_model.body(body).name for body in bodies),
            pose=pose,
            camera=camera,
            fovy=float(mj_model.cam_fovy[cam]),
            focus=focus,
            reach=reach,
            items=tuple(
                dataclasses.replace(item, body=bodies.index(item.body)) for item in found.items
            ),
            meshes=tuple(found.meshes),
            textures=tuple(found.images),
            sky=_sky(spec, mj_model, haze),
            haze=haze,
            ground=found.ground(haze),
            skipped=tuple(found.skipped),
            tendons=tendons,
            paths=paths,
            skins=skins,
        )

    @property
    def moving(self) -> np.ndarray:
        """Whether each body moves during the clip."""
        return _moving(self.pose)

    def pack(self, texture_size: int = 2048, quality: int = 90) -> tuple[dict[str, Any], bytes]:
        """The scene as a JSON-ready description and the binary data it refers to.

        Arrays sit in the data at 4-byte aligned offsets, referred to as ``{"dtype", "offset",
        "shape"}``. Mesh positions are quantized to 16 bits within their bounds ``low`` to
        ``high``, normals to 16 bits, and textures become WebP images, lossless unless lossy
        is smaller.

        Args:
            texture_size: Largest side of a texture, in pixels; larger ones are scaled down.
            quality: WebP quality of lossy textures.
        """
        blob = _Blob()
        moving = self.moving
        with ThreadPoolExecutor() as pool:
            encode = functools.partial(_webp, size=texture_size, quality=quality)
            textures = list(pool.map(encode, self.textures))
        meshes = []
        for mesh in self.meshes:
            low, high = mesh.position.min(axis=0), mesh.position.max(axis=0)
            span = np.where(high > low, high - low, 1.0)
            length = np.maximum(np.linalg.norm(mesh.normal, axis=1, keepdims=True), 1e-12)
            index = mesh.index.astype(np.uint16 if len(mesh.position) < 2**16 else np.uint32)
            meshes.append(
                {
                    "low": low.tolist(),
                    "high": (low + span).tolist(),
                    "position": blob.add(
                        np.round((mesh.position - low) / span * 65535).astype(np.uint16)
                    ),
                    "normal": blob.add(np.round(mesh.normal / length * 32767).astype(np.int16)),
                    "uv": None if mesh.uv is None else blob.add(mesh.uv.astype(np.float32)),
                    "index": blob.add(index),
                }
            )
        description = {
            "version": 1,
            "name": self.name,
            "label": self.label,
            "frames": len(self.time),
            "fps": float(1.0 / np.mean(np.diff(self.time))) if len(self.time) > 1 else 1.0,
            "fovy": self.fovy,
            "reach": self.reach,
            "sky": {"top": list(self.sky[0]), "horizon": list(self.sky[1])},
            "haze": list(self.haze),
            "ground": list(self.ground),
            "bodies": [
                {"name": name, "pose": None if moving[b] else self.pose[0, b].tolist()}
                for b, name in enumerate(self.bodies)
            ],
            "motion": blob.add(self.pose[:, moving].astype(np.float32)),
            "camera": blob.add(self.camera.astype(np.float32)),
            "focus": blob.add(self.focus.astype(np.float32)),
            "items": [dataclasses.asdict(item) for item in self.items],
            "meshes": meshes,
            "textures": textures,
            "tendons": [dataclasses.asdict(tendon) for tendon in self.tendons],
            "paths": blob.add(self.paths.astype(np.float32)),
            "skins": [
                {
                    "name": skin.name,
                    "rgba": list(skin.rgba),
                    "inflate": skin.inflate,
                    "position": blob.add(skin.position.astype(np.float32)),
                    "index": blob.add(skin.index.astype(np.uint32)),
                    "bones": skin.bones.tolist(),
                    "bind": blob.add(skin.bind.astype(np.float32)),
                    "count": blob.add(skin.count.astype(np.uint32)),
                    "vertex": blob.add(skin.vertex.astype(np.uint32)),
                    "weight": blob.add(skin.weight.astype(np.float32)),
                    "uv": None if skin.uv is None else blob.add(skin.uv.astype(np.float32)),
                    "texture": skin.texture,
                    "repeat": list(skin.repeat),
                }
                for skin in self.skins
            ],
        }
        return description, blob.data()


@dataclasses.dataclass(eq=False)
class _Found:
    """The visible items of a model, as they are collected."""

    mj_model: structs.MjModel
    items: list[Item] = dataclasses.field(default_factory=list)
    places: list[tuple[int, str, int]] = dataclasses.field(default_factory=list)
    meshes: list[Mesh] = dataclasses.field(default_factory=list)
    images: list[np.ndarray] = dataclasses.field(default_factory=list)
    skipped: list[str] = dataclasses.field(default_factory=list)
    skins: list[Skin] = dataclasses.field(default_factory=list)
    mesh_ids: dict[tuple[str, int], int] = dataclasses.field(default_factory=dict)
    texture_ids: dict[int, int] = dataclasses.field(default_factory=dict)

    def collect(self) -> None:
        """Find the geoms, sites and skins that MuJoCo draws by default."""
        m, option = self.mj_model, structs.MjvOption()
        for g in range(m.ngeom):
            if option.geomgroup[m.geom_group[g]]:
                self.add(
                    "geom",
                    g,
                    m.geom_type[g],
                    m.geom_size[g],
                    m.geom_bodyid[g],
                    m.geom_pos[g],
                    m.geom_quat[g],
                    m.geom_matid[g],
                    m.geom_rgba[g],
                )
        for s in range(m.nsite):
            if option.sitegroup[m.site_group[s]]:
                self.add(
                    "site",
                    s,
                    m.site_type[s],
                    m.site_size[s],
                    m.site_bodyid[s],
                    m.site_pos[s],
                    m.site_quat[s],
                    m.site_matid[s],
                    m.site_rgba[s],
                )
        for k in range(m.nskin):
            rgba = _colour(m, m.skin_matid[k], m.skin_rgba[k])
            if option.skingroup[m.skin_group[k]] and rgba[3] > 0:
                self.skins.append(self.skin(k, rgba))

    def skin(self, skin: int, rgba: np.ndarray) -> Skin:
        """A skin, with its material's 2D texture added to the found images if it has texture
        coordinates."""
        m, found = self.mj_model, _skin(self.mj_model, skin, rgba)
        matid = m.skin_matid[skin]
        if found.uv is None or matid < 0:
            return found
        texture = int(m.mat_texid[matid, int(enums.mjtTextureRole.mjTEXROLE_RGB)])
        if texture < 0 or m.tex_type[texture] != enums.mjtTexture.mjTEXTURE_2D:
            return found
        repeat = _floats(m.mat_texrepeat[matid])
        return dataclasses.replace(found, texture=self.texture(texture), repeat=repeat)

    def bones(self) -> set[int]:
        """The bodies whose motion moves the skins."""
        return {int(body) for skin in self.skins for body in skin.bones}

    def add(self, kind, index, shape, size, body, pos, quat, matid, rgba) -> None:
        """Add a geom or site, unless it is see-through or can't be drawn."""
        m = self.mj_model
        texture, repeat, uniform = -1, np.ones(2), True
        rgba = _colour(m, matid, rgba)
        if matid >= 0:
            texture = int(m.mat_texid[matid, int(enums.mjtTextureRole.mjTEXROLE_RGB)])
            repeat, uniform = m.mat_texrepeat[matid], bool(m.mat_texuniform[matid])
        if rgba[3] == 0:
            return
        name = getattr(m, kind)(index).name
        if int(shape) not in SHAPES:
            self.skipped.append(name)
            return
        hfield = int(shape) == int(enums.mjtGeom.mjGEOM_HFIELD)
        shape = SHAPES[int(shape)]
        mesh = self.mesh(int(m.geom_dataid[index]), hfield) if shape == "mesh" else None
        if hfield:  # texture coordinates in metres, as on planes
            extent = m.hfield_size[m.geom_dataid[index], :2]
            repeat = repeat / 2 if uniform else repeat / (2 * extent)
        if shape == "plane":
            repeat = repeat / 2 if uniform or not all(size[:2]) else repeat / (2 * size[:2])
        mapped = texture >= 0 and m.tex_type[texture] == enums.mjtTexture.mjTEXTURE_2D
        mapped &= shape == "plane" or (mesh is not None and self.meshes[mesh].uv is not None)
        self.places.append((int(body), kind, int(index)))
        self.items.append(
            Item(
                name=name,
                shape=shape,
                size=_floats(size),
                body=int(body),
                pos=_floats(pos),
                quat=_floats(quat),
                rgba=_floats(rgba),
                mesh=mesh,
                texture=self.texture(texture) if mapped else None,
                repeat=_floats(repeat),
            )
        )

    def mesh(self, mesh: int, hfield: bool = False) -> int:
        """Index of a model's mesh, or height field, among the found meshes, added if new."""
        key = ("hfield" if hfield else "mesh", mesh)
        if key not in self.mesh_ids:
            self.mesh_ids[key] = len(self.meshes)
            make = _grid if hfield else _mesh
            self.meshes.append(make(self.mj_model, mesh))
        return self.mesh_ids[key]

    def texture(self, texture: int) -> int:
        """Index of a model's texture among the found images, added if new."""
        if texture not in self.texture_ids:
            self.texture_ids[texture] = len(self.images)
            self.images.append(_image(self.mj_model, texture))
        return self.texture_ids[texture]

    def ground(self, haze: tuple[float, ...]) -> tuple[float, ...]:
        """Average colour of the lowest plane, or the haze's without planes."""
        planes = [(k, item) for k, item in enumerate(self.items) if item.shape == "plane"]
        if not planes:
            return haze
        _, item = min(planes, key=lambda pair: pair[1].pos[2])
        colour = np.array(item.rgba[:3])
        if item.texture is not None:
            colour = colour * self.images[item.texture][..., :3].mean(axis=(0, 1)) / 255
        return _floats(colour)


@dataclasses.dataclass(eq=False)
class _Blob:
    """Binary data of arrays at 4-byte aligned offsets."""

    parts: list[bytes] = dataclasses.field(default_factory=list)
    size: int = 0

    def add(self, array: np.ndarray) -> dict[str, Any]:
        """Append an array and return where it is."""
        data = np.ascontiguousarray(array).tobytes()
        ref = {"dtype": array.dtype.name, "offset": self.size, "shape": list(array.shape)}
        data += bytes(-len(data) % 4)
        self.parts.append(data)
        self.size += len(data)
        return ref

    def data(self) -> bytes:
        return b"".join(self.parts)


def _floats(values) -> tuple[float, ...]:
    return tuple(float(x) for x in values)


def _colour(mj_model: structs.MjModel, matid: int, rgba: np.ndarray) -> np.ndarray:
    """The colour MuJoCo draws with: its own, unless it is the default and a material is set."""
    if matid >= 0 and np.array_equal(rgba, DEFAULT_RGBA):
        return mj_model.mat_rgba[matid]
    return rgba


def _tendons(mj_model: structs.MjModel) -> list[int]:
    """The tendons that MuJoCo draws by default, unless they are see-through."""
    m, option = mj_model, structs.MjvOption()
    return [
        t
        for t in range(m.ntendon)
        if option.tendongroup[m.tendon_group[t]]
        and _colour(m, m.tendon_matid[t], m.tendon_rgba[t])[3] > 0
    ]


def _segments(mj_data: structs.MjData, tendon: int) -> list[np.ndarray]:
    """The straight segments of a tendon's path, which pulleys break."""
    start, count = mj_data.ten_wrapadr[tendon], mj_data.ten_wrapnum[tendon]
    points = mj_data.wrap_xpos.reshape(-1, 3)[start : start + count]
    objects = mj_data.wrap_obj.reshape(-1)[start : start + count]
    return [
        points[j : j + 2].copy()
        for j in range(count - 1)
        if objects[j] != -2 and objects[j + 1] != -2
    ]


def _paths(
    mj_model: structs.MjModel, shown: list[int], segments: list[list[list[np.ndarray]]]
) -> tuple[tuple[Tendon, ...], np.ndarray]:
    """Tendons with paths and the ends of their segments at every frame, as many as each ever has."""
    m = mj_model
    counts = [max((len(frame[k]) for frame in segments), default=0) for k in range(len(shown))]
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(int)
    paths = np.zeros((len(segments), int(starts[-1]), 2, 3))
    for frame, found in enumerate(segments):
        for k, pieces in enumerate(found):
            for j, piece in enumerate(pieces):
                paths[frame, starts[k] + j] = piece
    tendons = tuple(
        Tendon(
            name=m.tendon(t).name,
            rgba=_floats(_colour(m, m.tendon_matid[t], m.tendon_rgba[t])),
            width=float(m.tendon_width[t]),
            start=int(starts[k]),
            count=counts[k],
        )
        for k, t in enumerate(shown)
        if counts[k]
    )
    return tendons, paths


def _mesh(mj_model: structs.MjModel, mesh: int) -> Mesh:
    """A mesh with one vertex per distinct position, normal and texture coordinate."""
    m = mj_model
    faces = slice(m.mesh_faceadr[mesh], m.mesh_faceadr[mesh] + m.mesh_facenum[mesh])
    corners = [m.mesh_face[faces].ravel(), m.mesh_facenormal[faces].ravel()]
    textured = m.mesh_texcoordnum[mesh] > 0
    if textured:
        corners.append(m.mesh_facetexcoord[faces].ravel())
    unique, index = np.unique(np.stack(corners, axis=1), axis=0, return_inverse=True)
    return Mesh(
        position=m.mesh_vert[m.mesh_vertadr[mesh] + unique[:, 0]].astype(np.float64),
        normal=m.mesh_normal[m.mesh_normaladr[mesh] + unique[:, 1]].astype(np.float64),
        uv=m.mesh_texcoord[m.mesh_texcoordadr[mesh] + unique[:, 2]].astype(np.float64)
        if textured
        else None,
        index=index.reshape(-1, 3),
    )


def _grid(mj_model: structs.MjModel, hfield: int) -> Mesh:
    """The top surface of a height field: a vertex per elevation, rows along +y from
    ``-size[1]`` and columns along +x from ``-size[0]``, two triangles per cell, and texture
    coordinates in metres."""
    m = mj_model
    rows, cols = int(m.hfield_nrow[hfield]), int(m.hfield_ncol[hfield])
    x_size, y_size, top = m.hfield_size[hfield, :3]
    start = m.hfield_adr[hfield]
    elevation = m.hfield_data[start : start + rows * cols].reshape(rows, cols)
    y, x = np.meshgrid(
        np.linspace(-y_size, y_size, rows), np.linspace(-x_size, x_size, cols), indexing="ij"
    )
    position = np.stack([x, y, top * elevation], axis=-1).reshape(-1, 3).astype(np.float64)
    corner = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None]).ravel()
    index = np.concatenate(
        [
            np.stack([corner, corner + 1, corner + cols + 1], axis=1),
            np.stack([corner, corner + cols + 1, corner + cols], axis=1),
        ]
    )
    return Mesh(
        position=position, normal=_normals(position, index), uv=position[:, :2].copy(), index=index
    )


def _skin(mj_model: structs.MjModel, skin: int, rgba: np.ndarray) -> Skin:
    """A skin with its bones' bodies as model body ids, without a texture."""
    m = mj_model
    uv = m.skin_texcoordadr[skin]
    verts = slice(m.skin_vertadr[skin], m.skin_vertadr[skin] + m.skin_vertnum[skin])
    faces = slice(m.skin_faceadr[skin], m.skin_faceadr[skin] + m.skin_facenum[skin])
    bones = range(m.skin_boneadr[skin], m.skin_boneadr[skin] + m.skin_bonenum[skin])
    moved = [
        slice(m.skin_bonevertadr[b], m.skin_bonevertadr[b] + m.skin_bonevertnum[b]) for b in bones
    ]
    return Skin(
        name=m.skin(skin).name,
        rgba=_floats(rgba),
        inflate=float(m.skin_inflate[skin]),
        position=m.skin_vert[verts].astype(np.float64),
        index=m.skin_face[faces].astype(np.int64),
        bones=np.array([m.skin_bonebodyid[b] for b in bones]),
        bind=np.array(
            [[*m.skin_bonebindpos[b], *m.skin_bonebindquat[b]] for b in bones], np.float64
        ),
        count=np.array([m.skin_bonevertnum[b] for b in bones]),
        vertex=np.concatenate([m.skin_bonevertid[k] for k in moved]).astype(np.int64),
        weight=np.concatenate([m.skin_bonevertweight[k] for k in moved]).astype(np.float64),
        uv=None if uv < 0 else m.skin_texcoord[uv : uv + m.skin_vertnum[skin]].astype(np.float64),
    )


def _normals(position: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Unit vertex normals: the sum of the normals of each vertex's triangles, weighted by area."""
    corners = position[index]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal = np.zeros_like(position)
    for k in range(3):
        np.add.at(normal, index[:, k], face)
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)


def _image(mj_model: structs.MjModel, texture: int) -> np.ndarray:
    """The pixels of a texture, first row first."""
    m = mj_model
    height, width, channels = m.tex_height[texture], m.tex_width[texture], m.tex_nchannel[texture]
    start = m.tex_adr[texture]
    return m.tex_data[start : start + height * width * channels].reshape(height, width, channels)


def _sky(spec: specs.MjSpec, mj_model: structs.MjModel, haze: tuple[float, ...]):
    """Colours at the top of the sky and at the horizon, from the skybox texture."""
    for index, texture in enumerate(spec.textures):
        if texture.type != enums.mjtTexture.mjTEXTURE_SKYBOX:
            continue
        if texture.builtin == enums.mjtBuiltin.mjBUILTIN_GRADIENT:
            return _floats(texture.rgb1), _floats(texture.rgb2)
        mean = _floats(_image(mj_model, index)[..., :3].mean(axis=(0, 1)) / 255)
        return mean, mean
    return haze, haze


def _moving(pose: np.ndarray) -> np.ndarray:
    """Whether each body moves, from its poses at every frame."""
    return np.ptp(pose, axis=0).max(axis=-1) > 1e-6


def _reach(found: _Found, moving: list[bool], where: np.ndarray, focus: np.ndarray) -> float:
    """Distance from the focus that holds every moving item, or every item if none moves."""
    m = found.mj_model
    chosen = [
        k
        for k, item in enumerate(found.items)
        if item.shape != "plane" and (moving[k] or not any(moving))
    ]
    if not chosen:
        return 1.0
    radius = np.array(
        [
            m.geom_rbound[index] if kind == "geom" else np.linalg.norm(m.site_size[index])
            for _, kind, index in (found.places[k] for k in chosen)
        ]
    )
    distance = np.linalg.norm(where[:, chosen] - focus[:, None], axis=-1) + radius
    return float(distance.max())


def _webp(image: np.ndarray, size: int, quality: int) -> str:
    """A data URL of a texture as WebP, lossless unless lossy is smaller."""
    picture = Image.fromarray(image[..., 0] if image.shape[-1] == 1 else image)
    if max(picture.size) > size:
        scale = size / max(picture.size)
        shape = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
        picture = picture.resize(shape, Image.Resampling.LANCZOS)
    encoded = []
    for options in ({"lossless": True, "method": 0}, {"quality": quality, "method": 4}):
        buffer = io.BytesIO()
        picture.save(buffer, "WEBP", **options)
        encoded.append(buffer.getvalue())
    return "data:image/webp;base64," + base64.b64encode(min(encoded, key=len)).decode()
