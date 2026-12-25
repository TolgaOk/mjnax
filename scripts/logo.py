"""Render the mjnax logo in Blender: a copper ball on a checker floor under a sun.

Writes ``docs/logo.png`` for the README and ``mjweb/mjweb/web/icon.svg``, the icon of
mjweb's pages, which embeds a small render of the same scene.

Examples:
    Render both files::

        uv run --no-project --with bpy --with pillow python scripts/logo.py
"""

from __future__ import annotations

import base64
import io
import math
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BACKDROP = "#efefef"
FILL, SUN = 0.42, 2.3  # strengths of the backdrop's light and the sun
RADIUS = 28 / 128  # corner radius over the side


def linear(color: str) -> tuple[float, float, float, float]:
    """Return an sRGB hex colour as linear RGBA."""
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return (*rgb, 1.0)


def world() -> None:
    """Light the scene dimly with the backdrop, which the camera sees at full strength."""
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("world")
    nodes, links = scene.world.node_tree.nodes, scene.world.node_tree.links
    fill = nodes["Background"]
    fill.inputs["Color"].default_value = linear(BACKDROP)
    fill.inputs["Strength"].default_value = FILL
    seen = nodes.new("ShaderNodeBackground")
    seen.inputs["Color"].default_value = linear(BACKDROP)
    path, pick = nodes.new("ShaderNodeLightPath"), nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Camera Ray"], pick.inputs["Fac"])
    links.new(fill.outputs["Background"], pick.inputs[1])
    links.new(seen.outputs["Background"], pick.inputs[2])
    links.new(pick.outputs["Shader"], nodes["World Output"].inputs["Surface"])


def floor() -> None:
    """Add a checker floor of 1 m tiles that fades into the backdrop far away."""
    bpy.ops.mesh.primitive_plane_add(size=200)
    material = bpy.data.materials.new("floor")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    surface = nodes["Principled BSDF"]
    surface.inputs["Roughness"].default_value = 0.9
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = linear("#e6e6e6")
    checker.inputs["Color2"].default_value = linear("#cdcdcd")
    checker.inputs["Scale"].default_value = 200
    distance, fade = nodes.new("ShaderNodeCameraData"), nodes.new("ShaderNodeMapRange")
    fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = 9.0, 30.0
    clear, blend = nodes.new("ShaderNodeBsdfTransparent"), nodes.new("ShaderNodeMixShader")
    links.new(checker.outputs["Color"], surface.inputs["Base Color"])
    links.new(distance.outputs["View Distance"], fade.inputs["Value"])
    links.new(fade.outputs["Result"], blend.inputs["Fac"])
    links.new(surface.outputs["BSDF"], blend.inputs[1])
    links.new(clear.outputs["BSDF"], blend.inputs[2])
    links.new(blend.outputs["Shader"], nodes["Material Output"].inputs["Surface"])
    bpy.context.object.data.materials.append(material)


def ball() -> None:
    """Add a copper ball of radius 1 m resting on the floor."""
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=1.0, location=(0, 0, 1), segments=128, ring_count=64
    )
    bpy.ops.object.shade_smooth()
    material = bpy.data.materials.new("ball")
    surface = material.node_tree.nodes["Principled BSDF"]
    surface.inputs["Base Color"].default_value = linear("#c4664a")
    surface.inputs["Roughness"].default_value = 0.5
    surface.inputs["Coat Weight"].default_value = 0.25
    surface.inputs["Coat Roughness"].default_value = 0.32
    bpy.context.object.data.materials.append(material)


def render(size: int, samples: int) -> Image.Image:
    """Render the scene to a square image with rounded corners."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = samples, True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    world()
    floor()
    ball()
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(28), 0, math.radians(-35)))
    sun = bpy.context.object.data
    sun.energy, sun.angle = SUN, math.radians(1.5)  # a small sun casts a solid shadow
    bpy.ops.object.camera_add(location=(0, -6.3, 1.85))
    camera = bpy.context.object
    camera.data.lens = 62
    camera.rotation_euler = (
        (Vector((0, 0, 0.9)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    scene.camera = camera
    with tempfile.TemporaryDirectory() as tmp:
        scene.render.filepath = str(Path(tmp) / "logo.png")
        bpy.ops.render.render(write_still=True)
        image = Image.open(scene.render.filepath).convert("RGBA")
    mask = Image.new("L", (4 * size, 4 * size))
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, 4 * size - 1, 4 * size - 1), radius=4 * size * RADIUS, fill=255
    )
    image.putalpha(mask.resize(image.size, Image.Resampling.LANCZOS))
    return image


def png(image: Image.Image, size: int) -> bytes:
    """Return the image scaled to a side of ``size`` pixels, as PNG bytes."""
    out = io.BytesIO()
    image.resize((size, size), Image.Resampling.LANCZOS).save(out, "PNG", optimize=True)
    return out.getvalue()


def main() -> None:
    """Render the logo and write the README image and mjweb's icon."""
    image = render(size=1024, samples=256)
    (ROOT / "docs" / "logo.png").write_bytes(png(image, 256))
    icon = base64.b64encode(png(image, 64)).decode()
    (ROOT / "mjweb" / "mjweb" / "web" / "icon.svg").write_text(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>\n"
        f"  <image width='64' height='64' href='data:image/png;base64,{icon}'/>\n"
        "</svg>\n"
    )


if __name__ == "__main__":
    main()
