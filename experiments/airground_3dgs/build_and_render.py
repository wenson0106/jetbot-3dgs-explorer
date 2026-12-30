"""Build procedural indoor apartment + detailed virtual JetBot in Blender 5.2 and render 3DGS cubemaps + showcase animation."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from scene_layout import DOOR_SPEC, JETBOT_CAM_Z, OBSTACLES, ROOM_D, ROOM_H, ROOM_W, WINDOW_SPEC


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["all", "build", "dataset", "showcase", "hero", "demo_capture", "demo_capture_hq"], default="all")
    ap.add_argument("--samples-dataset", type=int, default=24)
    ap.add_argument("--samples-showcase", type=int, default=14)
    ap.add_argument("--cube-size", type=int, default=512)
    ap.add_argument("--hero-out", type=Path, default=None)
    return ap.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_make_col(name: str) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_to_col(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def set_cycles_optix(samples: int = 24, bounces: int = 6) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX"
    sc.cycles.max_bounces = bounces
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 2
    sc.cycles.transparent_max_bounces = 4
    sc.cycles.sample_clamp_indirect = 8.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = 0.25


def make_image_from_np(name: str, arr_u8: np.ndarray) -> bpy.types.Image:
    h, w, _ = arr_u8.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.flipud(arr_u8).astype(np.float32) / 255.0
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def make_textured_mat(name: str, img: bpy.types.Image, roughness: float = 0.45, emission: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if emission > 0.0:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_solid_mat(
    name: str,
    color: tuple[float, float, float],
    roughness: float = 0.55,
    metallic: float = 0.0,
    emission: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0 and "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def make_wood_mat(name: str, c1: tuple[float, float, float], c2: tuple[float, float, float], scale: float = 6.0, roughness: float = 0.38, plank: bool = False) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    texc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale * 0.22, scale)
    nt.links.new(texc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.5
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Distortion"].default_value = 1.6
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (*c1, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (*c2, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    if plank:
        brick = nt.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.5
        brick.inputs["Scale"].default_value = 2.6
        brick.inputs["Mortar Size"].default_value = 0.012
        brick.inputs["Brick Width"].default_value = 1.3
        brick.inputs["Row Height"].default_value = 0.20
        brick.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
        brick.inputs["Color2"].default_value = (0.86, 0.80, 0.74, 1.0)
        brick.inputs["Mortar"].default_value = (0.18, 0.12, 0.08, 1.0)
        nt.links.new(texc.outputs["Object"], brick.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.85
        nt.links.new(ramp.outputs["Color"], mix.inputs[6])
        nt.links.new(brick.outputs["Color"], mix.inputs[7])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.18
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08
        bump.inputs["Distance"].default_value = 0.005
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_plaster_mat(name: str, base_col: tuple[float, float, float], alt_col: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.82
    texc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(texc.outputs["Object"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (*base_col, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (*alt_col, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_fabric_mat(name: str, col: tuple[float, float, float], roughness: float = 0.90) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    texc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 28.0
    wave.inputs["Distortion"].default_value = 1.0
    nt.links.new(texc.outputs["Object"], wave.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (col[0] * 0.86, col[1] * 0.86, col[2] * 0.86, 1.0)
    ramp.color_ramp.elements[1].color = (min(1.0, col[0] * 1.12), min(1.0, col[1] * 1.12), min(1.0, col[2] * 1.12), 1.0)
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.003
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_procedural_art_textures() -> dict[str, bpy.types.Image]:
    imgs: dict[str, bpy.types.Image] = {}
    # 1. Abstract mid-century painting (sofa wall)
    w, h = 512, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    art1 = np.full((h, w, 3), [235, 224, 205], dtype=np.uint8)
    m1 = ((xx - 170) ** 2 + (yy - 165) ** 2) < 96 ** 2
    art1[m1] = [206, 98, 64]
    m2 = ((xx - 335) ** 2 + (yy - 140) ** 2) < 78 ** 2
    art1[m2] = [44, 96, 118]
    art1[205:278, 90:425] = [218, 174, 82]
    art1[45:290, 248:260] = [32, 36, 40]
    art1[118:192, 305:385] = [225, 212, 188]
    imgs["art_sofa"] = make_image_from_np("art_sofa", art1)

    # 2. Geometric woven rug
    rw, rh = 512, 384
    ry, rx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    rug = np.full((rh, rw, 3), [212, 198, 178], dtype=np.uint8)
    # Diamond grid
    pat = np.abs((rx % 64) - 32) + np.abs((ry % 64) - 32)
    rug[(pat > 26) & (pat < 32)] = [72, 92, 108]
    rug[pat < 8] = [184, 112, 72]
    # Border stripes
    rug[:18, :] = [52, 68, 82]
    rug[-18:, :] = [52, 68, 82]
    rug[:, :18] = [52, 68, 82]
    rug[:, -18:] = [52, 68, 82]
    rug[26:34, 26:-26] = [184, 112, 72]
    rug[-34:-26, 26:-26] = [184, 112, 72]
    imgs["rug"] = make_image_from_np("rug", rug)

    # 3. TV wallpaper (mountain sunset)
    tw, th = 512, 288
    ty, tx = np.mgrid[0:th, 0:tw].astype(np.float32)
    t_norm = ty / float(th)
    tv = np.zeros((th, tw, 3), dtype=np.uint8)
    tv[:, :, 0] = np.clip(62 + 165 * (1.0 - t_norm), 0, 255).astype(np.uint8)
    tv[:, :, 1] = np.clip(95 + 88 * (1.0 - t_norm) - 35 * np.abs(t_norm - 0.5), 0, 255).astype(np.uint8)
    tv[:, :, 2] = np.clip(145 - 65 * t_norm, 0, 255).astype(np.uint8)
    sun = ((tx - 335) ** 2 + (ty - 115) ** 2) < 42 ** 2
    tv[sun] = [252, 224, 165]
    hill1 = ty > (175 + 26 * np.sin(tx * 0.015) + 12 * np.cos(tx * 0.04))
    tv[hill1] = [42, 62, 82]
    hill2 = ty > (212 + 18 * np.sin(tx * 0.02 + 1.4))
    tv[hill2] = [24, 34, 48]
    imgs["tv"] = make_image_from_np("tv_screen", tv)

    # 4. Study monitor (clean code/UI dashboard)
    mw, mh = 512, 320
    mon = np.full((mh, mw, 3), [18, 26, 38], dtype=np.uint8)
    mon[:28, :] = [30, 44, 62]
    mon[44:155, 22:245] = [28, 42, 58]
    mon[44:155, 265:490] = [28, 42, 58]
    mon[172:295, 22:490] = [25, 36, 52]
    for r_i, col in enumerate(([72, 212, 168], [86, 178, 245], [248, 192, 92], [180, 148, 245])):
        mon[68 + r_i * 18 : 78 + r_i * 18, 38 : 110 + (r_i * 31) % 100] = col
        mon[195 + r_i * 22 : 206 + r_i * 22, 42 : 220 + (r_i * 67) % 210] = col
    imgs["monitor"] = make_image_from_np("monitor_ui", mon)

    # 5. Dining wall botanical print
    bw, bh = 320, 400
    by, bx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    bot = np.full((bh, bw, 3), [238, 232, 220], dtype=np.uint8)
    for lx, ly, rx_e, ry_e, ang, c in (
        (160, 185, 34, 82, 0.25, [62, 118, 86]),
        (115, 220, 28, 62, -0.65, [82, 138, 98]),
        (206, 218, 28, 60, 0.72, [48, 98, 76]),
        (162, 118, 24, 52, -0.1, [98, 152, 108]),
    ):
        dx = (bx - lx) * math.cos(ang) + (by - ly) * math.sin(ang)
        dy = -(bx - lx) * math.sin(ang) + (by - ly) * math.cos(ang)
        bot[(dx / rx_e) ** 2 + (dy / ry_e) ** 2 < 1.0] = c
    bot[120:320, 158:163] = [44, 72, 54]
    imgs["art_dining"] = make_image_from_np("art_dining", bot)
    return imgs


def add_box(name: str, x0: float, y0: float, x1: float, y1: float, z0: float, z1: float, mat: bpy.types.Material, col: bpy.types.Collection, bevel: float = 0.0) -> bpy.types.Object:
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    sx, sy, sz = max(1e-4, x1 - x0), max(1e-4, y1 - y0), max(1e-4, z1 - z0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return link_to_col(obj, col)


def add_cyl(name: str, cx: float, cy: float, z0: float, z1: float, r: float, mat: bpy.types.Material, col: bpy.types.Collection, verts: int = 24) -> bpy.types.Object:
    cz = 0.5 * (z0 + z1)
    h = max(1e-4, z1 - z0)
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return link_to_col(obj, col)


def add_plane_uv(name: str, center: tuple[float, float, float], rot_euler: tuple[float, float, float], size_x: float, size_y: float, mat: bpy.types.Material, col: bpy.types.Collection) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=center, rotation=rot_euler)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_x, size_y, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    return link_to_col(obj, col)


def add_potted_plant(prefix: str, cx: float, cy: float, pot_r: float, pot_h: float, mat_pot: bpy.types.Material, mat_leaf: bpy.types.Material, mat_soil: bpy.types.Material, col: bpy.types.Collection) -> None:
    add_cyl(f"{prefix}_pot", cx, cy, 0.0, pot_h, pot_r, mat_pot, col, 24)
    add_cyl(f"{prefix}_soil", cx, cy, pot_h - 0.03, pot_h + 0.005, pot_r * 0.88, mat_soil, col, 18)
    rng = random.Random(hash(prefix) & 0xFFFF)
    for k in range(10):
        ang = k * (2.0 * math.pi / 10.0) + rng.uniform(-0.18, 0.18)
        elev = rng.uniform(0.32, 0.88)
        stem_h = rng.uniform(0.28, 0.62)
        lx = cx + math.cos(ang) * pot_r * rng.uniform(0.55, 1.35)
        ly = cy + math.sin(ang) * pot_r * rng.uniform(0.55, 1.35)
        lz = pot_h + stem_h * elev
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rng.uniform(0.08, 0.14), location=(lx, ly, lz))
        lf = bpy.context.active_object
        lf.name = f"{prefix}_leaf_{k}"
        lf.scale = (1.15, 0.62, 0.35)
        lf.rotation_euler = (rng.uniform(-0.4, 0.4), rng.uniform(-0.5, 0.5), ang)
        lf.data.materials.append(mat_leaf)
        link_to_col(lf, col)


def build_apartment(col_room: bpy.types.Collection, col_ceil: bpy.types.Collection, imgs: dict[str, bpy.types.Image]) -> None:
    mat_floor = make_wood_mat("OakFloor", (0.42, 0.27, 0.15), (0.64, 0.46, 0.28), scale=1.0, roughness=0.36, plank=True)
    mat_wall_a = make_plaster_mat("WarmWall", (0.78, 0.74, 0.67), (0.88, 0.84, 0.77))
    mat_wall_accent = make_plaster_mat("SageWall", (0.36, 0.46, 0.41), (0.44, 0.54, 0.49))
    mat_ceil = make_plaster_mat("CeilingMat", (0.86, 0.84, 0.80), (0.92, 0.90, 0.86))
    mat_walnut = make_wood_mat("WalnutWood", (0.14, 0.08, 0.045), (0.28, 0.17, 0.095), scale=3.5, roughness=0.34)
    mat_oak = make_wood_mat("LightOak", (0.48, 0.34, 0.20), (0.66, 0.50, 0.32), scale=3.5, roughness=0.40)
    mat_sofa = make_fabric_mat("SofaNavy", (0.16, 0.24, 0.36))
    mat_pillow_a = make_fabric_mat("PillowMustard", (0.76, 0.52, 0.14))
    mat_pillow_b = make_fabric_mat("PillowTerra", (0.66, 0.26, 0.18))
    mat_otto = make_fabric_mat("OttomanCream", (0.74, 0.67, 0.56))
    mat_curtain = make_fabric_mat("CurtainLinen", (0.78, 0.73, 0.64), roughness=0.92)
    mat_metal_dark = make_solid_mat("DarkMetal", (0.09, 0.10, 0.12), roughness=0.34, metallic=0.85)
    mat_brass = make_solid_mat("Brass", (0.76, 0.58, 0.24), roughness=0.28, metallic=0.92)
    mat_ceramic = make_solid_mat("CeramicWhite", (0.88, 0.86, 0.82), roughness=0.22)
    mat_pot = make_solid_mat("TerracottaPot", (0.58, 0.30, 0.19), roughness=0.72)
    mat_soil = make_solid_mat("Soil", (0.12, 0.08, 0.05), roughness=0.95)
    mat_leaf = make_solid_mat("LeafGreen", (0.16, 0.38, 0.17), roughness=0.52)
    mat_led = make_solid_mat("WarmLED", (1.0, 0.92, 0.78), roughness=0.2, emission=7.5)
    mat_lamp_shade = make_solid_mat("LampShade", (0.98, 0.86, 0.64), roughness=0.75, emission=3.8)
    mat_sky = make_solid_mat("DayWindowSky", (0.88, 0.93, 1.0), roughness=0.5, emission=4.2)

    mat_rug = make_textured_mat("RugMat", imgs["rug"], roughness=0.94)
    mat_art1 = make_textured_mat("ArtSofaMat", imgs["art_sofa"], roughness=0.55)
    mat_art2 = make_textured_mat("ArtDiningMat", imgs["art_dining"], roughness=0.55)
    mat_tv = make_textured_mat("TVMat", imgs["tv"], roughness=0.18, emission=1.8)
    mat_mon = make_textured_mat("MonitorMat", imgs["monitor"], roughness=0.20, emission=2.2)

    wt = 0.14
    # Floor & Ceiling
    add_box("Floor", -wt, -wt, ROOM_W + wt, ROOM_D + wt, -0.08, 0.0, mat_floor, col_room)
    add_box("Ceiling", -wt, -wt, ROOM_W + wt, ROOM_D + wt, ROOM_H, ROOM_H + 0.10, mat_ceil, col_ceil)

    # Outer walls
    add_box("Wall_South", -wt, -wt, ROOM_W + wt, 0.0, 0.0, ROOM_H, mat_wall_accent, col_room)  # accent wall behind sofa
    add_box("Wall_West", -wt, 0.0, 0.0, ROOM_D, 0.0, ROOM_H, mat_wall_a, col_room)
    add_box("Wall_East", ROOM_W, 0.0, ROOM_W + wt, ROOM_D, 0.0, ROOM_H, mat_wall_a, col_room)

    # North wall with living-room window cutout
    wx0, wx1, wz0, wz1 = WINDOW_SPEC["x0"], WINDOW_SPEC["x1"], WINDOW_SPEC["z0"], WINDOW_SPEC["z1"]
    add_box("Wall_North_L", -wt, ROOM_D, wx0, ROOM_D + wt, 0.0, ROOM_H, mat_wall_a, col_room)
    add_box("Wall_North_R", wx1, ROOM_D, ROOM_W + wt, ROOM_D + wt, 0.0, ROOM_H, mat_wall_a, col_room)
    add_box("Wall_North_Bot", wx0, ROOM_D, wx1, ROOM_D + wt, 0.0, wz0, mat_wall_a, col_room)
    add_box("Wall_North_Top", wx0, ROOM_D, wx1, ROOM_D + wt, wz1, ROOM_H, mat_wall_a, col_room)
    # Window glow panel, mullions, sill & linen curtains
    add_box("Window_Sky", wx0, ROOM_D + 0.08, wx1, ROOM_D + 0.12, wz0, wz1, mat_sky, col_room)
    add_box("Window_Sill", wx0 - 0.05, ROOM_D - 0.06, wx1 + 0.05, ROOM_D + 0.06, wz0 - 0.03, wz0 + 0.02, mat_walnut, col_room)
    add_box("Window_Mull_V", 0.5 * (wx0 + wx1) - 0.02, ROOM_D + 0.01, 0.5 * (wx0 + wx1) + 0.02, ROOM_D + 0.06, wz0, wz1, mat_metal_dark, col_room)
    add_box("Window_Mull_H", wx0, ROOM_D + 0.01, wx1, ROOM_D + 0.06, 0.5 * (wz0 + wz1) - 0.02, 0.5 * (wz0 + wz1) + 0.02, mat_metal_dark, col_room)
    add_box("Curtain_L", wx0 - 0.14, ROOM_D - 0.10, wx0 + 0.16, ROOM_D - 0.02, 0.20, 2.58, mat_curtain, col_room, bevel=0.02)
    add_box("Curtain_R", wx1 - 0.16, ROOM_D - 0.10, wx1 + 0.14, ROOM_D - 0.02, 0.20, 2.58, mat_curtain, col_room, bevel=0.02)
    add_cyl("Curtain_Rod", 0.5 * (wx0 + wx1), ROOM_D - 0.06, 2.58, 2.61, 0.014, mat_brass, col_room)  # short placeholder below
    rod = bpy.data.objects.get("Curtain_Rod")
    if rod:
        rod.rotation_euler = (0.0, math.pi * 0.5, 0.0)
        rod.scale = (1.0, 1.0, (wx1 - wx0 + 0.55) / 0.03)

    # Baseboards around perimeter
    bh = 0.09
    add_box("Baseboard_S", 0.0, 0.0, ROOM_W, 0.02, 0.0, bh, mat_walnut, col_room)
    add_box("Baseboard_W", 0.0, 0.0, 0.02, ROOM_D, 0.0, bh, mat_walnut, col_room)
    add_box("Baseboard_E", ROOM_W - 0.02, 0.0, ROOM_W, ROOM_D, 0.0, bh, mat_walnut, col_room)
    add_box("Baseboard_N", 0.0, ROOM_D - 0.02, ROOM_W, ROOM_D, 0.0, bh, mat_walnut, col_room)

    # Entrance door (North-East wall)
    dx0, dx1, dz1 = DOOR_SPEC["x0"], DOOR_SPEC["x1"], DOOR_SPEC["z1"]
    add_box("Door_Frame_L", dx0 - 0.05, ROOM_D - 0.04, dx0, ROOM_D + 0.01, 0.0, dz1 + 0.05, mat_walnut, col_room)
    add_box("Door_Frame_R", dx1, ROOM_D - 0.04, dx1 + 0.05, ROOM_D + 0.01, 0.0, dz1 + 0.05, mat_walnut, col_room)
    add_box("Door_Frame_T", dx0 - 0.05, ROOM_D - 0.04, dx1 + 0.05, ROOM_D + 0.01, dz1, dz1 + 0.05, mat_walnut, col_room)
    add_box("Door_Panel", dx0, ROOM_D - 0.025, dx1, ROOM_D + 0.005, 0.0, dz1, mat_oak, col_room)
    add_box("Door_Handle", dx0 + 0.08, ROOM_D - 0.07, dx0 + 0.17, ROOM_D - 0.025, 0.96, 0.99, mat_brass, col_room)

    # Interior partition wall (exact layout footprint) + decorative walnut slats
    add_box("Partition_Wall", 3.48, 0.0, 3.64, 2.95, 0.0, ROOM_H, mat_wall_a, col_room)
    for si in range(4):
        sy = 2.40 + si * 0.13
        add_box(f"Part_Slat_{si}", 3.45, sy, 3.48, sy + 0.05, 0.0, ROOM_H, mat_walnut, col_room)
        add_box(f"Part_SlatR_{si}", 3.64, sy, 3.67, sy + 0.05, 0.0, ROOM_H, mat_walnut, col_room)

    # Recessed LED ceiling panels (in Ceiling collection)
    for lx, ly in ((1.75, 2.6), (4.95, 2.6), (1.75, 4.1)):
        add_box(f"Ceil_LED_{lx}_{ly}", lx - 0.28, ly - 0.28, lx + 0.28, ly + 0.28, ROOM_H - 0.02, ROOM_H + 0.005, mat_led, col_ceil)

    # --- Living Room ---
    # Woven Rug (flat, z=0.004 so JetBot drives smoothly over it)
    add_plane_uv("Living_Rug", (1.58, 2.22, 0.004), (0.0, 0.0, 0.0), 2.35, 1.75, mat_rug, col_room)

    # Sofa (0.25..2.45, 0.35..1.25)
    add_box("Sofa_Base", 0.25, 0.35, 2.45, 1.25, 0.08, 0.34, mat_walnut, col_room, bevel=0.015)
    for i in range(3):
        cx0 = 0.38 + i * 0.65
        add_box(f"Sofa_Seat_{i}", cx0, 0.45, cx0 + 0.63, 1.23, 0.34, 0.48, mat_sofa, col_room, bevel=0.04)
        add_box(f"Sofa_Back_{i}", cx0, 0.36, cx0 + 0.63, 0.56, 0.46, 0.85, mat_sofa, col_room, bevel=0.045)
    add_box("Sofa_Arm_L", 0.25, 0.35, 0.38, 1.25, 0.34, 0.68, mat_sofa, col_room, bevel=0.03)
    add_box("Sofa_Arm_R", 2.32, 0.35, 2.45, 1.25, 0.34, 0.68, mat_sofa, col_room, bevel=0.03)
    add_box("Pillow_1", 0.44, 0.58, 0.78, 0.76, 0.48, 0.76, mat_pillow_a, col_room, bevel=0.04)
    add_box("Pillow_2", 1.90, 0.58, 2.24, 0.76, 0.48, 0.76, mat_pillow_b, col_room, bevel=0.04)
    for lx in (0.34, 2.36):
        for ly in (0.44, 1.16):
            add_cyl(f"Sofa_Leg_{lx}_{ly}", lx, ly, 0.0, 0.08, 0.025, mat_metal_dark, col_room, 12)

    # Framed painting on South wall above sofa
    add_box("Art_Sofa_Frame", 0.78, 0.005, 1.98, 0.045, 1.24, 2.02, mat_walnut, col_room)
    add_plane_uv("Art_Sofa_Canvas", (1.38, 0.048, 1.63), (math.pi * 0.5, 0.0, 0.0), 1.12, 0.70, mat_art1, col_room)

    # Coffee Table (0.85..2.05, 1.85..2.55)
    add_box("Coffee_Top", 0.85, 1.85, 2.05, 2.55, 0.40, 0.45, mat_oak, col_room, bevel=0.015)
    add_box("Coffee_Shelf", 0.92, 1.92, 1.98, 2.48, 0.16, 0.19, mat_walnut, col_room)
    for lx in (0.91, 1.99):
        for ly in (1.91, 2.49):
            add_cyl(f"Coffee_Leg_{lx}_{ly}", lx, ly, 0.0, 0.40, 0.022, mat_metal_dark, col_room, 12)
    add_box("Coffee_Book1", 1.05, 2.05, 1.32, 2.30, 0.45, 0.48, mat_pillow_b, col_room)
    add_box("Coffee_Book2", 1.08, 2.08, 1.30, 2.28, 0.48, 0.505, mat_ceramic, col_room)
    add_cyl("Coffee_Mug", 1.68, 2.20, 0.45, 0.54, 0.042, mat_ceramic, col_room, 18)

    # Ottoman (2.55..3.05, 1.80..2.30)
    add_cyl("Ottoman_Body", 2.80, 2.05, 0.06, 0.40, 0.24, mat_otto, col_room, 28)
    add_cyl("Ottoman_Ring", 2.80, 2.05, 0.0, 0.06, 0.21, mat_walnut, col_room, 28)

    # Floor Lamp (2.70..3.15, 0.25..0.70)
    add_cyl("Lamp_Base", 2.92, 0.48, 0.0, 0.04, 0.18, mat_metal_dark, col_room, 24)
    add_cyl("Lamp_Pole", 2.92, 0.48, 0.04, 1.48, 0.018, mat_brass, col_room, 16)
    add_cyl("Lamp_Shade", 2.92, 0.48, 1.34, 1.64, 0.19, mat_lamp_shade, col_room, 28)

    # TV Console & TV (0.70..2.45, 4.55..5.05)
    add_box("TV_Console", 0.70, 4.55, 2.45, 5.05, 0.08, 0.52, mat_walnut, col_room, bevel=0.012)
    add_box("TV_Door_L", 0.74, 4.53, 1.54, 4.55, 0.12, 0.48, mat_oak, col_room)
    add_box("TV_Door_R", 1.60, 4.53, 2.41, 4.55, 0.12, 0.48, mat_oak, col_room)
    for lx in (0.78, 2.37):
        for ly in (4.62, 4.98):
            add_cyl(f"TVC_Leg_{lx}_{ly}", lx, ly, 0.0, 0.08, 0.022, mat_metal_dark, col_room, 12)
    # TV Stand + Screen (raised cleanly on wall/console)
    add_box("TV_Stand", 1.32, 4.72, 1.82, 4.88, 0.52, 0.55, mat_metal_dark, col_room)
    add_box("TV_Neck", 1.52, 4.78, 1.62, 4.84, 0.55, 0.68, mat_metal_dark, col_room)
    add_box("TV_Frame", 0.90, 4.74, 2.26, 4.80, 0.66, 1.44, mat_metal_dark, col_room, bevel=0.008)
    add_plane_uv("TV_Screen", (1.58, 4.738, 1.05), (math.pi * 0.5, 0.0, math.pi), 1.30, 0.72, mat_tv, col_room)

    # Corner Potted Plant (0.18..0.62, 4.45..4.95)
    add_potted_plant("LivingPlant", 0.40, 4.70, 0.18, 0.34, mat_pot, mat_leaf, mat_soil, col_room)

    # --- Study & Dining ---
    # Study Desk (5.40..6.25, 2.75..4.45)
    add_box("Desk_Top", 5.40, 2.75, 6.25, 4.45, 0.72, 0.76, mat_oak, col_room, bevel=0.012)
    add_box("Desk_Leg_S", 5.46, 2.80, 6.20, 2.88, 0.0, 0.72, mat_metal_dark, col_room)
    add_box("Desk_Leg_N", 5.46, 4.32, 6.20, 4.40, 0.0, 0.72, mat_metal_dark, col_room)
    # Monitor + Keyboard
    add_box("Mon_Base", 5.95, 3.45, 6.14, 3.75, 0.76, 0.785, mat_metal_dark, col_room)
    add_box("Mon_Arm", 6.02, 3.57, 6.08, 3.63, 0.785, 0.96, mat_metal_dark, col_room)
    add_box("Mon_Body", 5.96, 3.22, 6.02, 3.98, 0.92, 1.38, mat_metal_dark, col_room, bevel=0.008)
    add_plane_uv("Mon_Screen", (5.958, 3.60, 1.15), (math.pi * 0.5, 0.0, -math.pi * 0.5), 0.72, 0.42, mat_mon, col_room)
    add_box("Keyboard", 5.58, 3.38, 5.76, 3.82, 0.76, 0.78, mat_metal_dark, col_room)

    # Office Chair (4.85..5.38, 3.30..3.90)
    add_cyl("Chair_Stem", 5.12, 3.60, 0.06, 0.46, 0.025, mat_metal_dark, col_room, 16)
    for ai in range(5):
        ang = ai * (2.0 * math.pi / 5.0)
        bx = 5.12 + math.cos(ang) * 0.14
        by = 3.60 + math.sin(ang) * 0.14
        arm = add_box(f"Chair_Base_{ai}", bx - 0.12, by - 0.02, bx + 0.12, by + 0.02, 0.03, 0.07, mat_metal_dark, col_room)
        arm.rotation_euler = (0.0, 0.0, ang)
    add_box("Chair_Seat", 4.90, 3.36, 5.34, 3.84, 0.46, 0.52, mat_sofa, col_room, bevel=0.03)
    add_box("Chair_Back", 4.87, 3.38, 4.95, 3.82, 0.52, 1.02, mat_sofa, col_room, bevel=0.035)

    # Bookshelf (5.85..6.32, 0.45..2.35)
    add_box("Shelf_Back", 6.29, 0.45, 6.32, 2.35, 0.0, 2.10, mat_walnut, col_room)
    add_box("Shelf_SideS", 5.85, 0.45, 6.32, 0.50, 0.0, 2.10, mat_walnut, col_room)
    add_box("Shelf_SideN", 5.85, 2.30, 6.32, 2.35, 0.0, 2.10, mat_walnut, col_room)
    book_mats = [
        make_solid_mat("BkRed", (0.64, 0.22, 0.18), 0.7),
        make_solid_mat("BkTeal", (0.18, 0.46, 0.48), 0.7),
        make_solid_mat("BkGold", (0.76, 0.58, 0.20), 0.7),
        make_solid_mat("BkCream", (0.82, 0.77, 0.68), 0.7),
        make_solid_mat("BkNavy", (0.16, 0.24, 0.42), 0.7),
    ]
    rng = random.Random(42)
    for ti, tz in enumerate((0.04, 0.52, 1.02, 1.52, 2.04)):
        add_box(f"Shelf_Board_{ti}", 5.85, 0.45, 6.32, 2.35, tz, tz + 0.04, mat_walnut, col_room)
        if ti < 4:
            by = 0.54
            bi = 0
            while by < 2.18:
                bw = rng.uniform(0.055, 0.095)
                bh_b = rng.uniform(0.24, 0.36)
                bd = rng.uniform(0.18, 0.28)
                add_box(f"Book_{ti}_{bi}", 6.26 - bd, by, 6.26, by + bw, tz + 0.04, tz + 0.04 + bh_b, book_mats[(ti + bi) % len(book_mats)], col_room)
                by += bw + rng.uniform(0.008, 0.04)
                bi += 1

    # Dining Table (4.15..5.15, 0.85..1.85) + pendant lamp + botanical art
    add_box("Dining_Top", 4.15, 0.85, 5.15, 1.85, 0.72, 0.76, mat_oak, col_room, bevel=0.015)
    for lx in (4.24, 5.06):
        for ly in (0.94, 1.76):
            add_cyl(f"Din_Leg_{lx}_{ly}", lx, ly, 0.0, 0.72, 0.032, mat_walnut, col_room, 16)
    add_cyl("Dining_Bowl", 4.65, 1.35, 0.76, 0.84, 0.14, mat_ceramic, col_room, 24)
    add_box("Art_Din_Frame", 4.25, 0.005, 4.95, 0.04, 1.15, 1.98, mat_walnut, col_room)
    add_plane_uv("Art_Din_Canvas", (4.60, 0.043, 1.565), (math.pi * 0.5, 0.0, 0.0), 0.64, 0.78, mat_art2, col_room)

    # Dining Pendant (in Ceiling col so cutaway stays clear)
    add_cyl("Pendant_Cord", 4.65, 1.35, 1.92, ROOM_H, 0.008, mat_metal_dark, col_ceil, 12)
    add_cyl("Pendant_Shade", 4.65, 1.35, 1.78, 1.94, 0.22, mat_lamp_shade, col_ceil, 28)

    # Side Cabinet (3.75..4.85, 4.55..5.05) + small plant
    add_box("SideCab_Body", 3.75, 4.55, 4.85, 5.05, 0.10, 0.82, mat_oak, col_room, bevel=0.012)
    for lx in (3.82, 4.78):
        for ly in (4.62, 4.98):
            add_cyl(f"SC_Leg_{lx}_{ly}", lx, ly, 0.0, 0.10, 0.022, mat_metal_dark, col_room, 12)
    add_cyl("SC_Pot", 4.30, 4.80, 0.82, 1.00, 0.09, mat_ceramic, col_room, 18)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.14, location=(4.30, 4.80, 1.12))
    pl = bpy.context.active_object
    pl.name = "SC_Plant"
    pl.data.materials.append(mat_leaf)
    link_to_col(pl, col_room)


def setup_lights(col_lights: bpy.types.Collection) -> None:
    def add_area(name: str, loc: tuple[float, float, float], rot: tuple[float, float, float], energy: float, size_x: float, size_y: float, color: tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = rot
        link_to_col(lo, col_lights)

    # Strong daylight streaming from North living-room window
    add_area("Win_Daylight", (1.75, ROOM_D - 0.15, 1.65), (-math.pi * 0.36, 0.0, 0.0), 210.0, 1.85, 1.35, (0.94, 0.96, 1.0))
    # Ceiling warm fills (uniformly lit indoor look for clean 3DGS)
    add_area("Living_Main", (1.75, 2.55, 2.66), (0.0, 0.0, 0.0), 145.0, 1.5, 1.5, (1.0, 0.94, 0.85))
    add_area("Study_Main", (4.95, 3.05, 2.66), (0.0, 0.0, 0.0), 135.0, 1.4, 1.4, (1.0, 0.95, 0.88))
    add_area("Dining_Warm", (4.65, 1.35, 1.72), (0.0, 0.0, 0.0), 55.0, 0.45, 0.45, (1.0, 0.86, 0.66))
    # Soft floor lamp accent
    pl_d = bpy.data.lights.new("FloorLamp_Pt", type="POINT")
    pl_d.energy = 38.0
    pl_d.color = (1.0, 0.80, 0.56)
    pl_d.shadow_soft_size = 0.22
    pl_o = bpy.data.objects.new("FloorLamp_Pt", pl_d)
    pl_o.location = (2.92, 0.48, 1.46)
    link_to_col(pl_o, col_lights)

    # Soft ambient world so dark corners never clip pure black
    world = bpy.data.worlds.new("IndoorWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.30, 0.32, 0.36, 1.0)
    bg.inputs["Strength"].default_value = 0.45


def _import_stl_part(stl_path: Path, name: str, mat: bpy.types.Material, col: bpy.types.Collection, global_scale: float = 0.001) -> bpy.types.Object:
    bpy.ops.wm.stl_import(filepath=str(stl_path), global_scale=global_scale)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    # Smooth shading gives crisp highlights on curved CAD housings & tires
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return link_to_col(obj, col)


def build_jetbot(col_jb: bpy.types.Collection, assets_dir: Path | None = None) -> dict[str, bpy.types.Object]:
    """Assemble official NVIDIA JetBot v3 CAD + Ricoh Theta V 360 camera CAD facing local +X."""
    if assets_dir is None:
        assets_dir = Path(r"d:\3D Gaussian Splatting\data\jetbot_sim\assets")
    chassis_stl = assets_dir / "JetBot-v3-Chassis.stl"
    wheel_stl = assets_dir / "JetBot-v3-Wheel.stl"
    theta_stl = assets_dir / "theta_v.stl"

    root = bpy.data.objects.new("JetBot_Root", None)
    root.empty_display_size = 0.1
    link_to_col(root, col_jb)

    mat_chassis = make_solid_mat("JB_ChassisMat", (0.11, 0.12, 0.14), roughness=0.38, metallic=0.22)
    mat_green = make_solid_mat("JB_NvidiaGreen", (0.44, 0.80, 0.09), roughness=0.30, metallic=0.18)
    mat_tire = make_solid_mat("JB_Tire", (0.045, 0.045, 0.05), roughness=0.80, metallic=0.05)
    mat_alu = make_solid_mat("JB_Aluminum", (0.76, 0.78, 0.82), roughness=0.24, metallic=0.92)
    mat_theta = make_solid_mat("JB_ThetaBody", (0.20, 0.22, 0.26), roughness=0.30, metallic=0.72)
    mat_lens = make_solid_mat("JB_Lens360", (0.02, 0.03, 0.05), roughness=0.03, metallic=0.94)
    mat_led_g = make_solid_mat("JB_StatusLED", (0.20, 1.0, 0.42), roughness=0.15, emission=14.0)
    mat_cyan = make_solid_mat("JB_CyanLED", (0.10, 0.88, 1.0), roughness=0.15, emission=9.0)

    def attach(obj: bpy.types.Object, parent: bpy.types.Object = root) -> bpy.types.Object:
        obj.parent = parent
        return obj

    # 1. Official NVIDIA JetBot v3 Chassis (dusty-nv/jetbot_ros SDF pose: 0,0,0.043, pi/2, 0, pi/2)
    chassis = _import_stl_part(chassis_stl, "JB_Chassis_CAD", mat_chassis, col_jb, global_scale=0.001)
    chassis.location = (0.0, 0.0, 0.043)
    chassis.rotation_euler = (math.pi * 0.5, 0.0, math.pi * 0.5)
    attach(chassis)

    # Subtle Jetson Nano heatsink (remove boxy cover since real CAD already includes detailed Nano heatsink!)
    attach(add_box("JB_FrontStrip", 0.062, -0.032, 0.068, 0.032, 0.064, 0.072, mat_green, col_jb, bevel=0.001))
    attach(add_box("JB_FrontLED", 0.066, -0.018, 0.070, 0.018, 0.075, 0.079, mat_cyan, col_jb))

    # 2. Official JetBot v3 Wheels on symmetric pivots spinning around local Y axis
    # Measured raw wheel: X in [0, 8mm], Y/Z radius ~30mm -> rotate Z=90deg maps X -> +Y (thickness in [0, 8mm]).
    wheel_pivots = {}
    for side, wy in (("L", 0.056), ("R", -0.056)):
        pivot = bpy.data.objects.new(f"JB_WheelPivot_{side}", None)
        pivot.empty_display_size = 0.02
        pivot.location = (0.030, wy, 0.030)
        link_to_col(pivot, col_jb)
        attach(pivot, root)

        w_obj = _import_stl_part(wheel_stl, f"JB_Wheel_{side}", mat_tire, col_jb, global_scale=0.001)
        # Center the 8mm wheel thickness (Y in [0, 0.008] after +90deg Z rot) cleanly on pivot Y=0
        w_obj.rotation_euler = (0.0, 0.0, math.pi * 0.5)
        w_obj.location = (0.0, -0.004, 0.0)
        attach(w_obj, pivot)

        # Bright NVIDIA-green spoke hub ring + index bar centered on outer face of wheel
        hub_y = 0.0055 if side == "L" else -0.0055
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.015, depth=0.004, location=(0.0, hub_y, 0.0), rotation=(math.pi * 0.5, 0.0, 0.0))
        hub = bpy.context.active_object
        hub.name = f"JB_WheelHub_{side}"
        hub.data.materials.append(mat_green)
        link_to_col(hub, col_jb)
        attach(hub, pivot)
        bar_y = 0.0075 if side == "L" else -0.0075
        bar = add_box(f"JB_WheelBar_{side}", -0.0025, bar_y - 0.002, 0.015, bar_y + 0.002, -0.0025, 0.0025, mat_alu, col_jb)
        attach(bar, pivot)

        wheel_pivots[side] = pivot

    # 2.5 Open-source LDS-01 2D LiDAR module mounted cleanly on front-center deck bracket
    lds_stl = assets_dir / "lds.stl"
    if lds_stl.exists():
        mat_lidar_body = make_solid_mat("JB_LiDAR_Body", (0.14, 0.15, 0.18), roughness=0.35, metallic=0.30)
        mat_lidar_ring = make_solid_mat("JB_LiDAR_Ring", (1.0, 0.24, 0.20), roughness=0.18, emission=7.5)
        attach(add_cyl("JB_LiDAR_MountL", 0.024, 0.018, 0.088, 0.114, 0.004, mat_alu, col_jb, 12))
        attach(add_cyl("JB_LiDAR_MountR", 0.024, -0.018, 0.088, 0.114, 0.004, mat_alu, col_jb, 12))
        attach(add_box("JB_LiDAR_Plate", -0.006, -0.024, 0.056, 0.024, 0.112, 0.116, mat_chassis, col_jb, bevel=0.001))
        lidar_obj = _import_stl_part(lds_stl, "JB_LiDAR_CAD", mat_lidar_body, col_jb, global_scale=0.00072)
        # Raw LDS bounds (mm): X [-33.0, 60.85] (cx=13.9), Y [-34.4, 34.5] (cy=0.06), Z [-30.2, 9.0]
        lidar_obj.rotation_euler = (0.0, 0.0, math.pi)  # point cable/rear toward mast, turret toward +X
        lidar_obj.location = (0.026 + 0.0139 * 0.72, 0.0, 0.116 + 0.0302 * 0.72)
        attach(lidar_obj)
        # Glowing thin laser window ring around spinning turret
        attach(add_cyl("JB_LiDAR_LaserRing", 0.026, 0.0, 0.132, 0.136, 0.0245, mat_lidar_ring, col_jb, 28))

    # 3. Brushed aluminum 1/4"-20 tripod riser pole mounted cleanly on rear-center deck
    pole_x = -0.020
    attach(add_cyl("JB_RiserBase", pole_x, 0.0, 0.072, 0.098, 0.016, mat_chassis, col_jb, 24))
    attach(add_cyl("JB_Mast", pole_x, 0.0, 0.098, 0.168, 0.0068, mat_alu, col_jb, 20))
    attach(add_cyl("JB_TripodCollar", pole_x, 0.0, 0.162, 0.175, 0.012, mat_chassis, col_jb, 20))

    # 4. Real Ricoh Theta V 360° camera CAD (45 x 23 x 130.2 mm)
    # Raw bounds (mm): X [-18.995, 26.0] (cx=3.50), Y [-21.0, 2.0] (cy=-9.50), Z [-0.2, 130.0]
    # Rotate Z=90deg so thin lens faces point along +X and -X.
    theta_pivot = bpy.data.objects.new("JB_ThetaMount", None)
    theta_pivot.empty_display_size = 0.02
    theta_pivot.location = (pole_x, 0.0, 0.173)
    link_to_col(theta_pivot, col_jb)
    attach(theta_pivot, root)

    theta_obj = _import_stl_part(theta_stl, "JB_RicohThetaV_CAD", mat_theta, col_jb, global_scale=0.001)
    theta_obj.rotation_euler = (0.0, 0.0, math.pi * 0.5)
    # After +90deg Z rotation: (cx, cy) -> (-cy, cx) = (+0.0095, +0.0035); subtract to center on pivot
    theta_obj.location = (-0.0095, -0.0035, 0.0002)
    attach(theta_obj, theta_pivot)

    # Dual glossy hemispherical fisheye lenses protruding cleanly on +X and -X faces (at local z=0.105 -> world ~0.280m)
    lens_z = 0.105
    for lx_s, sx in (("F", 0.0115), ("B", -0.0115)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.0115, location=(sx, 0.0, lens_z))
        lens = bpy.context.active_object
        lens.name = f"JB_ThetaLens_{lx_s}"
        lens.scale = (0.72, 1.0, 1.0)
        lens.data.materials.append(mat_lens)
        for poly in lens.data.polygons:
            poly.use_smooth = True
        link_to_col(lens, col_jb)
        attach(lens, theta_pivot)

        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0132, depth=0.005, location=(sx * 0.88, 0.0, lens_z), rotation=(0.0, math.pi * 0.5, 0.0))
        bezel = bpy.context.active_object
        bezel.name = f"JB_ThetaBezel_{lx_s}"
        bezel.data.materials.append(mat_chassis)
        link_to_col(bezel, col_jb)
        attach(bezel, theta_pivot)

    # Glowing green Theta recording indicator LED embedded flush on front face
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0024, location=(0.0108, 0.0, 0.072))
    led = bpy.context.active_object
    led.name = "JB_ThetaLED"
    led.data.materials.append(mat_led_g)
    link_to_col(led, col_jb)
    attach(led, theta_pivot)

    # Slight uniform upscale (1.20x) for crisp visibility while staying within ROBOT_RADIUS=0.22m
    root.scale = (1.20, 1.20, 1.20)
    return {"root": root, "wheel_l": wheel_pivots["L"], "wheel_r": wheel_pivots["R"]}


def look_matrix(pos: Vector, target: Vector, up_hint: Vector = Vector((0.0, 0.0, 1.0))) -> Matrix:
    """Blender camera matrix_world looking from pos -> target (-Z forward, +Y up)."""
    fwd = (target - pos).normalized()
    right = fwd.cross(up_hint)
    if right.length < 1e-5:
        right = fwd.cross(Vector((0.0, 1.0, 0.0)))
    right.normalize()
    up = right.cross(fwd).normalized()
    m = Matrix.Identity(4)
    m[0][0], m[1][0], m[2][0] = right.x, right.y, right.z
    m[0][1], m[1][1], m[2][1] = up.x, up.y, up.z
    m[0][2], m[1][2], m[2][2] = -fwd.x, -fwd.y, -fwd.z
    m[0][3], m[1][3], m[2][3] = pos.x, pos.y, pos.z
    return m


def blender_to_cv_c2w(m_bl: Matrix) -> np.ndarray:
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.array(m_bl, dtype=np.float64) @ flip


def cubemap_rotations() -> list[tuple[str, Vector, Vector]]:
    """6 exact 90-degree cubemap directions (name, forward, up_hint) in Blender +Z up world."""
    return [
        ("front", Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("right", Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("back", Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("left", Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))),
        ("up", Vector((0.0, 0.0, 1.0)), Vector((-1.0, 0.0, 0.0))),
        ("down", Vector((0.0, 0.0, -1.0)), Vector((1.0, 0.0, 0.0))),
    ]


def build_swept_ribbon_mesh(name: str, pts_xy: list[tuple[float, float]], half_w: float, z: float, mat: bpy.types.Material, col: bpy.types.Collection) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    link_to_col(obj, col)
    update_ribbon_geometry(obj, pts_xy, half_w, z)
    return obj


def update_ribbon_geometry(obj: bpy.types.Object, pts_xy: list[tuple[float, float]], half_w: float, z: float) -> None:
    """Build a flat miter-clamped floor ribbon that never twists or spikes at sharp turns."""
    # Deduplicate near-identical consecutive points (e.g. in-place pivot frames)
    dedup: list[tuple[float, float]] = []
    for p in pts_xy:
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 0.025:
            dedup.append((float(p[0]), float(p[1])))
    if len(dedup) < 2:
        p0 = dedup[0] if dedup else (0.0, 0.0)
        dedup = [p0, (p0[0] + 0.01, p0[1])]

    verts = []
    faces = []
    n = len(dedup)
    for i in range(n):
        if i == 0:
            dx, dy = dedup[1][0] - dedup[0][0], dedup[1][1] - dedup[0][1]
            ln = max(math.hypot(dx, dy), 1e-6)
            mx, my = -dy / ln, dx / ln
            m_len = half_w
        elif i == n - 1:
            dx, dy = dedup[-1][0] - dedup[-2][0], dedup[-1][1] - dedup[-2][1]
            ln = max(math.hypot(dx, dy), 1e-6)
            mx, my = -dy / ln, dx / ln
            m_len = half_w
        else:
            d1x, d1y = dedup[i][0] - dedup[i - 1][0], dedup[i][1] - dedup[i - 1][1]
            l1 = max(math.hypot(d1x, d1y), 1e-6)
            n1x, n1y = -d1y / l1, d1x / l1
            d2x, d2y = dedup[i + 1][0] - dedup[i][0], dedup[i + 1][1] - dedup[i][1]
            l2 = max(math.hypot(d2x, d2y), 1e-6)
            n2x, n2y = -d2y / l2, d2x / l2
            bx, by = n1x + n2x, n1y + n2y
            bl = math.hypot(bx, by)
            if bl < 1e-4:
                mx, my, m_len = n1x, n1y, half_w
            else:
                mx, my = bx / bl, by / bl
                denom = max(mx * n1x + my * n1y, 0.55)  # clamp miter so sharp corners stay neat
                m_len = min(half_w / denom, half_w * 1.65)
        verts.append((dedup[i][0] + mx * m_len, dedup[i][1] + my * m_len, z))
        verts.append((dedup[i][0] - mx * m_len, dedup[i][1] - my * m_len, z))
        if i > 0:
            b = (i - 1) * 2
            faces.append((b, b + 1, b + 3, b + 2))
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], faces)
    mesh.update()


def render_dataset(out_dir: Path, samples: int, cube_size: int) -> None:
    sc = bpy.context.scene
    cov = json.loads((out_dir / "coverage_path.json").read_text(encoding="utf-8"))
    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_jb.hide_render = True
    col_ceil.hide_render = False
    if "Showcase" in bpy.data.collections:
        bpy.data.collections["Showcase"].hide_render = True

    set_cycles_optix(samples=samples, bounces=6)
    sc.render.resolution_x = cube_size
    sc.render.resolution_y = cube_size
    sc.render.resolution_percentage = 100

    cam_data = bpy.data.cameras.new("CubeCam")
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.pi * 0.5  # exact 90 deg FOV
    cam_data.clip_start = 0.03
    cam_data.clip_end = 25.0
    cam_obj = bpy.data.objects.new("CubeCam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    fx = fy = float(cube_size) * 0.5
    cx = cy = float(cube_size) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    img_dir = out_dir / "dataset" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    cameras_json = []
    face_defs = cubemap_rotations()

    def render_station_group(stations: list[dict], split: str) -> None:
        nonlocal depsgraph
        t0 = time.time()
        for si, st in enumerate(stations):
            pos = Vector((float(st["x"]), float(st["y"]), float(st["z"])))
            yaw = float(st.get("yaw", 0.0))
            rz = Matrix.Rotation(yaw, 3, "Z")
            for fname, fwd_l, up_l in face_defs:
                fwd_w = (rz @ fwd_l).normalized()
                up_w = (rz @ up_l).normalized()
                m_bl = look_matrix(pos, pos + fwd_w, up_w)
                cam_obj.matrix_world = m_bl
                c2w = blender_to_cv_c2w(m_bl)
                w2c = np.linalg.inv(c2w)

                img_name = f"{st['id']}_{fname}.png"
                img_path = img_dir / img_name
                if not img_path.exists():
                    sc.render.filepath = str(img_path)
                    bpy.ops.render.render(write_still=True)

                cameras_json.append({
                    "name": img_name,
                    "split": split,
                    "station_id": st["id"],
                    "face": fname,
                    "width": cube_size,
                    "height": cube_size,
                    "fx": fx,
                    "fy": fy,
                    "cx": cx,
                    "cy": cy,
                    "c2w": c2w.tolist(),
                    "w2c": w2c.tolist(),
                })
            if (si + 1) % 18 == 0 or si == len(stations) - 1:
                print(f"[dataset:{split}] {si + 1}/{len(stations)} stations ({(si+1)*6} views) in {time.time()-t0:.1f}s", flush=True)

    render_station_group(cov["train_stations"], "train")
    render_station_group(cov["val_stations"], "val")

    # Automated projection sanity check on camera 0
    depsgraph = bpy.context.evaluated_depsgraph_get()
    c0 = cameras_json[0]
    c2w0 = np.array(c0["c2w"], dtype=np.float64)
    w2c0 = np.array(c0["w2c"], dtype=np.float64)
    max_err = 0.0
    hits = 0
    rng = np.random.default_rng(7)
    for _ in range(200):
        u = float(rng.uniform(20, cube_size - 20))
        v = float(rng.uniform(20, cube_size - 20))
        ray_cv = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        ray_cv /= np.linalg.norm(ray_cv)
        dir_w = c2w0[:3, :3] @ ray_cv
        orig_w = c2w0[:3, 3]
        ok, loc, _norm, _idx, _obj, _m = sc.ray_cast(depsgraph, Vector(orig_w), Vector(dir_w), distance=20.0)
        if not ok:
            continue
        p_w = np.array([loc.x, loc.y, loc.z, 1.0], dtype=np.float64)
        p_c = w2c0 @ p_w
        if p_c[2] <= 0.05:
            continue
        up = fx * p_c[0] / p_c[2] + cx
        vp = fy * p_c[1] / p_c[2] + cy
        err = math.hypot(up - u, vp - v)
        max_err = max(max_err, err)
        hits += 1
    print(f"[dataset:sanity] ray projection hits={hits}/200 max_pixel_err={max_err:.5f} px", flush=True)
    if hits < 50 or max_err >= 0.75:
        raise RuntimeError(f"Projection sanity check failed: hits={hits}, max_err={max_err}")

    # Sample exact lit surface init_points.npz via 20x20 ray grid per training face
    print("[dataset:init_pts] Ray-casting clean dense surface initialization...", flush=True)
    g_n = 20
    us = np.linspace(12.0, cube_size - 12.0, g_n)
    vs = np.linspace(12.0, cube_size - 12.0, g_n)
    pts_xyz = []
    pts_rgb = []
    for entry in cameras_json:
        if entry["split"] != "train":
            continue
        c2w = np.array(entry["c2w"], dtype=np.float64)
        orig_w = Vector(c2w[:3, 3])
        R = c2w[:3, :3]
        im = bpy.data.images.load(str(img_dir / entry["name"]), check_existing=False)
        px = np.empty(cube_size * cube_size * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(cube_size, cube_size, 4)  # bottom-up in Blender
        bpy.data.images.remove(im)
        for v in vs:
            vi_top = int(round(v))
            vi_bl = cube_size - 1 - vi_top
            for u in us:
                ui = int(round(u))
                ray_cv = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
                ray_cv /= np.linalg.norm(ray_cv)
                dir_w = R @ ray_cv
                ok, loc, _norm, _idx, _obj, _m = sc.ray_cast(depsgraph, orig_w, Vector(dir_w), distance=18.0)
                if not ok:
                    continue
                rgb = np.clip(px[vi_bl, ui, :3], 0.0, 1.0)
                pts_xyz.append([loc.x, loc.y, loc.z])
                pts_rgb.append(rgb)

    xyz_arr = np.asarray(pts_xyz, dtype=np.float32)
    rgb_arr = np.asarray(pts_rgb, dtype=np.float32)
    # Voxel-grid dedup at 2.5cm to keep compact clean surface cloud ~120k-180k
    vq = np.round(xyz_arr / 0.025).astype(np.int32)
    _, keep = np.unique(vq, axis=0, return_index=True)
    xyz_arr = xyz_arr[keep]
    rgb_arr = rgb_arr[keep]
    if len(xyz_arr) > 180000:
        idx = rng.choice(len(xyz_arr), size=180000, replace=False)
        xyz_arr = xyz_arr[idx]
        rgb_arr = rgb_arr[idx]

    np.savez_compressed(out_dir / "dataset" / "init_points.npz", xyz=xyz_arr, rgb=rgb_arr)
    (out_dir / "dataset" / "cameras.json").write_text(json.dumps(cameras_json, indent=2), encoding="utf-8")
    print(f"[dataset] Saved {len(cameras_json)} views + {len(xyz_arr)} init points.", flush=True)


def render_hero_preview(out_path: Path, samples: int = 32) -> None:
    sc = bpy.context.scene
    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_jb.hide_render = False
    col_ceil.hide_render = False
    if "Showcase" in bpy.data.collections:
        bpy.data.collections["Showcase"].hide_render = True

    jb_root = bpy.data.objects["JetBot_Root"]
    jb_root.location = (1.55, 3.15, 0.0)
    jb_root.rotation_euler = (0.0, 0.0, -0.58)

    cam_d = bpy.data.cameras.new("HeroCam")
    cam_d.type = "PERSP"
    cam_d.lens = 45.0
    cam_o = bpy.data.objects.new("HeroCam", cam_d)
    sc.collection.objects.link(cam_o)
    # Pull camera back slightly to show full height from oak floor wheels up to top of Ricoh Theta V
    cam_pos = Vector((2.24, 2.66, 0.34))
    cam_tgt = Vector((1.55, 3.15, 0.185))
    cam_o.matrix_world = look_matrix(cam_pos, cam_tgt)
    cam_d.lens = 38.0
    sc.camera = cam_o

    set_cycles_optix(samples=samples, bounces=6)
    sc.render.resolution_x = 960
    sc.render.resolution_y = 540
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[hero] Saved {out_path}", flush=True)


def render_showcase(out_dir: Path, samples: int) -> None:
    sc = bpy.context.scene
    cov = json.loads((out_dir / "coverage_path.json").read_text(encoding="utf-8"))
    frames = cov["anim_frames"]

    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_sw = get_or_make_col("Showcase")
    col_sw.hide_render = False

    jb_root = bpy.data.objects["JetBot_Root"]
    wl_obj = bpy.data.objects["JB_WheelPivot_L"]
    wr_obj = bpy.data.objects["JB_WheelPivot_R"]

    # Subtle translucent soft-teal floor trail
    mat_ribbon = make_solid_mat("RibbonTealSoft", (0.14, 0.78, 0.88), roughness=0.55, emission=0.45, alpha=0.32)
    ribbon_obj = build_swept_ribbon_mesh("Swept_Ribbon", [(frames[0]["x"], frames[0]["y"])], 0.075, 0.006, mat_ribbon, col_sw)

    # Third-person chase + cutaway camera
    c3_d = bpy.data.cameras.new("ThirdCam")
    c3_d.type = "PERSP"
    c3_d.lens = 28.0
    c3_o = bpy.data.objects.new("ThirdCam", c3_d)
    sc.collection.objects.link(c3_o)

    # 360 equirectangular pano camera on JetBot Theta V lens center
    cp_d = bpy.data.cameras.new("PanoCam")
    cp_d.type = "PANO"
    cp_d.panorama_type = "EQUIRECTANGULAR"
    cp_o = bpy.data.objects.new("PanoCam", cp_d)
    sc.collection.objects.link(cp_o)

    sw_dir = out_dir / "showcase_frames"
    sw_dir.mkdir(parents=True, exist_ok=True)
    for stale in sw_dir.glob("*.png"):
        stale.unlink()
    set_cycles_optix(samples=samples, bounces=4)

    n_frames = len(frames)
    t0 = time.time()
    trail_xy: list[tuple[float, float]] = []
    for i, fr in enumerate(frames):
        fx_pos, fy_pos, fz_pos = float(fr["x"]), float(fr["y"]), float(fr["z"])
        yaw = float(fr["yaw"])
        trail_xy.append((fx_pos, fy_pos))

        # Move real CAD JetBot & spin differential wheel pivots around local Y
        jb_root.location = (fx_pos, fy_pos, 0.0)
        jb_root.rotation_euler = (0.0, 0.0, yaw)
        wl_obj.rotation_euler = (0.0, float(fr["wheel_l"]), 0.0)
        wr_obj.rotation_euler = (0.0, float(fr["wheel_r"]), 0.0)
        update_ribbon_geometry(ribbon_obj, trail_xy, 0.075, 0.006)

        # Smooth camera choreography with ray-cast unobstructed chase camera:
        # 0..71 (0-3s): close-up 3/4 follow shot showcasing real JetBot v3 + Ricoh Theta V
        # 72..120 (3-5s): smooth crane-up transition
        # 121..end: overhead architectural cutaway tracking both rooms
        col_jb.hide_render = True
        col_sw.hide_render = True
        col_ceil.hide_render = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        chase_tgt = Vector((fx_pos, fy_pos, 0.18))
        room_ctr = Vector((1.85 if fx_pos < 3.5 else 4.95, 2.85, 0.52))
        to_ctr = Vector((room_ctr.x - fx_pos, room_ctr.y - fy_pos, 0.0))
        if to_ctr.length < 0.05:
            to_ctr = Vector((1.0, 0.0, 0.0))
        else:
            to_ctr.normalize()
        # Try preferred angled offsets toward room interior so camera never clips behind ottoman/sofa/walls
        cand_offsets = [
            Vector((-math.cos(yaw) * 0.55 + to_ctr.x * 0.55, -math.sin(yaw) * 0.55 + to_ctr.y * 0.55, 0.58)),
            Vector((to_ctr.x * 0.85, to_ctr.y * 0.85, 0.64)),
            Vector((-math.cos(yaw) * 0.72, -math.sin(yaw) * 0.72, 0.72)),
            Vector((math.sin(yaw) * 0.72, -math.cos(yaw) * 0.72, 0.68)),
            Vector((-math.sin(yaw) * 0.72, math.cos(yaw) * 0.72, 0.68)),
        ]
        chase_pos = None
        for off in cand_offsets:
            cp_try = Vector((
                max(0.28, min(ROOM_W - 0.28, fx_pos + off.x)),
                max(0.28, min(ROOM_D - 0.28, fy_pos + off.y)),
                off.z,
            ))
            ray_d = cp_try - chase_tgt
            dist_r = ray_d.length
            hit, _loc, _nrm, _idx, _obj, _m = sc.ray_cast(depsgraph, chase_tgt, ray_d.normalized(), distance=dist_r)
            if not hit:
                chase_pos = cp_try
                break
        if chase_pos is None:
            chase_pos = Vector((max(0.30, min(ROOM_W - 0.30, fx_pos + to_ctr.x * 0.70)),
                                max(0.30, min(ROOM_D - 0.30, fy_pos + to_ctr.y * 0.70)),
                                0.85))

        t_ov = float(max(0, i - 72)) / max(n_frames - 73, 1)
        orbit_ang = -1.25 + 0.85 * t_ov
        ov_pos = Vector((3.2 + 2.4 * math.cos(orbit_ang), 2.5 + 3.2 * math.sin(orbit_ang), 5.35))
        ov_tgt = Vector((3.25 + 0.35 * (fx_pos - 3.2), 2.60 + 0.25 * (fy_pos - 2.6), 0.30))

        if i < 72:
            cam_pos, cam_tgt = chase_pos, chase_tgt
            c3_d.lens = 34.0
        elif i <= 120:
            u = (i - 72) / 48.0
            s = u * u * (3.0 - 2.0 * u)  # smoothstep
            cam_pos = chase_pos.lerp(ov_pos, s)
            cam_tgt = chase_tgt.lerp(ov_tgt, s)
            c3_d.lens = 34.0 + (24.0 - 34.0) * s
        else:
            cam_pos, cam_tgt = ov_pos, ov_tgt
            c3_d.lens = 24.0

        # Pass A: 3rd-person render (ceiling stays visible while camera is inside room)
        p_third = sw_dir / f"third_{i:04d}.png"
        col_jb.hide_render = False
        col_sw.hide_render = False
        col_ceil.hide_render = cam_pos.z > 2.30
        c3_o.matrix_world = look_matrix(cam_pos, cam_tgt)
        sc.camera = c3_o
        sc.render.resolution_x = 960
        sc.render.resolution_y = 540
        sc.render.filepath = str(p_third)
        bpy.ops.render.render(write_still=True)

        # Pass B: JetBot 360 equirectangular pano (ceiling visible, JetBot + ribbon hidden)
        p_pano = sw_dir / f"pano_{i:04d}.png"
        col_jb.hide_render = True
        col_sw.hide_render = True
        col_ceil.hide_render = False
        cp_o.location = (fx_pos, fy_pos, fz_pos)
        cp_o.rotation_euler = (math.pi * 0.5, 0.0, yaw - math.pi * 0.5)
        sc.camera = cp_o
        sc.render.resolution_x = 512
        sc.render.resolution_y = 256
        sc.render.filepath = str(p_pano)
        bpy.ops.render.render(write_still=True)

        if (i + 1) % 30 == 0 or i == n_frames - 1:
            print(f"[showcase] {i + 1}/{n_frames} frames in {time.time()-t0:.1f}s", flush=True)


def render_demo_capture(out_dir: Path, samples: int) -> None:
    """Render Tab 1 synced passes: fixed top-down cutaway (640x360) + front-left 30deg JetBot chase (640x360)."""
    sc = bpy.context.scene
    cov = json.loads((out_dir / "coverage_path.json").read_text(encoding="utf-8"))
    frames = cov["anim_frames"]

    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_sw = get_or_make_col("Showcase")
    col_sw.hide_render = False

    jb_root = bpy.data.objects["JetBot_Root"]
    wl_obj = bpy.data.objects["JB_WheelPivot_L"]
    wr_obj = bpy.data.objects["JB_WheelPivot_R"]

    mat_ribbon = make_solid_mat("RibbonTealSoft", (0.14, 0.78, 0.88), roughness=0.55, emission=0.45, alpha=0.32)
    ribbon_obj = build_swept_ribbon_mesh("Swept_Ribbon", [(frames[0]["x"], frames[0]["y"])], 0.075, 0.006, mat_ribbon, col_sw)

    # Fixed top-down architectural cutaway camera (640x360)
    w_d, h_d = 640, 360
    ct_d = bpy.data.cameras.new("TopDownDemoCam")
    ct_d.type = "PERSP"
    ct_d.lens = 24.0
    ct_d.sensor_width = 36.0
    ct_o = bpy.data.objects.new("TopDownDemoCam", ct_d)
    sc.collection.objects.link(ct_o)
    top_pos = Vector((3.20, 2.55, 7.60))
    top_tgt = Vector((3.20, 2.60, 0.0))
    top_m = look_matrix(top_pos, top_tgt, Vector((0.0, 1.0, 0.0)))
    ct_o.matrix_world = top_m

    # Save exact top-down intrinsics/extrinsics so compose_demo_videos.py projects 2D LiDAR rays pixel-perfectly
    top_c2w = blender_to_cv_c2w(top_m)
    top_w2c = np.linalg.inv(top_c2w)
    fx_top = float(w_d) * (ct_d.lens / ct_d.sensor_width)
    (out_dir / "topdown_cam.json").write_text(json.dumps({
        "width": w_d,
        "height": h_d,
        "fx": fx_top,
        "fy": fx_top,
        "cx": w_d * 0.5,
        "cy": h_d * 0.5,
        "w2c": top_w2c.tolist(),
    }, indent=2), encoding="utf-8")

    # Front-left 30deg JetBot chase camera (640x360)
    cf_d = bpy.data.cameras.new("FrontLeftDemoCam")
    cf_d.type = "PERSP"
    cf_d.lens = 34.0
    cf_o = bpy.data.objects.new("FrontLeftDemoCam", cf_d)
    sc.collection.objects.link(cf_o)

    demo_dir = out_dir / "demo_frames"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for stale in demo_dir.glob("*.png"):
        stale.unlink()

    set_cycles_optix(samples=samples, bounces=4)
    sc.render.resolution_x = w_d
    sc.render.resolution_y = h_d
    n_frames = len(frames)
    t0 = time.time()
    trail_xy: list[tuple[float, float]] = []

    for i, fr in enumerate(frames):
        fx_pos, fy_pos = float(fr["x"]), float(fr["y"])
        yaw = float(fr["yaw"])
        trail_xy.append((fx_pos, fy_pos))

        jb_root.location = (fx_pos, fy_pos, 0.0)
        jb_root.rotation_euler = (0.0, 0.0, yaw)
        wl_obj.rotation_euler = (0.0, float(fr["wheel_l"]), 0.0)
        wr_obj.rotation_euler = (0.0, float(fr["wheel_r"]), 0.0)
        update_ribbon_geometry(ribbon_obj, trail_xy, 0.075, 0.006)

        # Pass 1: Top-down fixed cutaway
        col_jb.hide_render = False
        col_sw.hide_render = False
        col_ceil.hide_render = True
        sc.camera = ct_o
        sc.render.filepath = str(demo_dir / f"topdown_{i:04d}.png")
        bpy.ops.render.render(write_still=True)

        # Pass 2: Front-left 30deg camera (with ray-cast pull-in if wall/furniture lies behind nominal spot)
        tgt_fl = Vector((fx_pos, fy_pos, 0.175))
        ang_fl = yaw + math.radians(30.0)
        nom_dist = 0.72
        cam_nom = Vector((
            fx_pos + math.cos(ang_fl) * nom_dist,
            fy_pos + math.sin(ang_fl) * nom_dist,
            0.39,
        ))
        col_jb.hide_render = True
        col_sw.hide_render = True
        col_ceil.hide_render = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        ray_v = cam_nom - tgt_fl
        ray_len = ray_v.length
        hit, hit_loc, _nrm, _idx, _obj, _m = sc.ray_cast(depsgraph, tgt_fl, ray_v.normalized(), distance=ray_len)
        if hit:
            d_hit = (hit_loc - tgt_fl).length
            safe_frac = max(0.32, d_hit - 0.10) / max(ray_len, 1e-6)
            cam_fl = tgt_fl + ray_v * min(1.0, safe_frac)
            cam_fl.z = max(0.30, cam_fl.z)
        else:
            cam_fl = cam_nom
        cam_fl.x = max(0.16, min(ROOM_W - 0.16, cam_fl.x))
        cam_fl.y = max(0.16, min(ROOM_D - 0.16, cam_fl.y))

        col_jb.hide_render = False
        col_sw.hide_render = False
        col_ceil.hide_render = False
        cf_o.matrix_world = look_matrix(cam_fl, tgt_fl)
        sc.camera = cf_o
        sc.render.filepath = str(demo_dir / f"frontleft_{i:04d}.png")
        bpy.ops.render.render(write_still=True)

        if (i + 1) % 30 == 0 or i == n_frames - 1:
            print(f"[demo_capture] {i + 1}/{n_frames} frames in {time.time()-t0:.1f}s", flush=True)


def render_demo_capture_hq(out_dir: Path, samples: int = 8) -> None:
    """Fast 3-pass persistent-data render for high-FPS Tab 1 video (pano 512x256, topdown 480x270, frontleft 480x270)."""
    sc = bpy.context.scene
    cov = json.loads((out_dir / "coverage_path.json").read_text(encoding="utf-8"))
    frames = cov["anim_frames"]
    n_frames = len(frames)

    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_sw = get_or_make_col("Showcase")
    col_sw.hide_render = False

    jb_root = bpy.data.objects["JetBot_Root"]
    wl_obj = bpy.data.objects["JB_WheelPivot_L"]
    wr_obj = bpy.data.objects["JB_WheelPivot_R"]

    old_rib = bpy.data.objects.get("Swept_Ribbon")
    if old_rib is not None:
        bpy.data.objects.remove(old_rib, do_unlink=True)
    mat_ribbon = make_solid_mat("RibbonTealSoft", (0.14, 0.78, 0.88), roughness=0.55, emission=0.45, alpha=0.32)
    ribbon_obj = build_swept_ribbon_mesh("Swept_Ribbon", [(frames[0]["x"], frames[0]["y"])], 0.075, 0.006, mat_ribbon, col_sw)

    # Cameras
    cp_d = bpy.data.cameras.new("PanoHQCam")
    cp_d.type = "PANO"
    cp_d.panorama_type = "EQUIRECTANGULAR"
    cp_o = bpy.data.objects.new("PanoHQCam", cp_d)
    sc.collection.objects.link(cp_o)

    w_d, h_d = 480, 270
    ct_d = bpy.data.cameras.new("TopDownHQCam")
    ct_d.type = "PERSP"
    ct_d.lens = 24.0
    ct_d.sensor_width = 36.0
    ct_o = bpy.data.objects.new("TopDownHQCam", ct_d)
    sc.collection.objects.link(ct_o)
    top_pos = Vector((3.20, 2.55, 7.60))
    top_tgt = Vector((3.20, 2.60, 0.0))
    top_m = look_matrix(top_pos, top_tgt, Vector((0.0, 1.0, 0.0)))
    ct_o.matrix_world = top_m

    # Save exact 480x270 top-down intrinsics/extrinsics for pixel-accurate 2D LiDAR overlay
    top_c2w = blender_to_cv_c2w(top_m)
    top_w2c = np.linalg.inv(top_c2w)
    fx_top = float(w_d) * (ct_d.lens / ct_d.sensor_width)
    (out_dir / "topdown_cam.json").write_text(json.dumps({
        "width": w_d,
        "height": h_d,
        "fx": fx_top,
        "fy": fx_top,
        "cx": w_d * 0.5,
        "cy": h_d * 0.5,
        "w2c": top_w2c.tolist(),
    }, indent=2), encoding="utf-8")

    cf_d = bpy.data.cameras.new("FrontLeftHQCam")
    cf_d.type = "PERSP"
    cf_d.lens = 34.0
    cf_o = bpy.data.objects.new("FrontLeftHQCam", cf_d)
    sc.collection.objects.link(cf_o)

    demo_dir = out_dir / "demo_frames_hq"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for stale in demo_dir.glob("*.jpg"):
        stale.unlink()

    # Fast persistent-data Cycles OptiX settings
    set_cycles_optix(samples=samples, bounces=3)
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 1
    sc.cycles.adaptive_threshold = 0.04
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.render.resolution_percentage = 100

    # --- Pass 1: 360 Equirectangular Pano (512x256) ---
    col_jb.hide_render = True
    col_sw.hide_render = True
    col_ceil.hide_render = False
    sc.camera = cp_o
    sc.render.resolution_x = 512
    sc.render.resolution_y = 256
    t0 = time.time()
    print(f"[demo_hq:pano] Rendering {n_frames} frames @ 512x256 (s={samples})...", flush=True)
    for i, fr in enumerate(frames):
        cp_o.location = (float(fr["x"]), float(fr["y"]), float(fr["z"]))
        cp_o.rotation_euler = (math.pi * 0.5, 0.0, float(fr["yaw"]) - math.pi * 0.5)
        sc.render.filepath = str(demo_dir / f"pano_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if (i + 1) % 240 == 0 or i == n_frames - 1:
            print(f"[demo_hq:pano] {i + 1}/{n_frames} in {time.time() - t0:.1f}s", flush=True)

    # --- Pass 2: Fixed Top-Down Cutaway (480x270) ---
    col_jb.hide_render = False
    col_sw.hide_render = False
    col_ceil.hide_render = True
    sc.camera = ct_o
    sc.render.resolution_x = w_d
    sc.render.resolution_y = h_d
    trail_xy: list[tuple[float, float]] = []
    last_rib: tuple[float, float] | None = None
    t0 = time.time()
    print(f"[demo_hq:topdown] Rendering {n_frames} frames @ {w_d}x{h_d} (s={samples})...", flush=True)
    for i, fr in enumerate(frames):
        fx_pos, fy_pos = float(fr["x"]), float(fr["y"])
        yaw = float(fr["yaw"])
        jb_root.location = (fx_pos, fy_pos, 0.0)
        jb_root.rotation_euler = (0.0, 0.0, yaw)
        wl_obj.rotation_euler = (0.0, float(fr["wheel_l"]), 0.0)
        wr_obj.rotation_euler = (0.0, float(fr["wheel_r"]), 0.0)
        if last_rib is None or i == n_frames - 1 or math.hypot(fx_pos - last_rib[0], fy_pos - last_rib[1]) >= 0.05:
            trail_xy.append((fx_pos, fy_pos))
            last_rib = (fx_pos, fy_pos)
            update_ribbon_geometry(ribbon_obj, trail_xy, 0.075, 0.006)
        sc.render.filepath = str(demo_dir / f"topdown_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if (i + 1) % 240 == 0 or i == n_frames - 1:
            print(f"[demo_hq:topdown] {i + 1}/{n_frames} in {time.time() - t0:.1f}s", flush=True)

    # --- Pass 3: Front-Left 30deg JetBot View (480x270) ---
    # Pre-compute all unobstructed camera spots with ONE depsgraph fetch
    col_jb.hide_render = True
    col_sw.hide_render = True
    col_ceil.hide_render = False
    depsgraph = bpy.context.evaluated_depsgraph_get()
    fl_poses: list[tuple[Vector, Vector]] = []
    nom_dist = 0.72
    for fr in frames:
        fx_pos, fy_pos = float(fr["x"]), float(fr["y"])
        yaw = float(fr["yaw"])
        tgt_fl = Vector((fx_pos, fy_pos, 0.175))
        ang_fl = yaw + math.radians(30.0)
        cam_nom = Vector((
            fx_pos + math.cos(ang_fl) * nom_dist,
            fy_pos + math.sin(ang_fl) * nom_dist,
            0.39,
        ))
        ray_v = cam_nom - tgt_fl
        ray_len = ray_v.length
        hit, hit_loc, _nrm, _idx, _obj, _m = sc.ray_cast(depsgraph, tgt_fl, ray_v.normalized(), distance=ray_len)
        if hit:
            d_hit = (hit_loc - tgt_fl).length
            safe_frac = max(0.32, d_hit - 0.10) / max(ray_len, 1e-6)
            cam_fl = tgt_fl + ray_v * min(1.0, safe_frac)
            cam_fl.z = max(0.30, cam_fl.z)
        else:
            cam_fl = cam_nom
        cam_fl.x = max(0.16, min(ROOM_W - 0.16, cam_fl.x))
        cam_fl.y = max(0.16, min(ROOM_D - 0.16, cam_fl.y))
        fl_poses.append((cam_fl, tgt_fl))

    col_jb.hide_render = False
    col_sw.hide_render = False
    col_ceil.hide_render = False
    sc.camera = cf_o
    sc.render.resolution_x = w_d
    sc.render.resolution_y = h_d
    trail_xy = []
    last_rib = None
    t0 = time.time()
    print(f"[demo_hq:frontleft] Rendering {n_frames} frames @ {w_d}x{h_d} (s={samples})...", flush=True)
    for i, fr in enumerate(frames):
        fx_pos, fy_pos = float(fr["x"]), float(fr["y"])
        yaw = float(fr["yaw"])
        jb_root.location = (fx_pos, fy_pos, 0.0)
        jb_root.rotation_euler = (0.0, 0.0, yaw)
        wl_obj.rotation_euler = (0.0, float(fr["wheel_l"]), 0.0)
        wr_obj.rotation_euler = (0.0, float(fr["wheel_r"]), 0.0)
        if last_rib is None or i == n_frames - 1 or math.hypot(fx_pos - last_rib[0], fy_pos - last_rib[1]) >= 0.05:
            trail_xy.append((fx_pos, fy_pos))
            last_rib = (fx_pos, fy_pos)
            update_ribbon_geometry(ribbon_obj, trail_xy, 0.075, 0.006)
        cam_fl, tgt_fl = fl_poses[i]
        cf_o.matrix_world = look_matrix(cam_fl, tgt_fl)
        sc.render.filepath = str(demo_dir / f"frontleft_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if (i + 1) % 240 == 0 or i == n_frames - 1:
            print(f"[demo_hq:frontleft] {i + 1}/{n_frames} in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blend_path = args.out_dir / "scene.blend"
    assets_dir = args.out_dir / "assets"

    if args.mode in ("all", "build", "hero") or not blend_path.exists():
        clear_scene()
        col_room = get_or_make_col("Room")
        col_ceil = get_or_make_col("Ceiling")
        col_lights = get_or_make_col("Lights")
        col_jb = get_or_make_col("JetBot")
        imgs = make_procedural_art_textures()
        build_apartment(col_room, col_ceil, imgs)
        setup_lights(col_lights)
        build_jetbot(col_jb, assets_dir=assets_dir)
        set_cycles_optix(samples=args.samples_dataset)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f"[build] Saved {blend_path}", flush=True)
    else:
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))

    if args.mode == "hero":
        hero_out = args.hero_out or (args.out_dir / "jetbot_hero_preview.png")
        render_hero_preview(hero_out, samples=32)

    if args.mode in ("all", "dataset"):
        render_dataset(args.out_dir, args.samples_dataset, args.cube_size)

    if args.mode in ("all", "showcase"):
        render_showcase(args.out_dir, args.samples_showcase)

    if args.mode == "demo_capture":
        render_demo_capture(args.out_dir, args.samples_showcase)

    if args.mode == "demo_capture_hq":
        render_demo_capture_hq(args.out_dir, args.samples_showcase)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
