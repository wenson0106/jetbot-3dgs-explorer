"""Render simulated aerial 360-degree drone capture animation (24 stations @ z=2.10m) + 6-face cubemap strip.

Simulation only: orders the 24 virtual aerial stations from mixed_equal.json into a clean
doorway-aware inspection path to visualize complementary high-angle sampling. Not validated autonomous flight.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import build_and_render as br
from scene_layout import ROOM_D, ROOM_W


def build_drone_model(col_dr: bpy.types.Collection, assets_dir: Path) -> dict[str, bpy.types.Object]:
    """Build sleek quadcopter carrying Ricoh Theta V 360 camera (lenses sit at root Z=0 -> world Z=2.10m)."""
    root = bpy.data.objects.new("Drone_Root", None)
    root.empty_display_size = 0.08
    br.link_to_col(root, col_dr)

    mat_carbon = br.make_solid_mat("DR_Carbon", (0.08, 0.09, 0.11), roughness=0.35, metallic=0.45)
    mat_alu = br.make_solid_mat("DR_Alu", (0.72, 0.75, 0.80), roughness=0.25, metallic=0.90)
    mat_amber = br.make_solid_mat("DR_AmberLED", (1.0, 0.62, 0.08), roughness=0.15, emission=14.0)
    mat_cyan = br.make_solid_mat("DR_CyanLED", (0.12, 0.88, 1.0), roughness=0.15, emission=10.0)
    mat_rotor = br.make_solid_mat("DR_RotorDisc", (0.78, 0.90, 1.0), roughness=0.25, alpha=0.28)
    mat_theta = br.make_solid_mat("DR_ThetaBody", (0.20, 0.22, 0.26), roughness=0.30, metallic=0.72)
    mat_lens = br.make_solid_mat("DR_Lens360", (0.02, 0.03, 0.05), roughness=0.03, metallic=0.94)

    def att(obj: bpy.types.Object, parent: bpy.types.Object = root) -> bpy.types.Object:
        obj.parent = parent
        return obj

    # Quadcopter frame sits at local z = +0.16 (so camera lenses below sit cleanly at world z = 2.10m, body <= 2.28m)
    body_z = 0.155
    att(br.add_box("DR_Body", -0.055, -0.042, 0.055, 0.042, body_z - 0.018, body_z + 0.024, mat_carbon, col_dr, bevel=0.008))
    att(br.add_box("DR_Battery", -0.040, -0.028, 0.040, 0.028, body_z + 0.024, body_z + 0.050, mat_carbon, col_dr, bevel=0.005))
    att(br.add_cyl("DR_GimbalPost", 0.0, 0.0, 0.040, body_z - 0.014, 0.008, mat_alu, col_dr, 16))

    # Front/rear LED strips
    att(br.add_box("DR_LED_F", 0.053, -0.024, 0.059, 0.024, body_z, body_z + 0.010, mat_cyan, col_dr))
    att(br.add_box("DR_LED_B", -0.059, -0.024, -0.053, 0.024, body_z, body_z + 0.010, mat_amber, col_dr))

    rotors = []
    for idx, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        mx, my = sx * 0.125, sy * 0.125
        # Diagonal arm
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx * 0.5, my * 0.5, body_z + 0.002))
        arm = bpy.context.active_object
        arm.name = f"DR_Arm_{idx}"
        arm.scale = (0.175, 0.018, 0.012)
        arm.rotation_euler = (0.0, 0.0, math.atan2(my, mx))
        arm.data.materials.append(mat_carbon)
        br.link_to_col(arm, col_dr)
        att(arm)

        # Motor bell + guard ring
        att(br.add_cyl(f"DR_Motor_{idx}", mx, my, body_z - 0.004, body_z + 0.028, 0.015, mat_alu, col_dr, 16))
        bpy.ops.mesh.primitive_torus_add(major_radius=0.078, minor_radius=0.0055, location=(mx, my, body_z + 0.028))
        guard = bpy.context.active_object
        guard.name = f"DR_Guard_{idx}"
        guard.data.materials.append(mat_carbon)
        br.link_to_col(guard, col_dr)
        att(guard)

        # Semi-transparent spinning rotor disc
        disc = br.add_cyl(f"DR_Rotor_{idx}", mx, my, body_z + 0.028, body_z + 0.032, 0.070, mat_rotor, col_dr, 24)
        att(disc)
        rotors.append(disc)

        # Arm tip LED
        led_mat = mat_cyan if sx > 0 else mat_amber
        att(br.add_cyl(f"DR_TipLED_{idx}", mx, my, body_z - 0.010, body_z - 0.004, 0.007, led_mat, col_dr, 10))

    # Mount real Ricoh Theta V 360 camera inverted cleanly beneath the drone (lenses centered at local z=0.0 -> world 2.10m)
    theta_stl = assets_dir / "theta_v.stl"
    if theta_stl.exists():
        theta_obj = br._import_stl_part(theta_stl, "DR_RicohThetaV", mat_theta, col_dr, global_scale=0.00085)
        theta_obj.rotation_euler = (math.pi, 0.0, math.pi * 0.5)
        theta_obj.location = (-0.008, 0.003, 0.088)
        att(theta_obj)
    else:
        att(br.add_box("DR_CamBody", -0.012, -0.020, 0.012, 0.020, -0.025, 0.065, mat_theta, col_dr, bevel=0.004))

    for sname, lx in (("F", 0.011), ("B", -0.011)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.010, location=(lx, 0.0, 0.0))
        lens = bpy.context.active_object
        lens.name = f"DR_ThetaLens_{sname}"
        lens.scale = (0.72, 1.0, 1.0)
        lens.data.materials.append(mat_lens)
        br.link_to_col(lens, col_dr)
        att(lens)

    return {"root": root, "rotors": rotors}


def order_aerial_tour(stations: list[dict]) -> tuple[list[dict], list[tuple[float, float, float, int]]]:
    """Order the 24 exact aerial stations into a smooth doorway-safe visual inspection path."""
    living = [s for s in stations if float(s["x"]) < 3.55]
    study = [s for s in stations if float(s["x"]) >= 3.55]

    def greedy_nn(group: list[dict], start_xy: tuple[float, float]) -> list[dict]:
        rem = list(group)
        ordered = []
        cx, cy = start_xy
        while rem:
            bi = min(range(len(rem)), key=lambda i: math.hypot(rem[i]["x"] - cx, rem[i]["y"] - cy))
            nxt = rem.pop(bi)
            ordered.append(nxt)
            cx, cy = float(nxt["x"]), float(nxt["y"])
        return ordered

    living_ord = greedy_nn(living, (0.3, 4.2))
    door_pt = (3.56, 3.62, 2.10)
    study_ord = greedy_nn(study, (door_pt[0], door_pt[1]))
    tour = living_ord + study_ord

    # Build waypoint list: (x, y, z, station_index_reached)
    wps: list[tuple[float, float, float, int]] = []
    for i, s in enumerate(living_ord):
        wps.append((float(s["x"]), float(s["y"]), float(s["z"]), i + 1))
    if living_ord and study_ord:
        wps.append((door_pt[0], door_pt[1], door_pt[2], len(living_ord)))
    for j, s in enumerate(study_ord):
        wps.append((float(s["x"]), float(s["y"]), float(s["z"]), len(living_ord) + j + 1))
    return tour, wps


def sample_tour_frames(wps: list[tuple[float, float, float, int]], n_frames: int = 960) -> list[dict]:
    """Build smooth constant-time-feel tour with brief hover pauses at each aerial station."""
    # Assign virtual duration per segment (move ~1.0 m/s + brief hover at station)
    segs: list[dict] = []
    cum_t = 0.0
    for i in range(len(wps) - 1):
        p0, p1 = wps[i], wps[i + 1]
        if i == 0:
            segs.append({"kind": "hold", "t0": cum_t, "t1": cum_t + 0.35, "p": p0})
            cum_t += 0.35
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        dt = max(0.35, dist * 0.85)
        segs.append({"kind": "move", "t0": cum_t, "t1": cum_t + dt, "p0": p0, "p1": p1})
        cum_t += dt
        if p1[3] > p0[3]:
            segs.append({"kind": "hold", "t0": cum_t, "t1": cum_t + 0.28, "p": p1})
            cum_t += 0.28

    frames: list[dict] = []
    si = 0
    last_yaw = 0.0
    for fi in range(n_frames):
        t = (fi / float(max(n_frames - 1, 1))) * cum_t
        while si < len(segs) - 1 and segs[si]["t1"] < t:
            si += 1
        seg = segs[si]
        if seg["kind"] == "hold":
            x, y, z, st_k = seg["p"]
            yaw = last_yaw
            hover_bob = 0.008 * math.sin(fi * 0.25)
        else:
            p0, p1 = seg["p0"], seg["p1"]
            u = max(0.0, min(1.0, (t - seg["t0"]) / max(seg["t1"] - seg["t0"], 1e-9)))
            s_e = u * u * (3.0 - 2.0 * u)
            x = p0[0] + (p1[0] - p0[0]) * s_e
            y = p0[1] + (p1[1] - p0[1]) * s_e
            z = p0[2] + (p1[2] - p0[2]) * s_e
            st_k = p0[3] if u < 0.85 else p1[3]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            if math.hypot(dx, dy) > 0.05:
                tgt_y = math.atan2(dy, dx)
                diff = math.atan2(math.sin(tgt_y - last_yaw), math.cos(tgt_y - last_yaw))
                yaw = last_yaw + diff * 0.14
                last_yaw = yaw
            else:
                yaw = last_yaw
            hover_bob = 0.006 * math.sin(fi * 0.28)
        frames.append({
            "frame": fi,
            "x": round(x, 4),
            "y": round(y, 4),
            "z": round(z, 4),
            "z_vis": round(z + hover_bob, 4),
            "yaw": round(yaw, 5),
            "station_idx": int(st_k),
        })
    return frames


def render_cubemap_strip(out_jpg: Path, pos: Vector, size: int = 256) -> None:
    """Render 6 distortion-free 90-degree cubemap faces from a representative aerial station."""
    sc = bpy.context.scene
    col_dr = bpy.data.collections["Drone"]
    col_sw = br.get_or_make_col("AerialOverlay")
    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_dr.hide_render = True
    col_sw.hide_render = True
    col_jb.hide_render = True
    col_ceil.hide_render = False

    cam_d = bpy.data.cameras.new("CubeStripCam")
    cam_d.type = "PERSP"
    cam_d.lens_unit = "FOV"
    cam_d.angle = math.pi * 0.5
    cam_o = bpy.data.objects.new("CubeStripCam", cam_d)
    sc.collection.objects.link(cam_o)
    sc.camera = cam_o

    br.set_cycles_optix(samples=16, bounces=4)
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 94
    sc.render.resolution_x = size
    sc.render.resolution_y = size

    tmp_dir = out_jpg.parent / "_cubemap_faces"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for fname, fwd_l, up_l in br.cubemap_rotations():
        cam_o.matrix_world = br.look_matrix(pos, pos + fwd_l, up_l)
        sc.render.filepath = str(tmp_dir / f"{fname}.jpg")
        bpy.ops.render.render(write_still=True)
    print(f"[cubemap_strip] Rendered 6 faces -> {tmp_dir}", flush=True)


def main() -> int:
    data_root = Path(r"d:\3D Gaussian Splatting\data")
    blend_path = data_root / "jetbot_sim" / "scene.blend"
    assets_dir = data_root / "jetbot_sim" / "assets"
    mixed_json = Path(r"d:\3D Gaussian Splatting\jetbot-3dgs-explorer\experiments\airground_3dgs\mixed_equal.json")
    cov_json = data_root / "jetbot_sim" / "coverage_path.json"
    out_dir = data_root / "airground_hq"
    frames_dir = out_dir / "drone_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in frames_dir.glob("*.jpg"):
        stale.unlink()

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    sc = bpy.context.scene

    col_jb = bpy.data.collections["JetBot"]
    col_ceil = bpy.data.collections["Ceiling"]
    col_dr = br.get_or_make_col("Drone")
    col_sw = br.get_or_make_col("AerialOverlay")
    col_jb.hide_render = True

    drone_parts = build_drone_model(col_dr, assets_dir)
    dr_root = drone_parts["root"]

    # Load exact 24 aerial camera stations from mixed_equal.json
    mixed = json.loads(mixed_json.read_text(encoding="utf-8"))
    raw_aerial = [s for s in mixed["train_stations"] if s.get("platform") == "drone"]
    tour, wps = order_aerial_tour(raw_aerial)
    frames = sample_tour_frames(wps, n_frames=960)
    n_frames = len(frames)

    # Subtle JetBot ground coverage path ribbon for complementarity visual
    mat_jb_trail = br.make_solid_mat("JB_GroundRefRibbon", (0.14, 0.78, 0.88), roughness=0.55, emission=0.35, alpha=0.26)
    if cov_json.exists():
        jb_cov = json.loads(cov_json.read_text(encoding="utf-8"))
        jb_pts = [(float(f["x"]), float(f["y"])) for f in jb_cov["anim_frames"][::12]]
        br.build_swept_ribbon_mesh("JB_GroundRef", jb_pts, 0.045, 0.008, mat_jb_trail, col_sw)

    # 24 glowing amber aerial station rings + progressive aerial path ribbon
    mat_station = br.make_solid_mat("DR_StationMarker", (1.0, 0.62, 0.08), roughness=0.3, emission=5.5, alpha=0.88)
    for i, s in enumerate(tour):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.10, minor_radius=0.016, location=(float(s["x"]), float(s["y"]), 2.09))
        mk = bpy.context.active_object
        mk.name = f"DR_Station_{i:02d}"
        mk.data.materials.append(mat_station)
        br.link_to_col(mk, col_sw)

    mat_dr_trail = br.make_solid_mat("DR_AerialRibbon", (1.0, 0.62, 0.10), roughness=0.45, emission=2.6, alpha=0.65)
    dr_ribbon = br.build_swept_ribbon_mesh("DR_PathRibbon", [(frames[0]["x"], frames[0]["y"])], 0.032, 2.085, mat_dr_trail, col_sw)

    # Save top-down camera metadata + tour timeline for video composition
    w_d, h_d = 480, 270
    ct_d = bpy.data.cameras.new("TopDownDroneCam")
    ct_d.type = "PERSP"
    ct_d.lens = 24.0
    ct_d.sensor_width = 36.0
    ct_o = bpy.data.objects.new("TopDownDroneCam", ct_d)
    sc.collection.objects.link(ct_o)
    top_m = br.look_matrix(Vector((3.20, 2.55, 7.60)), Vector((3.20, 2.60, 0.0)), Vector((0.0, 1.0, 0.0)))
    ct_o.matrix_world = top_m

    cp_d = bpy.data.cameras.new("DronePanoCam")
    cp_d.type = "PANO"
    cp_d.panorama_type = "EQUIRECTANGULAR"
    cp_o = bpy.data.objects.new("DronePanoCam", cp_d)
    sc.collection.objects.link(cp_o)

    cc_d = bpy.data.cameras.new("DroneChaseCam")
    cc_d.type = "PERSP"
    cc_d.lens = 26.0
    cc_o = bpy.data.objects.new("DroneChaseCam", cc_d)
    sc.collection.objects.link(cc_o)

    (out_dir / "drone_tour.json").write_text(json.dumps({
        "n_stations": len(tour),
        "n_frames": n_frames,
        "fps": 30,
        "stations": tour,
        "frames": frames,
    }, indent=2), encoding="utf-8")

    # Fast persistent-data Cycles OptiX
    br.set_cycles_optix(samples=8, bounces=3)
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 1
    sc.cycles.adaptive_threshold = 0.04
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.render.resolution_percentage = 100

    # --- Pass 1: 360 Equirectangular Pano (512x256, drone & overlays hidden) ---
    col_dr.hide_render = True
    col_sw.hide_render = True
    col_ceil.hide_render = False
    sc.camera = cp_o
    sc.render.resolution_x = 512
    sc.render.resolution_y = 256
    t0 = time.time()
    print(f"[drone_hq:pano] Rendering {n_frames} frames @ 512x256...", flush=True)
    for i, fr in enumerate(frames):
        cp_o.location = (float(fr["x"]), float(fr["y"]), float(fr["z"]))
        cp_o.rotation_euler = (math.pi * 0.5, 0.0, float(fr["yaw"]) - math.pi * 0.5)
        sc.render.filepath = str(frames_dir / f"pano_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if (i + 1) % 160 == 0 or i == n_frames - 1:
            print(f"[drone_hq:pano] {i + 1}/{n_frames} in {time.time() - t0:.1f}s", flush=True)

    # --- Pass 2: Top-Down Cutaway (480x270, drone + amber aerial path + faint teal ground path) ---
    col_dr.hide_render = False
    col_sw.hide_render = False
    col_ceil.hide_render = True
    sc.camera = ct_o
    sc.render.resolution_x = w_d
    sc.render.resolution_y = h_d
    trail_xy: list[tuple[float, float]] = []
    last_pt: tuple[float, float] | None = None
    t0 = time.time()
    print(f"[drone_hq:topdown] Rendering {n_frames} frames @ {w_d}x{h_d}...", flush=True)
    for i, fr in enumerate(frames):
        fx, fy = float(fr["x"]), float(fr["y"])
        dr_root.location = (fx, fy, float(fr["z_vis"]))
        dr_root.rotation_euler = (0.0, 0.0, float(fr["yaw"]))
        if last_pt is None or i == n_frames - 1 or math.hypot(fx - last_pt[0], fy - last_pt[1]) >= 0.06:
            trail_xy.append((fx, fy))
            last_pt = (fx, fy)
            br.update_ribbon_geometry(dr_ribbon, trail_xy, 0.032, 2.085)
        sc.render.filepath = str(frames_dir / f"topdown_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if (i + 1) % 160 == 0 or i == n_frames - 1:
            print(f"[drone_hq:topdown] {i + 1}/{n_frames} in {time.time() - t0:.1f}s", flush=True)

    # --- Pass 3: 3rd-Person Inside-Scene Drone View (480x270) ---
    col_dr.hide_render = True
    col_sw.hide_render = True
    col_ceil.hide_render = False
    depsgraph = bpy.context.evaluated_depsgraph_get()
    chase_poses: list[tuple[Vector, Vector]] = []
    for fr in frames:
        fx, fy, fz = float(fr["x"]), float(fr["y"]), float(fr["z_vis"])
        tgt = Vector((fx, fy, fz - 0.04))
        rc_x = 1.85 if fx < 3.55 else 4.90
        to_ctr = Vector((rc_x - fx, 2.75 - fy, 0.0))
        if to_ctr.length < 0.1:
            to_ctr = Vector((1.0, 0.0, 0.0))
        else:
            to_ctr.normalize()
        # Try offset toward room center slightly above the drone looking gently downward across room
        cands = [
            Vector((fx + to_ctr.x * 1.15 - to_ctr.y * 0.35, fy + to_ctr.y * 1.15 + to_ctr.x * 0.35, 2.38)),
            Vector((fx + to_ctr.x * 1.05, fy + to_ctr.y * 1.05, 2.34)),
            Vector((fx - to_ctr.x * 0.90, fy - to_ctr.y * 0.90, 2.32)),
        ]
        chosen = cands[0]
        for cp in cands:
            cp.x = max(0.24, min(ROOM_W - 0.24, cp.x))
            cp.y = max(0.24, min(ROOM_D - 0.24, cp.y))
            rv = cp - tgt
            hit, hit_loc, _n, _idx, _o, _m = sc.ray_cast(depsgraph, tgt, rv.normalized(), distance=rv.length)
            if not hit:
                chosen = cp
                break
            d_hit = (hit_loc - tgt).length
            if d_hit > 0.55:
                chosen = tgt + rv.normalized() * (d_hit - 0.14)
                chosen.z = max(1.90, min(2.58, chosen.z))
                break
        chase_poses.append((chosen, tgt))

    col_dr.hide_render = False
    col_sw.hide_render = True
    col_ceil.hide_render = False
    sc.camera = cc_o
    sc.render.resolution_x = w_d
    sc.render.resolution_y = h_d
    t0 = time.time()
    print(f"[drone_hq:chase] Rendering {n_frames} frames @ {w_d}x{h_d}...", flush=True)
    for i, fr in enumerate(frames):
        dr_root.location = (float(fr["x"]), float(fr["y"]), float(fr["z_vis"]))
        dr_root.rotation_euler = (0.0, 0.0, float(fr["yaw"]))
        cp, tgt = chase_poses[i]
        cc_o.matrix_world = br.look_matrix(cp, tgt)
        sc.render.filepath = str(frames_dir / f"chase_{i:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        if (i + 1) % 160 == 0 or i == n_frames - 1:
            print(f"[drone_hq:chase] {i + 1}/{n_frames} in {time.time() - t0:.1f}s", flush=True)

    # Render representative 6-face cubemap strip from aerial station drone_tr_054
    render_cubemap_strip(out_dir / "cubemap_demo_strip.jpg", Vector((2.425, 3.375, 2.10)), size=256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
