"""Minimalist RTX 4090 3DGS Live Demo Server (collision & 2D map derived purely from splat.ply)."""
from __future__ import annotations

import argparse
import base64
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, request, send_file
from gsplat.rendering import rasterization
from plyfile import PlyData

from scene_layout import JETBOT_CAM_Z, PRESETS


def load_ply_gs(ply_path: Path, device: str) -> dict[str, torch.Tensor]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32).reshape(-1, 3, 1).transpose(0, 2, 1)
    rest_names = sorted([n for n in v.dtype.names if n.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    f_rest = np.stack([v[n] for n in rest_names], axis=1).astype(np.float32)
    n_sh = f_rest.shape[1] // 3
    f_rest = f_rest.reshape(-1, 3, n_sh).transpose(0, 2, 1)
    colors = np.concatenate([f_dc, f_rest], axis=1)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32))
    opac = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    return {
        "means": torch.tensor(xyz, device=device),
        "colors": torch.tensor(colors, device=device),
        "scales": torch.tensor(scales, device=device),
        "opacities": torch.tensor(opac, device=device),
        "quats": torch.tensor(quats, device=device),
    }


def build_collision_map_from_gs(
    gs: dict[str, torch.Tensor],
    spawn_xy: tuple[float, float],
    res: float = 0.05,
    robot_radius: float = 0.22,
    z_min: float = 0.08,
    z_max: float = 0.85,
    opac_thresh: float = 0.50,
    max_scale: float = 0.25,
    min_pts_per_cell: int = 5,
) -> dict:
    """Derive 2D obstacle & navigable collision grids purely from trained 3DGS ellipsoids (zero GT layout)."""
    xyz = gs["means"].detach().cpu().numpy()
    opac = gs["opacities"].detach().cpu().numpy()
    max_s = gs["scales"].detach().cpu().numpy().max(axis=1)

    valid_all = (opac >= opac_thresh) & (max_s < max_scale)
    p_lo = np.percentile(xyz[valid_all, :2], 0.2, axis=0)
    p_hi = np.percentile(xyz[valid_all, :2], 99.8, axis=0)
    x0 = float(math.floor(p_lo[0] / res) * res)
    y0 = float(math.floor(p_lo[1] / res) * res)
    x1 = float(math.ceil(p_hi[0] / res) * res)
    y1 = float(math.ceil(p_hi[1] / res) * res)
    gw = int(round((x1 - x0) / res))
    gh = int(round((y1 - y0) / res))

    # Project robot-height solid Gaussians onto 2D grid
    slice_mask = valid_all & (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max)
    pts = xyz[slice_mask]
    gx = np.floor((pts[:, 0] - x0) / res).astype(np.int32)
    gy = np.floor((pts[:, 1] - y0) / res).astype(np.int32)
    inb = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
    hist = np.zeros((gh, gw), dtype=np.int32)
    np.add.at(hist, (gy[inb], gx[inb]), 1)

    raw_obs = (hist >= min_pts_per_cell).astype(np.uint8)
    raw_obs[0, :] = 1
    raw_obs[-1, :] = 1
    raw_obs[:, 0] = 1
    raw_obs[:, -1] = 1

    # Close small shell gaps & flood-fill reachable free space from spawn to seal hollow furniture interiors
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed_obs = cv2.morphologyEx(raw_obs, cv2.MORPH_CLOSE, kc)
    free0 = (1 - closed_obs).astype(np.uint8)
    sx = max(0, min(gw - 1, int(math.floor((spawn_xy[0] - x0) / res))))
    sy = max(0, min(gh - 1, int(math.floor((spawn_xy[1] - y0) / res))))
    num, lbl = cv2.connectedComponents(free0, connectivity=4)
    target_lbl = int(lbl[sy, sx])
    if target_lbl == 0 and num > 1:
        ys, xs = np.where(free0 > 0)
        di = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
        target_lbl = int(lbl[ys[di], xs[di]])
    reach_free = (lbl == target_lbl).astype(np.uint8)
    solid_obs = (1 - reach_free).astype(np.uint8)

    # Inflate 3DGS obstacles by robot radius for safe collision sliding
    rad_px = int(math.ceil(robot_radius / res))
    k_rad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_px + 1, 2 * rad_px + 1))
    nav_raw = (1 - cv2.dilate(solid_obs, k_rad)).astype(np.uint8)
    num2, lbl2 = cv2.connectedComponents(nav_raw, connectivity=4)
    t_lbl2 = int(lbl2[sy, sx])
    if t_lbl2 == 0 and num2 > 1:
        ys, xs = np.where(nav_raw > 0)
        di = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
        t_lbl2 = int(lbl2[ys[di], xs[di]])
    nav_free = (lbl2 == t_lbl2).astype(np.uint8)

    # Also store thin boundary surface mask for crisp LiDAR ray-casting + minimap contours
    surface_obs = (raw_obs | solid_obs).astype(np.uint8)
    return {
        "origin_xy": (round(x0, 4), round(y0, 4)),
        "grid_res": res,
        "grid_w": gw,
        "grid_h": gh,
        "room_w": round(gw * res, 4),
        "room_d": round(gh * res, 4),
        "reach_free": reach_free,
        "nav_free": nav_free,
        "solid_obs": solid_obs,
        "raw_obs": raw_obs,
        "surface_obs": surface_obs,
        "slice_gaussians": int(slice_mask.sum()),
    }


def jetbot_pose_to_w2c(pos: list[float], yaw: float, pitch: float) -> np.ndarray:
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    fwd = np.array([cy * cp, sy * cp, sp], dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rn = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0], dtype=np.float64) if rn < 1e-6 else right / rn
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-8)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    c2w[:3, 3] = np.asarray(pos, dtype=np.float64)
    return np.linalg.inv(c2w).astype(np.float32)


def make_minimap_png_b64(reach_free: np.ndarray, nav_free: np.ndarray, solid_obs: np.ndarray, raw_obs: np.ndarray) -> str:
    scale = 4
    gh, gw = solid_obs.shape
    w, h = gw * scale, gh * scale
    canvas = np.full((h, w, 3), (24, 24, 28), dtype=np.uint8)
    reach_u = cv2.resize(reach_free, (w, h), interpolation=cv2.INTER_NEAREST)
    nav_u = cv2.resize(nav_free, (w, h), interpolation=cv2.INTER_NEAREST)
    obs_u = cv2.resize(solid_obs, (w, h), interpolation=cv2.INTER_NEAREST)
    edge_u = cv2.resize(raw_obs, (w, h), interpolation=cv2.INTER_NEAREST)

    canvas[reach_u > 0] = (46, 48, 52)
    canvas[nav_u > 0] = (62, 66, 70)
    canvas[obs_u > 0] = (34, 30, 28)
    # Crisp light rim directly from high-opacity 3DGS surface cells
    canvas[edge_u > 0] = (142, 148, 158)

    canvas = np.flipud(canvas).copy()
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("minimap encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def create_app(data_dir: Path) -> Flask:
    device = "cuda"
    splat_path = data_dir / "gs_model" / "splat.ply"
    metrics_path = data_dir / "gs_model" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    print(f"[jetbot_viewer] Loading {splat_path}...", flush=True)
    gs = load_ply_gs(splat_path, device)
    n_gs = int(gs["means"].shape[0])

    spawn_pos = list(PRESETS[0]["pos"])
    spawn = {
        "pos": spawn_pos,
        "yaw": round(math.radians(PRESETS[0]["yaw_deg"]), 5),
        "pitch": round(math.radians(PRESETS[0]["pitch_deg"]), 5),
    }

    # Build collision & 2D LiDAR minimap STRICTLY from splat.ply Gaussians
    gs_map = build_collision_map_from_gs(gs, spawn_xy=(spawn_pos[0], spawn_pos[1]))
    x0, y0 = gs_map["origin_xy"]
    res = gs_map["grid_res"]
    gw, gh = gs_map["grid_w"], gs_map["grid_h"]
    nav_free = gs_map["nav_free"]
    solid_obs = gs_map["solid_obs"]

    print(
        f"[jetbot_viewer] 3DGS collision map ready: {gw}x{gh} @ {res:.2f}m | "
        f"origin=({x0:.2f},{y0:.2f}) | slice_gs={gs_map['slice_gaussians']} | nav_cells={int(nav_free.sum())}",
        flush=True,
    )

    minimap_b64 = make_minimap_png_b64(gs_map["reach_free"], nav_free, solid_obs, gs_map["raw_obs"])
    nav_free_b64 = base64.b64encode(nav_free.astype(np.uint8).tobytes()).decode("ascii")
    obs_grid_b64 = base64.b64encode(solid_obs.astype(np.uint8).tobytes()).decode("ascii")

    def is_free_xy(x: float, y: float) -> bool:
        gx = int(math.floor((x - x0) / res))
        gy = int(math.floor((y - y0) / res))
        return 0 <= gx < gw and 0 <= gy < gh and bool(nav_free[gy, gx])

    def nearest_free_xy(x: float, y: float) -> tuple[float, float]:
        gx = max(0, min(gw - 1, int(math.floor((x - x0) / res))))
        gy = max(0, min(gh - 1, int(math.floor((y - y0) / res))))
        if nav_free[gy, gx]:
            return x, y
        ys, xs = np.where(nav_free > 0)
        di = int(np.argmin((xs - gx) ** 2 + (ys - gy) ** 2))
        return float(x0 + (xs[di] + 0.5) * res), float(y0 + (ys[di] + 0.5) * res)

    def slide_collision(pos: list[float], prev_pos: list[float] | None) -> tuple[list[float], bool]:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        collided = False
        zc = max(0.18, min(0.70, z))
        if zc != z:
            collided = True
        if is_free_xy(x, y):
            return [x, y, zc], collided
        collided = True
        if prev_pos is not None and len(prev_pos) == 3:
            px, py = float(prev_pos[0]), float(prev_pos[1])
            if is_free_xy(x, py):
                return [x, py, zc], True
            if is_free_xy(px, y):
                return [px, y, zc], True
            if is_free_xy(px, py):
                return [px, py, zc], True
        nx, ny = nearest_free_xy(x, y)
        return [nx, ny, zc], True

    render_lock = threading.Lock()
    ui_html = Path(__file__).resolve().parent / "jetbot_viewer_ui.html"
    vid_dir = data_dir / "demo_videos"
    video_map = {
        "capture_360": vid_dir / "capture_360.mp4",
        "capture_topdown": vid_dir / "capture_topdown.mp4",
        "capture_frontleft": vid_dir / "capture_frontleft.mp4",
        "full_360": vid_dir / "full_360.mp4",
        "capture_composite": vid_dir / "demo_capture_composite.mp4",
        "capture_1x_composite": vid_dir / "capture_1x_composite.mp4",
    }

    app = Flask(__name__)

    @app.get("/")
    def index():
        return send_file(ui_html, mimetype="text/html")

    @app.get("/api/meta")
    def api_meta():
        return jsonify({
            "gaussians": n_gs,
            "metrics": metrics,
            "collision_source": "3dgs_splat_ply",
            "grid_origin": [x0, y0],
            "grid_w": gw,
            "grid_h": gh,
            "grid_res": res,
            "room_w": gs_map["room_w"],
            "room_d": gs_map["room_d"],
            "nav_free_b64": nav_free_b64,
            "obs_grid_b64": obs_grid_b64,
            "spawn": spawn,
            "default_cam_z": JETBOT_CAM_Z,
            "minimap_png_b64": minimap_b64,
        })

    @app.post("/api/render")
    def api_render():
        data = request.get_json(force=True, silent=True) or {}
        raw_pos = data.get("pos", spawn["pos"])
        prev_pos = data.get("prev_pos")
        pos, collided = slide_collision(raw_pos, prev_pos)
        yaw = float(data.get("yaw", spawn["yaw"]))
        pitch = float(data.get("pitch", spawn["pitch"]))
        fov_deg = max(45.0, min(105.0, float(data.get("fov", 78.0))))
        scale_mult = max(0.08, min(1.0, float(data.get("scale_mult", 1.0))))
        rw = max(320, min(1280, int(data.get("width", 960))))
        rh = max(180, min(720, int(data.get("height", 540))))

        f = float(rw) / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
        K_np = np.array([[f, 0.0, rw * 0.5], [0.0, f, rh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        w2c_np = jetbot_pose_to_w2c(pos, yaw, pitch)
        with render_lock, torch.no_grad():
            t0 = time.perf_counter()
            vm_t = torch.tensor(w2c_np, dtype=torch.float32, device=device)[None]
            K_t = torch.tensor(K_np, dtype=torch.float32, device=device)[None]
            scales_use = gs["scales"] if scale_mult >= 0.999 else (gs["scales"] * scale_mult)
            out_r, _, _ = rasterization(
                gs["means"], gs["quats"], scales_use, gs["opacities"], gs["colors"],
                vm_t, K_t, rw, rh,
                near_plane=0.03, far_plane=25.0, sh_degree=3,
                packed=False, rasterize_mode="antialiased", render_mode="RGB",
            )
            rgb = np.clip(np.round(out_r[0, ..., :3].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            ms = (time.perf_counter() - t0) * 1000.0
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return Response(
            buf.tobytes(),
            mimetype="image/jpeg",
            headers={
                "X-Render-Ms": f"{ms:.1f}",
                "X-Clamped-Pos": f"{pos[0]:.5f},{pos[1]:.5f},{pos[2]:.5f}",
                "X-Collision": "1" if collided else "0",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/video/<name>")
    def api_video(name: str):
        p = video_map.get(name)
        if p is None or not p.exists():
            return Response("Video not found", status=404)
        return send_file(p, mimetype="video/mp4", conditional=True)

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    app = create_app(args.data_dir)
    print(f"[jetbot_viewer] Ready on http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
