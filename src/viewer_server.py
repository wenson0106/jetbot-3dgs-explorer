"""Dual-model RTX 4090 3DGS Server: Free-Fly Camera + Synchronized Before/After Slider (JetBot Only vs JetBot + Drone)."""
from __future__ import annotations

import argparse
import json
import math
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, request, send_file
from gsplat.rendering import rasterization
from plyfile import PlyData

from scene_layout import ROOM_D, ROOM_H, ROOM_W


def load_ply_gs(ply_path: Path, device: str) -> dict[str, torch.Tensor]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32).reshape(-1, 3, 1).transpose(0, 2, 1)
    rest_names = sorted([n for n in v.dtype.names if n.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    f_rest = np.stack([v[n] for n in rest_names], axis=1).astype(np.float32)
    n_sh = f_rest.shape[1] // 3
    f_rest = f_rest.reshape(-1, 3, n_sh).transpose(0, 2, 1)
    colors = np.concatenate([f_dc, f_rest], axis=1).copy()
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32))
    opac = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    quats_t = torch.nn.functional.normalize(torch.tensor(quats, device=device), dim=-1)
    return {
        "means": torch.tensor(xyz, device=device),
        "colors": torch.tensor(colors, device=device).contiguous(),
        "scales": torch.tensor(scales, device=device),
        "opacities": torch.tensor(opac, device=device),
        "quats": quats_t,
    }


def pose_to_w2c(pos: list[float], yaw: float, pitch: float) -> np.ndarray:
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


def clamp_room_bounds(pos: list[float]) -> list[float]:
    """Free-fly camera clamp strictly inside the indoor apartment volume (no JetBot height limit or 2D collision)."""
    x = max(0.18, min(ROOM_W - 0.18, float(pos[0])))
    y = max(0.18, min(ROOM_D - 0.18, float(pos[1])))
    z = max(0.12, min(ROOM_H - 0.22, float(pos[2])))
    return [x, y, z]


def render_single(
    gs: dict[str, torch.Tensor],
    vm_t: torch.Tensor,
    K_t: torch.Tensor,
    rw: int,
    rh: int,
    scale_mult: float,
    jpeg_quality: int,
) -> bytes:
    scales_use = gs["scales"] if scale_mult >= 0.999 else (gs["scales"] * scale_mult)
    out_r, _, _ = rasterization(
        gs["means"], gs["quats"], scales_use, gs["opacities"], gs["colors"],
        vm_t, K_t, rw, rh,
        near_plane=0.03, far_plane=25.0, sh_degree=3,
        packed=False, rasterize_mode="antialiased", render_mode="RGB",
    )
    rgb = np.clip(np.round(out_r[0, ..., :3].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def create_app(
    data_dir: Path,
    ground_ply: Path,
    mixed_ply: Path,
    airground_dir: Path,
    exp_dir: Path,
) -> Flask:
    device = "cuda"
    print(f"[viewer] Loading BEFORE (JetBot Only): {ground_ply}...", flush=True)
    gs_before = load_ply_gs(ground_ply, device)
    print(f"[viewer] Loading AFTER (JetBot + Drone): {mixed_ply}...", flush=True)
    gs_after = load_ply_gs(mixed_ply, device)
    n_before = int(gs_before["means"].shape[0])
    n_after = int(gs_after["means"].shape[0])
    print(f"[viewer] Ready: BEFORE={n_before:,} Gaussians | AFTER={n_after:,} Gaussians | free-fly enabled", flush=True)

    metrics_path = exp_dir / "results" / "metrics.json"
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    bounds = {
        "x_min": 0.18, "x_max": round(ROOM_W - 0.18, 2),
        "y_min": 0.18, "y_max": round(ROOM_D - 0.18, 2),
        "z_min": 0.12, "z_max": round(ROOM_H - 0.22, 2),
    }

    # Default spawn & curated free-fly presets highlighting low vs high viewpoint complementarity
    presets = [
        {"id": "above_table", "label": "Above Table (1.55m)", "pos": [1.45, 3.28, 1.55], "yaw": -1.57, "pitch": -0.58},
        {"id": "under_table", "label": "Under Table (0.22m)", "pos": [1.45, 3.05, 0.22], "yaw": -1.57, "pitch": 0.08},
        {"id": "dining_high", "label": "Dining High (1.95m)", "pos": [4.08, 2.52, 1.95], "yaw": -1.14, "pitch": -0.66},
        {"id": "overview", "label": "Room Overview (2.15m)", "pos": [2.95, 4.35, 2.15], "yaw": -2.02, "pitch": -0.46},
    ]
    spawn = {"pos": list(presets[0]["pos"]), "yaw": presets[0]["yaw"], "pitch": presets[0]["pitch"]}

    render_lock = threading.Lock()
    ui_html = Path(__file__).resolve().parent / "jetbot_viewer_ui.html"
    video_map = {
        "capture_1x_composite": data_dir / "demo_videos" / "capture_1x_composite.mp4",
        "drone_capture_1x_composite": airground_dir / "drone_capture_1x_composite.mp4",
        "airground_walkthrough": exp_dir / "results" / "airground_three_way_walkthrough.mp4",
    }
    image_map = {
        "cubemap_strip": airground_dir / "cubemap_demo_strip.jpg",
        "qa3_low": exp_dir / "results" / "qa3_low.jpg",
        "qa3_high": exp_dir / "results" / "qa3_high.jpg",
        "qa3_dining": exp_dir / "results" / "qa3_dining.jpg",
    }

    app = Flask(__name__)

    @app.get("/")
    def index():
        resp = send_file(ui_html, mimetype="text/html", max_age=0)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        return resp

    @app.get("/api/meta")
    def api_meta():
        return jsonify({
            "mode": "free_fly_dual_compare",
            "room_w": ROOM_W,
            "room_d": ROOM_D,
            "room_h": ROOM_H,
            "bounds": bounds,
            "spawn": spawn,
            "presets": presets,
            "models": {
                "before": {"name": "JetBot Only", "gaussians": n_before, "stations": "108 low (648 views)"},
                "after": {"name": "JetBot + Drone", "gaussians": n_after, "stations": "84 low + 24 high (648 views)"},
            },
            "experiment": metrics_data,
        })

    @app.post("/api/render_pair")
    def api_render_pair():
        """Render BOTH models at the FULL viewport with identical pose, intrinsics, FOV, and resolution."""
        data = request.get_json(force=True, silent=True) or {}
        pos = clamp_room_bounds(data.get("pos", spawn["pos"]))
        yaw = float(data.get("yaw", spawn["yaw"]))
        pitch = max(-1.44, min(1.44, float(data.get("pitch", spawn["pitch"]))))
        fov_deg = max(45.0, min(105.0, float(data.get("fov", 78.0))))
        scale_mult = max(0.08, min(1.0, float(data.get("scale_mult", 1.0))))
        rw = max(320, min(1280, int(data.get("width", 960))))
        rh = max(180, min(720, int(data.get("height", 540))))
        jpeg_q = 80 if rw <= 800 else 86

        f = float(rw) / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
        K_np = np.array([[f, 0.0, rw * 0.5], [0.0, f, rh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        w2c_np = pose_to_w2c(pos, yaw, pitch)

        with render_lock, torch.no_grad():
            t0 = time.perf_counter()
            vm_t = torch.tensor(w2c_np, dtype=torch.float32, device=device)[None]
            K_t = torch.tensor(K_np, dtype=torch.float32, device=device)[None]
            jpg_before = render_single(gs_before, vm_t, K_t, rw, rh, scale_mult, jpeg_q)
            jpg_after = render_single(gs_after, vm_t, K_t, rw, rh, scale_mult, jpeg_q)
            ms = (time.perf_counter() - t0) * 1000.0

        # Binary frame: [uint32_le len_before][jpeg_before][jpeg_after]
        payload = struct.pack("<I", len(jpg_before)) + jpg_before + jpg_after
        return Response(
            payload,
            mimetype="application/octet-stream",
            headers={
                "X-Render-Ms": f"{ms:.1f}",
                "X-Clamped-Pos": f"{pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/video/<name>")
    def api_video(name: str):
        p = video_map.get(name)
        if p is None or not p.exists():
            return Response("Video not found", status=404)
        return send_file(p, mimetype="video/mp4", conditional=True)

    @app.get("/api/image/<name>")
    def api_image(name: str):
        p = image_map.get(name)
        if p is None or not p.exists():
            return Response("Image not found", status=404)
        return send_file(p, mimetype="image/jpeg")

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--ground-ply", type=Path, default=Path("/workspace/data/airground_hq/ground_full/gs_model/splat.ply"))
    ap.add_argument("--mixed-ply", type=Path, default=Path("/workspace/data/airground_hq/mixed_equal/gs_model/splat.ply"))
    ap.add_argument("--airground-dir", type=Path, default=Path("/workspace/data/airground_hq"))
    ap.add_argument("--exp-dir", type=Path, default=Path("/workspace/jetbot-3dgs-explorer/experiments/airground_3dgs"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    app = create_app(args.data_dir, args.ground_ply, args.mixed_ply, args.airground_dir, args.exp_dir)
    print(f"[viewer] Serving on http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
