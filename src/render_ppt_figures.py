"""Render clean 3DGS figures (normal vs 0.2x ellipsoids + high-angle limitation) for PPT and GitHub README."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization

from viewer_server import jetbot_pose_to_w2c, load_ply_gs


def render_view(gs: dict, pos: list[float], yaw_deg: float, pitch_deg: float, w: int, h: int, fov_deg: float, scale_mult: float, device: str) -> np.ndarray:
    f = float(w) / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
    K = torch.tensor([[[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]]], dtype=torch.float32, device=device)
    vm = torch.tensor(jetbot_pose_to_w2c(pos, math.radians(yaw_deg), math.radians(pitch_deg)), dtype=torch.float32, device=device)[None]
    scales = gs["scales"] if scale_mult >= 0.999 else (gs["scales"] * scale_mult)
    with torch.no_grad():
        r, _, _ = rasterization(
            gs["means"], gs["quats"], scales, gs["opacities"], gs["colors"],
            vm, K, w, h,
            near_plane=0.03, far_plane=25.0, sh_degree=3,
            packed=False, rasterize_mode="antialiased", render_mode="RGB",
        )
        rgb = np.clip(np.round(r[0, ..., :3].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    gs = load_ply_gs(args.data_dir / "gs_model" / "splat.ply", device)

    # 1. Normal vs Ellipsoid side-by-side
    norm = render_view(gs, [0.65, 3.35, 0.28], -28.0, 7.0, 960, 540, 78.0, 1.0, device)
    ell = render_view(gs, [0.65, 3.35, 0.28], -28.0, 7.0, 960, 540, 78.0, 0.20, device)
    cv2.imwrite(str(args.out_dir / "fig_gs_normal.png"), norm)
    cv2.imwrite(str(args.out_dir / "fig_gs_ellipsoids.png"), ell)

    tw, th = 620, 349
    pair = np.full((th + 46, tw * 2 + 24, 3), (15, 23, 36), dtype=np.uint8)
    pair[36 : 36 + th, 8 : 8 + tw] = cv2.resize(ell, (tw, th), interpolation=cv2.INTER_AREA)
    pair[36 : 36 + th, 16 + tw : 16 + tw * 2] = cv2.resize(norm, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(pair, "3D Gaussian Ellipsoids (Scale 0.20x)", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (192, 132, 252), 1, cv2.LINE_AA)
    cv2.putText(pair, "Rendered 3DGS (715,793 Gaussians)", (22 + tw, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (134, 239, 172), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.out_dir / "fig_gs_pair.png"), pair)

    # Light white-background academic version for PPT & README
    pair_light = np.full((th + 46, tw * 2 + 28, 3), (255, 255, 255), dtype=np.uint8)
    l_ell = cv2.resize(ell, (tw, th), interpolation=cv2.INTER_AREA)
    l_nrm = cv2.resize(norm, (tw, th), interpolation=cv2.INTER_AREA)
    pair_light[36 : 36 + th, 8 : 8 + tw] = l_ell
    pair_light[36 : 36 + th, 20 + tw : 20 + tw * 2] = l_nrm
    cv2.rectangle(pair_light, (7, 35), (8 + tw, 36 + th), (226, 232, 240), 1)
    cv2.rectangle(pair_light, (19 + tw, 35), (20 + tw * 2, 36 + th), (226, 232, 240), 1)
    # BGR dark navy (15, 23, 42 -> 42, 23, 15)
    cv2.putText(pair_light, "3D Gaussian Ellipsoids (Scale 0.20x)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (184, 78, 29), 1, cv2.LINE_AA)
    cv2.putText(pair_light, "Rendered 3DGS (715,793 Gaussians)", (22 + tw, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (110, 118, 15), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.out_dir / "fig_gs_pair_light.png"), pair_light)

    # 2. High-angle limitation shot (far above JetBot's fixed 28cm capture height!)
    high = render_view(gs, [2.15, 3.75, 2.22], -58.0, -40.0, 960, 540, 78.0, 1.0, device)
    cv2.imwrite(str(args.out_dir / "fig_limitation_high_angle.png"), high)

    print("[render_ppt_figures] Saved all 4 figures to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
