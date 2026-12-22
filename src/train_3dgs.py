"""Train pure 3DGS on JetBot 360 cubemap dataset (exact GT poses + clean surface init) and render QA + tour video."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fused_ssim import fused_ssim
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from scene_layout import GRID_RES, OBSTACLES, ROOM_D, ROOM_W, JETBOT_CAM_Z


SH_C0 = 0.28209479177387814


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / SH_C0


def psnr_metric(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = F.mse_loss(pred, gt).item()
    return 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))


def save_ply(params: torch.nn.ParameterDict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xyz = params["means"].detach().cpu().numpy().astype(np.float32)
    f_dc = params["sh0"].detach().cpu().numpy().transpose(0, 2, 1).reshape(xyz.shape[0], -1).astype(np.float32)
    f_rest = params["shN"].detach().cpu().numpy().transpose(0, 2, 1).reshape(xyz.shape[0], -1).astype(np.float32)
    opac = params["opacities"].detach().cpu().numpy().reshape(-1, 1).astype(np.float32)
    scales = params["scales"].detach().cpu().numpy().astype(np.float32)
    quats = F.normalize(params["quats"].detach(), dim=-1).cpu().numpy().astype(np.float32)
    normals = np.zeros_like(xyz)

    attrs = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    dtype_full = [(a, "f4") for a in attrs]
    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    arr = np.concatenate([xyz, normals, f_dc, f_rest, opac, scales, quats], axis=1)
    elements[:] = list(map(tuple, arr))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(out_path))


def jetbot_pose_to_w2c(pos: np.ndarray | list[float], yaw: float, pitch: float) -> np.ndarray:
    """Blender +Z up world -> OpenCV (+X right, +Y down, +Z forward) w2c."""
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


def draw_minimap_pip(frame_bgr: np.ndarray, x: float, y: float, yaw: float, nav_free: np.ndarray, trail: list[tuple[float, float]]) -> np.ndarray:
    mw, mh = 196, 160
    mm = np.full((mh, mw, 3), (20, 18, 16), dtype=np.uint8)
    pad = 10
    sc = min((mw - 2 * pad) / ROOM_W, (mh - 2 * pad) / ROOM_D)
    rw, rh = int(round(ROOM_W * sc)), int(round(ROOM_D * sc))
    ox, oy = (mw - rw) // 2, (mh - rh) // 2

    def w2p(px: float, py: float) -> tuple[int, int]:
        return ox + int(round(px * sc)), oy + rh - int(round(py * sc))

    cv2.rectangle(mm, (ox, oy), (ox + rw, oy + rh), (52, 48, 44), -1)
    for x0, y0, x1, y1, _z0, _z1, _n, cat in OBSTACLES:
        cv2.rectangle(mm, w2p(x0, y1), w2p(x1, y0), (26, 26, 30) if cat == "wall" else (92, 74, 58), -1)
    for i in range(1, len(trail)):
        cv2.line(mm, w2p(*trail[i - 1]), w2p(*trail[i]), (255, 225, 70), 2, cv2.LINE_AA)
    jp = w2p(x, y)
    cone_len = 22
    tri = np.array([
        jp,
        (jp[0] + int(round(math.cos(yaw - 0.5) * cone_len)), jp[1] - int(round(math.sin(yaw - 0.5) * cone_len))),
        (jp[0] + int(round(math.cos(yaw + 0.5) * cone_len)), jp[1] - int(round(math.sin(yaw + 0.5) * cone_len))),
    ], dtype=np.int32)
    ov = mm.copy()
    cv2.fillConvexPoly(ov, tri, (120, 255, 160))
    cv2.addWeighted(ov, 0.35, mm, 0.65, 0.0, mm)
    cv2.circle(mm, jp, 5, (70, 235, 115), -1, cv2.LINE_AA)
    cv2.rectangle(mm, (0, 0), (mw - 1, mh - 1), (110, 125, 140), 1)
    out = frame_bgr.copy()
    y0, x0 = 14, out.shape[1] - mw - 14
    out[y0 : y0 + mh, x0 : x0 + mw] = mm
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--qa-png", type=Path, default=None)
    args = ap.parse_args()

    device = "cuda"
    ds_dir = args.data_dir / "dataset"
    img_dir = ds_dir / "images"
    cameras = json.loads((ds_dir / "cameras.json").read_text(encoding="utf-8"))
    init_data = np.load(ds_dir / "init_points.npz")
    xyz_np = init_data["xyz"].astype(np.float32)
    rgb_np = init_data["rgb"].astype(np.float32)

    train_idx = [i for i, c in enumerate(cameras) if c["split"] == "train"]
    val_idx = [i for i, c in enumerate(cameras) if c["split"] == "val"]
    W, H = int(cameras[0]["width"]), int(cameras[0]["height"])
    print(f"[train_3dgs] Loading {len(train_idx)} train + {len(val_idx)} val views ({W}x{H}) and {len(xyz_np)} init pts...", flush=True)

    # Load all images onto CPU pinned/uint8 tensor (720 * 512 * 512 * 3 = 566 MB)
    imgs_u8 = []
    viewmats_np = []
    Ks_np = []
    for c in cameras:
        bgr = cv2.imread(str(img_dir / c["name"]))
        if bgr is None:
            raise RuntimeError(f"Missing image: {c['name']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        imgs_u8.append(torch.from_numpy(rgb))
        viewmats_np.append(np.asarray(c["w2c"], dtype=np.float32))
        Ks_np.append(np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]], dtype=np.float32))

    pixels_all = torch.stack(imgs_u8, dim=0)  # CPU uint8 [N, H, W, 3]
    viewmats_all = torch.tensor(np.stack(viewmats_np), dtype=torch.float32, device=device)
    Ks_all = torch.tensor(np.stack(Ks_np), dtype=torch.float32, device=device)

    # Initialize Gaussians from exact clean surface points
    tree = cKDTree(xyz_np)
    dists, _ = tree.query(xyz_np, k=4)
    avg_d = np.clip(np.mean(dists[:, 1:], axis=1), 0.008, 0.08).astype(np.float32)
    init_scales = np.log(np.repeat((avg_d * 0.55)[:, None], 3, axis=1)).astype(np.float32)

    n_pts = xyz_np.shape[0]
    sh_degree = 3
    n_sh = (sh_degree + 1) ** 2
    sh0 = rgb_to_sh(torch.tensor(rgb_np, dtype=torch.float32, device=device))[:, None, :]
    shN = torch.zeros((n_pts, n_sh - 1, 3), dtype=torch.float32, device=device)
    quats = torch.zeros((n_pts, 4), dtype=torch.float32, device=device)
    quats[:, 0] = 1.0
    opac = torch.logit(torch.full((n_pts,), 0.55, dtype=torch.float32, device=device))

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(xyz_np, dtype=torch.float32, device=device)),
        "scales": torch.nn.Parameter(torch.tensor(init_scales, dtype=torch.float32, device=device)),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opac),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })

    scene_scale = 3.2
    lr_map = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {k: torch.optim.Adam([v], lr=lr_map[k], eps=1e-15) for k, v in params.items()}

    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.00025,
        grow_scale3d=0.012,
        prune_scale3d=0.10,
        refine_start_iter=500,
        refine_stop_iter=15000,
        reset_every=3000,
        refine_every=150,
        absgrad=False,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    t0 = time.time()
    rng = np.random.default_rng(123)
    order: list[int] = []
    max_log_scale = math.log(0.15)
    for step in range(args.steps):
        if not order:
            order = train_idx.copy()
            rng.shuffle(order)
        ci = order.pop()

        # Exponential decay on means LR
        t_prog = step / float(max(args.steps - 1, 1))
        lr_means = (1.6e-4 * scene_scale) * ((0.01) ** t_prog)
        optimizers["means"].param_groups[0]["lr"] = lr_means

        cur_sh = min(sh_degree, step // 1000)
        gt = pixels_all[ci].to(device=device, dtype=torch.float32) / 255.0
        gt = gt[None]  # [1, H, W, 3]
        vm = viewmats_all[ci : ci + 1]
        K = Ks_all[ci : ci + 1]

        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        scales_e = torch.exp(params["scales"])
        opac_s = torch.sigmoid(params["opacities"])

        renders, alphas, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=scales_e,
            opacities=opac_s,
            colors=colors,
            viewmats=vm,
            Ks=K,
            width=W,
            height=H,
            near_plane=0.03,
            far_plane=25.0,
            sh_degree=cur_sh,
            packed=False,
            rasterize_mode="antialiased",
            render_mode="RGB",
        )
        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)

        pred = renders[..., :3].clamp(0.0, 1.0)
        l1 = F.l1_loss(pred, gt)
        ssim_val = fused_ssim(pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), padding="valid")
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)
        # Gentle cap against giant needle splats
        over = F.relu(params["scales"] - max_log_scale)
        if over.numel() > 0:
            loss = loss + 0.05 * over.mean()

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)

        if step % 2000 == 0 or step == args.steps - 1:
            print(f"[train_3dgs] step {step:5d}/{args.steps} loss={loss.item():.4f} active_gs={params['means'].shape[0]:,} elapsed={time.time()-t0:.1f}s", flush=True)

    # Save PLY model
    model_dir = args.data_dir / "gs_model"
    ply_path = model_dir / "splat.ply"
    save_ply(params, ply_path)

    # Evaluate train (subset 60) & full val (72 views)
    colors_f = torch.cat([params["sh0"], params["shN"]], dim=1).detach()
    scales_f = torch.exp(params["scales"]).detach()
    opac_f = torch.sigmoid(params["opacities"]).detach()
    quats_f = params["quats"].detach()
    means_f = params["means"].detach()

    def eval_split(indices: list[int], collect_qa: bool = False):
        psnrs, ssims, qa_items = [], [], []
        with torch.no_grad():
            for ci in indices:
                r, _, _ = rasterization(
                    means_f, quats_f, scales_f, opac_f, colors_f,
                    viewmats_all[ci : ci + 1], Ks_all[ci : ci + 1], W, H,
                    near_plane=0.03, far_plane=25.0, sh_degree=sh_degree,
                    packed=False, rasterize_mode="antialiased", render_mode="RGB",
                )
                pred = r[..., :3].clamp(0.0, 1.0)
                gt = pixels_all[ci].to(device=device, dtype=torch.float32)[None] / 255.0
                ps = psnr_metric(pred, gt)
                ss = float(fused_ssim(pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), padding="valid").item())
                psnrs.append(ps)
                ssims.append(ss)
                if collect_qa:
                    qa_items.append((ci, ps, ss, gt[0].cpu().numpy(), pred[0].cpu().numpy()))
        return float(np.mean(psnrs)), float(np.mean(ssims)), qa_items

    val_psnr, val_ssim, val_qa = eval_split(val_idx, collect_qa=True)
    tr_sub = train_idx[:: max(1, len(train_idx) // 60)]
    tr_psnr, tr_ssim, _ = eval_split(tr_sub, collect_qa=False)

    metrics = {
        "gaussians": int(means_f.shape[0]),
        "train_views": len(train_idx),
        "val_views": len(val_idx),
        "val_psnr": round(val_psnr, 2),
        "val_ssim": round(val_ssim, 4),
        "train_psnr": round(tr_psnr, 2),
        "train_ssim": round(tr_ssim, 4),
        "steps": args.steps,
        "minutes": round((time.time() - t0) / 60.0, 2),
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train_3dgs] DONE: {json.dumps(metrics)}", flush=True)

    # Save side-by-side validation QA grid (6 held-out views across front/side/right)
    if args.qa_png is not None and val_qa:
        picks = np.linspace(0, len(val_qa) - 1, min(6, len(val_qa))).astype(int)
        rows = []
        for pi in picks:
            ci, ps, ss, gt_np, pr_np = val_qa[int(pi)]
            g_bgr = cv2.resize(cv2.cvtColor((gt_np * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (440, 440))
            p_bgr = cv2.resize(cv2.cvtColor((pr_np * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (440, 440))
            bar = np.full((28, 880, 3), (20, 18, 16), dtype=np.uint8)
            cv2.putText(bar, f"GT Cycles | {cameras[ci]['name']}", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
            cv2.putText(bar, f"3DGS Render | PSNR {ps:.2f} dB  SSIM {ss:.4f}", (450, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (125, 245, 145), 1, cv2.LINE_AA)
            rows.append(np.vstack([bar, np.hstack([g_bgr, p_bgr])]))
        args.qa_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.qa_png), np.vstack(rows))

    # Render 10s (240f @ 24fps) smooth first-person 3DGS JetBot drive tour!
    occ = np.load(args.data_dir / "occupancy_grid.npz")
    nav_free = occ["nav_free"]
    waypoints = [
        (0.75, 3.30, -0.35),
        (1.65, 3.25, -0.95),
        (2.35, 3.45, -0.25),
        (2.95, 3.75, 0.05),
        (3.60, 3.85, -0.05),
        (4.25, 3.75, 0.02),
        (4.45, 3.15, -1.30),
        (4.05, 2.55, -0.90),
        (3.85, 1.55, -0.55),
        (4.65, 0.55, 0.35),
        (5.45, 1.15, 1.55),
        (5.45, 2.35, 2.25),
        (4.65, 2.75, 2.95),
        (3.50, 3.65, 3.10),
        (1.65, 3.15, -1.55),
    ]
    n_tour = 240
    wp_arr = np.array([[w[0], w[1]] for w in waypoints], dtype=np.float64)
    wp_yaw = np.unwrap(np.array([w[2] for w in waypoints], dtype=np.float64))
    segs = np.linalg.norm(wp_arr[1:] - wp_arr[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    sg = np.linspace(0.0, float(cum[-1]), n_tour)
    xs = np.interp(sg, cum, wp_arr[:, 0])
    ys = np.interp(sg, cum, wp_arr[:, 1])
    yaws = np.interp(sg, cum, wp_yaw)
    # Smooth
    ker = np.exp(-0.5 * ((np.arange(11) - 5) / 2.6) ** 2)
    ker /= ker.sum()
    xs = np.convolve(np.pad(xs, 5, mode="edge"), ker, mode="valid")
    ys = np.convolve(np.pad(ys, 5, mode="edge"), ker, mode="valid")
    yaws = np.convolve(np.pad(yaws, 5, mode="edge"), ker, mode="valid")

    tw, th = 960, 540
    tf = float(tw) / (2.0 * math.tan(math.radians(78.0) * 0.5))
    K_tour = torch.tensor([[[tf, 0.0, tw * 0.5], [0.0, tf, th * 0.5], [0.0, 0.0, 1.0]]], dtype=torch.float32, device=device)
    tour_mp4 = args.data_dir / "jetbot_3dgs_drive_tour.mp4"
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{tw}x{th}", "-pix_fmt", "bgr24", "-r", "24",
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart",
        str(tour_mp4),
    ], stdin=subprocess.PIPE)
    trail: list[tuple[float, float]] = []
    try:
        with torch.no_grad():
            for i in range(n_tour):
                x, y, yaw = float(xs[i]), float(ys[i]), float(yaws[i])
                trail.append((x, y))
                vm_t = torch.tensor(jetbot_pose_to_w2c([x, y, JETBOT_CAM_Z], yaw, 0.09), dtype=torch.float32, device=device)[None]
                r, _, _ = rasterization(
                    means_f, quats_f, scales_f, opac_f, colors_f,
                    vm_t, K_tour, tw, th,
                    near_plane=0.03, far_plane=25.0, sh_degree=sh_degree,
                    packed=False, rasterize_mode="antialiased", render_mode="RGB",
                )
                rgb = np.clip(np.round(r[0, ..., :3].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                bgr = draw_minimap_pip(bgr, x, y, yaw, nav_free, trail)
                cv2.rectangle(bgr, (12, 12), (430, 44), (18, 16, 14), -1)
                cv2.putText(bgr, f"3DGS JETBOT FREE-ROAM | VAL PSNR {val_psnr:.2f} dB", (22, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (125, 245, 145), 1, cv2.LINE_AA)
                assert proc.stdin is not None
                proc.stdin.write(bgr.tobytes())
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg tour encode failed")
    print(f"[train_3dgs] Saved tour video: {tour_mp4} ({tour_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
