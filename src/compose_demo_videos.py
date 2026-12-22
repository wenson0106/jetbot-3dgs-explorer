"""Compose speed-ramped Tab 1 demo videos (360, top-down with 2D LiDAR rays, front-left 30deg) + composite + full 360."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np


def build_speed_ramp_timeline(n_src: int = 360, fps: int = 24, total_sec: float = 16.0) -> list[dict]:
    """Build exact Fast -> Slow-down -> Real-time -> Speed-up -> Fast curve spanning 0..n_src-1."""
    n_out = int(round(fps * total_sec))
    raw_weights = np.empty(n_out, dtype=np.float64)
    for k in range(n_out):
        t = k / float(fps)
        if t < 3.0:
            w = 3.4
        elif t < 5.0:
            u = (t - 3.0) / 2.0
            s = u * u * (3.0 - 2.0 * u)
            w = 3.4 + (1.0 - 3.4) * s
        elif t < 10.0:
            w = 1.0
        elif t < 12.0:
            u = (t - 10.0) / 2.0
            s = u * u * (3.0 - 2.0 * u)
            w = 1.0 + (3.8 - 1.0) * s
        else:
            w = 3.8
        raw_weights[k] = w

    # Normalize integral so k=0 maps to 0 and k=n_out-1 maps to n_src-1
    cum = np.concatenate([[0.0], np.cumsum(raw_weights[:-1])])
    total_w = float(cum[-1])
    src_floats = (cum / max(total_w, 1e-9)) * float(n_src - 1)
    # Effective speed multiplier relative to uniform 15s (n_src-1)/15 frames/sec
    base_rate = float(n_src - 1) / 15.0
    scale_factor = (float(n_src - 1) / total_w) * float(fps) / base_rate

    timeline = []
    for k in range(n_out):
        t = k / float(fps)
        sp = float(raw_weights[k])  # direct user-facing speed multiplier curve: 3.4x -> 1.0x -> 3.8x
        if sp >= 2.4:
            label = f"Fast {sp:.1f}x"
        elif sp <= 1.25:
            label = "1.0x Real-Time"
        else:
            label = f"{sp:.1f}x"
        timeline.append({
            "out_frame": k,
            "t_sec": round(t, 3),
            "src_frame": int(round(src_floats[k])),
            "speed_x": round(sp, 2),
            "label": label,
        })
    return timeline


def project_point(p_xyz: np.ndarray, w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[int, int] | None:
    pc = w2c @ np.array([p_xyz[0], p_xyz[1], p_xyz[2], 1.0], dtype=np.float64)
    if pc[2] <= 0.05:
        return None
    u = int(round(fx * pc[0] / pc[2] + cx))
    v = int(round(fy * pc[1] / pc[2] + cy))
    return u, v


def draw_lidar_overlay(img_bgr: np.ndarray, scan: dict, cam: dict) -> np.ndarray:
    """Project real 2D LiDAR rays onto the fixed top-down cutaway frame."""
    out = img_bgr.copy()
    w2c = np.asarray(cam["w2c"], dtype=np.float64)
    fx, fy, cx, cy = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])
    z_lidar = 0.16
    p0 = project_point(np.array([scan["x"], scan["y"], z_lidar]), w2c, fx, fy, cx, cy)
    if p0 is None:
        return out
    overlay = out.copy()
    for hx, hy in scan["hits"]:
        p1 = project_point(np.array([hx, hy, z_lidar]), w2c, fx, fy, cx, cy)
        if p1 is not None:
            cv2.line(overlay, p0, p1, (70, 95, 255), 1, cv2.LINE_AA)
            cv2.circle(out, p1, 2, (95, 130, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.42, out, 0.58, 0.0, out)
    cv2.circle(out, p0, 3, (100, 255, 140), -1, cv2.LINE_AA)
    return out


def open_ffmpeg(path: Path, w: int, h: int, fps: int = 24, crf: int = 20) -> subprocess.Popen:
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-movflags", "+faststart",
        str(path),
    ], stdin=subprocess.PIPE)


def compose_hq_streaming(data_dir: Path, out_dir: Path, fps: int, crf: int) -> int:
    hq_dir = data_dir / "demo_frames_hq"
    top_cam = json.loads((data_dir / "topdown_cam.json").read_text(encoding="utf-8"))
    lidar_data = json.loads((data_dir / "lidar_scans.json").read_text(encoding="utf-8"))
    scans = lidar_data["scans"]
    cov = json.loads((data_dir / "coverage_path.json").read_text(encoding="utf-8"))
    cov_frames = cov["anim_frames"]
    n_src = len(cov_frames)

    comp1x_p = out_dir / "capture_1x_composite.mp4"
    tmp_p = out_dir / "capture_1x_composite.tmp.mp4"
    if tmp_p.exists():
        tmp_p.unlink()

    print(f"[compose_hq] Streaming {n_src} frames @ {fps} fps (crf={crf}) -> {comp1x_p.name}", flush=True)
    proc = open_ffmpeg(tmp_p, 1280, 720, fps=fps, crf=crf)
    left_w, left_h, lx, ly = 780, 390, 16, 165
    rw, rh, rx, ry1, ry2 = 452, 254, 812, 96, 378
    try:
        assert proc.stdin is not None
        for i in range(n_src):
            ip = cv2.imread(str(hq_dir / f"pano_{i:04d}.jpg"))
            it = cv2.imread(str(hq_dir / f"topdown_{i:04d}.jpg"))
            ifl = cv2.imread(str(hq_dir / f"frontleft_{i:04d}.jpg"))
            if ip is None or it is None or ifl is None:
                raise RuntimeError(f"Missing HQ frame triplet at index {i}")
            it_ov = draw_lidar_overlay(it, scans[i], top_cam)

            c1x = np.full((720, 1280, 3), (12, 16, 22), dtype=np.uint8)
            c1x[ly : ly + left_h, lx : lx + left_w] = cv2.resize(ip, (left_w, left_h), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(c1x, (lx, ly), (lx + left_w - 1, ly + left_h - 1), (65, 78, 95), 1)
            cv2.putText(c1x, "360 CAMERA", (lx + 10, ly - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

            c1x[ry1 : ry1 + rh, rx : rx + rw] = cv2.resize(it_ov, (rw, rh), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(c1x, (rx, ry1), (rx + rw - 1, ry1 + rh - 1), (65, 78, 95), 1)
            phase_lbl = "EXPLORE" if cov_frames[i].get("phase") == "frontier_explore" else "SWEEP"
            cv2.putText(c1x, f"TOP-DOWN + 2D LIDAR ({phase_lbl} {cov_frames[i]['coverage_pct']:.0f}%)", (rx + 8, ry1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (125, 225, 255), 1, cv2.LINE_AA)

            c1x[ry2 : ry2 + rh, rx : rx + rw] = cv2.resize(ifl, (rw, rh), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(c1x, (rx, ry2), (rx + rw - 1, ry2 + rh - 1), (65, 78, 95), 1)
            cv2.putText(c1x, "JETBOT VIEW (30 DEG FRONT-LEFT)", (rx + 8, ry2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (134, 239, 172), 1, cv2.LINE_AA)

            cv2.putText(c1x, "JETBOT 360 DATA COLLECTION", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (241, 245, 249), 2, cv2.LINE_AA)
            proc.stdin.write(c1x.tobytes())
            if (i + 1) % 480 == 0 or i == n_src - 1:
                print(f"[compose_hq] Encoded {i + 1}/{n_src} frames", flush=True)
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            if tmp_p.exists():
                tmp_p.unlink()
            raise RuntimeError(f"ffmpeg HQ encode failed with rc={rc}")

    tmp_p.replace(comp1x_p)
    print(f"[compose_hq] {comp1x_p.name}: {comp1x_p.stat().st_size / (1024*1024):.2f} MB ({n_src} frames @ {fps} fps = {n_src/fps:.2f}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--storyboard", type=Path, default=None)
    ap.add_argument("--hq", action="store_true", help="Stream-encode demo_frames_hq JPG triplets into capture_1x_composite.mp4")
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--crf", type=int, default=None)
    args = ap.parse_args()

    out_dir = args.data_dir / "demo_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.hq:
        fps_hq = args.fps if args.fps is not None else 48
        crf_hq = args.crf if args.crf is not None else 24
        return compose_hq_streaming(args.data_dir, out_dir, fps=fps_hq, crf=crf_hq)
    demo_dir = args.data_dir / "demo_frames"
    pano_dir = args.data_dir / "showcase_frames"

    top_cam = json.loads((args.data_dir / "topdown_cam.json").read_text(encoding="utf-8"))
    lidar_data = json.loads((args.data_dir / "lidar_scans.json").read_text(encoding="utf-8"))
    scans = lidar_data["scans"]
    cov = json.loads((args.data_dir / "coverage_path.json").read_text(encoding="utf-8"))
    cov_frames = cov["anim_frames"]
    n_src = len(cov_frames)

    fps = 24
    timeline = build_speed_ramp_timeline(n_src=n_src, fps=fps, total_sec=16.0)
    (args.data_dir / "demo_timeline.json").write_text(json.dumps({
        "fps": fps,
        "duration_sec": 16.0,
        "frames": timeline,
    }), encoding="utf-8")

    # Pre-load frames with 2D LiDAR overlay on top-down
    print(f"[compose_demo] Loading {n_src} source frame triplets...", flush=True)
    p_imgs = []
    t_imgs = []
    f_imgs = []
    for i in range(n_src):
        ip = cv2.imread(str(pano_dir / f"pano_{i:04d}.png"))
        it = cv2.imread(str(demo_dir / f"topdown_{i:04d}.png"))
        ifl = cv2.imread(str(demo_dir / f"frontleft_{i:04d}.png"))
        if ip is None or it is None or ifl is None:
            raise RuntimeError(f"Missing demo frame triplet at index {i}")
        p_imgs.append(cv2.resize(ip, (854, 428), interpolation=cv2.INTER_AREA))
        t_imgs.append(draw_lidar_overlay(it, scans[i], top_cam))
        f_imgs.append(ifl)

    # 1) Encode uniform-speed full_360.mp4 AND clean uniform-1x composite (for YouTube-style player)
    full360_p = out_dir / "full_360.mp4"
    comp1x_p = out_dir / "capture_1x_composite.mp4"
    proc_full = open_ffmpeg(full360_p, 854, 428, fps=fps)
    proc_1x = open_ffmpeg(comp1x_p, 1280, 720, fps=fps)
    try:
        for si, im in enumerate(p_imgs):
            assert proc_full.stdin is not None and proc_1x.stdin is not None
            proc_full.stdin.write(im.tobytes())

            # Clean uniform-1x 1-left + 2-right layout (NO baked speed badge or progress bar)
            c1x = np.full((720, 1280, 3), (12, 16, 22), dtype=np.uint8)
            left_w, left_h = 780, 390
            lx, ly = 16, 165
            c1x[ly : ly + left_h, lx : lx + left_w] = cv2.resize(im, (left_w, left_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(c1x, (lx, ly), (lx + left_w - 1, ly + left_h - 1), (65, 78, 95), 1)
            cv2.putText(c1x, "360 CAMERA", (lx + 10, ly - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

            rw, rh = 452, 254
            rx = 812
            ry1, ry2 = 96, 378
            c1x[ry1 : ry1 + rh, rx : rx + rw] = cv2.resize(t_imgs[si], (rw, rh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(c1x, (rx, ry1), (rx + rw - 1, ry1 + rh - 1), (65, 78, 95), 1)
            cv2.putText(c1x, f"TOP-DOWN + 2D LIDAR ({cov_frames[si]['coverage_pct']:.0f}%)", (rx + 8, ry1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (125, 225, 255), 1, cv2.LINE_AA)

            c1x[ry2 : ry2 + rh, rx : rx + rw] = cv2.resize(f_imgs[si], (rw, rh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(c1x, (rx, ry2), (rx + rw - 1, ry2 + rh - 1), (65, 78, 95), 1)
            cv2.putText(c1x, "JETBOT VIEW (30 DEG FRONT-LEFT)", (rx + 8, ry2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (134, 239, 172), 1, cv2.LINE_AA)

            cv2.putText(c1x, "JETBOT 360 DATA COLLECTION", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (241, 245, 249), 2, cv2.LINE_AA)
            proc_1x.stdin.write(c1x.tobytes())
    finally:
        for pr in (proc_full, proc_1x):
            if pr.stdin is not None:
                pr.stdin.close()
            if pr.wait() != 0:
                raise RuntimeError("ffmpeg 1x encode failed")

    # 2) Encode the 3 synchronized speed-ramped Tab 1 streams + 1 composite video
    cap360_p = out_dir / "capture_360.mp4"
    captop_p = out_dir / "capture_topdown.mp4"
    capfl_p = out_dir / "capture_frontleft.mp4"
    comp_p = out_dir / "demo_capture_composite.mp4"

    pr_360 = open_ffmpeg(cap360_p, 854, 428, fps=fps)
    pr_top = open_ffmpeg(captop_p, 640, 360, fps=fps)
    pr_fl = open_ffmpeg(capfl_p, 640, 360, fps=fps)
    pr_cmp = open_ffmpeg(comp_p, 1280, 720, fps=fps)

    picks = {20, 150, 260, len(timeline) - 1}
    story_tiles = []
    try:
        for item in timeline:
            si = min(n_src - 1, max(0, int(item["src_frame"])))
            im_p = p_imgs[si]
            im_t = t_imgs[si]
            im_f = f_imgs[si]

            assert pr_360.stdin and pr_top.stdin and pr_fl.stdin and pr_cmp.stdin
            pr_360.stdin.write(im_p.tobytes())
            pr_top.stdin.write(im_t.tobytes())
            pr_fl.stdin.write(im_f.tobytes())

            # Minimal 1-left + 2-right composite (1280x720)
            canvas = np.full((720, 1280, 3), (12, 16, 22), dtype=np.uint8)
            left_w, left_h = 780, 390
            lx, ly = 16, 165
            canvas[ly : ly + left_h, lx : lx + left_w] = cv2.resize(im_p, (left_w, left_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (lx, ly), (lx + left_w - 1, ly + left_h - 1), (65, 78, 95), 1)
            cv2.putText(canvas, "360 CAMERA", (lx + 10, ly - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

            rw, rh = 452, 254
            rx = 812
            ry1, ry2 = 96, 378
            canvas[ry1 : ry1 + rh, rx : rx + rw] = cv2.resize(im_t, (rw, rh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (rx, ry1), (rx + rw - 1, ry1 + rh - 1), (65, 78, 95), 1)
            cv2.putText(canvas, f"TOP-DOWN + 2D LIDAR ({cov_frames[si]['coverage_pct']:.0f}%)", (rx + 8, ry1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (125, 225, 255), 1, cv2.LINE_AA)

            canvas[ry2 : ry2 + rh, rx : rx + rw] = cv2.resize(im_f, (rw, rh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (rx, ry2), (rx + rw - 1, ry2 + rh - 1), (65, 78, 95), 1)
            cv2.putText(canvas, "JETBOT VIEW (30 DEG FRONT-LEFT)", (rx + 8, ry2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (134, 239, 172), 1, cv2.LINE_AA)

            # Minimal header + speed badge
            cv2.putText(canvas, "JETBOT 360 DATA COLLECTION", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (241, 245, 249), 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (1065, 18), (1262, 50), (30, 41, 59), -1)
            cv2.putText(canvas, item["label"], (1082, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (253, 224, 71), 1, cv2.LINE_AA)

            # Progress bar
            bx0, bx1, by0, by1 = 16, 1264, 682, 690
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (36, 46, 60), -1)
            fx_bar = bx0 + int(round((bx1 - bx0) * (item["out_frame"] / float(max(len(timeline) - 1, 1)))))
            cv2.rectangle(canvas, (bx0, by0), (fx_bar, by1), (56, 189, 248), -1)

            pr_cmp.stdin.write(canvas.tobytes())
            if item["out_frame"] in picks:
                story_tiles.append(cv2.resize(canvas, (640, 360), interpolation=cv2.INTER_AREA))
    finally:
        for p in (pr_360, pr_top, pr_fl, pr_cmp):
            if p.stdin:
                p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("ffmpeg demo encode failed")

    if args.storyboard is not None and len(story_tiles) == 4:
        args.storyboard.parent.mkdir(parents=True, exist_ok=True)
        grid = np.vstack([np.hstack(story_tiles[:2]), np.hstack(story_tiles[2:])])
        cv2.imwrite(str(args.storyboard), grid)

    for p in (cap360_p, captop_p, capfl_p, comp_p, comp1x_p, full360_p):
        print(f"[compose_demo] {p.name}: {p.stat().st_size / (1024*1024):.2f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
