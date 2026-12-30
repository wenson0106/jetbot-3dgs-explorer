"""Compose simulated aerial 360 capture MP4 (1280x720 @ 30fps) + labeled 6-face cubemap strip."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    out_dir = Path("/workspace/data/airground_hq")
    frames_dir = out_dir / "drone_frames"
    tour = json.loads((out_dir / "drone_tour.json").read_text(encoding="utf-8"))
    frames = tour["frames"]
    n_frames = len(frames)
    n_stations = int(tour["n_stations"])
    fps = int(tour.get("fps", 30))

    # 1) Compose labeled 6-face cubemap strip
    face_dir = out_dir / "_cubemap_faces"
    faces = [("front", "FRONT"), ("right", "RIGHT"), ("back", "BACK"), ("left", "LEFT"), ("up", "UP"), ("down", "DOWN")]
    tiles = []
    for key, label in faces:
        im = cv2.imread(str(face_dir / f"{key}.jpg"))
        if im is None:
            raise RuntimeError(f"Missing cubemap face: {key}")
        tile = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        bar = np.full((30, 256, 3), (15, 22, 33), dtype=np.uint8)
        cv2.putText(bar, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 198, 92), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (255, 255), (65, 78, 95), 1)
        tiles.append(np.vstack([bar, tile]))
    strip = np.hstack(tiles)
    cv2.imwrite(str(out_dir / "cubemap_demo_strip.jpg"), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[compose_drone] Saved cubemap_demo_strip.jpg ({strip.shape[1]}x{strip.shape[0]})", flush=True)

    # 2) Stream-encode drone_capture_1x_composite.mp4 (1280x720 @ 30fps)
    out_mp4 = out_dir / "drone_capture_1x_composite.mp4"
    tmp_mp4 = out_dir / "drone_capture_1x_composite.tmp.mp4"
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    proc = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x720", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ], stdin=subprocess.PIPE)

    left_w, left_h, lx, ly = 780, 390, 16, 165
    rw, rh, rx, ry1, ry2 = 452, 254, 812, 96, 378
    try:
        assert proc.stdin is not None
        for i in range(n_frames):
            ip = cv2.imread(str(frames_dir / f"pano_{i:04d}.jpg"))
            it = cv2.imread(str(frames_dir / f"topdown_{i:04d}.jpg"))
            ic = cv2.imread(str(frames_dir / f"chase_{i:04d}.jpg"))
            if ip is None or it is None or ic is None:
                raise RuntimeError(f"Missing drone frame triplet at {i}")
            fr = frames[i]
            canvas = np.full((720, 1280, 3), (12, 16, 22), dtype=np.uint8)
            canvas[ly : ly + left_h, lx : lx + left_w] = cv2.resize(ip, (left_w, left_h), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(canvas, (lx, ly), (lx + left_w - 1, ly + left_h - 1), (65, 78, 95), 1)
            cv2.putText(canvas, "DRONE 360 CAMERA (z = 2.10 m)", (lx + 10, ly - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, (226, 232, 240), 1, cv2.LINE_AA)

            canvas[ry1 : ry1 + rh, rx : rx + rw] = cv2.resize(it, (rw, rh), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(canvas, (rx, ry1), (rx + rw - 1, ry1 + rh - 1), (65, 78, 95), 1)
            cv2.putText(canvas, f"TOP-DOWN PATH (STATION {fr['station_idx']}/{n_stations})", (rx + 8, ry1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (251, 191, 36), 1, cv2.LINE_AA)

            canvas[ry2 : ry2 + rh, rx : rx + rw] = cv2.resize(ic, (rw, rh), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(canvas, (rx, ry2), (rx + rw - 1, ry2 + rh - 1), (65, 78, 95), 1)
            cv2.putText(canvas, "DRONE IN SCENE (3RD-PERSON)", (rx + 8, ry2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (134, 239, 172), 1, cv2.LINE_AA)

            cv2.putText(canvas, "SIMULATED AERIAL 360 CAPTURE", (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, (241, 245, 249), 2, cv2.LINE_AA)
            cv2.putText(canvas, "24 VIRTUAL STATIONS  |  z = 2.10 m  |  NOT VALIDATED FLIGHT", (18, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (251, 191, 36), 1, cv2.LINE_AA)
            proc.stdin.write(canvas.tobytes())
            if (i + 1) % 240 == 0 or i == n_frames - 1:
                print(f"[compose_drone] Encoded {i + 1}/{n_frames}", flush=True)
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg drone encode failed")

    tmp_mp4.replace(out_mp4)
    print(f"[compose_drone] {out_mp4.name}: {out_mp4.stat().st_size / (1024*1024):.2f} MB ({n_frames}f @ {fps}fps = {n_frames/fps:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
