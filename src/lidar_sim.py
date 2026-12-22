"""Analytical 2D LiDAR ray-casting simulator against room outer walls and obstacle AABBs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scene_layout import OBSTACLES, ROOM_D, ROOM_W


def get_wall_and_obstacle_boxes() -> np.ndarray:
    """Return [M, 4] float64 array of (x0, y0, x1, y1) collidable boxes including thin outer walls."""
    boxes = [[x0, y0, x1, y1] for x0, y0, x1, y1, _z0, _z1, _n, _c in OBSTACLES]
    t = 0.05
    boxes.extend([
        [-t, -t, ROOM_W + t, 0.0],
        [-t, ROOM_D, ROOM_W + t, ROOM_D + t],
        [-t, 0.0, 0.0, ROOM_D],
        [ROOM_W, 0.0, ROOM_W + t, ROOM_D],
    ])
    return np.asarray(boxes, dtype=np.float64)


def cast_lidar_scan(
    x: float,
    y: float,
    yaw: float,
    n_rays: int = 72,
    max_range: float = 5.0,
    boxes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast 360-degree 2D rays from (x, y) and return (angles_world, ranges, hit_xy)."""
    if boxes is None:
        boxes = get_wall_and_obstacle_boxes()

    rel_angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    angles_world = rel_angles + float(yaw)
    dx = np.cos(angles_world)[:, None]  # [R, 1]
    dy = np.sin(angles_world)[:, None]

    inv_dx = np.where(np.abs(dx) > 1e-12, 1.0 / np.where(np.abs(dx) > 1e-12, dx, 1.0), np.inf)
    inv_dy = np.where(np.abs(dy) > 1e-12, 1.0 / np.where(np.abs(dy) > 1e-12, dy, 1.0), np.inf)

    x0 = boxes[:, 0][None, :]  # [1, M]
    y0 = boxes[:, 1][None, :]
    x1 = boxes[:, 2][None, :]
    y1 = boxes[:, 3][None, :]

    tx1 = (x0 - x) * inv_dx
    tx2 = (x1 - x) * inv_dx
    tmin_x = np.minimum(tx1, tx2)
    tmax_x = np.maximum(tx1, tx2)

    ty1 = (y0 - y) * inv_dy
    ty2 = (y1 - y) * inv_dy
    tmin_y = np.minimum(ty1, ty2)
    tmax_y = np.maximum(ty1, ty2)

    # Handle axis-parallel rays cleanly
    inside_x = (x >= x0) & (x <= x1)
    inside_y = (y >= y0) & (y <= y1)
    par_x = np.abs(dx) <= 1e-12
    par_y = np.abs(dy) <= 1e-12
    tmin_x = np.where(par_x, np.where(inside_x, -np.inf, np.inf), tmin_x)
    tmax_x = np.where(par_x, np.where(inside_x, np.inf, -np.inf), tmax_x)
    tmin_y = np.where(par_y, np.where(inside_y, -np.inf, np.inf), tmin_y)
    tmax_y = np.where(par_y, np.where(inside_y, np.inf, -np.inf), tmax_y)

    t_enter = np.maximum(tmin_x, tmin_y)
    t_exit = np.minimum(tmax_x, tmax_y)
    valid = (t_exit >= np.maximum(t_enter, 0.0)) & (t_enter >= 0.0)
    t_hit = np.where(valid, t_enter, max_range)

    ranges = np.clip(np.min(t_hit, axis=1), 0.0, max_range)
    hit_x = x + ranges * dx[:, 0]
    hit_y = y + ranges * dy[:, 0]
    hit_xy = np.stack([hit_x, hit_y], axis=1)
    return angles_world, ranges, hit_xy


class VirtualLidarSensor:
    """Pure 2D LiDAR sensor oracle. Callers only receive range scans, never the map."""

    def __init__(self, boxes: np.ndarray | None = None, default_rays: int = 108, default_range: float = 4.5) -> None:
        self._boxes = get_wall_and_obstacle_boxes() if boxes is None else boxes
        self.default_rays = default_rays
        self.default_range = default_range

    def scan(
        self,
        x: float,
        y: float,
        yaw: float,
        n_rays: int | None = None,
        max_range: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return cast_lidar_scan(
            x,
            y,
            yaw,
            n_rays=self.default_rays if n_rays is None else n_rays,
            max_range=self.default_range if max_range is None else max_range,
            boxes=self._boxes,
        )

    def is_world_collision_free(self, x: float, y: float, robot_radius: float = 0.22) -> bool:
        """External post-hoc QA check ONLY — never called by the explorer."""
        if x < robot_radius or x > ROOM_W - robot_radius or y < robot_radius or y > ROOM_D - robot_radius:
            return False
        for x0, y0, x1, y1 in self._boxes:
            cx = min(max(x, x0), x1)
            cy = min(max(y, y0), y1)
            if math.hypot(x - cx, y - cy) < robot_radius - 1e-4:
                return False
        return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--n-rays", type=int, default=72)
    ap.add_argument("--max-range", type=float, default=5.0)
    args = ap.parse_args()

    cov = json.loads((args.data_dir / "coverage_path.json").read_text(encoding="utf-8"))
    boxes = get_wall_and_obstacle_boxes()
    scans = []
    all_ranges = []
    for fr in cov["anim_frames"]:
        angles, ranges, hits = cast_lidar_scan(
            float(fr["x"]), float(fr["y"]), float(fr["yaw"]),
            n_rays=args.n_rays, max_range=args.max_range, boxes=boxes,
        )
        if not np.isfinite(ranges).all():
            raise RuntimeError(f"Non-finite LiDAR range at frame {fr['frame']}")
        all_ranges.append(ranges)
        scans.append({
            "frame": int(fr["frame"]),
            "x": float(fr["x"]),
            "y": float(fr["y"]),
            "yaw": float(fr["yaw"]),
            "hits": np.round(hits, 4).tolist(),
            "ranges": np.round(ranges, 3).tolist(),
        })

    arr = np.asarray(all_ranges, dtype=np.float64)
    out_path = args.data_dir / "lidar_scans.json"
    out_path.write_text(json.dumps({"n_rays": args.n_rays, "max_range": args.max_range, "scans": scans}), encoding="utf-8")
    print(f"[lidar_sim] Saved {len(scans)} scans ({args.n_rays} rays each) -> {out_path} | mean_range={arr.mean():.3f}m min={arr.min():.3f}m max={arr.max():.3f}m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
