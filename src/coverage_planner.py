"""Generate 2D occupancy grid, Roomba wall-follow + boustrophedon coverage path, and train/val stations."""
from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from scene_layout import (
    GRID_RES,
    JETBOT_CAM_Z,
    JETBOT_HIGH_Z,
    OBSTACLES,
    PRESETS,
    ROBOT_RADIUS,
    ROOM_D,
    ROOM_W,
    START_XY,
    SWEEP_RADIUS,
)


def world_to_grid(x: float, y: float, res: float = GRID_RES) -> tuple[int, int]:
    return int(math.floor(x / res)), int(math.floor(y / res))


def grid_to_world(gx: int, gy: int, res: float = GRID_RES) -> tuple[float, float]:
    return (gx + 0.5) * res, (gy + 0.5) * res


def build_occupancy_grid(res: float = GRID_RES, robot_radius: float = ROBOT_RADIUS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (raw_free, nav_free, obstacle_map) as uint8 [H, W] indexed by [gy, gx]."""
    gw = int(round(ROOM_W / res))
    gh = int(round(ROOM_D / res))
    obstacle_map = np.zeros((gh, gw), dtype=np.uint8)

    for x0, y0, x1, y1, _z0, _z1, _name, _cat in OBSTACLES:
        gx0 = max(0, int(math.floor(x0 / res)))
        gy0 = max(0, int(math.floor(y0 / res)))
        gx1 = min(gw, int(math.ceil(x1 / res)))
        gy1 = min(gh, int(math.ceil(y1 / res)))
        obstacle_map[gy0:gy1, gx0:gx1] = 1

    raw_free = (1 - obstacle_map).astype(np.uint8)

    # Inflate obstacles & room outer walls by robot_radius
    rad_px = int(math.ceil(robot_radius / res))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_px + 1, 2 * rad_px + 1))
    inflated_obs = cv2.dilate(obstacle_map, k)

    # Outer walls
    inflated_obs[:rad_px, :] = 1
    inflated_obs[-rad_px:, :] = 1
    inflated_obs[:, :rad_px] = 1
    inflated_obs[:, -rad_px:] = 1

    nav_free = (1 - inflated_obs).astype(np.uint8)

    # Keep only the largest connected component reachable from START_XY
    sx, sy = world_to_grid(START_XY[0], START_XY[1], res)
    sx = max(0, min(gw - 1, sx))
    sy = max(0, min(gh - 1, sy))
    num_labels, labels = cv2.connectedComponents(nav_free, connectivity=4)
    if num_labels <= 1:
        raise RuntimeError("No navigable free space found!")
    target_lbl = int(labels[sy, sx])
    if target_lbl == 0:
        # Pick nearest free pixel
        ys, xs = np.where(nav_free > 0)
        di = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
        target_lbl = int(labels[ys[di], xs[di]])
    nav_free = (labels == target_lbl).astype(np.uint8)
    return raw_free, nav_free, obstacle_map


def astar(nav_free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    gh, gw = nav_free.shape
    if start == goal:
        return [start]
    if not nav_free[goal[1], goal[0]]:
        return []
    heap: list[tuple[float, int, int]] = [(0.0, start[0], start[1])]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (-1, -1, 1.4142)]
    while heap:
        _, cx, cy = heapq.heappop(heap)
        if (cx, cy) == goal:
            path = [(cx, cy)]
            while (cx, cy) in came:
                cx, cy = came[(cx, cy)]
                path.append((cx, cy))
            path.reverse()
            return path
        cg = g_score[(cx, cy)]
        for dx, dy, cost in moves:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < gw and 0 <= ny < gh) or not nav_free[ny, nx]:
                continue
            # Prevent diagonal corner clipping
            if dx != 0 and dy != 0 and (not nav_free[cy, nx] or not nav_free[ny, cx]):
                continue
            ng = cg + cost
            if ng < g_score.get((nx, ny), 1e18):
                g_score[(nx, ny)] = ng
                came[(nx, ny)] = (cx, cy)
                h = math.hypot(goal[0] - nx, goal[1] - ny)
                heapq.heappush(heap, (ng + h, nx, ny))
    return []


def nearest_free(nav_free: np.ndarray, gx: int, gy: int) -> tuple[int, int]:
    gh, gw = nav_free.shape
    gx = max(0, min(gw - 1, gx))
    gy = max(0, min(gh - 1, gy))
    if nav_free[gy, gx]:
        return gx, gy
    ys, xs = np.where(nav_free > 0)
    di = int(np.argmin((xs - gx) ** 2 + (ys - gy) ** 2))
    return int(xs[di]), int(ys[di])


def extract_wall_follow_phase(nav_free: np.ndarray, start_g: tuple[int, int]) -> list[tuple[int, int]]:
    """Trace the outer perimeter contour of nav_free for Phase A (Roomba wall-following)."""
    contours, _ = cv2.findContours(nav_free, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [start_g]
    cnt = max(contours, key=cv2.contourArea)
    pts = [(int(p[0][0]), int(p[0][1])) for p in cnt]
    # Rotate contour to start closest to start_g
    idx0 = int(np.argmin([(x - start_g[0]) ** 2 + (y - start_g[1]) ** 2 for x, y in pts]))
    pts = pts[idx0:] + pts[:idx0]
    # Ensure every point is inside nav_free (findContours uses pixel centers on boundary, usually inside)
    pts = [p for p in pts if nav_free[p[1], p[0]]]
    if not pts:
        return [start_g]
    # Close loop by connecting start -> contour -> start
    path = astar(nav_free, start_g, pts[0])
    step = 2
    cur = path[-1] if path else pts[0]
    for p in pts[::step]:
        if p == cur:
            continue
        if abs(p[0] - cur[0]) <= 2 and abs(p[1] - cur[1]) <= 2:
            path.append(p)
        else:
            seg = astar(nav_free, cur, p)
            if len(seg) > 1:
                path.extend(seg[1:])
        cur = path[-1]
    return path


def extract_boustrophedon_segments(nav_free: np.ndarray, x_range_g: tuple[int, int], lane_step_g: int) -> list[list[tuple[int, int]]]:
    """Build contiguous vertical sweeping lane segments inside nav_free[gy, gx]."""
    gh, gw = nav_free.shape
    x0, x1 = max(0, x_range_g[0]), min(gw - 1, x_range_g[1])
    xs = list(range(x0, x1 + 1, lane_step_g))
    if xs and xs[-1] < x1:
        xs.append(x1)
    segs: list[list[tuple[int, int]]] = []
    flip = False
    for gx in xs:
        col = nav_free[:, gx]
        runs: list[tuple[int, int]] = []
        in_run = False
        rs = 0
        for gy in range(gh):
            if col[gy] and not in_run:
                rs = gy
                in_run = True
            elif not col[gy] and in_run:
                runs.append((rs, gy - 1))
                in_run = False
        if in_run:
            runs.append((rs, gh - 1))
        if flip:
            runs.reverse()
        for r0, r1 in runs:
            pts = [(gx, gy) for gy in range(r0, r1 + 1, 2)]
            if pts[-1][1] != r1:
                pts.append((gx, r1))
            if flip:
                pts.reverse()
            if len(pts) >= 2:
                segs.append(pts)
        flip = not flip
    return segs


def order_and_connect_segments(nav_free: np.ndarray, start_g: tuple[int, int], segs: list[list[tuple[int, int]]]) -> list[tuple[int, int]]:
    """Greedily visit the closest unvisited lane segment end using A* inside nav_free."""
    remaining = list(segs)
    cur = start_g
    path: list[tuple[int, int]] = []
    while remaining:
        best_i, best_rev, best_d = 0, False, 1e18
        for i, seg in enumerate(remaining):
            d_f = math.hypot(seg[0][0] - cur[0], seg[0][1] - cur[1])
            d_r = math.hypot(seg[-1][0] - cur[0], seg[-1][1] - cur[1])
            if d_f < best_d:
                best_d, best_i, best_rev = d_f, i, False
            if d_r < best_d:
                best_d, best_i, best_rev = d_r, i, True
        seg = remaining.pop(best_i)
        if best_rev:
            seg = list(reversed(seg))
        conn = astar(nav_free, cur, seg[0])
        if conn:
            path.extend(conn[1:] if path and conn[0] == path[-1] else conn)
        path.extend(seg[1:] if path and seg[0] == path[-1] else seg)
        cur = path[-1]
    return path


def mark_coverage_gaps(nav_free: np.ndarray, path_xy: list[tuple[float, float]], res: float = GRID_RES) -> list[tuple[int, int]]:
    """Find any uncovered navigable grid cells (sweep_radius) and return their grid coords."""
    gh, gw = nav_free.shape
    cov = np.zeros((gh, gw), dtype=np.uint8)
    r_px = max(1, int(round(SWEEP_RADIUS / res)))
    for x, y in path_xy:
        gx, gy = world_to_grid(x, y, res)
        cv2.circle(cov, (gx, gy), r_px, 1, -1)
    uncovered = (nav_free > 0) & (cov == 0)
    ys, xs = np.where(uncovered)
    if len(xs) == 0:
        return []
    # Cluster/subsample uncovered points spaced >= 0.30m
    pts: list[tuple[int, int]] = []
    for gx, gy in zip(xs[::3], ys[::3]):
        if all(math.hypot(gx - px, gy - py) >= 6 for px, py in pts):
            pts.append((int(gx), int(gy)))
    return pts


def smooth_world_path(raw_xy: list[tuple[float, float]], nav_free: np.ndarray, passes: int = 2) -> list[tuple[float, float]]:
    """Gentle Laplacian smoothing that keeps every waypoint strictly inside nav_free."""
    pts = [list(p) for p in raw_xy]
    for _ in range(passes):
        new_pts = [pts[0]]
        for i in range(1, len(pts) - 1):
            cx = 0.25 * pts[i - 1][0] + 0.50 * pts[i][0] + 0.25 * pts[i + 1][0]
            cy = 0.25 * pts[i - 1][1] + 0.50 * pts[i][1] + 0.25 * pts[i + 1][1]
            gx, gy = world_to_grid(cx, cy)
            if 0 <= gx < nav_free.shape[1] and 0 <= gy < nav_free.shape[0] and nav_free[gy, gx]:
                new_pts.append([cx, cy])
            else:
                new_pts.append(pts[i])
        new_pts.append(pts[-1])
        pts = new_pts
    return [(float(p[0]), float(p[1])) for p in pts]


def snap_to_free_world(x: float, y: float, nav_free: np.ndarray) -> tuple[float, float]:
    gx, gy = world_to_grid(x, y)
    gh, gw = nav_free.shape
    if 0 <= gx < gw and 0 <= gy < gh and nav_free[gy, gx]:
        return x, y
    fx, fy = nearest_free(nav_free, gx, gy)
    return grid_to_world(fx, fy)


def resample_with_phases(path_items: list[tuple[float, float, str]], n_samples: int, nav_free: np.ndarray | None = None) -> list[tuple[float, float, str, float]]:
    """Resample polyline uniformly by arc-length into n_samples poses with cumulative distance."""
    pts = np.array([[p[0], p[1]] for p in path_items], dtype=np.float64)
    phases = [p[2] for p in path_items]
    segs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    s_grid = np.linspace(0.0, total, n_samples)
    out = []
    j = 0
    for s in s_grid:
        while j < len(cum) - 2 and cum[j + 1] < s:
            j += 1
        denom = max(cum[j + 1] - cum[j], 1e-9)
        t = float(np.clip((s - cum[j]) / denom, 0.0, 1.0))
        x = float(pts[j, 0] + t * (pts[j + 1, 0] - pts[j, 0]))
        y = float(pts[j, 1] + t * (pts[j + 1, 1] - pts[j, 1]))
        if nav_free is not None:
            x, y = snap_to_free_world(x, y, nav_free)
        ph = phases[j if t < 0.5 else j + 1]
        out.append((x, y, ph, float(s)))
    return out


def compute_smooth_yaws(xy: list[tuple[float, float]]) -> list[float]:
    raw_yaws = []
    n = len(xy)
    for i in range(n):
        j0 = max(0, i - 1)
        j1 = min(n - 1, i + 1)
        dx = xy[j1][0] - xy[j0][0]
        dy = xy[j1][1] - xy[j0][1]
        if math.hypot(dx, dy) < 1e-6:
            raw_yaws.append(raw_yaws[-1] if raw_yaws else 0.0)
        else:
            raw_yaws.append(math.atan2(dy, dx))
    unwrapped = np.unwrap(np.array(raw_yaws, dtype=np.float64))
    # Smooth yaw gently
    k = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
    padded = np.pad(unwrapped, (2, 2), mode="edge")
    sm = np.convolve(padded, k, mode="valid")
    return [float(v) for v in sm]


def farthest_point_select(cands: np.ndarray, k: int, existing: np.ndarray | None = None) -> list[int]:
    if len(cands) == 0 or k <= 0:
        return []
    k = min(k, len(cands))
    if existing is not None and len(existing) > 0:
        dmin = np.min(np.linalg.norm(cands[:, None, :] - existing[None, :, :], axis=2), axis=1)
    else:
        dmin = np.full(len(cands), 1e9, dtype=np.float64)
        dmin[0] = 1e12
    chosen: list[int] = []
    for _ in range(k):
        idx = int(np.argmax(dmin))
        chosen.append(idx)
        d_new = np.linalg.norm(cands - cands[idx : idx + 1], axis=1)
        dmin = np.minimum(dmin, d_new)
        dmin[idx] = -1.0
    return chosen


def save_verification_plot(
    out_png: Path,
    raw_free: np.ndarray,
    nav_free: np.ndarray,
    obstacle_map: np.ndarray,
    anim_frames: list[dict],
    train_stations: list[dict],
    val_stations: list[dict],
    final_cov_pct: float,
) -> None:
    scale = 6
    gh, gw = obstacle_map.shape
    canvas = np.full((gh * scale, gw * scale, 3), (28, 22, 18), dtype=np.uint8)

    # Free space
    free_u = cv2.resize(raw_free, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    nav_u = cv2.resize(nav_free, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[free_u > 0] = (54, 48, 42)
    canvas[nav_u > 0] = (72, 64, 56)

    # Swept coverage tint
    cov = np.zeros((gh, gw), dtype=np.uint8)
    r_px = max(1, int(round(SWEEP_RADIUS / GRID_RES)))
    for fr in anim_frames:
        gx, gy = world_to_grid(fr["x"], fr["y"])
        cv2.circle(cov, (gx, gy), r_px, 1, -1)
    cov = (cov & nav_free).astype(np.uint8)
    cov_u = cv2.resize(cov, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[cov_u > 0] = (108, 126, 62)  # teal-ish BGR

    # Draw obstacles (without text before flipud)
    for x0, y0, x1, y1, _z0, _z1, _name, cat in OBSTACLES:
        p0 = (int(round(x0 / GRID_RES * scale)), int(round(y0 / GRID_RES * scale)))
        p1 = (int(round(x1 / GRID_RES * scale)), int(round(y1 / GRID_RES * scale)))
        col = (35, 35, 42) if cat == "wall" else (95, 72, 54)
        cv2.rectangle(canvas, p0, p1, col, -1)
        cv2.rectangle(canvas, p0, p1, (165, 145, 125), 1)

    # Draw Roomba path (yellow=wall_follow, cyan=boustrophedon)
    for i in range(1, len(anim_frames)):
        f0, f1 = anim_frames[i - 1], anim_frames[i]
        p0 = (int(round(f0["x"] / GRID_RES * scale)), int(round(f0["y"] / GRID_RES * scale)))
        p1 = (int(round(f1["x"] / GRID_RES * scale)), int(round(f1["y"] / GRID_RES * scale)))
        col = (60, 215, 255) if f1["phase"] == "wall_follow" else (255, 225, 70)
        cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)

    # Train stations (green=28cm, orange=45cm), Val stations (magenta diamonds)
    for st in train_stations:
        p = (int(round(st["x"] / GRID_RES * scale)), int(round(st["y"] / GRID_RES * scale)))
        col = (120, 245, 120) if st["z"] < 0.35 else (60, 165, 255)
        cv2.circle(canvas, p, 3 if st["z"] < 0.35 else 5, col, -1)
    for st in val_stations:
        p = (int(round(st["x"] / GRID_RES * scale)), int(round(st["y"] / GRID_RES * scale)))
        cv2.circle(canvas, p, 5, (255, 90, 255), -1)
        cv2.circle(canvas, p, 6, (255, 255, 255), 1)

    # Flip Y so +Y is up like standard floorplan, THEN draw upright labels
    canvas = np.flipud(canvas).copy()
    ch = canvas.shape[0]
    for x0, y0, x1, y1, _z0, _z1, name, _cat in OBSTACLES:
        cx = int(round(((x0 + x1) * 0.5) / GRID_RES * scale)) - 26
        cy = ch - int(round(((y0 + y1) * 0.5) / GRID_RES * scale)) + 4
        cv2.putText(canvas, name.replace("_", " "), (max(2, cx), max(12, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 235, 235), 1, cv2.LINE_AA)
    bar = np.full((42, canvas.shape[1], 3), (20, 16, 14), dtype=np.uint8)
    title = (f"Autonomous Coverage Plan | Nav Cov: {final_cov_pct:.1f}% | "
             f"Train: {len(train_stations)} ({len(train_stations)*6} views) | "
             f"Val: {len(val_stations)} ({len(val_stations)*6} views)")
    cv2.putText(bar, title, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 248, 255), 1, cv2.LINE_AA)
    out = np.vstack([bar, canvas])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)


def _seg_is_free(p0: tuple[float, float], p1: tuple[float, float], nav_free: np.ndarray, step: float = 0.02) -> bool:
    gh, gw = nav_free.shape
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(1, int(math.ceil(dist / step)))
    for k in range(n + 1):
        t = k / float(n)
        gx, gy = world_to_grid(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
        if not (0 <= gx < gw and 0 <= gy < gh and nav_free[gy, gx]):
            return False
    return True


def simplify_polyline_los(items_xy: list[tuple[float, float, str]], nav_free: np.ndarray) -> list[tuple[float, float, str]]:
    """Prune only tiny collinear/staircase jitter (deviation <= 0.06m) so every sweeping lane stays intact."""
    if len(items_xy) <= 2:
        return items_xy
    out: list[tuple[float, float, str]] = [items_xy[0]]
    i = 0
    n = len(items_xy)
    while i < n - 1:
        p0 = (items_xy[i][0], items_xy[i][1])
        best = i + 1
        max_j = min(n - 1, i + 18)
        for j in range(i + 2, max_j + 1):
            if items_xy[j][2] != items_xy[i][2]:
                break
            pj = (items_xy[j][0], items_xy[j][1])
            seg_dx, seg_dy = pj[0] - p0[0], pj[1] - p0[1]
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len < 1e-6:
                best = j
                continue
            # Ensure every intermediate point stays within 0.06m of the straight line p0->pj
            max_dev = 0.0
            for k in range(i + 1, j):
                pk = (items_xy[k][0], items_xy[k][1])
                cross = abs((pk[0] - p0[0]) * seg_dy - (pk[1] - p0[1]) * seg_dx) / seg_len
                if cross > max_dev:
                    max_dev = cross
                    if max_dev > 0.06:
                        break
            if max_dev <= 0.06 and _seg_is_free(p0, pj, nav_free):
                best = j
            else:
                break
        if math.hypot(items_xy[best][0] - out[-1][0], items_xy[best][1] - out[-1][1]) >= 0.04 or best == n - 1:
            out.append(items_xy[best])
        i = best
    return out


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def simulate_diff_drive_anim(
    waypoints: list[tuple[float, float, str]],
    nav_free: np.ndarray,
    n_frames: int = 360,
) -> list[dict]:
    """True differential-drive Roomba kinematics: straight legs + smooth in-place corner pivots (zero crab-walk)."""
    clean = []
    for x, y, ph in waypoints:
        x, y = snap_to_free_world(x, y, nav_free)
        if not clean or math.hypot(x - clean[-1][0], y - clean[-1][1]) >= 0.05:
            clean.append((x, y, ph))
    if len(clean) < 2:
        clean = [(START_XY[0], START_XY[1], "wall_follow"), (START_XY[0] + 0.1, START_XY[1], "wall_follow")]

    wheel_r = 0.036  # scaled JetBot v3 wheel radius (0.030 * 1.20)
    wheel_track = 0.1344  # scaled track (2 * 0.056 * 1.20)
    v_drive = 1.0  # virtual m/s (normalized to exact total duration below)
    omega_turn = 2.6  # virtual rad/s for in-place pivots
    turn_thresh = math.radians(8.0)

    # Build timeline of ("turn" | "drive") actions with virtual durations
    actions: list[dict] = []
    cur_yaw = math.atan2(clean[1][1] - clean[0][1], clean[1][0] - clean[0][0])
    cum_arc = 0.0
    cum_t = 0.0
    for i in range(len(clean) - 1):
        x0, y0, ph0 = clean[i]
        x1, y1, ph1 = clean[i + 1]
        ds = math.hypot(x1 - x0, y1 - y0)
        if ds < 1e-4:
            continue
        tgt_yaw = math.atan2(y1 - y0, x1 - x0)
        dyaw = _wrap_angle(tgt_yaw - cur_yaw)
        if abs(dyaw) > turn_thresh:
            dt_turn = abs(dyaw) / omega_turn
            actions.append({
                "kind": "turn",
                "t0": cum_t,
                "t1": cum_t + dt_turn,
                "x": x0,
                "y": y0,
                "yaw0": cur_yaw,
                "dyaw": dyaw,
                "arc0": cum_arc,
                "phase": ph1,
            })
            cum_t += dt_turn
            cur_yaw = tgt_yaw
        dt_drv = ds / v_drive
        actions.append({
            "kind": "drive",
            "t0": cum_t,
            "t1": cum_t + dt_drv,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "yaw": tgt_yaw,
            "ds": ds,
            "arc0": cum_arc,
            "phase": ph1,
        })
        cum_t += dt_drv
        cum_arc += ds
        cur_yaw = tgt_yaw

    total_t = max(cum_t, 1e-6)
    gh, gw = nav_free.shape
    cov_grid = np.zeros((gh, gw), dtype=np.uint8)
    nav_total = int(nav_free.sum())
    r_px = max(1, int(round(SWEEP_RADIUS / GRID_RES)))

    frames: list[dict] = []
    ai = 0
    wl, wr = 0.0, 0.0
    prev_x, prev_y, prev_yaw, prev_s = clean[0][0], clean[0][1], actions[0]["yaw"] if actions[0]["kind"] == "drive" else actions[0]["yaw0"], 0.0
    for fi in range(n_frames):
        t = (fi / float(max(n_frames - 1, 1))) * total_t
        while ai < len(actions) - 1 and actions[ai]["t1"] < t:
            ai += 1
        act = actions[ai]
        dur = max(act["t1"] - act["t0"], 1e-9)
        u = float(np.clip((t - act["t0"]) / dur, 0.0, 1.0))
        # Smoothstep easing inside turns and straight legs for gentle accel/decel
        s_ease = u * u * (3.0 - 2.0 * u)
        if act["kind"] == "turn":
            x, y = act["x"], act["y"]
            yaw = act["yaw0"] + act["dyaw"] * s_ease
            arc = act["arc0"]
            step_d = 0.0
            dyaw = _wrap_angle(yaw - prev_yaw)
            wl += (-0.5 * wheel_track * dyaw) / wheel_r
            wr += (+0.5 * wheel_track * dyaw) / wheel_r
        else:
            x = act["x0"] + (act["x1"] - act["x0"]) * s_ease
            y = act["y0"] + (act["y1"] - act["y0"]) * s_ease
            yaw = act["yaw"]
            arc = act["arc0"] + act["ds"] * s_ease
            step_d = arc - prev_s
            wl += step_d / wheel_r
            wr += step_d / wheel_r
        x, y = snap_to_free_world(x, y, nav_free)
        prev_x, prev_y, prev_yaw, prev_s = x, y, yaw, arc

        gx, gy = world_to_grid(x, y)
        cv2.circle(cov_grid, (gx, gy), r_px, 1, -1)
        cov_pct = float((cov_grid & nav_free).sum()) / float(max(nav_total, 1)) * 100.0
        frames.append({
            "frame": fi,
            "x": round(x, 4),
            "y": round(y, 4),
            "z": JETBOT_CAM_Z,
            "yaw": round(yaw, 5),
            "wheel_l": round(wl, 4),
            "wheel_r": round(wr, 4),
            "phase": act["phase"],
            "arc_m": round(arc, 3),
            "coverage_pct": round(cov_pct, 2),
        })
    return frames


def save_light_academic_plot(
    out_png: Path,
    raw_free: np.ndarray,
    nav_free: np.ndarray,
    obstacle_map: np.ndarray,
    anim_frames: list[dict],
    train_stations: list[dict],
    val_stations: list[dict],
    final_cov_pct: float,
) -> None:
    scale = 6
    gh, gw = obstacle_map.shape
    canvas = np.full((gh * scale, gw * scale, 3), (252, 250, 248), dtype=np.uint8)

    # Free & navigable space in subtle academic grays
    free_u = cv2.resize(raw_free, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    nav_u = cv2.resize(nav_free, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[free_u > 0] = (242, 240, 238)
    canvas[nav_u > 0] = (248, 246, 244)

    # Swept coverage in soft academic teal tint (BGR)
    cov = np.zeros((gh, gw), dtype=np.uint8)
    r_px = max(1, int(round(SWEEP_RADIUS / GRID_RES)))
    for fr in anim_frames:
        gx, gy = world_to_grid(fr["x"], fr["y"])
        cv2.circle(cov, (gx, gy), r_px, 1, -1)
    cov = (cov & nav_free).astype(np.uint8)
    cov_u = cv2.resize(cov, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[cov_u > 0] = (232, 240, 204)

    # Obstacles in crisp slate
    for x0, y0, x1, y1, _z0, _z1, _name, cat in OBSTACLES:
        p0 = (int(round(x0 / GRID_RES * scale)), int(round(y0 / GRID_RES * scale)))
        p1 = (int(round(x1 / GRID_RES * scale)), int(round(y1 / GRID_RES * scale)))
        col = (75, 65, 55) if cat == "wall" else (218, 212, 205)
        cv2.rectangle(canvas, p0, p1, col, -1)
        cv2.rectangle(canvas, p0, p1, (140, 128, 118), 1)

    # Coverage path: deep navy wall-follow, crisp royal blue boustrophedon (BGR)
    for i in range(1, len(anim_frames)):
        f0, f1 = anim_frames[i - 1], anim_frames[i]
        p0 = (int(round(f0["x"] / GRID_RES * scale)), int(round(f0["y"] / GRID_RES * scale)))
        p1 = (int(round(f1["x"] / GRID_RES * scale)), int(round(f1["y"] / GRID_RES * scale)))
        col = (138, 58, 30) if f1["phase"] == "wall_follow" else (216, 78, 29)
        cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)

    # Capture stations
    for st in train_stations:
        p = (int(round(st["x"] / GRID_RES * scale)), int(round(st["y"] / GRID_RES * scale)))
        col = (110, 118, 15) if st["z"] < 0.35 else (20, 130, 217)
        cv2.circle(canvas, p, 3 if st["z"] < 0.35 else 5, col, -1)
    for st in val_stations:
        p = (int(round(st["x"] / GRID_RES * scale)), int(round(st["y"] / GRID_RES * scale)))
        cv2.circle(canvas, p, 5, (28, 28, 185), -1)
        cv2.circle(canvas, p, 6, (255, 255, 255), 1)

    canvas = np.flipud(canvas).copy()
    ch = canvas.shape[0]
    for x0, y0, x1, y1, _z0, _z1, name, cat in OBSTACLES:
        if cat == "wall":
            continue
        cx = int(round(((x0 + x1) * 0.5) / GRID_RES * scale)) - 26
        cy = ch - int(round(((y0 + y1) * 0.5) / GRID_RES * scale)) + 4
        cv2.putText(canvas, name.replace("_", " "), (max(2, cx), max(12, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (55, 45, 35), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (205, 198, 192), 2)
    bar = np.full((40, canvas.shape[1], 3), (255, 255, 255), dtype=np.uint8)
    title = (f"Autonomous Coverage Plan  |  Coverage: {final_cov_pct:.1f}%  |  "
             f"Train: {len(train_stations)} ({len(train_stations)*6} views)  |  "
             f"Val: {len(val_stations)} ({len(val_stations)*6} views)")
    cv2.putText(bar, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (42, 23, 15), 1, cv2.LINE_AA)
    out = np.vstack([bar, canvas])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--plot-path", type=Path, default=None)
    ap.add_argument("--light-plot", type=Path, default=None)
    ap.add_argument("--anim-frames", type=int, default=2880)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_free, nav_free, obstacle_map = build_occupancy_grid()
    start_g = nearest_free(nav_free, *world_to_grid(*START_XY))

    # Phase A: Wall-Following perimeter trace
    wall_g = extract_wall_follow_phase(nav_free, start_g)

    # Phase B: Boustrophedon lanes across Living Room + Study/Dining
    lane_step_g = int(round(0.45 / GRID_RES))
    segs_living = extract_boustrophedon_segments(nav_free, (0, int(round(3.5 / GRID_RES))), lane_step_g)
    segs_study = extract_boustrophedon_segments(nav_free, (int(round(3.5 / GRID_RES)) + 1, nav_free.shape[1] - 1), lane_step_g)
    bou_living = order_and_connect_segments(nav_free, wall_g[-1], segs_living)
    bou_study = order_and_connect_segments(nav_free, bou_living[-1] if bou_living else wall_g[-1], segs_study)
    bou_g = bou_living + bou_study

    items_xy: list[tuple[float, float, str]] = []
    for p in wall_g:
        x, y = grid_to_world(p[0], p[1])
        items_xy.append((x, y, "wall_follow"))
    for p in bou_g:
        x, y = grid_to_world(p[0], p[1])
        items_xy.append((x, y, "boustrophedon"))

    # Mop up any remaining uncovered pockets via A*
    gap_cells = mark_coverage_gaps(nav_free, [(x, y) for x, y, _ in items_xy])
    cur_g = bou_g[-1] if bou_g else wall_g[-1]
    for gc in gap_cells:
        seg = astar(nav_free, cur_g, gc)
        for p in seg[1:]:
            x, y = grid_to_world(p[0], p[1])
            items_xy.append((x, y, "boustrophedon"))
        if seg:
            cur_g = seg[-1]

    # Prune staircase jitter into clean LOS straight legs, then simulate true differential-drive kinematics (default 2880f = 60s @ 48fps)
    simp_items = simplify_polyline_los(items_xy, nav_free)
    anim_frames = simulate_diff_drive_anim(simp_items, nav_free, n_frames=args.anim_frames)
    final_cov_pct = anim_frames[-1]["coverage_pct"]
    gh, gw = nav_free.shape
    nav_total = int(nav_free.sum())

    # Build 92 base train stations at z=0.28m via FPS on dense navigable path points + free-space grid
    ys, xs = np.where(nav_free > 0)
    grid_xy = np.array([grid_to_world(int(gx), int(gy)) for gx, gy in zip(xs, ys)], dtype=np.float64)
    # Seed with path-start and preset-adjacent points
    seed_xy = np.array([[p["pos"][0], p["pos"][1]] for p in PRESETS], dtype=np.float64)
    base_sel_idx = farthest_point_select(grid_xy, 92, existing=None)
    train_base_xy = grid_xy[base_sel_idx]

    # Add 16 elevated stations at z=0.45m via FPS
    elev_sel_idx = farthest_point_select(grid_xy, 16, existing=None)
    train_elev_xy = grid_xy[elev_sel_idx]

    train_stations: list[dict] = []
    for i, (x, y) in enumerate(train_base_xy):
        train_stations.append({"id": f"tr_{i:03d}", "x": round(float(x), 4), "y": round(float(y), 4), "z": JETBOT_CAM_Z, "yaw": 0.0, "tier": "base"})
    for i, (x, y) in enumerate(train_elev_xy):
        train_stations.append({"id": f"tr_hi_{i:02d}", "x": round(float(x), 4), "y": round(float(y), 4), "z": JETBOT_HIGH_Z, "yaw": 0.0, "tier": "high"})

    # Held-out 12 val stations >= 0.20m from all train stations
    d_to_train = np.min(np.linalg.norm(grid_xy[:, None, :] - train_base_xy[None, :, :], axis=2), axis=1)
    val_pool = grid_xy[d_to_train >= 0.20]
    if len(val_pool) < 12:
        val_pool = grid_xy[np.argsort(-d_to_train)[:48]]
    val_sel_idx = farthest_point_select(val_pool, 12, existing=seed_xy[:0])
    val_stations: list[dict] = []
    for i, vi in enumerate(val_sel_idx):
        x, y = val_pool[vi]
        zv = JETBOT_CAM_Z if i % 3 != 2 else 0.36
        val_stations.append({"id": f"val_{i:02d}", "x": round(float(x), 4), "y": round(float(y), 4), "z": zv, "yaw": round(0.35 * i, 4)})

    # Verify zero collisions on all anim_frames, train_stations, val_stations, presets
    def check_pt(px: float, py: float, label: str) -> None:
        gx, gy = world_to_grid(px, py)
        if not (0 <= gx < gw and 0 <= gy < gh and nav_free[gy, gx]):
            raise RuntimeError(f"Collision/OOB detected on {label} ({px:.3f}, {py:.3f}) -> grid ({gx}, {gy})")

    for fr in anim_frames:
        check_pt(fr["x"], fr["y"], f"anim_{fr['frame']}")
    for st in train_stations:
        check_pt(st["x"], st["y"], st["id"])
    for st in val_stations:
        check_pt(st["x"], st["y"], st["id"])
    for p in PRESETS:
        check_pt(p["pos"][0], p["pos"][1], f"preset_{p['id']}")

    # Export occupancy & path files
    np.savez_compressed(
        args.out_dir / "occupancy_grid.npz",
        raw_free=raw_free,
        nav_free=nav_free,
        obstacle_map=obstacle_map,
    )
    occ_meta = {
        "room_w": ROOM_W,
        "room_d": ROOM_D,
        "grid_res": GRID_RES,
        "grid_w": gw,
        "grid_h": gh,
        "robot_radius": ROBOT_RADIUS,
        "sweep_radius": SWEEP_RADIUS,
        "final_coverage_pct": round(final_cov_pct, 2),
        "total_path_m": round(anim_frames[-1]["arc_m"], 2),
        "nav_cells": nav_total,
    }
    (args.out_dir / "occupancy_meta.json").write_text(json.dumps(occ_meta, indent=2), encoding="utf-8")

    cov_data = {
        "meta": occ_meta,
        "anim_frames": anim_frames,
        "train_stations": train_stations,
        "val_stations": val_stations,
        "presets": PRESETS,
    }
    (args.out_dir / "coverage_path.json").write_text(json.dumps(cov_data, indent=2), encoding="utf-8")

    if args.plot_path is not None:
        save_verification_plot(args.plot_path, raw_free, nav_free, obstacle_map, anim_frames, train_stations, val_stations, final_cov_pct)
    if args.light_plot is not None:
        save_light_academic_plot(args.light_plot, raw_free, nav_free, obstacle_map, anim_frames, train_stations, val_stations, final_cov_pct)

    print(
        f"[coverage_planner] OK | cov={final_cov_pct:.1f}% | path={anim_frames[-1]['arc_m']:.1f}m | "
        f"train={len(train_stations)} ({len(train_stations)*6} views) | val={len(val_stations)} ({len(val_stations)*6} views)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
