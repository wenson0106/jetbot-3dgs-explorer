"""Unknown-environment 2D LiDAR online log-odds SLAM + Frontier Exploration + Coverage Sweep.

The explorer has ZERO access to ground-truth OBSTACLES, ROOM_W, or ROOM_D.
It starts with an all-UNKNOWN local grid and discovers the apartment solely via 2D LiDAR rays.
A clearly separated post-hoc QA validator checks true collisions and coverage AFTER planning finishes.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from lidar_sim import VirtualLidarSensor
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


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def astar(nav_free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    gh, gw = nav_free.shape
    if start == goal:
        return [start]
    if not (0 <= goal[0] < gw and 0 <= goal[1] < gh and nav_free[goal[1], goal[0]]):
        return []
    heap: list[tuple[float, int, int]] = [(0.0, start[0], start[1])]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    moves = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (-1, -1, 1.4142),
    )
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
            if dx != 0 and dy != 0 and (not nav_free[cy, nx] or not nav_free[ny, cx]):
                continue
            ng = cg + cost
            if ng < g_score.get((nx, ny), 1e18):
                g_score[(nx, ny)] = ng
                came[(nx, ny)] = (cx, cy)
                heapq.heappush(heap, (ng + math.hypot(goal[0] - nx, goal[1] - ny), nx, ny))
    return []


def extract_boustrophedon_segments(nav_free: np.ndarray, lane_step_g: int) -> list[list[tuple[int, int]]]:
    """Build contiguous vertical sweeping lane segments inside a discovered nav_free grid."""
    gh, gw = nav_free.shape
    ys, xs_all = np.where(nav_free > 0)
    if len(xs_all) == 0:
        return []
    x0, x1 = int(xs_all.min()), int(xs_all.max())
    xs = list(range(x0, x1 + 1, lane_step_g))
    if xs[-1] < x1:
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


def farthest_point_select(cands: np.ndarray, k: int) -> list[int]:
    if len(cands) == 0 or k <= 0:
        return []
    k = min(k, len(cands))
    dmin = np.full(len(cands), 1e9, dtype=np.float64)
    dmin[0] = 1e12
    chosen: list[int] = []
    for _ in range(k):
        idx = int(np.argmax(dmin))
        chosen.append(idx)
        dmin = np.minimum(dmin, np.linalg.norm(cands - cands[idx : idx + 1], axis=1))
        dmin[idx] = -1.0
    return chosen


class OnlineLidarExplorer:
    """Autonomous unknown-map explorer using ONLY 2D LiDAR scans."""

    def __init__(
        self,
        start_xy: tuple[float, float],
        sensor: VirtualLidarSensor,
        grid_res: float = GRID_RES,
        robot_radius: float = ROBOT_RADIUS,
        sweep_radius: float = SWEEP_RADIUS,
        grid_size: int = 320,
        n_rays: int = 108,
        max_range: float = 4.5,
    ) -> None:
        self.sensor = sensor
        self.res = grid_res
        self.robot_radius = robot_radius
        self.sweep_radius = sweep_radius
        self.grid_size = grid_size
        self.n_rays = n_rays
        self.max_range = max_range

        half = (grid_size * grid_res) * 0.5
        self.origin_x = start_xy[0] - half
        self.origin_y = start_xy[1] - half

        # Local SLAM grid: 0.0 = UNKNOWN, < -0.5 = FREE, >= 0.8 = OCCUPIED
        self.log_odds = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.swept_mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
        self.rad_px = int(math.ceil(robot_radius / grid_res))
        self._inflate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.rad_px + 1, 2 * self.rad_px + 1))
        self._cross_k = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        self._sweep_r_px = max(1, int(round(sweep_radius / grid_res)))

        self.x, self.y = float(start_xy[0]), float(start_xy[1])
        self.yaw = 0.0
        self.waypoints: list[tuple[float, float, str]] = []
        self.scan_count = 0

    def w2g(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor((x - self.origin_x) / self.res)), int(math.floor((y - self.origin_y) / self.res))

    def g2w(self, gx: int, gy: int) -> tuple[float, float]:
        return self.origin_x + (gx + 0.5) * self.res, self.origin_y + (gy + 0.5) * self.res

    def update_from_scan(self) -> None:
        angles, ranges, hits = self.sensor.scan(self.x, self.y, self.yaw, n_rays=self.n_rays, max_range=self.max_range)
        self.scan_count += 1
        step = self.res * 0.5
        n_steps = int(math.ceil(self.max_range / step))
        ts = np.arange(0, n_steps, dtype=np.float32) * step  # [S]
        dx = np.cos(angles).astype(np.float32)[:, None]  # [R, 1]
        dy = np.sin(angles).astype(np.float32)[:, None]
        r_arr = ranges.astype(np.float32)[:, None]

        # Vectorized ray marching for interior FREE cells (stop strictly before hit surface)
        valid_step = ts[None, :] < np.maximum(0.0, r_arr - self.res * 0.75)
        rx = self.x + dx * ts[None, :]
        ry = self.y + dy * ts[None, :]
        gx = np.floor((rx - self.origin_x) / self.res).astype(np.int32)
        gy = np.floor((ry - self.origin_y) / self.res).astype(np.int32)
        inb = valid_step & (gx >= 0) & (gx < self.grid_size) & (gy >= 0) & (gy < self.grid_size)
        if np.any(inb):
            free_idx = np.unique(gy[inb] * self.grid_size + gx[inb])
            fy, fx = np.divmod(free_idx, self.grid_size)
            self.log_odds[fy, fx] = np.clip(self.log_odds[fy, fx] - 0.70, -5.0, 6.0)

        # Endpoint OCCUPIED hits (skip max-range no-returns)
        hit_mask = ranges < (self.max_range - 0.03)
        if np.any(hit_mask):
            hx = np.floor((hits[hit_mask, 0] - self.origin_x) / self.res).astype(np.int32)
            hy = np.floor((hits[hit_mask, 1] - self.origin_y) / self.res).astype(np.int32)
            hinb = (hx >= 0) & (hx < self.grid_size) & (hy >= 0) & (hy < self.grid_size)
            if np.any(hinb):
                occ_idx = np.unique(hy[hinb] * self.grid_size + hx[hinb])
                oy, ox = np.divmod(occ_idx, self.grid_size)
                self.log_odds[oy, ox] = np.clip(self.log_odds[oy, ox] + 2.20, -5.0, 6.0)

        # Mark swept footprint around robot pose
        cgx, cgy = self.w2g(self.x, self.y)
        cv2.circle(self.swept_mask, (cgx, cgy), self._sweep_r_px, 1, -1)

    def get_online_maps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        known_occ = (self.log_odds >= 0.80).astype(np.uint8)
        known_free = (self.log_odds <= -0.50).astype(np.uint8)
        unknown = ((known_occ == 0) & (known_free == 0)).astype(np.uint8)
        inf_occ = cv2.dilate(known_occ, self._inflate_k)
        # Keep strictly known-free & inflated-obstacle-clear cells
        raw_nav = (known_free & (1 - inf_occ)).astype(np.uint8)
        cgx, cgy = self.w2g(self.x, self.y)
        num, labels = cv2.connectedComponents(raw_nav, connectivity=4)
        cur_lbl = int(labels[cgy, cgx]) if (0 <= cgx < self.grid_size and 0 <= cgy < self.grid_size) else 0
        if cur_lbl == 0 and num > 1:
            # Robot grazed a newly discovered dilation rim: snap logically to the nearest cell
            # belonging to the main explored connected component (not a tiny isolated corner speck).
            areas = np.bincount(labels.ravel())[1:]
            big_lbls = [i + 1 for i, a in enumerate(areas) if a >= max(50, int(0.25 * areas.max()))]
            if big_lbls:
                best_l, best_d = big_lbls[0], 1e18
                for bl in big_lbls:
                    ys, xs = np.where(labels == bl)
                    d = float(np.min((xs - cgx) ** 2 + (ys - cgy) ** 2))
                    if d < best_d:
                        best_d, best_l = d, bl
                cur_lbl = best_l
            else:
                cur_lbl = int(np.argmax(areas)) + 1
        nav_safe = (labels == cur_lbl).astype(np.uint8) if cur_lbl > 0 else raw_nav
        return known_occ, known_free, unknown, nav_safe

    def _find_nearest_frontier_goal(self, nav_safe: np.ndarray, unknown: np.ndarray) -> tuple[int, int] | None:
        # Frontier = safe cell adjacent to unknown cell (where robot can legally stand and see into unknown)
        unk_dil = cv2.dilate(unknown, self._cross_k)
        frontier = (nav_safe & unk_dil).astype(np.uint8)
        # Filter out tiny 1-2 cell noise specks when larger frontier clusters exist
        n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(frontier, connectivity=8)
        if n_cc <= 1:
            return None
        big_mask = np.zeros_like(frontier)
        for lbl in range(1, n_cc):
            if stats[lbl, cv2.CC_STAT_AREA] >= 3:
                big_mask[cc_lbl == lbl] = 1
        cand = big_mask if big_mask.any() else frontier

        # BFS over nav_safe from current cell -> exact shortest reachable frontier
        sx, sy = self.w2g(self.x, self.y)
        if not nav_safe[sy, sx]:
            ys, xs = np.where(nav_safe > 0)
            if len(xs) == 0:
                return None
            di = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
            sx, sy = int(xs[di]), int(ys[di])

        q: deque[tuple[int, int]] = deque([(sx, sy)])
        visited = np.zeros_like(nav_safe, dtype=np.uint8)
        visited[sy, sx] = 1
        gh, gw = nav_safe.shape
        while q:
            cx, cy = q.popleft()
            if cand[cy, cx]:
                return (cx, cy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < gw and 0 <= ny < gh and nav_safe[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = 1
                    q.append((nx, ny))
        return None

    def _follow_path_online(self, path_g: list[tuple[int, int]], phase: str, step_cells: int = 3) -> bool:
        """Walk along planned grid path taking LiDAR scans every step; return False if replan needed."""
        if len(path_g) < 2:
            return True
        idx = 1
        while idx < len(path_g):
            nxt_idx = min(idx + step_cells - 1, len(path_g) - 1)
            # Check intermediate cells against latest SLAM map before stepping
            _, _, _, nav_safe = self.get_online_maps()
            for k in range(idx, nxt_idx + 1):
                gx, gy = path_g[k]
                if not nav_safe[gy, gx]:
                    return False
            gx, gy = path_g[nxt_idx]
            wx, wy = self.g2w(gx, gy)
            if math.hypot(wx - self.x, wy - self.y) > 1e-4:
                self.yaw = math.atan2(wy - self.y, wx - self.x)
            self.x, self.y = wx, wy
            self.waypoints.append((self.x, self.y, phase))
            self.update_from_scan()
            idx = nxt_idx + 1
        return True

    def explore_frontiers(self, max_iters: int = 120) -> int:
        iters = 0
        while iters < max_iters:
            iters += 1
            _, _, unknown, nav_safe = self.get_online_maps()
            goal = self._find_nearest_frontier_goal(nav_safe, unknown)
            if goal is None:
                break
            start = self.w2g(self.x, self.y)
            if not nav_safe[start[1], start[0]]:
                ys, xs = np.where(nav_safe > 0)
                di = int(np.argmin((xs - start[0]) ** 2 + (ys - start[1]) ** 2))
                start = (int(xs[di]), int(ys[di]))
            path = astar(nav_safe, start, goal)
            if len(path) < 2:
                # Unreachable frontier pixel: stop if no alternative exists
                break
            # Walk up to ~1.2m (8 steps of 3 cells = 24 cells) before re-evaluating nearest frontier
            chunk = path[: min(len(path), 25)]
            self._follow_path_online(chunk, phase="frontier_explore", step_cells=3)
        return iters

    def sweep_discovered_space(self) -> None:
        """Boustrophedon coverage strictly inside the LiDAR-discovered nav_safe map."""
        lane_step_g = max(2, int(round(0.45 / self.res)))
        for pass_idx in range(2):
            _, _, unknown, nav_safe = self.get_online_maps()
            # Collect lane segments covering still-unswept areas
            raw_segs = extract_boustrophedon_segments(nav_safe, lane_step_g)
            segs: list[list[tuple[int, int]]] = []
            for seg in raw_segs:
                # Keep lane if it contains at least one unswept safe cell within 1 cell
                has_new = any(self.swept_mask[gy, gx] == 0 for gx, gy in seg)
                if has_new:
                    segs.append(seg)
            if not segs:
                break

            remaining = list(segs)
            while remaining:
                _, _, _, nav_safe = self.get_online_maps()
                cur = self.w2g(self.x, self.y)
                if not nav_safe[cur[1], cur[0]]:
                    ys, xs = np.where(nav_safe > 0)
                    di = int(np.argmin((xs - cur[0]) ** 2 + (ys - cur[1]) ** 2))
                    cur = (int(xs[di]), int(ys[di]))

                best_i, best_rev, best_d = 0, False, 1e18
                for i, seg in enumerate(remaining):
                    df = math.hypot(seg[0][0] - cur[0], seg[0][1] - cur[1])
                    dr = math.hypot(seg[-1][0] - cur[0], seg[-1][1] - cur[1])
                    if df < best_d:
                        best_d, best_i, best_rev = df, i, False
                    if dr < best_d:
                        best_d, best_i, best_rev = dr, i, True
                seg = remaining.pop(best_i)
                if best_rev:
                    seg = list(reversed(seg))
                # Skip segment if already completely swept
                if not any(self.swept_mask[gy, gx] == 0 for gx, gy in seg):
                    continue
                conn = astar(nav_safe, cur, seg[0])
                full = (conn[:-1] + seg) if conn else seg
                self._follow_path_online(full, phase="coverage_sweep", step_cells=3)

            # Mop up any remaining isolated unswept safe pockets
            _, _, _, nav_safe = self.get_online_maps()
            unswept = (nav_safe > 0) & (self.swept_mask == 0)
            ys, xs = np.where(unswept)
            if len(xs) == 0:
                break
            targets: list[tuple[int, int]] = []
            for gx, gy in zip(xs[::3], ys[::3]):
                if all(math.hypot(gx - tx, gy - ty) >= 5 for tx, ty in targets):
                    targets.append((int(gx), int(gy)))
            for tgt in targets:
                if self.swept_mask[tgt[1], tgt[0]]:
                    continue
                _, _, _, nav_safe = self.get_online_maps()
                cur = self.w2g(self.x, self.y)
                path = astar(nav_safe, cur, tgt)
                if len(path) >= 2:
                    self._follow_path_online(path, phase="coverage_sweep", step_cells=3)
            if pass_idx == 0:
                # If sweeping revealed any new room corner frontier, explore it now
                self.explore_frontiers(max_iters=40)

    def run(self) -> tuple[list[tuple[float, float, str]], dict]:
        self.waypoints.append((self.x, self.y, "frontier_explore"))
        self.update_from_scan()
        f_iters = self.explore_frontiers(max_iters=140)
        self.sweep_discovered_space()
        known_occ, known_free, unknown, nav_safe = self.get_online_maps()

        # Crop tightly around discovered cells (1-cell margin)
        disc = (known_occ > 0) | (known_free > 0)
        ys, xs = np.where(disc)
        gx0 = max(0, int(xs.min()) - 1)
        gy0 = max(0, int(ys.min()) - 1)
        gx1 = min(self.grid_size, int(xs.max()) + 2)
        gy1 = min(self.grid_size, int(ys.max()) + 2)
        crop_occ = known_occ[gy0:gy1, gx0:gx1].copy()
        crop_free = known_free[gy0:gy1, gx0:gx1].copy()
        crop_nav = nav_safe[gy0:gy1, gx0:gx1].copy()
        crop_swept = self.swept_mask[gy0:gy1, gx0:gx1].copy()
        origin_xy = (
            round(self.origin_x + gx0 * self.res, 4),
            round(self.origin_y + gy0 * self.res, 4),
        )
        cov_pct = float((crop_swept & crop_nav).sum()) / float(max(int(crop_nav.sum()), 1)) * 100.0
        maps = {
            "raw_free": crop_free,
            "nav_free": crop_nav,
            "obstacle_map": crop_occ,
            "origin_xy": origin_xy,
            "frontier_iters": f_iters,
            "scans": self.scan_count,
            "self_coverage_pct": round(cov_pct, 2),
        }
        return self.waypoints, maps


def _world_to_crop(x: float, y: float, origin_xy: tuple[float, float], res: float = GRID_RES) -> tuple[int, int]:
    return int(math.floor((x - origin_xy[0]) / res)), int(math.floor((y - origin_xy[1]) / res))


def _crop_to_world(gx: int, gy: int, origin_xy: tuple[float, float], res: float = GRID_RES) -> tuple[float, float]:
    return origin_xy[0] + (gx + 0.5) * res, origin_xy[1] + (gy + 0.5) * res


def _snap_to_free(x: float, y: float, nav_free: np.ndarray, origin_xy: tuple[float, float]) -> tuple[float, float]:
    gh, gw = nav_free.shape
    gx, gy = _world_to_crop(x, y, origin_xy)
    if 0 <= gx < gw and 0 <= gy < gh and nav_free[gy, gx]:
        return x, y
    ys, xs = np.where(nav_free > 0)
    gx_c = max(0, min(gw - 1, gx))
    gy_c = max(0, min(gh - 1, gy))
    di = int(np.argmin((xs - gx_c) ** 2 + (ys - gy_c) ** 2))
    return _crop_to_world(int(xs[di]), int(ys[di]), origin_xy)


def _seg_is_free(p0: tuple[float, float], p1: tuple[float, float], nav_free: np.ndarray, origin_xy: tuple[float, float], step: float = 0.02) -> bool:
    gh, gw = nav_free.shape
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(1, int(math.ceil(dist / step)))
    for k in range(n + 1):
        t = k / float(n)
        gx, gy = _world_to_crop(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), origin_xy)
        if not (0 <= gx < gw and 0 <= gy < gh and nav_free[gy, gx]):
            return False
    return True


def simplify_polyline_los(items_xy: list[tuple[float, float, str]], nav_free: np.ndarray, origin_xy: tuple[float, float]) -> list[tuple[float, float, str]]:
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
            max_dev = 0.0
            for k in range(i + 1, j):
                pk = (items_xy[k][0], items_xy[k][1])
                cross = abs((pk[0] - p0[0]) * seg_dy - (pk[1] - p0[1]) * seg_dx) / seg_len
                if cross > max_dev:
                    max_dev = cross
                    if max_dev > 0.06:
                        break
            if max_dev <= 0.06 and _seg_is_free(p0, pj, nav_free, origin_xy):
                best = j
            else:
                break
        if math.hypot(items_xy[best][0] - out[-1][0], items_xy[best][1] - out[-1][1]) >= 0.04 or best == n - 1:
            out.append(items_xy[best])
        i = best
    return out


def simulate_diff_drive_anim(
    waypoints: list[tuple[float, float, str]],
    nav_free: np.ndarray,
    origin_xy: tuple[float, float],
    n_frames: int = 2880,
) -> list[dict]:
    clean = []
    for x, y, ph in waypoints:
        x, y = _snap_to_free(x, y, nav_free, origin_xy)
        if not clean or math.hypot(x - clean[-1][0], y - clean[-1][1]) >= 0.05:
            clean.append((x, y, ph))
    if len(clean) < 2:
        clean = [(START_XY[0], START_XY[1], "frontier_explore"), (START_XY[0] + 0.1, START_XY[1], "frontier_explore")]

    wheel_r = 0.036
    wheel_track = 0.1344
    v_drive = 1.0
    omega_turn = 2.6
    turn_thresh = math.radians(8.0)

    actions: list[dict] = []
    cur_yaw = math.atan2(clean[1][1] - clean[0][1], clean[1][0] - clean[0][0])
    cum_arc = 0.0
    cum_t = 0.0
    for i in range(len(clean) - 1):
        x0, y0, _ = clean[i]
        x1, y1, ph1 = clean[i + 1]
        ds = math.hypot(x1 - x0, y1 - y0)
        if ds < 1e-4:
            continue
        tgt_yaw = math.atan2(y1 - y0, x1 - x0)
        dyaw = _wrap_angle(tgt_yaw - cur_yaw)
        if abs(dyaw) > turn_thresh:
            dt_turn = abs(dyaw) / omega_turn
            actions.append({
                "kind": "turn", "t0": cum_t, "t1": cum_t + dt_turn,
                "x": x0, "y": y0, "yaw0": cur_yaw, "dyaw": dyaw,
                "arc0": cum_arc, "phase": ph1,
            })
            cum_t += dt_turn
            cur_yaw = tgt_yaw
        dt_drv = ds / v_drive
        actions.append({
            "kind": "drive", "t0": cum_t, "t1": cum_t + dt_drv,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "yaw": tgt_yaw, "ds": ds, "arc0": cum_arc, "phase": ph1,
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
    prev_yaw = actions[0]["yaw"] if actions[0]["kind"] == "drive" else actions[0]["yaw0"]
    prev_s = 0.0
    for fi in range(n_frames):
        t = (fi / float(max(n_frames - 1, 1))) * total_t
        while ai < len(actions) - 1 and actions[ai]["t1"] < t:
            ai += 1
        act = actions[ai]
        dur = max(act["t1"] - act["t0"], 1e-9)
        u = float(np.clip((t - act["t0"]) / dur, 0.0, 1.0))
        s_ease = u * u * (3.0 - 2.0 * u)
        if act["kind"] == "turn":
            x, y = act["x"], act["y"]
            yaw = act["yaw0"] + act["dyaw"] * s_ease
            arc = act["arc0"]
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
        x, y = _snap_to_free(x, y, nav_free, origin_xy)
        prev_yaw, prev_s = yaw, arc

        gx, gy = _world_to_crop(x, y, origin_xy)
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
    origin_xy: tuple[float, float],
    anim_frames: list[dict],
    train_stations: list[dict],
    val_stations: list[dict],
    cov_pct: float,
) -> None:
    """Plot strictly the robot's LiDAR-discovered map + exploration/sweep trajectory (no GT boxes)."""
    scale = 6
    gh, gw = obstacle_map.shape
    canvas = np.full((gh * scale, gw * scale, 3), (234, 232, 229), dtype=np.uint8)  # unknown = light warm gray

    free_u = cv2.resize(raw_free, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    nav_u = cv2.resize(nav_free, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[free_u > 0] = (248, 246, 244)
    canvas[nav_u > 0] = (252, 251, 250)

    # Swept coverage tint
    cov = np.zeros((gh, gw), dtype=np.uint8)
    r_px = max(1, int(round(SWEEP_RADIUS / GRID_RES)))
    for fr in anim_frames:
        gx, gy = _world_to_crop(fr["x"], fr["y"], origin_xy)
        cv2.circle(cov, (gx, gy), r_px, 1, -1)
    cov = (cov & nav_free).astype(np.uint8)
    cov_u = cv2.resize(cov, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[cov_u > 0] = (232, 240, 204)

    # LiDAR-hit occupied cells only (no ground-truth OBSTACLES rectangles)
    obs_u = cv2.resize(obstacle_map, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
    canvas[obs_u > 0] = (62, 54, 48)

    # Trajectory: dark teal/navy = frontier_explore, crisp royal blue = coverage_sweep (BGR)
    for i in range(1, len(anim_frames)):
        f0, f1 = anim_frames[i - 1], anim_frames[i]
        gx0, gy0 = _world_to_crop(f0["x"], f0["y"], origin_xy)
        gx1, gy1 = _world_to_crop(f1["x"], f1["y"], origin_xy)
        p0 = (int(gx0 * scale + scale // 2), int(gy0 * scale + scale // 2))
        p1 = (int(gx1 * scale + scale // 2), int(gy1 * scale + scale // 2))
        col = (110, 118, 15) if f1["phase"] == "frontier_explore" else (216, 78, 29)
        cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)

    for st in train_stations:
        gx, gy = _world_to_crop(st["x"], st["y"], origin_xy)
        p = (int(gx * scale + scale // 2), int(gy * scale + scale // 2))
        col = (110, 118, 15) if st["z"] < 0.35 else (20, 130, 217)
        cv2.circle(canvas, p, 3 if st["z"] < 0.35 else 4, col, -1)
    for st in val_stations:
        gx, gy = _world_to_crop(st["x"], st["y"], origin_xy)
        p = (int(gx * scale + scale // 2), int(gy * scale + scale // 2))
        cv2.circle(canvas, p, 4, (28, 28, 185), -1)
        cv2.circle(canvas, p, 5, (255, 255, 255), 1)

    canvas = np.flipud(canvas).copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (205, 198, 192), 2)
    bar = np.full((42, canvas.shape[1], 3), (255, 255, 255), dtype=np.uint8)
    title = f"Online LiDAR Map  |  Frontier Explore + Sweep  |  Cov: {cov_pct:.1f}%  |  Path: {anim_frames[-1]['arc_m']:.1f} m"
    cv2.putText(bar, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (42, 23, 15), 1, cv2.LINE_AA)
    out = np.vstack([bar, canvas])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)


def validate_against_world_truth(
    sensor: VirtualLidarSensor,
    anim_frames: list[dict],
    train_stations: list[dict],
    val_stations: list[dict],
) -> tuple[int, float]:
    """External post-hoc QA ONLY: verify zero real collisions & measure true floor coverage."""
    collisions = 0
    for fr in anim_frames:
        if not sensor.is_world_collision_free(fr["x"], fr["y"], ROBOT_RADIUS):
            collisions += 1
    for st in train_stations + val_stations:
        if not sensor.is_world_collision_free(st["x"], st["y"], ROBOT_RADIUS):
            collisions += 1

    # Compute true GT navigable floor coverage
    gw = int(round(ROOM_W / GRID_RES))
    gh = int(round(ROOM_D / GRID_RES))
    obs = np.zeros((gh, gw), dtype=np.uint8)
    for x0, y0, x1, y1, _z0, _z1, _n, _c in OBSTACLES:
        obs[max(0, int(math.floor(y0 / GRID_RES))):min(gh, int(math.ceil(y1 / GRID_RES))),
            max(0, int(math.floor(x0 / GRID_RES))):min(gw, int(math.ceil(x1 / GRID_RES)))] = 1
    rad_px = int(math.ceil(ROBOT_RADIUS / GRID_RES))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_px + 1, 2 * rad_px + 1))
    inf = cv2.dilate(obs, k)
    inf[:rad_px, :] = 1
    inf[-rad_px:, :] = 1
    inf[:, :rad_px] = 1
    inf[:, -rad_px:] = 1
    gt_nav = (1 - inf).astype(np.uint8)
    cov = np.zeros((gh, gw), dtype=np.uint8)
    r_px = max(1, int(round(SWEEP_RADIUS / GRID_RES)))
    for fr in anim_frames:
        gx = int(math.floor(fr["x"] / GRID_RES))
        gy = int(math.floor(fr["y"] / GRID_RES))
        cv2.circle(cov, (gx, gy), r_px, 1, -1)
    true_cov_pct = float((cov & gt_nav).sum()) / float(max(int(gt_nav.sum()), 1)) * 100.0
    return collisions, round(true_cov_pct, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/data/jetbot_sim"))
    ap.add_argument("--light-plot", type=Path, default=None)
    ap.add_argument("--anim-frames", type=int, default=0, help="0 = auto (~1.35 m/s @ 48 fps)")
    ap.add_argument("--keep-stations", action="store_true", help="Keep existing train/val stations so trained 3DGS stays untouched")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sensor = VirtualLidarSensor()
    explorer = OnlineLidarExplorer(START_XY, sensor=sensor)
    raw_waypoints, maps = explorer.run()

    raw_free = maps["raw_free"]
    nav_free = maps["nav_free"]
    obstacle_map = maps["obstacle_map"]
    origin_xy = maps["origin_xy"]
    gh, gw = nav_free.shape

    simp_items = simplify_polyline_los(raw_waypoints, nav_free, origin_xy)
    # Estimate path length for comfortable ~1.35 m/s @ 48 fps video duration
    est_len = sum(math.hypot(simp_items[i + 1][0] - simp_items[i][0], simp_items[i + 1][1] - simp_items[i][1]) for i in range(len(simp_items) - 1))
    if args.anim_frames > 0:
        n_frames = args.anim_frames
    else:
        dur_sec = max(45.0, min(70.0, est_len / 1.35))
        n_frames = int(round(dur_sec * 48))

    anim_frames = simulate_diff_drive_anim(simp_items, nav_free, origin_xy, n_frames=n_frames)
    final_cov_pct = anim_frames[-1]["coverage_pct"]

    # Reuse existing train/val stations when updating only the exploration trajectory (preserves trained 3DGS)
    cov_file = args.out_dir / "coverage_path.json"
    if args.keep_stations and cov_file.exists():
        prev_cov = json.loads(cov_file.read_text(encoding="utf-8"))
        train_stations = prev_cov["train_stations"]
        val_stations = prev_cov["val_stations"]
    else:
        ys, xs = np.where(nav_free > 0)
        grid_xy = np.array([_crop_to_world(int(gx), int(gy), origin_xy) for gx, gy in zip(xs, ys)], dtype=np.float64)
        base_idx = farthest_point_select(grid_xy, 92)
        train_base_xy = grid_xy[base_idx]
        elev_idx = farthest_point_select(grid_xy, 16)
        train_elev_xy = grid_xy[elev_idx]
        train_stations = [
            {"id": f"tr_{i:03d}", "x": round(float(x), 4), "y": round(float(y), 4), "z": JETBOT_CAM_Z, "yaw": 0.0, "tier": "base"}
            for i, (x, y) in enumerate(train_base_xy)
        ] + [
            {"id": f"tr_hi_{i:02d}", "x": round(float(x), 4), "y": round(float(y), 4), "z": JETBOT_HIGH_Z, "yaw": 0.0, "tier": "high"}
            for i, (x, y) in enumerate(train_elev_xy)
        ]
        d_to_train = np.min(np.linalg.norm(grid_xy[:, None, :] - train_base_xy[None, :, :], axis=2), axis=1)
        val_pool = grid_xy[d_to_train >= 0.20]
        if len(val_pool) < 12:
            val_pool = grid_xy[np.argsort(-d_to_train)[:48]]
        val_idx = farthest_point_select(val_pool, 12)
        val_stations = [
            {"id": f"val_{i:02d}", "x": round(float(val_pool[vi][0]), 4), "y": round(float(val_pool[vi][1]), 4),
             "z": JETBOT_CAM_Z if i % 3 != 2 else 0.36, "yaw": round(0.35 * i, 4)}
            for i, vi in enumerate(val_idx)
        ]

    # External post-hoc QA (never used during planning)
    collisions, true_cov_pct = validate_against_world_truth(sensor, anim_frames, train_stations, val_stations)

    np.savez_compressed(
        args.out_dir / "occupancy_grid.npz",
        raw_free=raw_free,
        nav_free=nav_free,
        obstacle_map=obstacle_map,
        origin_xy=np.asarray(origin_xy, dtype=np.float32),
    )
    occ_meta = {
        "source": "online_2d_lidar_slam",
        "origin_xy": list(origin_xy),
        "room_w": round(gw * GRID_RES, 3),
        "room_d": round(gh * GRID_RES, 3),
        "grid_res": GRID_RES,
        "grid_w": gw,
        "grid_h": gh,
        "robot_radius": ROBOT_RADIUS,
        "sweep_radius": SWEEP_RADIUS,
        "final_coverage_pct": round(final_cov_pct, 2),
        "true_gt_coverage_pct": true_cov_pct,
        "real_collisions": collisions,
        "total_path_m": round(anim_frames[-1]["arc_m"], 2),
        "anim_frames": len(anim_frames),
        "frontier_iters": maps["frontier_iters"],
        "lidar_scans_used": maps["scans"],
        "nav_cells": int(nav_free.sum()),
    }
    (args.out_dir / "occupancy_meta.json").write_text(json.dumps(occ_meta, indent=2), encoding="utf-8")

    cov_data = {
        "meta": occ_meta,
        "anim_frames": anim_frames,
        "train_stations": train_stations,
        "val_stations": val_stations,
        "presets": PRESETS,
    }
    cov_file.write_text(json.dumps(cov_data, indent=2), encoding="utf-8")

    if args.light_plot is not None:
        save_light_academic_plot(args.light_plot, raw_free, nav_free, obstacle_map, origin_xy, anim_frames, train_stations, val_stations, true_cov_pct)

    n_exp = sum(1 for fr in anim_frames if fr["phase"] == "frontier_explore")
    n_swp = len(anim_frames) - n_exp
    print(
        f"[online_lidar_explorer] OK | true_cov={true_cov_pct:.1f}% | slam_cov={final_cov_pct:.1f}% | "
        f"collisions={collisions} | path={anim_frames[-1]['arc_m']:.1f}m | frames={len(anim_frames)} ({len(anim_frames)/48.0:.1f}s@48fps) | "
        f"frontier_iters={maps['frontier_iters']} scans={maps['scans']} | explore={n_exp}f sweep={n_swp}f"
    )
    if collisions > 0:
        raise RuntimeError(f"QA failed: {collisions} collisions detected against world geometry!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
