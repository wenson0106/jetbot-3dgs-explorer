"""Single source of truth for the virtual indoor apartment layout and JetBot presets."""
from __future__ import annotations

ROOM_W = 6.4  # X axis (meters)
ROOM_D = 5.2  # Y axis (meters)
ROOM_H = 2.8  # Z axis (meters)

GRID_RES = 0.05
ROBOT_RADIUS = 0.22
SWEEP_RADIUS = 0.32

JETBOT_CAM_Z = 0.28
JETBOT_HIGH_Z = 0.45

# (x0, y0, x1, y1, z0, z1, name, category)
OBSTACLES: list[tuple[float, float, float, float, float, float, str, str]] = [
    # Interior partition wall between Living Room and Study/Dining (doorway at y in [2.95, 5.20])
    (3.48, 0.00, 3.64, 2.95, 0.0, ROOM_H, "partition_wall", "wall"),
    # Living Room (x in [0.0, 3.48])
    (0.25, 0.35, 2.45, 1.25, 0.0, 0.85, "sofa", "furniture"),
    (0.85, 1.85, 2.05, 2.55, 0.0, 0.46, "coffee_table", "furniture"),
    (0.70, 4.55, 2.45, 5.05, 0.0, 0.56, "tv_console", "furniture"),
    (0.18, 4.45, 0.62, 4.95, 0.0, 1.35, "corner_plant", "decor"),
    (2.70, 0.25, 3.15, 0.70, 0.0, 1.65, "floor_lamp", "decor"),
    (2.55, 1.80, 3.05, 2.30, 0.0, 0.42, "ottoman", "furniture"),
    # Study & Dining (x in [3.64, 6.40])
    (5.40, 2.75, 6.25, 4.45, 0.0, 0.76, "study_desk", "furniture"),
    (4.85, 3.30, 5.38, 3.90, 0.0, 1.05, "office_chair", "furniture"),
    (5.85, 0.45, 6.32, 2.35, 0.0, 2.10, "bookshelf", "furniture"),
    (4.15, 0.85, 5.15, 1.85, 0.0, 0.76, "dining_table", "furniture"),
    (3.75, 4.55, 4.85, 5.05, 0.0, 0.85, "side_cabinet", "furniture"),
]

# Start position for connectivity & autonomous coverage sweep
START_XY = (1.80, 3.40)

# 6 named JetBot presets (x, y, z, yaw_deg, pitch_deg, label)
PRESETS = [
    {"id": 0, "label": "Living Room", "pos": [0.65, 3.35, JETBOT_CAM_Z], "yaw_deg": -28.0, "pitch_deg": 7.0},
    {"id": 1, "label": "TV Wall", "pos": [1.55, 2.95, JETBOT_CAM_Z], "yaw_deg": 92.0, "pitch_deg": 8.0},
    {"id": 2, "label": "Hallway", "pos": [2.95, 3.85, JETBOT_CAM_Z], "yaw_deg": -12.0, "pitch_deg": 5.0},
    {"id": 3, "label": "Study Desk", "pos": [4.35, 3.65, JETBOT_CAM_Z], "yaw_deg": 4.0, "pitch_deg": 8.0},
    {"id": 4, "label": "Bookshelf", "pos": [5.40, 2.25, JETBOT_CAM_Z], "yaw_deg": -62.0, "pitch_deg": 10.0},
    {"id": 5, "label": "Dining Table", "pos": [4.10, 2.55, JETBOT_CAM_Z], "yaw_deg": -45.0, "pitch_deg": 6.0},
]

# Decorative window & door openings (for Blender builder & reference)
WINDOW_SPEC = {"x0": 0.80, "x1": 2.70, "z0": 0.85, "z1": 2.35, "y": ROOM_D}
DOOR_SPEC = {"x0": 5.10, "x1": 5.95, "z0": 0.0, "z1": 2.15, "y": ROOM_D}
