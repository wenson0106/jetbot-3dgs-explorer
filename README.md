# Indoor 3DGS Explorer: JetBot + Drone

## New demo: JetBot vs. Drone vs. Combined

**[▶ Watch the 18-second three-way comparison video (MP4)](experiments/airground_3dgs/results/airground_three_way_walkthrough.mp4)**

[![Three-way 3DGS comparison at a high viewpoint — click to watch the video](experiments/airground_3dgs/results/qa3_high.jpg)](experiments/airground_3dgs/results/airground_three_way_walkthrough.mp4)

The new simulation compares low viewpoints from JetBot, high viewpoints from a drone-mounted 360° camera, and a combined dataset trained with the same 3DGS algorithm. All three models use the same number of training images (648), the same 20,000 training steps, and the same 144 held-out test views.

| Capture strategy | Low PSNR | High PSNR | Overall PSNR | Overall SSIM |
| --- | ---: | ---: | ---: | ---: |
| JetBot only | 33.38 | 26.37 | 29.87 | 0.9430 |
| Drone only | 25.41 | **37.09** | 31.25 | 0.9385 |
| **JetBot + Drone** | **33.65** | 36.20 | **34.92** | **0.9708** |

![Low-angle comparison with ground truth and three independently trained models](experiments/airground_3dgs/results/qa3_low.jpg)

Combining low and high viewpoints gives the best overall reconstruction in this simulated apartment. This is a simulation using Blender ground-truth camera poses and mesh-derived initial points, not a real-world drone experiment or proof that JetBot is essential.

**[Full experiment, source code and reproduction steps](experiments/airground_3dgs/README.md)** · [Metrics JSON](experiments/airground_3dgs/results/metrics.json)

---

## Original JetBot-only project

We built a virtual indoor setup using a **JetBot v3**, a **2D LiDAR (LDS-01)**, and a **360° camera (Ricoh Theta V)** to capture full indoor coverage, train a **3D Gaussian Splatting (3DGS)** scene, and walk around it in a browser.

**Live demo:** https://indoorgs.20256573.xyz

<p align="center">
  <img src="media/jetbot_lidar_hero.png" width="720" alt="Virtual JetBot v3 with LDS-01 2D LiDAR and Ricoh Theta V">
</p>

## Why we built this

We first tried recording a real apartment with a phone to train indoor 3DGS. Plain white walls kept breaking camera tracking, and moving slightly off the walking path immediately showed holes.

Using a virtual robot made it easy to test the full pipeline cleanly:
- **Exact poses** directly from Blender (no tracking drift)
- **Unknown-map exploration** using online 2D LiDAR log-odds SLAM + frontier exploration + coverage sweep (`97.0%` floor coverage, `0` collisions)
- **360° capture** split into 6 distortion-free cubemap faces per station
- **3DGS-based collision** built directly by projecting trained Gaussians (`z = 0.08–0.85 m`, `opacity >= 0.5`) into a 2D occupancy grid

## Results

### 3D Gaussian Splatting
Trained on **648 cubemap views** (108 stations × 6 faces) using `gsplat` on an RTX 4090 (~4.4 min):
- **715,793** Gaussians
- **32.62 dB PSNR / 0.9602 SSIM** across 72 unseen validation views ([validation grid](media/gs_val_qa.png))

![3DGS Ellipsoids vs Rendered Room](media/gs_normal_vs_ellipsoids.png)

### Live Web App (2 Tabs)
![Live Web Interface](media/demo_live_ui.png)

1. **Data Collection** — YouTube-style player with `0.5x–8x` speed control (`49s @ 48 fps`) showing the synced 360° camera, top-down online 2D LiDAR exploration/sweep view, and front-left 30° robot view ([`media/capture_1x_composite.mp4`](media/capture_1x_composite.mp4)).
2. **3DGS Space** — Walk inside at JetBot height (`28 cm`) using `WASD` + drag to look, with a live 2D LiDAR minimap and wall collision derived directly from `splat.ply`, plus a floating **Ellipsoid Scale** slider (`0.08x–1.00x`).

### Coverage & High-Angle Limitation
| Online LiDAR Explore + Sweep (97.0%) | High-Angle Limitation (z = 2.2 m) |
| :---: | :---: |
| ![Coverage Plan](media/coverage_plan.png) | ![High-Angle Limitation](media/limitation_high_angle.png) |

Because the robot camera is fixed at **28 cm**, views looking down from above (tabletops, sofa cushions) were never observed and appear softer.

## Quick Reproduce

### Requirements
- **Blender 5.2+** (Cycles OptiX recommended)
- **Python 3.10+**, CUDA, `ffmpeg`, and an NVIDIA GPU
- `pip install -r requirements.txt`

### 1. Download the 4 open-source STL meshes
```bash
mkdir -p data/jetbot_sim/assets
curl -L -o data/jetbot_sim/assets/JetBot-v3-Chassis.stl https://raw.githubusercontent.com/dusty-nv/jetbot_ros/master/gazebo/models/jetbot/meshes/JetBot-v3-Chassis.stl
curl -L -o data/jetbot_sim/assets/JetBot-v3-Wheel.stl   https://raw.githubusercontent.com/dusty-nv/jetbot_ros/master/gazebo/models/jetbot/meshes/JetBot-v3-Wheel.stl
curl -L -o data/jetbot_sim/assets/lds.stl               https://raw.githubusercontent.com/issaiass/jetbot_description/master/meshes/laser/lds.stl
curl -L -o data/jetbot_sim/assets/theta_v.stl           https://raw.githubusercontent.com/monschine/extract_camm/main/theta_v.stl
```

### 2. Plan coverage path & simulate 2D LiDAR
```bash
python src/coverage_planner.py --out-dir data/jetbot_sim --light-plot media/coverage_plan.png
python src/lidar_sim.py --data-dir data/jetbot_sim --n-rays 72 --max-range 5.0
```

### 3. Build scene & render views in Blender
```bash
blender --background --python src/build_and_render.py -- --out-dir data/jetbot_sim --mode all
blender --background --python src/build_and_render.py -- --out-dir data/jetbot_sim --mode demo_capture_hq --samples-showcase 8
```

### 4. Compose capture video & train 3DGS
```bash
python src/compose_demo_videos.py --data-dir data/jetbot_sim --hq --fps 48
python src/train_3dgs.py --data-dir data/jetbot_sim --steps 20000 --qa-png media/gs_val_qa.png
```

### 5. Start the web viewer
```bash
python src/viewer_server.py --data-dir data/jetbot_sim
```

## Repo Layout
```text
src/            # Blender builder, coverage planner, LiDAR sim, 3DGS trainer, web viewer
media/          # Videos and screenshots (large .ply/.blend/frames excluded)
presentation/   # 5-slide deck with speaker notes
```

## Credits
- JetBot v3 CAD: [`dusty-nv/jetbot_ros`](https://github.com/dusty-nv/jetbot_ros)
- LDS-01 2D LiDAR CAD: [`issaiass/jetbot_description`](https://github.com/issaiass/jetbot_description)
- Ricoh Theta V CAD: [`monschine/extract_camm`](https://github.com/monschine/extract_camm)
- 3DGS renderer: [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat)

## License
MIT


## New experiment: Air-ground and drone-only 3DGS comparison

See [the three-way simulated experiment](experiments/airground_3dgs/README.md) for the equal-budget protocol, reconstruction metrics, source code, and comparison video. The original JetBot demo remains unchanged.
