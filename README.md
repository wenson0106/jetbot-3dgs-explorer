# Virtual JetBot 3DGS Explorer

A virtual indoor robot setup that uses a **360° camera**, a **2D LiDAR**, and **autonomous floor coverage** to capture multi-view data, train a **3D Gaussian Splatting (3DGS)** scene, and let you walk around the reconstructed space in a browser with wall collision.

<p align="center">
  <img src="media/jetbot_lidar_hero.png" width="760" alt="Virtual JetBot v3 with LDS-01 2D LiDAR and Ricoh Theta V 360 camera">
</p>

## Why I Built This

I started by recording a real apartment with a phone to train indoor 3DGS. Plain white walls kept breaking camera tracking, and the moment I moved the camera away from my walking path, holes and floating artifacts showed up everywhere.

Switching to a virtual robot solves both problems for testing and prototyping:
- Exact camera poses come straight from Blender (no tracking drift).
- A wall-follow + back-and-forth coverage path covers **99.6%** of the walkable floor.
- A 360° camera gives clean views in every direction, split into 6 distortion-free cubemap faces for training.
- The same 2D occupancy map and simulated LiDAR guide both data collection and live collision in the web viewer.

## Showcase

### 1. Autonomous Data Collection (3 Synced Views)
![Data Collection Storyboard](media/demo_capture_storyboard.png)

Video: [`media/demo_capture_composite.mp4`](media/demo_capture_composite.mp4) (speed ramps from fast → real-time → fast)
- **Left**: 360° equirectangular camera on top of the robot
- **Top-right**: Overhead view with simulated 2D LiDAR rays and swept path
- **Bottom-right**: Chase camera 30° front-left of the JetBot

### 2. 3D Gaussian Splatting Result
![3DGS Ellipsoids vs Rendered View](media/gs_normal_vs_ellipsoids.png)

Trained on **648 cubemap views** (108 stations × 6 faces) using `gsplat` on an RTX 4090 (~4.4 minutes):
- **715,793** Gaussians
- **32.62 dB PSNR / 0.9602 SSIM** across 72 unseen validation views ([validation grid](media/gs_val_qa.png))
- First-person 3DGS walkthrough video: [`media/jetbot_3dgs_drive_tour.mp4`](media/jetbot_3dgs_drive_tour.mp4)

### 3. Coverage Map & Known Limitation
| Autonomous Coverage Path (99.6%) | High-Angle Limitation (2.2 m) |
| :---: | :---: |
| ![Coverage Plan](media/coverage_plan.png) | ![High-Angle Limitation](media/limitation_high_angle.png) |

Because the robot's camera stays fixed at **28 cm**, views looking down from high above (like the top of the coffee table or sofa) were never observed and look softer or incomplete.

## Interactive Web Demo

Run the local server and open `http://localhost:8765`:
1. **Data Collection**: Synced 3-video playback (360° / top-down + LiDAR / front-left 30°) with speed ramp indicator.
2. **3DGS**: Full 360° capture video side-by-side with the live 3DGS room and an **Ellipsoid Scale slider** (`0.08x` to `1.00x`).
3. **Navigation**: Walk inside the reconstructed space at JetBot eye height (`28 cm`) with smooth WASD movement, live 2D LiDAR rays on the minimap, and wall/furniture collision.

## Repository Structure

```text
jetbot-3dgs-explorer/
├── src/
│   ├── scene_layout.py         # Apartment layout and obstacle boxes
│   ├── coverage_planner.py     # 2D occupancy grid + autonomous coverage path
│   ├── lidar_sim.py            # Analytical 2D LiDAR ray simulator
│   ├── build_and_render.py     # Blender 5.2 scene builder & Cycles OptiX renderer
│   ├── compose_demo_videos.py  # Speed-ramped multi-view videos with LiDAR overlay
│   ├── train_3dgs.py           # gsplat 3DGS training + validation + tour video
│   ├── render_ppt_figures.py   # Comparison & limitation screenshots
│   ├── viewer_server.py        # Flask + gsplat live streaming server
│   ├── viewer_ui.html          # Minimal 3-tab browser UI
│   └── build_ppt.py            # Slide deck generator
├── media/                      # Videos and rendered screenshots
├── presentation/
│   └── JetBot_3DGS_Presentation.pptx
├── requirements.txt
└── LICENSE
```

*(Large binary outputs such as `splat.ply`, `scene.blend`, and raw frame folders are excluded via `.gitignore`.)*

## How to Run

### Prerequisites
- **Blender 5.2+** with Cycles GPU (OptiX recommended)
- **Python 3.10+** with CUDA (`torch`, `gsplat`, `fused-ssim`) and `ffmpeg`
- An NVIDIA GPU (tested on RTX 4090)

### 1. Download open-source CAD meshes
Place these three STL files into `data/jetbot_sim/assets/`:
- `JetBot-v3-Chassis.stl` & `JetBot-v3-Wheel.stl` from [`dusty-nv/jetbot_ros`](https://github.com/dusty-nv/jetbot_ros)
- `lds.stl` (LDS-01 2D LiDAR) from [`issaiass/jetbot_description`](https://github.com/issaiass/jetbot_description)
- `theta_v.stl` (Ricoh Theta V 360° camera) from [`monschine/extract_camm`](https://github.com/monschine/extract_camm)

### 2. Plan coverage path & simulate 2D LiDAR
```bash
python src/coverage_planner.py --out-dir data/jetbot_sim --plot-path media/coverage_plan.png
python src/lidar_sim.py --data-dir data/jetbot_sim --n-rays 72 --max-range 5.0
```

### 3. Build scene & render views in Blender
```bash
blender --background --python src/build_and_render.py -- --out-dir data/jetbot_sim --mode all
blender --background --python src/build_and_render.py -- --out-dir data/jetbot_sim --mode demo_capture
```

### 4. Compose demo videos & train 3DGS
```bash
python src/compose_demo_videos.py --data-dir data/jetbot_sim --storyboard media/demo_capture_storyboard.png
python src/train_3dgs.py --data-dir data/jetbot_sim --steps 20000 --qa-png media/gs_val_qa.png
```

### 5. Launch the live web viewer
```bash
python src/viewer_server.py --data-dir data/jetbot_sim --port 8765
```
Open `http://localhost:8765` in your browser.

## Credits
- Robot chassis & wheels: [`dusty-nv/jetbot_ros`](https://github.com/dusty-nv/jetbot_ros)
- LDS-01 2D LiDAR mesh: [`issaiass/jetbot_description`](https://github.com/issaiass/jetbot_description)
- Ricoh Theta V mesh: [`monschine/extract_camm`](https://github.com/monschine/extract_camm)
- 3DGS rasterizer: [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat)

## License
MIT
