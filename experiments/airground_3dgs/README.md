# Air-ground 360° capture: three-way 3DGS comparison

This experiment extends the virtual JetBot indoor reconstruction with complementary high viewpoints from a simulated drone-mounted 360° camera. It compares low-only, high-only, and combined capture at an equal training-image budget.

**Simulation only.** No physical drone/JetBot joint capture, autonomous flight, real sensor calibration or COLMAP pose estimation was demonstrated. All camera poses and each arm's independent surface-point initialization come from the synthetic Blender scene.

## Results (December 30, 2026)

| Capture strategy | Training stations | Low-view PSNR / SSIM | High-view PSNR / SSIM | All held-out PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: |
| JetBot only | 108 low | 33.38 / 0.9644 | 26.37 / 0.9215 | 29.87 / 0.9430 |
| JetBot + drone | 84 low + 24 high | 33.65 / 0.9653 | 36.20 / 0.9763 | **34.92 / 0.9708** |
| Drone only | 108 high | 25.41 / 0.8938 | **37.09 / 0.9833** | 31.25 / 0.9385 |

Each arm uses 648 training images (108 six-face cubemap stations), 144 identical held-out images (72 low, 72 high), and 20,000 optimization steps with seed 123. Low training camera centers are 0.28/0.45 m; high training centers are fixed at 2.10 m. All rendered training and validation PNGs were verified, held-out RGB hashes and camera poses matched across arms, and there was no train/validation pose overlap.

The mixed capture improves aggregate PSNR by 5.05 dB versus JetBot-only and 3.67 dB versus fixed-height drone-only. The drone-only arm has the best high-view result; the combined arm preserves low views much better. This demonstrates high/low viewpoint complementarity in this simulated apartment, not that a JetBot is inherently necessary or that a variable-height drone or phone could not reconstruct both viewpoints.

- [Full numeric results](results/metrics.json)
- [18-second three-way walkthrough (MP4)](results/airground_three_way_walkthrough.mp4)

Actual model renders at held-out viewpoints (left to right: Blender ground truth, JetBot, combined, drone):

![Low viewpoint](results/qa3_low.jpg)
![High viewpoint](results/qa3_high.jpg)

## Reproduce

Tested original training runs: Blender 5.2.6, Cycles OptiX (24 samples, adaptive threshold 0.03, denoising on), 512 x 512 RGB, NVIDIA T4, Python 3.13.16, PyTorch 2.11.0+cu130 with a compatible CUDA toolkit, gsplat, fused-ssim. FFmpeg/ffprobe are used for the video. The main repository's requirements file lists the shared Python dependencies; use compatible CUDA builds and install Pillow for PNG verification. OptiX must be functional in Blender (including the driver-matched denoiser data).

From the repository root, after installing requirements in a CUDA-enabled Python environment:

```bash
export AIRGROUND_OUTPUT="$PWD/data/airground_hq"
mkdir -p "$AIRGROUND_OUTPUT"
cd experiments/airground_3dgs
blender -b -P render_hq.py
blender -b -P drone_only.py
for arm in ground_full mixed_equal drone_only; do
  python train_compare.py --data-dir "$AIRGROUND_OUTPUT/$arm" \
    --steps 20000 --qa-png "$AIRGROUND_OUTPUT/$arm/qa.png"
done
python drone_finalize.py
```

Use a fresh output directory. The renderer shares identical RGB frames via hard links and regenerates each arm's mesh-raycast initialization independently. The 24 aerial stations in the mixed arm are reused for drone-only, supplemented with 84 farthest-point-sampled virtual stations. The generator checks approximate camera/body clearance, not a flight trajectory. The finalizer checks all PNGs, dataset splits and held-out hashes before rendering the video and packaging the new model.

The checked-in source is the experimental renderer/trainer with portable output paths and equivalent settings; the packaging instructions were syntax/plan checked after adapting the paths, not a second full GPU training run. Trained PLYs and raw RGB datasets are intentionally omitted from Git due to size; the scripts regenerate them. The video and example images are from the actual original trained models, not simulated predictions of their quality.

The original demo/main pipeline is unchanged.
