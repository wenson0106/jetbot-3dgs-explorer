"""Build the 5-slide white academic minimalist English presentation (.pptx) with group Speaker Notes."""
from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


BG = RGBColor(255, 255, 255)
CARD = RGBColor(248, 250, 252)
BORDER = RGBColor(226, 232, 240)
INK = RGBColor(15, 23, 42)
BODY = RGBColor(71, 85, 105)
MUTED = RGBColor(100, 116, 139)
BLUE = RGBColor(29, 78, 216)
TEAL = RGBColor(15, 118, 110)
CRIMSON = RGBColor(185, 28, 28)

FONT = "Segoe UI"
LIVE_URL = "https://indoorgs.20256573.xyz"


def set_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_col=CARD, border_col=BORDER, border_pt=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_col
    if border_col is not None:
        sh.line.color.rgb = border_col
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sh.adjustments[0] = 0.04
        except Exception:
            pass
    return sh


def add_text(slide, x, y, w, h, text, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, url: str | None = None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    if url:
        r.hyperlink.address = url
        r.font.underline = True
    return tb


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_header(slide, title: str, rule_col=BLUE):
    add_text(slide, 0.72, 0.46, 11.5, 0.62, title, size=30, bold=True, color=INK)
    add_rect(slide, 0.72, 1.09, 1.15, 0.045, fill_col=rule_col, border_col=None, shape=MSO_SHAPE.RECTANGLE)
    add_rect(slide, 1.87, 1.11, 10.74, 0.012, fill_col=BORDER, border_col=None, shape=MSO_SHAPE.RECTANGLE)


def add_slide_num(slide, idx: int, total: int = 5):
    add_text(slide, 11.85, 7.03, 0.80, 0.32, f"{idx} / {total}", size=10.5, color=MUTED, align=PP_ALIGN.RIGHT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", type=Path, required=True)
    ap.add_argument("--gs-pair", type=Path, required=True)
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--demo-ui", type=Path, required=True)
    ap.add_argument("--high-angle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------- SLIDE 1: Title ----------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    add_rect(s1, 0.72, 1.92, 0.065, 2.22, fill_col=BLUE, border_col=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(s1, 1.00, 1.96, 5.75, 1.55, "Autonomous Indoor\n3DGS with JetBot", size=38, bold=True, color=INK)
    add_text(s1, 1.00, 3.55, 5.50, 0.72, "360° camera and 2D LiDAR coverage\nfor walkable indoor Gaussian Splatting", size=17.5, color=BODY)
    add_rect(s1, 1.00, 4.62, 4.25, 0.42, fill_col=CARD, border_col=BORDER, border_pt=1.0)
    add_text(s1, 1.12, 4.66, 4.00, 0.34, "NVIDIA JetBot v3  ·  LDS-01  ·  Ricoh Theta V", size=11.5, color=BLUE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    add_rect(s1, 7.00, 1.84, 5.66, 3.82, fill_col=CARD, border_col=BORDER, border_pt=1.0)
    s1.shapes.add_picture(str(args.hero), Inches(7.14), Inches(1.98), width=Inches(5.38))
    add_text(s1, 7.14, 5.12, 5.38, 0.34, "Virtual JetBot v3 equipped with LDS-01 2D LiDAR and Ricoh Theta V", size=11, color=MUTED, align=PP_ALIGN.CENTER)
    add_slide_num(s1, 1)
    add_notes(s1, (
        "Hi everyone, today we're presenting our project on building a walkable indoor 3D scene using a virtual JetBot.\n\n"
        "We actually started by recording a real apartment with a phone, and it didn't go well — "
        "plain white walls broke camera tracking, and moving away from our walking path caused holes everywhere.\n\n"
        "So we moved to a cleaner virtual setup: mount a 360-degree camera and a 2D LiDAR on a JetBot, "
        "let it cover the floor automatically, and train 3D Gaussian Splatting on that data."
    ))

    # ---------------- SLIDE 2: 3DGS Goal & Core Idea ----------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "What Is 3D Gaussian Splatting?", rule_col=BLUE)

    add_rect(s2, 0.72, 1.44, 5.82, 1.24, fill_col=CARD, border_col=BORDER)
    add_text(s2, 0.96, 1.60, 2.0, 0.28, "GOAL", size=11, bold=True, color=TEAL)
    add_text(s2, 0.96, 1.88, 5.34, 0.66, "Novel View Synthesis — render realistic views\nfrom positions we never directly captured.", size=16, color=INK)

    add_rect(s2, 6.78, 1.44, 5.82, 1.24, fill_col=CARD, border_col=BORDER)
    add_text(s2, 7.02, 1.60, 2.5, 0.28, "PRINCIPLE", size=11, bold=True, color=BLUE)
    add_text(s2, 7.02, 1.88, 5.34, 0.66, "Represent the scene as 3D ellipsoids\n(position, shape, color, and opacity).", size=16, color=INK)

    add_rect(s2, 0.72, 2.94, 11.88, 3.88, fill_col=BG, border_col=BORDER)
    s2.shapes.add_picture(str(args.gs_pair), Inches(0.92), Inches(3.12), width=Inches(11.48))
    add_slide_num(s2, 2)
    add_notes(s2, (
        "Quick overview of 3D Gaussian Splatting before we jump into the demo.\n\n"
        "The goal is novel view synthesis — we capture a set of views and then render new angles freely in real time.\n\n"
        "Instead of a heavy triangle mesh, 3DGS fills the room with soft 3D ellipsoids, "
        "each storing position, shape, color, and opacity. On the left we shrunk them down to 20 percent so you can see the dots; "
        "on the right they blend together into a sharp room. We'll drag a live slider in our demo to show this too."
    ))

    # ---------------- SLIDE 3: System & Tech Stack ----------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "System & Tech Stack", rule_col=BLUE)

    steps = [
        ("01  SIMULATE", "Blender 5.2\nCycles OptiX", "JetBot v3 · LDS-01\nRicoh Theta V", BLUE),
        ("02  CAPTURE", "2D LiDAR +\nCoverage Path", "99.6% floor swept\n648 cubemap views", TEAL),
        ("03  TRAIN", "gsplat\nRTX 4090", "715k Gaussians\n32.6 dB val PSNR", BLUE),
        ("04  VIEWER", "Flask +\nWeb UI", "Live stream\n2D map collision", TEAL),
    ]
    sx = 0.72
    bw = 2.66
    gap = 0.41
    for i, (tag, main_t, sub_t, col) in enumerate(steps):
        add_rect(s3, sx, 1.48, bw, 2.02, fill_col=CARD, border_col=BORDER, border_pt=1.0)
        add_rect(s3, sx, 1.48, bw, 0.055, fill_col=col, border_col=None, shape=MSO_SHAPE.RECTANGLE)
        add_text(s3, sx + 0.22, 1.66, bw - 0.4, 0.28, tag, size=10.5, bold=True, color=col)
        add_text(s3, sx + 0.22, 2.00, bw - 0.4, 0.76, main_t, size=19, bold=True, color=INK)
        add_text(s3, sx + 0.22, 2.84, bw - 0.4, 0.52, sub_t, size=12, color=MUTED)
        if i < 3:
            add_text(s3, sx + bw + 0.02, 2.24, gap - 0.04, 0.46, "→", size=22, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
        sx += bw + gap

    add_rect(s3, 0.72, 3.82, 4.70, 3.04, fill_col=BG, border_col=BORDER)
    s3.shapes.add_picture(str(args.coverage), Inches(1.48), Inches(3.96), height=Inches(2.76))

    add_rect(s3, 5.72, 3.82, 6.88, 3.04, fill_col=CARD, border_col=BORDER)
    add_text(s3, 6.04, 4.10, 6.2, 0.36, "Key Design Choices", size=16.5, bold=True, color=INK)
    add_text(
        s3, 6.04, 4.58, 6.2, 2.05,
        "•  Open-source CAD models (JetBot v3, LDS-01, Theta V)\n\n"
        "•  Robot mesh hidden during capture to avoid floaters\n\n"
        "•  360° views split into 6 distortion-free cubemap faces\n\n"
        "•  Collision uses the 2D occupancy map, not ellipsoids",
        size=14.5, color=BODY,
    )
    add_slide_num(s3, 3)
    add_notes(s3, (
        "Here is our four-step pipeline.\n\n"
        "We built the apartment in Blender 5.2 and assembled three open-source CAD models: "
        "the NVIDIA JetBot v3, an LDS-01 2D LiDAR, and a Ricoh Theta V 360 camera.\n\n"
        "During capture, we follow a wall-follow plus back-and-forth path covering 99.6 percent of the floor. "
        "One practical lesson we learned: we hide the robot mesh when saving training frames, "
        "otherwise the downward camera captures the robot itself and turns it into floating artifacts.\n\n"
        "Training with gsplat takes about 4.4 minutes on an RTX 4090 and reaches 32.6 dB PSNR on unseen test views. "
        "For walking collision in the web app, we use the 2D occupancy map built from the floor layout — "
        "the 3DGS ellipsoids themselves are only for rendering, while the LiDAR rays visualize real-time distance to walls."
    ))

    # ---------------- SLIDE 4: Live Demo ----------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "Live Demo", rule_col=TEAL)

    # Clickable URL pill
    add_rect(s4, 0.72, 1.38, 4.35, 0.50, fill_col=CARD, border_col=BLUE, border_pt=1.2)
    add_text(s4, 0.88, 1.44, 4.02, 0.38, LIVE_URL, size=14.5, bold=True, color=BLUE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, url=LIVE_URL)

    # Two concise tab cards on left
    add_rect(s4, 0.72, 2.12, 4.35, 2.12, fill_col=CARD, border_col=BORDER)
    add_text(s4, 0.98, 2.34, 3.8, 0.32, "01 · DATA COLLECTION", size=11, bold=True, color=BLUE)
    add_text(s4, 0.98, 2.70, 3.8, 0.40, "3 Synced Views", size=20, bold=True, color=INK)
    add_text(s4, 0.98, 3.16, 3.8, 0.90, "360° camera · Top-down with 2D LiDAR\nFront-left 30° JetBot camera\nPlayback speed control (0.5x – 4x)", size=13, color=BODY)

    add_rect(s4, 0.72, 4.46, 4.35, 2.26, fill_col=CARD, border_col=BORDER)
    add_text(s4, 0.98, 4.68, 3.8, 0.32, "02 · 3DGS SPACE", size=11, bold=True, color=TEAL)
    add_text(s4, 0.98, 5.04, 3.8, 0.40, "Walk & Inspect", size=20, bold=True, color=INK)
    add_text(s4, 0.98, 5.50, 3.8, 1.00, "Walk inside at JetBot height (28 cm)\n2D LiDAR minimap + wall collision\nLive Ellipsoid Scale slider (0.08x – 1.00x)", size=13, color=BODY)

    # Fresh live screenshot of the new 2-tab web app on right
    add_rect(s4, 5.36, 1.38, 7.24, 5.34, fill_col=CARD, border_col=BORDER, border_pt=1.0)
    s4.shapes.add_picture(str(args.demo_ui), Inches(5.52), Inches(1.56), width=Inches(6.92))
    add_text(s4, 5.52, 6.08, 6.92, 0.40, "Screenshot of the live web interface (2. 3DGS Space)", size=11, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_slide_num(s4, 4)
    add_notes(s4, (
        "Let's open the live demo link on this slide.\n\n"
        "The web app only has two tabs to keep it simple.\n\n"
        "In Tab 1, Data Collection, we play a 3-view video showing the 360 camera on the left, "
        "the top-down LiDAR view on top-right, and the front-left 30-degree robot camera on bottom-right. "
        "We can jump around the timeline and switch playback speed from 0.5x up to 4x like YouTube.\n\n"
        "In Tab 2, 3DGS Space, we walk around inside the room at JetBot height with WASD and watch the live LiDAR rays "
        "on the top-right minimap. We can also drag the Ellipsoid Scale slider in the bottom-right corner to verify the 3D Gaussians."
    ))

    # ---------------- SLIDE 5: Limitations ----------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "Limitations", rule_col=CRIMSON)

    add_rect(s5, 0.72, 1.50, 5.45, 5.20, fill_col=CARD, border_col=BORDER)
    add_text(s5, 1.05, 1.82, 4.8, 0.30, "01 · WITHOUT A 360° CAMERA", size=11, bold=True, color=CRIMSON)
    add_text(s5, 1.05, 2.24, 4.8, 0.78, "Fragmented Data &\nHard Pose Estimation", size=23, bold=True, color=INK)
    add_text(
        s5, 1.05, 3.22, 4.8, 2.80,
        "•  Single-lens footage leaves blind spots\n   whenever we turn or leave the path.\n\n"
        "•  COLMAP drifts or fails on plain white\n   walls with few visual features.\n\n"
        "•  Filling missing views later relies on\n   generative models instead of real data.",
        size=15, color=BODY,
    )

    add_rect(s5, 6.46, 1.50, 6.14, 5.20, fill_col=CARD, border_col=BORDER)
    add_text(s5, 6.78, 1.82, 5.5, 0.30, "02 · FIXED LOW CAMERA HEIGHT (28 CM)", size=11, bold=True, color=CRIMSON)
    add_text(s5, 6.78, 2.24, 5.5, 0.45, "Missing High-Angle Views", size=21, bold=True, color=INK)
    s5.shapes.add_picture(str(args.high_angle), Inches(6.78), Inches(2.82), width=Inches(5.50))
    add_text(
        s5, 6.78, 6.00, 5.5, 0.50,
        "Rendered at z = 2.2 m — upper tabletops and sofa cushions were never observed.",
        size=11.5, color=MUTED, align=PP_ALIGN.CENTER,
    )
    add_slide_num(s5, 5)
    add_notes(s5, (
        "To finish up, here are two limitations we noticed.\n\n"
        "First, without a 360 camera, indoor capture is much harder. "
        "In our earlier real-world phone tests, plain white walls confused COLMAP, "
        "and stepping slightly off our walking path created obvious holes.\n\n"
        "Second, because the JetBot camera sits fixed at 28 centimeters, it never sees high angles. "
        "This screenshot is rendered from 2.2 meters up in the exact same 3DGS model — "
        "the floorboards look sharp, while the tops of the coffee table and sofa look blurry and incomplete. "
        "Adding a taller camera pass would fix that. Thank you!"
    ))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(args.out))
    print(f"[build_ppt] Saved {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
