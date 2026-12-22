"""Build the 5-slide minimalist English presentation (.pptx) with built-in conversational Speaker Notes."""
from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


BG = RGBColor(10, 14, 22)
CARD = RGBColor(18, 25, 38)
BORDER = RGBColor(52, 68, 92)
TEXT = RGBColor(238, 242, 248)
MUTED = RGBColor(152, 168, 190)
ACCENT = RGBColor(56, 189, 248)
GREEN = RGBColor(74, 222, 128)
PURPLE = RGBColor(192, 132, 252)
CORAL = RGBColor(248, 113, 113)

FONT = "Segoe UI"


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
            sh.adjustments[0] = 0.06
        except Exception:
            pass
    return sh


def add_text(slide, x, y, w, h, text, size=18, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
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
    return tb


def add_notes(slide, text: str):
    ns = slide.notes_slide
    tf = ns.notes_text_frame
    tf.text = text.strip()


def add_slide_num(slide, idx: int, total: int = 5):
    add_text(slide, 12.15, 7.02, 0.9, 0.35, f"{idx} / {total}", size=11, color=MUTED, align=PP_ALIGN.RIGHT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", type=Path, required=True)
    ap.add_argument("--gs-pair", type=Path, required=True)
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--demo-strip", type=Path, required=True)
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
    add_rect(s1, 0.72, 1.85, 0.08, 2.25, fill_col=ACCENT, border_col=None, shape=MSO_SHAPE.RECTANGLE)
    add_text(s1, 1.02, 1.94, 5.75, 1.65, "Autonomous Indoor\n3DGS with JetBot", size=39, bold=True, color=TEXT)
    add_text(s1, 1.02, 3.58, 5.65, 0.75, "360° camera + 2D LiDAR coverage\nfor walkable indoor Gaussian Splatting", size=18.5, color=MUTED)
    add_rect(s1, 1.02, 4.66, 4.20, 0.44, fill_col=RGBColor(20, 32, 48), border_col=RGBColor(56, 189, 248), border_pt=1.0)
    add_text(s1, 1.16, 4.71, 3.92, 0.34, "NVIDIA JetBot v3  ·  LDS-01  ·  Ricoh Theta V", size=12, color=ACCENT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Hero image framed cleanly and centered vertically on right
    add_rect(s1, 7.05, 1.84, 5.62, 3.84, fill_col=CARD, border_col=BORDER, border_pt=1.2)
    s1.shapes.add_picture(str(args.hero), Inches(7.19), Inches(1.98), width=Inches(5.34))
    add_text(s1, 7.19, 5.10, 5.34, 0.36, "Virtual JetBot v3 with LDS-01 2D LiDAR and Ricoh Theta V", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
    add_slide_num(s1, 1)
    add_notes(s1, (
        "Hi everyone, this is my project on building a walkable indoor 3D scene using a virtual JetBot.\n\n"
        "To be honest, I originally tried recording my real apartment with a phone. It didn't go great — "
        "plain white walls broke camera tracking, and the moment I moved away from my walking path, holes popped up everywhere.\n\n"
        "So I switched to a cleaner virtual setup: put a 360-degree camera and a 2D LiDAR on a JetBot, "
        "let it cover the whole floor automatically, and then train 3D Gaussian Splatting on that data."
    ))

    # ---------------- SLIDE 2: 3DGS Goal & Idea ----------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_text(s2, 0.72, 0.50, 10.0, 0.65, "What Is 3D Gaussian Splatting?", size=32, bold=True)
    add_rect(s2, 0.72, 1.15, 1.35, 0.05, fill_col=ACCENT, border_col=None, shape=MSO_SHAPE.RECTANGLE)

    # Two concise goal / principle cards
    add_rect(s2, 0.72, 1.48, 5.82, 1.34, fill_col=CARD, border_col=BORDER)
    add_text(s2, 0.98, 1.65, 2.0, 0.30, "GOAL", size=12, bold=True, color=GREEN)
    add_text(s2, 0.98, 1.98, 5.30, 0.72, "Novel View Synthesis — render realistic views\nfrom new positions you never captured.", size=16.5, color=TEXT)

    add_rect(s2, 6.78, 1.48, 5.82, 1.34, fill_col=CARD, border_col=BORDER)
    add_text(s2, 7.04, 1.65, 2.5, 0.30, "CORE IDEA", size=12, bold=True, color=PURPLE)
    add_text(s2, 7.04, 1.98, 5.30, 0.72, "Represent the room as 3D ellipsoids\n(position, shape, color, and opacity).", size=16.5, color=TEXT)

    # Real 3DGS pair image
    add_rect(s2, 0.72, 3.06, 11.88, 3.82, fill_col=CARD, border_col=BORDER)
    s2.shapes.add_picture(str(args.gs_pair), Inches(0.92), Inches(3.22), width=Inches(11.48))
    add_slide_num(s2, 2)
    add_notes(s2, (
        "Before the demo, here's a quick recap of 3D Gaussian Splatting.\n\n"
        "The goal is simple: novel view synthesis. We want to take a set of images and then move the camera freely anywhere in the room.\n\n"
        "Instead of building a heavy triangle mesh, 3DGS fills the scene with tiny soft 3D ellipsoids. "
        "Each one stores where it sits, how stretched it is, its color, and how transparent it is.\n\n"
        "On the left you can see those ellipsoids when I shrink them down. When they expand and blend together on the right, "
        "you get a sharp real-time scene — and in the demo I'll drag a live slider to show this directly."
    ))

    # ---------------- SLIDE 3: Pipeline & Tech Stack ----------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_text(s3, 0.72, 0.50, 10.0, 0.65, "System & Tech Stack", size=32, bold=True)
    add_rect(s3, 0.72, 1.15, 1.35, 0.05, fill_col=ACCENT, border_col=None, shape=MSO_SHAPE.RECTANGLE)

    steps = [
        ("01  SIMULATE", "Blender 5.2\nCycles OptiX", "JetBot v3 · LDS-01\nRicoh Theta V", ACCENT),
        ("02  CAPTURE", "2D LiDAR +\nCoverage Path", "99.6% floor swept\n648 cubemap views", GREEN),
        ("03  TRAIN", "gsplat\nRTX 4090", "715k Gaussians\n32.6 dB val PSNR", PURPLE),
        ("04  DEMO", "Flask +\nWeb UI", "Real-time stream\n2D wall collision", ACCENT),
    ]
    sx = 0.72
    bw = 2.66
    gap = 0.41
    for i, (tag, main_t, sub_t, col) in enumerate(steps):
        add_rect(s3, sx, 1.62, bw, 2.15, fill_col=CARD, border_col=col, border_pt=1.4)
        add_text(s3, sx + 0.22, 1.80, bw - 0.4, 0.30, tag, size=11.5, bold=True, color=col)
        add_text(s3, sx + 0.22, 2.18, bw - 0.4, 0.80, main_t, size=20, bold=True, color=TEXT)
        add_text(s3, sx + 0.22, 3.04, bw - 0.4, 0.58, sub_t, size=12.5, color=MUTED)
        if i < 3:
            add_text(s3, sx + bw + 0.02, 2.40, gap - 0.04, 0.5, "→", size=24, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
        sx += bw + gap

    # Clean bottom strip with centered coverage map + short tech line
    add_rect(s3, 0.72, 4.10, 4.65, 2.86, fill_col=CARD, border_col=BORDER)
    s3.shapes.add_picture(str(args.coverage), Inches(1.56), Inches(4.24), height=Inches(2.58))

    add_rect(s3, 5.65, 4.10, 6.95, 2.86, fill_col=CARD, border_col=BORDER)
    add_text(s3, 5.95, 4.38, 6.3, 0.40, "Key Implementation Notes", size=17, bold=True, color=TEXT)
    add_text(
        s3, 5.95, 4.88, 6.3, 1.85,
        "•  Open-source CAD models (JetBot v3, LDS-01, Theta V)\n"
        "•  Robot mesh is hidden during dataset capture\n"
        "•  360° views split into 6 distortion-free faces\n"
        "•  Same 2D occupancy map drives live collision",
        size=16, color=MUTED,
    )
    add_slide_num(s3, 3)
    add_notes(s3, (
        "Here's the whole pipeline in four steps.\n\n"
        "First, I built the apartment in Blender 5.2 and put three real open-source CAD models together: "
        "the NVIDIA JetBot v3, an LDS-01 2D LiDAR, and a Ricoh Theta V 360 camera.\n\n"
        "Second, the robot follows a wall-follow plus back-and-forth path to cover 99.6% of the floor. "
        "One handy trick: I hide the robot body whenever I save training images, otherwise the downward camera sees the robot itself "
        "and turns it into floating artifacts inside 3DGS.\n\n"
        "Third, I train gsplat on an RTX 4090 — takes about 4.4 minutes and hits 32.6 dB PSNR on unseen test views. "
        "Finally, a small Flask server streams live renders to a browser and reuses the 2D map so you can't walk through walls."
    ))

    # ---------------- SLIDE 4: Live Demo ----------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_text(s4, 0.72, 0.50, 10.0, 0.65, "Live Demo", size=32, bold=True)
    add_rect(s4, 0.72, 1.15, 1.35, 0.05, fill_col=ACCENT, border_col=None, shape=MSO_SHAPE.RECTANGLE)

    demo_cards = [
        ("01", "Data Collection", "3 synced views with speed ramp\n360° · Top-down + LiDAR · Front-left 30°", ACCENT),
        ("02", "3DGS Inspection", "Full 360° video vs trained space\nLive slider to scale 3D ellipsoids", PURPLE),
        ("03", "Navigation", "Walk inside at JetBot eye height (28 cm)\n2D LiDAR map with wall collision", GREEN),
    ]
    cx = 0.72
    cw = 3.74
    cgap = 0.33
    for num, title, desc, col in demo_cards:
        add_rect(s4, cx, 1.50, cw, 1.88, fill_col=CARD, border_col=col, border_pt=1.3)
        add_text(s4, cx + 0.24, 1.68, 1.0, 0.45, num, size=24, bold=True, color=col)
        add_text(s4, cx + 0.24, 2.18, cw - 0.48, 0.40, title, size=19, bold=True, color=TEXT)
        add_text(s4, cx + 0.24, 2.60, cw - 0.48, 0.66, desc, size=12.5, color=MUTED)
        cx += cw + cgap

    add_rect(s4, 0.72, 3.64, 11.88, 3.24, fill_col=CARD, border_col=BORDER)
    # Center 16:9 storyboard cleanly inside bottom card (h=2.96 -> w=5.26 -> x=(0.72 + (11.88-5.26)/2) = 4.03)
    s4.shapes.add_picture(str(args.demo_strip), Inches(4.03), Inches(3.78), height=Inches(2.96))
    add_slide_num(s4, 4)
    add_notes(s4, (
        "Let's switch over to the live demo on port 8765 — it has three tabs.\n\n"
        "Tab 1 shows data collection: the 360 camera on the left, the top-down view with live LiDAR rays on top-right, "
        "and a front-left 30-degree chase view on bottom-right so you can see the robot moving. It ramps from fast to real-time and back to fast.\n\n"
        "Tab 2 compares the full 360 capture video with the trained 3DGS room. "
        "I'll drag the Ellipsoid Scale slider down so you can literally see the 715 thousand 3D ellipsoids that make up the scene.\n\n"
        "Tab 3 lets me walk around at JetBot height with WASD. Watch the live LiDAR rays on the minimap — "
        "if I push into the table or a wall, collision stops me cleanly."
    ))

    # ---------------- SLIDE 5: Limitations ----------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_text(s5, 0.72, 0.50, 10.0, 0.65, "Limitations", size=32, bold=True)
    add_rect(s5, 0.72, 1.15, 1.35, 0.05, fill_col=CORAL, border_col=None, shape=MSO_SHAPE.RECTANGLE)

    # Left card: Without 360 camera
    add_rect(s5, 0.72, 1.56, 5.45, 5.10, fill_col=CARD, border_col=BORDER)
    add_text(s5, 1.05, 1.88, 4.8, 0.35, "01 · WITHOUT A 360° CAMERA", size=12, bold=True, color=CORAL)
    add_text(s5, 1.05, 2.34, 4.8, 0.75, "Fragmented Data &\nHard Pose Estimation", size=24, bold=True, color=TEXT)
    add_text(
        s5, 1.05, 3.30, 4.8, 2.65,
        "•  Single-lens footage leaves blind spots\n   whenever you turn or leave the path.\n\n"
        "•  COLMAP drifts or fails on plain white\n   walls with few visual features.\n\n"
        "•  Fixing missing angles later requires\n   heavy generative fill, not real data.",
        size=15.5, color=MUTED,
    )

    # Right card: Fixed low camera height + real high-angle 3DGS screenshot
    add_rect(s5, 6.46, 1.56, 6.14, 5.10, fill_col=CARD, border_col=BORDER)
    add_text(s5, 6.78, 1.88, 5.5, 0.35, "02 · FIXED LOW CAMERA HEIGHT (28 CM)", size=12, bold=True, color=CORAL)
    add_text(s5, 6.78, 2.32, 5.5, 0.45, "Missing High-Angle Views", size=22, bold=True, color=TEXT)
    s5.shapes.add_picture(str(args.high_angle), Inches(6.78), Inches(2.88), width=Inches(5.50))
    add_text(
        s5, 6.78, 6.04, 5.5, 0.50,
        "Rendered at z = 2.2 m — upper tabletops and high angles were never observed.",
        size=12.5, color=MUTED, align=PP_ALIGN.CENTER,
    )
    add_slide_num(s5, 5)
    add_notes(s5, (
        "To wrap up, two honest limitations I ran into.\n\n"
        "First, without a 360 camera, capturing an indoor room is really tough. "
        "Earlier, when I tried recording my own apartment with a phone, plain white walls confused COLMAP, "
        "and moving off the path immediately revealed holes.\n\n"
        "Second, even with a 360 camera, JetBot is only 28 centimeters tall. "
        "This screenshot is rendered from 2.2 meters up in the exact same 3DGS model — "
        "the top of the table and desk look softer and incomplete because the robot simply never looked down from that height.\n\n"
        "If we wanted full free-roaming at human height too, we'd need a taller mast or a second elevated pass. Thanks!"
    ))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(args.out))
    print(f"[build_ppt] Saved {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
