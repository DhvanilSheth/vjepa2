"""A one-minute animation of the problem tau-JEPA addresses and of the method.

    python make_explainer.py            # writes tau_jepa_explainer.mp4 and a poster frame
    python make_explainer.py --still 31 # writes still_31.0.png (the frame at 31 s), for checking

Needs matplotlib and ffmpeg.  Everything drawn is a schematic: a ball on a
track stands for motion in a scene.  The numbers of the last card are those
of V3_STRING/PROGRESS.md on the date it shows."""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

INK, MUTED, FAINT, PALE = "#1f1f1f", "#6b6b6b", "#b5b5b5", "#f3f3f3"
FIXED = "#f47230"  # the fixed 0.25 s, and speed
CLOCK = "#257de0"  # a time told to the model
FPS = 20
W, H = 16.0, 9.0


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def between(t, start, end):
    """0 before `start`, 1 after `end`, eased in between."""
    return ease((t - start) / (end - start))


def text(ax, x, y, s, size=17, color=INK, ha="left", va="center", alpha=1.0):
    if alpha > 0.01:
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, alpha=min(1.0, alpha))


def frame(ax, x, y, w, pos=None, edge=INK, lw=2.0, alpha=1.0, face=PALE, ball=INK):
    """A frame of the video: a square with the ball at `pos` (0 to 1)."""
    if alpha <= 0.01:
        return
    ax.add_patch(Rectangle((x, y), w, w, fc=face, ec=edge, lw=lw, alpha=alpha))
    if pos is not None:
        ax.add_patch(Circle((x + w * (0.16 + 0.68 * pos), y + w * 0.5), w * 0.11, fc=ball, ec="none", alpha=alpha))


def arrow(ax, start, end, color=INK, lw=2.0, alpha=1.0):
    if alpha > 0.01:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, lw=lw, color=color, alpha=alpha))


def heading(ax, s, sub=None):
    text(ax, 0.8, 8.25, s, size=25)
    if sub:
        text(ax, 0.8, 7.6, sub, size=16, color=MUTED)


# ------------------------------------------------------------------ scenes
def intro(ax, t, d):
    text(ax, W / 2, 5.3, "τ-JEPA", size=58, ha="center", alpha=between(t, 0.1, 0.8))
    text(ax, W / 2, 3.9, "teaching a video encoder the scale of time", size=22, color=MUTED, ha="center",
         alpha=between(t, 0.6, 1.4))


def problem(ax, t, d):
    heading(ax, "The problem: frames do not say how fast")
    run = 9.0  # seconds of animation for 1.5 s of the world
    world = 1.5 * min(1.0, t / run)
    x0, x1 = 1.0, 8.2
    rows = ((5.9, "Scene A:  a fast ball, filmed at 24 frames per second", 0.25, 1 / 24),
            (3.0, "Scene B:  the ball 6 times slower, filmed at 4 frames per second", 1.5, 1 / 4))
    text(ax, 15.2, 8.25, f"time  {world:4.2f} s", size=17, color=MUTED, ha="right")
    for y, name, crossing, period in rows:
        text(ax, x0, y + 1.0, name, size=16)
        ax.plot([x0, x1], [y, y], color=FAINT, lw=2, solid_capstyle="round")
        where = min(1.0, world / crossing)
        ax.add_patch(Circle((x0 + (x1 - x0) * where, y + 0.22), 0.22, fc=INK, ec="none"))
        taken = min(6, int(world / period + 1e-9))
        since = world - taken * period
        if since < 0.03 * crossing / 0.25 and world < crossing + 1e-6:  # the shutter
            ax.add_patch(Circle((x0 + (x1 - x0) * taken / 6, y + 0.22), 0.36, fc="none", ec=CLOCK, lw=2.5))
        for k in range(7):
            shown = k <= taken
            frame(ax, 9.3 + k * 0.86, y - 0.25, 0.78, k / 6 if shown else None, edge=INK if shown else FAINT,
                  lw=1.6 if shown else 1.0, face=PALE if shown else "white")
        text(ax, 9.3, y - 0.55, "the frames the camera took", size=12, color=MUTED)
    done = between(t, run + 0.3, run + 1.2)
    if done > 0:
        for y in (5.9, 3.0):
            ax.add_patch(Rectangle((9.18, y - 0.37), 6.14, 1.02, fc="none", ec=FIXED, lw=3, alpha=done))
        text(ax, 12.25, 4.47, "identical frames", size=17, color=FIXED, ha="center", alpha=done)
    text(ax, 0.8, 1.35, "The same frames come from speeds 6 times apart.", size=19, alpha=between(t, run + 1.3, run + 2.1))
    text(ax, 0.8, 0.7, "From frames alone, an encoder can know how far things moved between frames, not how fast.",
         size=16, color=MUTED, alpha=between(t, run + 2.3, run + 3.1))


def displacement(ax, t, d):
    heading(ax, "So today's encoders describe displacement",
            "A token is two frames. What it shows depends on how far apart they were taken.")
    steps = (1, 2, 4, 6)
    stage = min(len(steps) - 1, int(t / 1.7))
    blend = between(t, stage * 1.7 - 0.5, stage * 1.7) if stage else 1.0
    gap = steps[stage] if not stage else steps[stage - 1] + (steps[stage] - steps[stage - 1]) * blend
    frame(ax, 1.0, 3.6, 2.6, 0.06, lw=2.5)
    frame(ax, 4.0, 3.6, 2.6, 0.06 + 0.15 * gap, lw=2.5)
    ax.add_patch(Circle((4.0 + 2.6 * (0.16 + 0.68 * 0.06), 3.6 + 1.3), 0.286, fc="none", ec=MUTED, lw=1.5))
    text(ax, 2.3, 3.2, "first frame", size=14, color=MUTED, ha="center")
    text(ax, 5.3, 3.2, {1: "1/24", 2: "1/12", 4: "1/6", 6: "1/4"}[steps[stage]] + " s later", size=14, color=CLOCK,
         ha="center")
    for y, name, length, colour in ((5.5, "the ball's speed", 2.0, FIXED),
                                     (4.2, "what the two frames show: how far it moved", 0.9 * gap, INK)):
        text(ax, 8.0, y + 0.5, name, size=15, color=MUTED)
        ax.add_patch(Rectangle((8.0, y - 0.18), length, 0.36, fc=colour, ec="none"))
    text(ax, 0.8, 1.6, "Same ball, same speed. Sample the video differently and the description changes.", size=18,
         alpha=between(t, 2.0, 2.8))
    text(ax, 0.8, 0.9, "A released V-JEPA 2.1 behaves this way: its features follow the gap between the frames.",
         size=15, color=MUTED, alpha=between(t, 3.4, 4.2))


def strip(ax, y, w=0.9, pitch=1.0, x0=1.5):
    for i in range(13):
        frame(ax, x0 + i * pitch, y, w, i / 12, edge=FAINT, lw=1.0, face="white", ball=MUTED)
    for i, label in ((0, "0 s"), (6, "1/4 s"), (12, "1/2 s")):
        text(ax, x0 + i * pitch + w / 2, y + w + 0.25, label, size=12, color=MUTED, ha="center")
    return lambda i: x0 + i * pitch


def method(ax, t, d):
    heading(ax, "τ-JEPA: tell the model the time, ask one fixed question")
    at = strip(ax, 5.45)
    pair = (1, 2, 4, 6)[min(3, int(max(0.0, t - 2.5) / 2.4))]
    first = between(t, 0.4, 1.2)
    second = between(t, 2.5, 3.3)
    text(ax, 0.8, 7.6, "1.  Every frame comes with its time in seconds.", size=16, color=CLOCK, alpha=first)
    text(ax, 0.8, 7.1, "2.  Every token gets the same target: the motion over a fixed 0.25 s.", size=16, color=FIXED,
         alpha=second)
    # the student
    for i in (0, pair):
        ax.add_patch(Rectangle((at(i) - 0.05, 5.4), 1.0, 1.0, fc="none", ec=INK, lw=3, alpha=first))
    ax.add_patch(Rectangle((0.8, 1.55), 6.2, 3.35, fc="white", ec=FAINT, lw=1.2, alpha=first))
    text(ax, 1.05, 4.55, "Student (being trained)", size=15, alpha=first)
    frame(ax, 1.3, 2.35, 1.6, 0.0, alpha=first)
    frame(ax, 3.2, 2.35, 1.6, pair / 12, alpha=first)
    text(ax, 2.1, 2.05, "t = 0", size=13, color=CLOCK, ha="center", alpha=first)
    text(ax, 4.0, 2.05, "t = " + {1: "1/24", 2: "1/12", 4: "1/6", 6: "1/4"}[pair] + " s", size=13, color=CLOCK,
         ha="center", alpha=first)
    text(ax, 5.05, 3.35, "sees any", size=13, color=MUTED, alpha=first)
    text(ax, 5.05, 2.95, "gap, and", size=13, color=MUTED, alpha=first)
    text(ax, 5.05, 2.55, "its times", size=13, color=MUTED, alpha=first)
    # the teacher
    for i in (0, 6):
        ax.add_patch(Rectangle((at(i) - 0.12, 5.33), 1.14, 1.14, fc="none", ec=FIXED, lw=3, ls=(0, (4, 2)),
                               alpha=second))
    ax.add_patch(Rectangle((9.0, 1.55), 6.2, 3.35, fc="white", ec=FAINT, lw=1.2, alpha=second))
    text(ax, 9.25, 4.55, "Teacher (the released encoder, frozen)", size=15, alpha=second)
    frame(ax, 9.5, 2.35, 1.6, 0.0, edge=FIXED, alpha=second)
    frame(ax, 11.4, 2.35, 1.6, 0.5, edge=FIXED, alpha=second)
    text(ax, 11.25, 2.05, "always 0.25 s apart", size=13, color=FIXED, ha="center", alpha=second)
    text(ax, 13.25, 3.15, "its feature", size=13, color=MUTED, alpha=second)
    text(ax, 13.25, 2.75, "is the target", size=13, color=MUTED, alpha=second)
    arrow(ax, (7.15, 3.2), (8.85, 3.2), alpha=second)
    text(ax, 8.0, 3.6, "must match", size=13, color=MUTED, ha="center", alpha=second)
    text(ax, 0.8, 0.95, "Whatever gap the student is shown, its target describes the next 0.25 s.", size=18,
         alpha=between(t, 5.0, 5.8))
    text(ax, 0.8, 0.35, "To reach it from a shorter pair it has to use the times: how far, divided by how long.",
         size=15, color=MUTED, alpha=between(t, 7.0, 7.8))


def static(ax, t, d):
    heading(ax, "A token that shows no motion keeps a single-frame target")
    at = strip(ax, 5.75)
    ax.add_patch(Rectangle((at(4) - 0.05, 5.7), 1.0, 1.0, fc="none", ec=INK, lw=3))
    ax.add_patch(Rectangle((0.8, 1.9), 6.2, 3.0, fc="white", ec=FAINT, lw=1.2))
    text(ax, 1.05, 4.55, "Student", size=15)
    frame(ax, 1.3, 2.4, 1.6, 4 / 12)
    frame(ax, 3.2, 2.4, 1.6, 4 / 12)
    text(ax, 3.05, 2.1, "the same frame, twice", size=13, color=MUTED, ha="center")
    ax.add_patch(Rectangle((9.0, 1.9), 6.2, 3.0, fc="white", ec=FAINT, lw=1.2))
    text(ax, 9.25, 4.55, "Teacher", size=15)
    frame(ax, 10.45, 2.4, 1.6, 4 / 12, edge=FIXED)
    text(ax, 11.25, 2.1, "that one frame", size=13, color=FIXED, ha="center")
    arrow(ax, (7.15, 3.2), (8.85, 3.2))
    text(ax, 8.0, 3.6, "must match", size=13, color=MUTED, ha="center")
    text(ax, 0.8, 1.15, "A quarter of the training clips are like this.", size=18, alpha=between(t, 1.0, 1.8))
    text(ax, 0.8, 0.5, "It keeps the per-frame features: object tracking stays within a point of the released model.",
         size=15, color=MUTED, alpha=between(t, 2.2, 3.0))


def status(ax, t, d):
    heading(ax, "Where it stands", "14 December 2026, fine-tuned from the released V-JEPA 2.1 ViT-B")
    lines = (
        ("Rendered motion", "a speed code, also from a single token (slope near 0; released model 0.7 to 0.8)."),
        ("Real video", "in a clip, features move most of the way to a fixed 0.25 s (slope 0.09; released 0.86)."),
        ("", "A token by itself gets about halfway (0.47); the rest comes from neighbouring frames."),
        ("Tracking", "kept: 68.5 against 68.9 J&F on DAVIS-2017."),
        ("Open", "the lines we set on real video are missed; training from scratch is untried."),
    )
    for k, (name, what) in enumerate(lines):
        shown = between(t, 0.5 + 0.8 * k, 1.1 + 0.8 * k)
        text(ax, 0.8, 6.3 - 1.0 * k, name, size=17, color=FIXED if name != "Open" else MUTED, alpha=shown)
        text(ax, 3.9, 6.3 - 1.0 * k, what, size=15, alpha=shown)
    text(ax, 0.8, 0.8, "Tests, numbers and limits: V3_STRING/PROGRESS.md and V3_STRING/EVAL_PROTOCOL.md", size=13,
         color=MUTED, alpha=between(t, 4.6, 5.2))


SCENES = ((intro, 3.0), (problem, 15.0), (displacement, 8.0), (method, 13.5), (static, 6.5), (status, 9.0))
TOTAL = sum(d for _, d in SCENES)


def draw(ax, seconds):
    ax.cla()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    start = 0.0
    for scene, duration in SCENES:
        if seconds < start + duration or scene is SCENES[-1][0]:
            local = seconds - start
            scene(ax, local, duration)
            veil = 1 - min(between(local, 0.0, 0.35), 1 - between(local, duration - 0.35, duration))
            if scene is SCENES[-1][0]:
                veil = 1 - between(local, 0.0, 0.35)
            if veil > 0.01:
                ax.add_patch(Rectangle((0, 0), W, H, fc="white", ec="none", alpha=veil, zorder=50))
            return
        start += duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--still", type=float, help="write the frame at this time (s) as a PNG and stop")
    parser.add_argument("--out", default="tau_jepa_explainer.mp4")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    if args.still is not None:
        draw(ax, args.still)
        fig.savefig(f"still_{args.still}.png")
        return
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, args.out, dpi=100):
        for i in range(int(TOTAL * FPS)):
            draw(ax, i / FPS)
            writer.grab_frame()
    draw(ax, 3.0 + 15.0 + 8.0 + 9.0)
    fig.savefig("tau_jepa_explainer_poster.png")


if __name__ == "__main__":
    main()
