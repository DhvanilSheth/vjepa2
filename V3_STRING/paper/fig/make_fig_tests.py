"""Figures of the paper that show what is tested (no results) and one that
shows the readings behind the slopes:

  tests.pdf     (a) the rendered speed test, (b) the reading on real video,
                (c) what else a token can see in each layout
  clocks.pdf    the true clock, a false clock and a video played backward
  readings.pdf  share of moving tokens per reading, for each pair shown
                (numbers: EVAL_PROTOCOL.md 11a, 24 test videos, true clock)

Run: python make_fig_tests.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

INK, MUTED, FAINT, PALE = "#1f1f1f", "#6b6b6b", "#b5b5b5", "#f1f1f1"
TARGET = "#f47230"  # the fixed 0.25 s the target describes
CLOCK = "#257de0"  # a time that is told to the model
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def canvas(width, height):
    """A figure whose one axis is measured in inches."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def frame(ax, x, y, s, pos, kind="other", ghost=None):
    """A frame as a square with the moving thing as a dot at `pos` (0 to 1).
    `ghost` draws where the thing was, and an arrow from there."""
    edge = {"own": INK, "other": FAINT}[kind]
    ax.add_patch(Rectangle((x, y), s, s, fc=PALE if kind == "own" else "white", ec=edge,
                           lw=1.1 if kind == "own" else 0.6))
    cx = lambda p: x + s * (0.16 + 0.68 * p)
    if ghost is not None:
        ax.add_patch(Circle((cx(ghost), y + s * 0.5), s * 0.11, fc="white", ec=MUTED, lw=0.6))
        ax.add_patch(FancyArrowPatch((cx(ghost) + s * 0.12, y + s * 0.5), (cx(pos) - s * 0.12, y + s * 0.5),
                                     arrowstyle="-|>", mutation_scale=4, lw=0.6, color=MUTED))
    ax.add_patch(Circle((cx(pos), y + s * 0.5), s * 0.11, fc=INK if kind == "own" else MUTED, ec="none"))


def title(ax, x, y, text):
    ax.text(x, y, text, fontsize=7.4, color=INK, ha="left", va="bottom")


def key(ax, x, y, colour, text, outline=False, dashed=False):
    ax.add_patch(Rectangle((x, y - 0.035), 0.07, 0.07, fc="white" if outline else colour, ec=colour,
                           lw=0.9, ls=(0, (2, 1.2)) if dashed else "-"))
    ax.text(x + 0.11, y, text, fontsize=6.3, color=INK, ha="left", va="center")


# ---------------------------------------------------------------- tests.pdf
fig, ax = canvas(6.9, 3.25)

# (a) the rendered speed test
x0 = 0.08
title(ax, x0, 3.0, "(a) Rendered motion: the speed test")
for y, gap, shift, moved, what in ((2.2, "1/24 s", 0.13, "moves d", "a speed readout is fitted here"),
                                   (1.25, "1/4 s", 0.78, "moves 6d", "and used here, at the same speed")):
    ax.text(x0, y + 0.56, what, fontsize=6.5, color=INK, ha="left", va="bottom")
    frame(ax, x0, y, 0.46, 0.08, "own")
    frame(ax, x0 + 0.56, y, 0.46, 0.08 + shift, "own", ghost=0.08)
    ax.text(x0 + 1.12, y + 0.30, f"frames {gap} apart", fontsize=6.5, color=INK, ha="left", va="center")
    ax.text(x0 + 1.12, y + 0.14, f"the image {moved}", fontsize=6.5, color=MUTED, ha="left", va="center")
ax.text(x0, 0.86, "If the feature holds", fontsize=6.5, color=MUTED, ha="left", va="center")
key(ax, x0, 0.66, TARGET, "speed: the readout is still right (slope 0)")
key(ax, x0, 0.46, INK, "displacement: it answers 6 times too fast,")
ax.text(x0 + 0.11, 0.31, "off by the ratio of the gaps (slope 1)", fontsize=6.3, color=INK, ha="left", va="center")

# (b) the reading on real video
x0, s, pitch = 2.42, 0.165, 0.185
title(ax, x0, 3.0, "(b) Real video: the reading")
centre = lambda i: x0 + i * pitch + s / 2
ystrip = 2.42
for i in range(13):
    frame(ax, x0 + i * pitch, ystrip, s, i / 12, "own" if i < 2 else "other")
for i, text in ((0, "0"), (1, "1/24"), (6, "1/4 s"), (12, "1/2 s")):
    ax.text(centre(i), ystrip + s + 0.03, text, fontsize=5.8, color=TARGET if i == 6 else MUTED, ha="center",
            va="bottom")
ax.plot([centre(0) - s / 2, centre(1) + s / 2], [ystrip + s + 0.17] * 2, color=INK, lw=0.8)
ax.text(centre(0) - s / 2, ystrip + s + 0.2, "the student sees this pair and its times", fontsize=6.3, color=INK,
        ha="left", va="bottom")
for gap in (12, 8, 6, 4, 3, 2, 1):
    colour, width = (TARGET, 1.3) if gap == 6 else (INK, 1.1) if gap == 1 else (FAINT, 0.7)
    ax.add_patch(Arc(((centre(0) + centre(gap)) / 2, ystrip - 0.02), centre(gap) - centre(0), 0.10 + 0.105 * gap,
                     theta1=180, theta2=360, ec=colour, lw=width))
ax.text(x0, 1.52, "Seven references from the frozen teacher:", fontsize=6.3, color=MUTED, ha="left",
        va="center")
ax.text(x0, 1.38, "frame 0 with the frame 1, 2, 3, 4, 6, 8 or 12 later.", fontsize=6.3, color=MUTED,
        ha="left", va="center")
ax.text(x0, 1.06, "Reading: the reference nearest to the student's feature.", fontsize=6.5, color=INK,
        ha="left", va="center")
key(ax, x0, 0.80, INK, "reads the pair shown: how far (slope 1)")
key(ax, x0, 0.60, TARGET, "reads 1/4 s whatever is shown: how fast (slope 0)")

# (c) what else the token can see
x0, s, pitch = 5.12, 0.066, 0.083
title(ax, x0, 3.0, "(c) What else a token can see")
rows = (  # name, frames present, the token's two frames, the frame 1/4 s after its first
    ("in a clip", (0, 1, 6, 7, 12, 13, 18, 19), (6, 7), 12),
    ("last token of a clip", (0, 1, 6, 7, 12, 13), (12, 13), 18),
    ("fed alone", (6, 7), (6, 7), 12),
    ("tokens 1/3 s apart", (0, 1, 8, 9, 16, 17), (8, 9), 14),
)
for r, (name, present, own, wanted) in enumerate(rows):
    y = 2.52 - 0.52 * r
    ax.text(x0, y + 0.14, name, fontsize=6.5, color=INK, ha="left", va="bottom")
    ax.plot([x0, x0 + 20 * pitch - (pitch - s)], [y + s / 2] * 2, color="#e4e4e4", lw=0.6, zorder=0)
    for i in present:
        ax.add_patch(Rectangle((x0 + i * pitch, y), s, s, fc=INK if i in own else FAINT, ec="none"))
    there = wanted in present
    ax.add_patch(Rectangle((x0 + wanted * pitch - 0.022, y - 0.022), s + 0.044, s + 0.044, fc="none", ec=TARGET,
                           lw=1.0, ls="-" if there else (0, (2, 1.2))))
    ax.text(x0, y - 0.07, "the frame 1/4 s later is in the clip" if there else
            ("it is not; the nearest is 2 frames after" if name.startswith("tokens") else "it is not in the clip"),
            fontsize=5.9, color=MUTED, ha="left", va="top")
key(ax, x0, 0.50, INK, "the token's two frames")
key(ax, x0, 0.34, FAINT, "frames of other tokens")
key(ax, x0, 0.18, TARGET, "the frame 1/4 s after its first", outline=True)
for x in (2.27, 4.97):
    ax.plot([x, x], [0.1, 3.15], color="#e4e4e4", lw=0.6)
fig.savefig("tests.pdf")
fig.savefig("tests.png", dpi=240)

# --------------------------------------------------------------- clocks.pdf
fig, ax = canvas(3.4, 2.85)
rows = (  # name, positions of the thing in the two frames, the two times told, colour of the times, what is right
    ("True clock", (0.15, 0.6), ("0", "1/12 s"), MUTED,
     ("The feature should describe", "the 1/4 s after the first frame.")),
    ("False clock, twice the time", (0.15, 0.6), ("0", "1/6 s"), CLOCK,
     ("Uses the clock: reads 1/8 s (slope 1).", "Ignores it: still 1/4 s (slope 0).")),
    ("Played backward, true times", (0.6, 0.15), ("1/12 s", "0"), MUTED,
     ("Should describe the scene as filmed,", "not the scene run in reverse.")),
)
for r, (name, positions, times, colour, right) in enumerate(rows):
    y = 2.02 - 0.84 * r
    ax.text(0.06, y + 0.56, name, fontsize=7.2, color=INK, ha="left", va="bottom")
    for k in range(2):
        frame(ax, 0.06 + 0.5 * k, y + 0.08, 0.42, positions[k], "own", ghost=positions[0] if k else None)
        ax.text(0.06 + 0.5 * k + 0.21, y + 0.045, times[k], fontsize=6.2, color=colour, ha="center", va="top")
    for k, line in enumerate(right):
        ax.text(1.16, y + 0.38 - 0.15 * k, line, fontsize=6.5, color=INK, ha="left", va="center")
ax.text(0.06, 0.13, "Under each frame: the time told to the model. Blue: a false clock.",
        fontsize=5.8, color=MUTED, ha="left", va="bottom")
ax.text(0.06, 0.03, "The frames of the first two rows are the same.", fontsize=5.8, color=MUTED, ha="left", va="bottom")
fig.savefig("clocks.pdf")
fig.savefig("clocks.png", dpi=260)

# ------------------------------------------------------------- readings.pdf
READS = ["1/24", "1/12", "1/8", "1/6", "1/4", "1/3", "1/2"]
SHOWN = ["1/24", "1/12", "1/6", "1/4"]
SHOWN_COLUMN = [0, 1, 3, 4]
PANELS = (
    ("Released model, in a clip", "slope 0.86",
     [[79, 12, 4, 3, 1, 1, 0], [6, 79, 10, 4, 1, 1, 0], [1, 3, 10, 80, 4, 1, 0], [1, 1, 2, 6, 83, 6, 1]]),
    ("Ours, in a clip", "slope 0.09",
     [[5, 9, 11, 16, 34, 21, 5], [3, 10, 13, 17, 28, 24, 5], [1, 3, 10, 47, 27, 10, 3], [0, 0, 1, 2, 94, 3, 0]]),
    ("Ours, token fed alone", "slope 0.47",
     [[23, 26, 20, 15, 8, 5, 2], [6, 31, 26, 19, 10, 6, 3], [1, 3, 10, 61, 16, 6, 2], [0, 0, 0, 0, 99, 0, 0]]),
)
blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#bcd7f5", "#257de0", "#174f93"])
fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.85), sharey=True)
for ax, (name, slope, shares) in zip(axes, PANELS):
    shares = np.array(shares)
    ax.imshow(shares, cmap=blues, vmin=0, vmax=100, aspect="auto")
    for i in range(4):
        for j in range(7):
            ax.text(j, i, str(shares[i, j]), ha="center", va="center", fontsize=6.3,
                    color="white" if shares[i, j] >= 55 else INK)
        ax.add_patch(Rectangle((SHOWN_COLUMN[i] - 0.46, i - 0.44), 0.92, 0.88, fc="none", ec=INK, lw=1.0))
    ax.add_patch(Rectangle((4 - 0.5, -0.5), 1.0, 4.0, fc="none", ec=TARGET, lw=1.2, ls=(0, (3, 1.6)), clip_on=False))
    ax.set_xticks(range(7), READS)
    ax.set_yticks(range(4), [f"{t} s" for t in SHOWN])
    ax.tick_params(length=0, labelsize=6.3, colors=MUTED)
    ax.get_xticklabels()[4].set_color(TARGET)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{name}  ({slope})", fontsize=7.2, color=INK, loc="left", pad=4)
    ax.set_xlabel("reading, s", fontsize=6.5, color=MUTED, labelpad=2)
axes[0].set_ylabel("pair shown", fontsize=6.5, color=MUTED)
fig.tight_layout(w_pad=1.2)
fig.savefig("readings.pdf")
fig.savefig("readings.png", dpi=240)
