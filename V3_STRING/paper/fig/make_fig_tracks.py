"""Figure of the point-track test on one frame of each dataset:

  tracks.pdf   per dataset, left to right: the frame with its annotated
               points and where each is 6 frames later (the label); what
               the encoder is shown, two frames 1 apart and two frames 6
               apart, as double exposures; and, for the released model and
               for ours, on every one of the 256 patches, how the readout's
               answer to "how far does this patch move in 6 frames" changes
               between the two (answer from 1 apart over answer from 6
               apart).  The readout is the test's own: fitted at a pair 6
               frames apart, on other videos.

The frame is drawn by `run pointtrack-figure --seed 0` (EVAL_PROTOCOL.md,
section 11, 2026-12-16), not picked.  Data: the four .npz files that command
wrote, in data/ (read without pickle).

Run: python -I make_fig_tracks.py"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

INK, MUTED, FAINT = "#1f1f1f", "#6b6b6b", "#b5b5b5"
TARGET = "#f47230"  # the fixed 0.25 s the label and the target describe
CLOCK = "#257de0"
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
# two hues and a neutral middle: the answer shrinks (blue), stays (pale grey), grows (orange)
CHANGE = LinearSegmentedColormap.from_list("change", ["#0b3f86", CLOCK, "#a9cdf3", "#efefef", "#fbc7a4", TARGET, "#8f3306"])
SPAN = np.log2(6.0)  # a pair 1 frame apart shows a sixth of the move of a pair 6 apart

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = (
    ("TAP-Vid-DAVIS", "davis", "figure_seed0_davis", (8, 128)),
    ("RoboTAP", "robotap", "figure_seed0_every12_robotap", (2, 32)),
)
MODELS = (
    ("Released V-JEPA 2.1", "g0_pointtrack_vjepa2_1_vitb_dist_vitG_384_"),
    ("$\\tau$-JEPA (ours)", "g0_pointtrack_w14-warm-canonical-instant-e90_e89_"),
)
FITTED = 6  # the readout shown is the one fitted at a pair 6 frames (0.25 s) apart
SHOWN = ((1, "shown 1 frame apart"), (6, "shown 6 frames apart"))


def read(prefix, stem):
    with np.load(os.path.join(HERE, "data", prefix + stem + ".npz"), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def numbers():
    """What the figure shows, as text: for the caption and the protocol."""
    lines = []
    for title, _, stem, _ in SETS:
        for name, prefix in MODELS:
            d = read(prefix, stem)
            pairs = list(d["pairs"])
            label = np.hypot(d["label_dx"], d["label_dy"])
            at = 2.0 ** d["answers"][pairs.index(FITTED)][:, d["label_token"]]
            lines.append(
                f"{title}, {d['video']} frame {int(d['frame'])}, {name}: {len(label)} points, label median "
                f"{np.median(label):.1f} px; readout fitted at {FITTED}, median answer at the points, shown "
                + ", ".join(f"{pair}: {np.median(at[pairs.index(pair)]):.1f}" for pair in pairs)
                + "; over all 256 patches "
                + ", ".join(f"{pair}: {np.median(2.0 ** d['answers'][pairs.index(FITTED), pairs.index(pair)]):.1f}" for pair in pairs)
            )
    return lines


def times(ratio):
    """A ratio as words: 0.33 -> '3.0x smaller', 1.2 -> '1.2x larger'."""
    if ratio < 0.95:
        return f"{1 / ratio:.1f}\u00d7 smaller"
    if ratio > 1.05:
        return f"{ratio:.1f}\u00d7 larger"
    return "the same"


def main():
    width, height = 6.9, 3.72
    fig = plt.figure(figsize=(width, height))
    side, gap, left, top = 1.1, 0.05, 0.2, 0.62
    norm = Normalize(-SPAN, SPAN)
    lines = []
    for row, (title, _, stem, _) in enumerate(SETS):
        data = [read(prefix, stem) for _, prefix in MODELS]
        first = data[0]
        for other in data[1:]:  # every model was shown the same frame
            assert str(other["video"]) == str(first["video"]) and int(other["frame"]) == int(first["frame"])
            assert np.array_equal(other["pictures"], first["pictures"])
        s = int(first["frame"])
        pictures = first["pictures"].astype(np.float32)
        shown_frames = list(first["shown_frames"])
        size = pictures.shape[1]
        grey = pictures[0].mean(axis=2)
        pairs = list(first["pairs"])
        points, hidden = first["points"], first["occluded"]
        label = np.hypot(first["label_dx"], first["label_dy"])
        tracked = first["label_point"]
        start = points[tracked, s]
        bottom = height - top - (row + 1) * side - row * 0.5

        def panel(column, extra=0.0):
            ax = fig.add_axes([(left + column * (side + gap) + extra) / width, bottom / height, side / width, side / height])
            ax.set_xlim(0, size)
            ax.set_ylim(size, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(FAINT)
                spine.set_linewidth(0.5)
            return ax

        def under(ax, words, colour=MUTED, weight="normal"):
            ax.text(0.5, -0.04, words, transform=ax.transAxes, ha="center", va="top", color=colour, linespacing=1.3, fontweight=weight)

        def over(ax, words, level=0, weight="normal", colour=INK, x=0.5):
            ax.text(x, 1.045 + 0.15 * level, words, transform=ax.transAxes, ha="center", va="bottom", color=colour, fontweight=weight)

        # 1. the frame, its annotated points, and the label: where each point is 6 frames later
        ax = panel(0)
        ax.imshow(pictures[0].astype(np.uint8), extent=(0, size, size, 0), interpolation="bilinear")
        inside = ~hidden[:, s] & (points[:, s] >= 0).all(axis=1) & (points[:, s] < size).all(axis=1)
        ax.scatter(points[inside, s, 0], points[inside, s, 1], s=5, facecolor="white", edgecolor=INK, linewidth=0.4, zorder=3)
        for (x, y), dx, dy in zip(start, first["label_dx"], first["label_dy"]):
            ax.annotate(
                "", xy=(x + dx, y + dy), xytext=(x, y), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.14", color=TARGET, linewidth=0.8, shrinkA=0, shrinkB=0),
            )  # fmt: skip
        ax.text(-0.04, 0.5, title, transform=ax.transAxes, rotation=90, ha="right", va="center", color=INK, fontweight="bold")
        under(ax, f"true move in 6 frames:\n{np.median(label):.0f} px (median, {len(label)} points)")
        if row == 0:
            over(ax, "arrows: the next 6 frames")
            over(ax, "Annotated points", 1, "bold")

        # 2. what the encoder is shown: the same first frame with a second frame 1 later, and 6 later
        for k, pair in enumerate((1, 6)):
            ax = panel(1 + k, extra=0.1)
            both = 0.5 * (pictures[0] + pictures[shown_frames.index(s + pair)])
            ax.imshow(both.astype(np.uint8), extent=(0, size, size, 0), interpolation="bilinear")
            moved = np.median(np.linalg.norm(points[tracked, s + pair] - start, axis=1))
            under(ax, f"points move {moved:.0f} px\nbetween the two frames")
            if row == 0:
                over(ax, f"{pair} frame{'s' if pair > 1 else ''} apart")
                if k == 0:
                    over(ax, "Encoder input: two frames, overlaid", 1, "bold", x=1.0 + gap / side / 2)

        # 3. how the answer changes between the two, on every patch
        last = None
        for m, (name, _) in enumerate(MODELS):
            answers = data[m]["answers"][pairs.index(FITTED)]  # [pair shown, patches], log2 px in 6 frames
            change = answers[pairs.index(1)] - answers[pairs.index(6)]  # octaves: 0 is the same answer
            grid = int(round(np.sqrt(len(change))))
            ax = panel(3 + m, extra=0.2)
            ax.imshow(grey, extent=(0, size, size, 0), cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
            last = ax.imshow(
                change.reshape(grid, grid), extent=(0, size, size, 0), cmap=CHANGE, norm=norm, alpha=0.85, interpolation="nearest"
            )  # fmt: skip
            ax.scatter(start[:, 0], start[:, 1], s=9, facecolor="none", edgecolor=INK, linewidth=0.6, zorder=3)
            at = 2.0 ** np.median(change[data[m]["label_token"]])
            whole = 2.0 ** np.median(change)
            under(ax, "answer at the points:")
            ax.text(0.5, -0.235, f"whole frame: {times(whole)}", transform=ax.transAxes, ha="center", va="top", color=MUTED, fontsize=5.6)
            under(ax, f"\n{times(at)}", INK, "bold")
            lines.append(
                f"{title}, {first['video']} frame {s}, {name}: answer from 1 frame apart over answer from 6 apart, "
                f"median at the {len(label)} points {at:.2f}, over all patches {2.0 ** np.median(change):.2f}"
            )
            if row == 0:
                over(ax, name)
                if m == 0:
                    over(ax, "Answer from 1 apart vs. from 6 apart", 1, "bold", x=1.0 + gap / side / 2)
        cax = fig.add_axes([(left + 5 * (side + gap) + 0.23) / width, bottom / height, 0.07 / width, side / height])
        bar = fig.colorbar(last, cax=cax)
        bar.solids.set_alpha(1.0)
        bar.set_ticks([-SPAN, -np.log2(3.0), 0.0, np.log2(3.0), SPAN])
        bar.set_ticklabels(["6\u00d7 smaller", "3\u00d7 smaller", "same", "3\u00d7 larger", "6\u00d7 larger"])
        bar.ax.tick_params(length=2, width=0.4, colors=MUTED, pad=1.5, labelsize=5.6)
        bar.outline.set_linewidth(0.4)
        bar.outline.set_edgecolor(FAINT)
    fig.text(
        left / width, 1 - 0.1 / height,
        "Every patch is asked twice how far it moves in 6 frames: once from two frames 1 apart, once from two frames 6 apart.",
        ha="left", va="top", color=INK,
    )  # fmt: skip
    fig.savefig(os.path.join(HERE, "tracks.pdf"))
    fig.savefig(os.path.join(HERE, "tracks.png"), dpi=300)
    for line in numbers() + lines:
        print(line)


if __name__ == "__main__":
    main()
