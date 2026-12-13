"""Figure of the paper: the two real-video slopes of the method over training,
for all moving tokens of a clip, for the last token of a clip, and for tokens
fed alone.  Numbers: EVAL_PROTOCOL.md 11a (one run and its continuations;
intervals are 95% over videos).  Run: python make_fig_training.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
CLIP, LAST, ALONE = "#00b894", "#7a4fd0", "#d63f76"
UPDATES = [3, 6, 9, 12, 15, 18, 21, 24, 27]  # thousands
ALONE_AT = [9, 18, 27]
# value, low, high per count of updates
INTERVAL = {
    "clip": [(0.80, 0.76, 0.82), (0.39, 0.37, 0.42), (0.24, 0.22, 0.27), (0.19, 0.17, 0.21), (0.16, 0.14, 0.18),
             (0.14, 0.12, 0.15), (0.12, 0.10, 0.14), (0.10, 0.09, 0.12), (0.09, 0.08, 0.11)],
    "last": [0.84, 0.59, 0.51, 0.49, 0.49, 0.48, 0.47, 0.46, 0.46],
    "alone": [0.58, 0.50, 0.47],
}
CLOCK = {
    "clip": [(0.12, 0.11, 0.13), (0.42, 0.40, 0.44), (0.52, 0.49, 0.54), (0.57, 0.54, 0.59), (0.60, 0.58, 0.63),
             (0.64, 0.61, 0.66), (0.66, 0.63, 0.69), (0.68, 0.65, 0.70), (0.69, 0.66, 0.72)],
    "last": [0.07, 0.25, 0.27, 0.26, 0.26, 0.26, 0.26, 0.27, 0.27],
    "alone": [0.23, 0.24, 0.25],
}
RELEASED = 0.86  # interval slope of the released model in a clip

plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.15), sharey=True)


def panel(ax, data, title, line, line_text, line_above):
    values = [v for v, _, _ in data["clip"]]
    ax.fill_between(UPDATES, [lo for _, lo, _ in data["clip"]], [hi for _, _, hi in data["clip"]],
                    color=CLIP, alpha=0.18, lw=0)
    ax.plot(UPDATES, values, color=CLIP, lw=1.6, marker="o", ms=3.2, mec="white", mew=0.5,
            label="all tokens of a clip")
    ax.plot(UPDATES, data["last"], color=LAST, lw=1.6, marker="s", ms=3.0, mec="white", mew=0.5,
            label="last token")
    ax.plot(ALONE_AT, data["alone"], color=ALONE, lw=0, marker="D", ms=4.2, mec="white", mew=0.6,
            label="fed alone", zorder=4)
    ax.axhline(line, color=MUTED, lw=0.8, ls=(0, (1.5, 2)))
    ax.text(27.6, line + (0.02 if line_above else -0.025), line_text, ha="right",
            va="bottom" if line_above else "top", color=MUTED, fontsize=6.3)
    ax.text(28.0, values[-1], f"{values[-1]:.2f}", ha="left", va="center", color=INK, fontsize=6.3)
    ax.set_xlim(1.5, 31.5)
    ax.set_ylim(-0.02, 1.0)
    ax.set_xticks([3, 9, 18, 27])
    ax.set_xlabel("updates, thousands")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=7.2, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)


panel(a, INTERVAL, "(a) interval slope ↓", 0.20, "our line", True)
a.axhline(RELEASED, color=MUTED, lw=0.8, ls=(0, (4, 3)))
a.text(27.6, RELEASED + 0.02, "released model", ha="right", va="bottom", color=MUTED, fontsize=6.3)
a.text(28.0, 0.50, "0.47\n0.46", ha="left", va="center", color=INK, fontsize=6.3, linespacing=1.05)
a.set_ylabel("slope")
panel(b, CLOCK, "(b) clock slope ↑", 0.80, "our line", True)
b.text(28.0, 0.275, "0.27\n0.25", ha="left", va="center", color=INK, fontsize=6.3, linespacing=1.05)
handles, labels = a.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5,
           handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.52, -0.01))
fig.tight_layout(w_pad=0.8, rect=(0, 0.07, 1, 1))
fig.savefig("training.pdf")
fig.savefig("training.png", dpi=260)
