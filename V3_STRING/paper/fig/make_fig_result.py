"""Figure 1 of the paper: speed-test slope against tracking, and the error of
a speed readout moved across frame intervals.  Numbers: PROGRESS.md 3.1, 5.2
(one training run per point).  Run: python make_fig_result.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
GROUPS = {  # label, colour, marker
    "none": ("no time supplied", "#8a8a8a", "o"),
    "time": ("time supplied", "#257de0", "s"),
    "canon": ("+ canonical targets", "#f47230", "D"),
    "ours": ("+ single-frame target (ours)", "#00b894", "*"),
}
# name, group, pan slope (low, high), J&F with one frame per token, label offset
RUNS = [
    ("released", "none", 0.72, 0.79, 68.9, (0.03, 0.55)),
    ("", "none", 0.72, 0.79, 68.9, None),  # + anchor (same point)
    ("", "none", 0.73, 0.79, 68.4, None),  # + varied intervals
    ("", "none", 0.73, 0.75, 68.2, None),  # interval embedding only
    ("canonical targets,\nno time", "none", 0.70, 0.83, 67.2, (0.0, -0.75)),
    ("", "none", 0.73, 0.83, 68.7, None),  # canonical targets, released intervals
    ("time", "time", 0.30, 0.34, 67.8, (0.05, -0.2)),
    ("", "time", 0.34, 0.36, 67.4, None),  # rotary time only
    ("", "time", 0.31, 0.35, 66.2, None),  # whole time steps hidden
    ("canonical targets,\nevery token", "canon", -0.03, 0.06, 62.5, (0.0, 0.85)),
    ("ours", "ours", -0.14, -0.01, 68.4, (-0.02, -1.0)),
]
TRANSFER = [("released", "none", 1.89), ("time", "time", 0.95),
            ("canonical,\nevery token", "canon", 0.51), ("ours", "ours", 0.43)]

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [1.55, 1]})

for x, text in ((0, "speed code"), (1, "displacement code")):
    a.axvline(x, color=GRID, lw=1.0, zorder=0)
    a.text(x + 0.015, 65.9, text, ha="left", va="center", color=MUTED, fontsize=7, rotation=90)
seen = set()
for name, group, lo, hi, jf, offset in RUNS:
    label, colour, marker = GROUPS[group]
    mid = (lo + hi) / 2
    a.plot([lo, hi], [jf, jf], color=colour, lw=2, solid_capstyle="round", zorder=2)
    a.scatter([mid], [jf], s=95 if marker == "*" else 30, marker=marker, color=colour,
              edgecolor="white", linewidth=0.8, zorder=3, label=None if group in seen else label)
    seen.add(group)
    if offset:
        a.annotate(name, (mid, jf), (mid + offset[0], jf + offset[1]), color=INK, fontsize=7,
                   ha="left" if offset[0] > 0 else "center", va="center")
a.set_xlim(-0.25, 1.1)
a.set_ylim(61.3, 70.2)
a.set_xlabel("slope of the speed test (pan)")
a.set_ylabel("tracking, J&F")
a.grid(axis="y", color=GRID, lw=0.6)
a.set_axisbelow(True)
a.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
a.set_title("(a) code of motion against tracking", loc="left", fontsize=8, color=INK)

xs = range(len(TRANSFER))
bars = b.bar(xs, [v for _, _, v in TRANSFER], width=0.58,
             color=[GROUPS[g][1] for _, g, _ in TRANSFER])
for x, (_, _, v) in zip(xs, TRANSFER):
    b.text(x, v + 0.04, f"{v:.2f}", ha="center", va="bottom", color=INK, fontsize=7)
b.axhline(1.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
b.text(3.4, 1.53, "answering the mean", ha="right", va="bottom", color=MUTED, fontsize=7)
b.set_xticks(list(xs))
b.set_xticklabels([n for n, _, _ in TRANSFER], color=INK, fontsize=7)
b.set_ylim(0, 2.15)
b.set_ylabel("error, octaves")
b.grid(axis="y", color=GRID, lw=0.6)
b.set_axisbelow(True)
b.set_title("(b) fitted at 1/4 s, used at 1/24 s", loc="left", fontsize=8, color=INK)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)
fig.tight_layout(w_pad=1.6)
fig.savefig("result.pdf")
fig.savefig("result.png", dpi=220)
