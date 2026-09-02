"""Generate exact, original teaching diagrams; no benchmark data is used."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUT = Path(__file__).resolve().parent
NAVY = "#193349"
TEAL = "#147D82"
ORANGE = "#D97A32"
GRAY = "#627585"
LIGHT = "#EAF1F5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "text.color": NAVY, "svg.fonttype": "path"})


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.subplots_adjust(left=.035, right=.965, top=.96, bottom=.04)
    return fig, ax


def box(ax, x, y, w, h, title, subtitle="", color=TEAL, face="#F0F8F7"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.01,rounding_size=0.014",
                 linewidth=1.4, edgecolor=color, facecolor=face))
    if subtitle:
        ax.text(x+w/2, y+h*.66, title, ha="center", va="center", weight="bold", fontsize=12)
        ax.text(x+w/2, y+h*.29, subtitle, ha="center", va="center", fontsize=10.5, color=GRAY)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center", fontsize=12)


def arrow(ax, start, end, color=GRAY, curved=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                color=color, linewidth=1.5,
                                connectionstyle=f"arc3,rad={curved}"))


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, facecolor="white")
    plt.close(fig)


def dataflow():
    fig, ax = canvas(12.5, 8.2)
    ax.text(.02, .96, "Same attention. Different data movement.", fontsize=21, weight="bold")
    ax.text(.02, .915, "Unfused baseline versus a teaching Q-block-outer forward pass", color=GRAY)
    ax.text(.245, .845, "STANDARD", ha="center", color=ORANGE, weight="bold", fontsize=14)
    ax.text(.735, .845, "TILED + FUSED", ha="center", color=TEAL, weight="bold", fontsize=14)
    left = [("Compute scores", r"$S = QK^T / \sqrt{d}$"),
            ("Write / read S in HBM", r"Full $N \times N$ score matrix"),
            ("Softmax; write / read P in HBM", r"Full $N \times N$ probability matrix"),
            ("Compute and write O", r"$O = PV$")]
    right = [("Keep Q tile; load next K/V tile", "Input tiles move from HBM to on-chip storage"),
             ("Compute score tile and exp weights", "Intermediate tiles stay on chip"),
             ("Update running m, l, accumulator", "Rescale old state; add the new contribution"),
             ("Normalize and write O tile + LSE", "Only after all K/V tiles for this Q tile")]
    ys = [.67, .485, .30, .115]
    for x, items, color, face in [(.035, left, ORANGE, "#FFF5ED"),
                                 (.525, right, TEAL, "#F0F8F7")]:
        for i, ((title, subtitle), y) in enumerate(zip(items, ys)):
            box(ax, x, y, .42, .12, title, subtitle, color, face)
            if i < 3:
                arrow(ax, (x+.21, y-.013), (x+.21, ys[i+1]+.135))
    # The loop repeats K/V loading and state updates while retaining one Q tile.
    ax.plot([.955, .979, .979, .955], [.36, .36, .73, .73], color=TEAL, linewidth=1.5)
    arrow(ax, (.979, .73), (.955, .73), color=TEAL)
    ax.text(.985, .55, "next K/V tile", rotation=90, fontsize=9, color=TEAL,
            ha="center", va="center")
    ax.text(.5, .033, "On chip = registers / shared memory; computations run on GPU execution units.",
            ha="center", fontsize=10.5, color=GRAY)
    save(fig, "dataflow")


def tiling():
    fig, ax = canvas(10.4, 7.7)
    ax.text(.025, .96, "A logical score matrix, visited one tile at a time", fontsize=18, weight="bold")
    ax.text(.025, .912, r"Example: $N=8$, $B_r=B_c=2$; one Q tile stays resident", color=GRAY)
    x0, y0, cell = .19, .13, .078
    for row in range(8):
        for col in range(8):
            active = 2 <= row < 4
            face = "#D8EFEB" if active and col < 4 else "#F9DEC5" if active and col < 6 else LIGHT
            ax.add_patch(Rectangle((x0+col*cell, y0+(7-row)*cell), cell, cell,
                                   facecolor=face, edgecolor="white", linewidth=1.2))
    for i in range(0, 9, 2):
        ax.plot([x0, x0+8*cell], [y0+i*cell]*2, color=GRAY, linewidth=1)
        ax.plot([x0+i*cell]*2, [y0, y0+8*cell], color=GRAY, linewidth=1)
    ax.add_patch(Rectangle((x0, y0+4*cell), 8*cell, 2*cell,
                           fill=False, edgecolor=TEAL, linewidth=2.4))
    ax.add_patch(Rectangle((x0+4*cell, y0+4*cell), 2*cell, 2*cell,
                           fill=False, edgecolor=ORANGE, linewidth=2.5))
    for i in range(4):
        ax.text(x0+(2*i+1)*cell, .80, f"K/V block {i+1}", ha="center", fontsize=10.5)
        ax.text(.17, y0+(7-2*i)*cell, f"Q block {i+1}", ha="right", va="center", fontsize=10.5)
    ax.text(.853, y0+5*cell, "active\nQ tile", ha="left", va="center", color=TEAL, weight="bold")
    # Keep the scan direction outside the grid, so it cannot imply another Q row.
    arrow(ax, (.205, .865), (.805, .865), color=TEAL)
    ax.text(.51, .838, "scan K/V blocks from left to right", fontsize=10, ha="center", color=TEAL)
    for x, face, label in [(.21, "#D8EFEB", "processed"), (.435, "#F9DEC5", "current tile"),
                            (.68, LIGHT, "other scores")]:
        ax.add_patch(Rectangle((x, .056), .022, .025, facecolor=face, edgecolor=GRAY, linewidth=.6))
        ax.text(x+.034, .068, label, va="center", fontsize=10.5)
    ax.text(.5, .007, "This grid explains the schedule; the full score matrix is never allocated by the tiled algorithm.",
            ha="center", fontsize=9.5, color=GRAY)
    save(fig, "tiling")


def rescale():
    fig, ax = canvas(12.5, 7)
    ax.text(.02, .95, "When the maximum changes, change the scale of old state.", fontsize=19, weight="bold")
    ax.text(.02, .895, r"Scores: $[\ln 2,\ 0\ |\ \ln 4,\ 0]$     Values: $[(1,0),(0,2)\ |\ (3,1),(2,4)]$",
            color=GRAY, fontsize=12)
    box(ax, .025, .635, .265, .155, "After block A", r"$m=\ln 2,\quad l=3/2,\quad a=[1,1]$")
    box(ax, .025, .30, .265, .155, "Old state on the NEW scale", r"$l=3/4,\quad a=[1/2,1/2]$")
    arrow(ax, (.1575, .625), (.1575, .465), TEAL)
    ax.text(.17, .55, r"$\alpha=e^{\ln 2-\ln 4}=1/2$", fontsize=12, va="center", color=TEAL)
    box(ax, .395, .635, .265, .155, "Block B on the new scale", r"$w_B=[1,1/4],\quad m_{new}=\ln 4$", ORANGE, "#FFF5ED")
    box(ax, .395, .30, .265, .155, "New block contribution", r"$l_B=5/4,\quad a_B=[7/2,2]$", ORANGE, "#FFF5ED")
    arrow(ax, (.5275, .625), (.5275, .465), ORANGE)
    ax.text(.54, .55, r"$l_B=\sum w_B,\quad a_B=w_BV_B$", fontsize=11.5, va="center", color=ORANGE)
    box(ax, .765, .30, .205, .155, "Merge by addition", r"$l=2,\quad a=[4,5/2]$")
    # Routes stay below the state boxes to keep every quantity readable.
    ax.plot([.1575, .1575, .868], [.288, .21, .21], color=TEAL, linewidth=1.5)
    arrow(ax, (.868, .21), (.868, .289), TEAL)
    arrow(ax, (.671, .3775), (.753, .3775), ORANGE)
    box(ax, .765, .635, .205, .155, "Final output", r"$O=a/l=[2,5/4]$")
    arrow(ax, (.868, .467), (.868, .623), TEAL)
    ax.text(.883, .55, r"$\div\ l$", fontsize=14, color=TEAL, va="center")
    ax.text(.5, .11, "Rescale BOTH denominator and accumulator. Divide by the final denominator only at the end.",
            fontsize=12, ha="center", weight="bold")
    ax.text(.5, .042, r"State invariant: $l=\sum_j e^{s_j-m}$ and $a=\sum_j e^{s_j-m}v_j$ over all processed keys.",
            fontsize=12, ha="center", color=GRAY)
    save(fig, "rescale")


if __name__ == "__main__":
    dataflow()
    tiling()
    rescale()
    print("Generated dataflow, tiling, rescale (SVG + PNG).")
