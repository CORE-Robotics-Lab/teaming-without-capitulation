"""Figure 1: the pushing team. Both panels are ILLUSTRATIONS drawn with matplotlib primitives
(lines, rectangles, ellipses, text); neither panel plots data.

  setup_1d.png      left panel: schematic of the 1-D pushing task (spring, block, two pushes, goal)
  push_bubbles.png  right panel: cartoon of the misread (thought bubbles)

No AI image generator was used: every mark below is a matplotlib call you can read.
Run:  python fig1_pushing_team.py [output_dir]     (default: current directory)
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
NAVY = "#23405D"; TEAL = "#1F8A96"; ORANGE = "#D9772B"; GRAY = "#5B6B7B"; LIGHT = "#C9D6E2"
HUMAN = "#2F6DB5"; ROBOT = "#8A5BA8"
rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 19, "axes.edgecolor": GRAY,
    "axes.labelcolor": NAVY, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm",
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=250, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))

def setup_1d():
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    W = 6.9; p0 = 0.3; p = 2.7; hw = 0.45
    ax.plot([W, W], [-0.05, 1.05], color=NAVY, lw=4)
    for yy in np.linspace(0, 1.0, 6): ax.plot([W, W + 0.18], [yy, yy - 0.12], color=NAVY, lw=1.2)
    zz = np.linspace(p + hw, W, 300); s0, s1 = p + hw + 0.2, W - 0.2
    ax.plot(zz, 0.5 + 0.13 * np.sign(np.sin((zz - s0) * 10)) * (zz > s0) * (zz < s1), color=GRAY, lw=1.6)
    ax.text((p + hw + W) / 2, 0.8, "spring, stiffness k", color=GRAY, fontsize=12, ha="center")
    ax.add_patch(plt.Rectangle((p - hw, 0.05), 2 * hw, 0.9, color="#8B6B4A"))
    for yy, c, lab in ((0.7, HUMAN, r"$u_h$"), (0.3, ROBOT, r"$u_r$")):
        ax.annotate("", xy=(p - hw - 0.02, yy), xytext=(p - hw - 1.0, yy), arrowprops=dict(arrowstyle="-|>", color=c, lw=3, mutation_scale=18))
        ax.text(p - hw - 1.07, yy, lab, color=c, fontsize=16, ha="right", va="center")
    ax.annotate("", xy=(7.4, -0.35), xytext=(-0.4, -0.35), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2))
    ax.text(7.45, -0.35, r"$\hat{\imath}$", color=NAVY, fontsize=15, va="center")
    for xx, lab, c in ((p0, "0 (spring at rest)", GRAY), (p, r"$p$", NAVY)):
        ax.plot([xx] * 2, [-0.42, -0.28], color=c, lw=1.4); ax.text(xx, -0.52, lab, color=c, fontsize=14, ha="center", va="top")
    ax.scatter([4.6], [-0.35], marker="*", s=220, color=TEAL, zorder=5); ax.text(4.6, -0.52, r"$p^\star$", color=TEAL, fontsize=15, ha="center", va="top")
    ax.set_xlim(-0.5, 7.7); ax.set_ylim(-0.95, 1.3); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "setup_1d.png")

def push_bubbles():
    from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, Ellipse, Polygon
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.add_patch(Rectangle((2.6, 1.15), 3.0, 0.22, color="#8C7B6B"))           # table top
    for xl in (2.8, 5.3): ax.add_patch(Rectangle((xl, 0.2), 0.12, 0.95, color="#8C7B6B"))
    ax.plot([0.2, 8.6], [0.2, 0.2], color=LIGHT, lw=2)
    # human (left)
    ax.add_patch(Circle((1.45, 2.05), 0.28, color=HUMAN))
    ax.plot([1.45, 1.45], [1.77, 0.95], color=HUMAN, lw=6, solid_capstyle="round")
    ax.plot([1.45, 1.1], [0.95, 0.22], color=HUMAN, lw=6, solid_capstyle="round"); ax.plot([1.45, 1.8], [0.95, 0.22], color=HUMAN, lw=6, solid_capstyle="round")
    ax.plot([1.45, 2.6], [1.5, 1.28], color=HUMAN, lw=5, solid_capstyle="round")
    # robot (right)
    ax.add_patch(FancyBboxPatch((6.35, 0.9), 0.9, 1.0, boxstyle="round,pad=0.04", color=ROBOT))
    ax.add_patch(Rectangle((6.5, 1.95), 0.6, 0.42, color=ROBOT)); ax.add_patch(Circle((6.68, 2.16), 0.06, color="white")); ax.add_patch(Circle((6.92, 2.16), 0.06, color="white"))
    ax.add_patch(Rectangle((6.45, 0.2), 0.7, 0.7, color=ROBOT, alpha=0.75))
    ax.plot([6.35, 5.6], [1.45, 1.28], color=ROBOT, lw=5, solid_capstyle="round")
    # pushes, both toward the target on the right
    ax.annotate("", xy=(2.55, 0.75), xytext=(1.85, 0.75), arrowprops=dict(arrowstyle="-|>", color=HUMAN, lw=3, mutation_scale=20))
    ax.annotate("", xy=(8.1, 0.75), xytext=(7.35, 0.75), arrowprops=dict(arrowstyle="-|>", color=ROBOT, lw=3, mutation_scale=20))
    ax.scatter([8.45], [0.55], marker="*", s=420, color=TEAL, zorder=5); ax.text(8.45, 0.92, "goal", color=TEAL, ha="center", fontsize=13, weight="bold")
    def bubble(cx, cy, w, h, text, col, tail):
        ax.add_patch(Ellipse((cx, cy), w, h, facecolor="white", edgecolor=col, lw=2))
        for k, (tx, ty, r) in enumerate(tail): ax.add_patch(Ellipse((tx, ty), r, r * 0.8, facecolor="white", edgecolor=col, lw=1.6))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=12.5, color=col)
    bubble(2.25, 3.45, 4.3, 1.35, "“If the robot pushes harder,\nI can ease off.”", HUMAN, [(1.75, 2.62, 0.22), (1.6, 2.38, 0.14)])
    bubble(6.75, 3.45, 4.3, 1.35, "“The human is resisting.\nI must push harder!”", ROBOT, [(6.75, 2.62, 0.22), (6.8, 2.42, 0.14)])
    ax.set_xlim(0, 9.0); ax.set_ylim(0, 4.2); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "push_bubbles.png")

setup_1d()
push_bubbles()
