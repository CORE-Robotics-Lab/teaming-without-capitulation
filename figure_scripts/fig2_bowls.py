"""Figure 2: computed from the model, nothing typed in.

Model (paper, Section 3), in absolute pushes:
    physics:      k p = u_h + u_r
    models:       p_hat_h = (u_h + w_h u_r) / k,   p_hat_r = (w_r u_h + u_r) / k
    losses:       f_h = (k/2)(p_hat_h - p_star)^2 + (lam/2) u_h^2
                  f_r = (k/2)(p_hat_r - p_star)^2 + (lam/2) u_r^2
    strategy:     each partner steps down the slope of its OWN loss along its OWN push,
                  u_h <- u_h - eta * df_h/du_h,   u_r <- u_r - eta * df_r/du_r   (simultaneously)

The gradient field and the updates use numerical derivatives of the loss functions
(central differences), so nothing below is hand-coded from the paper's Jacobian.
The script checks them against the analytic slopes (Equations 8-9) and prints the equilibrium.

Run:  python fig2_bowls.py [output.png]      (default: bowls.png)
Needs: numpy, matplotlib
"""
import sys
import numpy as np
OUT = sys.argv[1] if len(sys.argv) > 1 else "bowls.png"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- parameters (paper's running example)
k, lam, p_star = 1.0, 0.1, 1.0      # N/m, m/N, m
w_h = 1.0                           # human reads the robot correctly
eta = 0.8                           # step size, N/m (same for both partners)
CASES = [("Robot reads correctly ($w_r = 1$)", 1.0), ("Robot misreads ($w_r = -2$)", -2.0)]

HUMAN, ROBOT, NAVY, TEAL, ORANGE, LIGHT = "#2F6DB5", "#8A5BA8", "#23405D", "#1F8A96", "#D9772B", "#D5DEE7"

# ---------------------------------------------------------------- the model
def f_h(uh, ur, w_r):
    p_hat_h = (uh + w_h * ur) / k
    return 0.5 * k * (p_hat_h - p_star) ** 2 + 0.5 * lam * uh ** 2

def f_r(uh, ur, w_r):
    p_hat_r = (w_r * uh + ur) / k
    return 0.5 * k * (p_hat_r - p_star) ** 2 + 0.5 * lam * ur ** 2

H = 1e-5
def slopes(uh, ur, w_r):
    """Each partner's slope along its own push, by central differences of its own loss."""
    g_h = (f_h(uh + H, ur, w_r) - f_h(uh - H, ur, w_r)) / (2 * H)
    g_r = (f_r(uh, ur + H, w_r) - f_r(uh, ur - H, w_r)) / (2 * H)
    return g_h, g_r

def analytic_slopes(uh, ur, w_r):   # Equations 8-9, used only as a check
    d = 1 / k + lam
    return d * uh + (w_h / k) * ur - p_star, (w_r / k) * uh + d * ur - p_star

def equilibrium(w_r):
    """Pushes where both slopes are zero: solve the 2x2 linear system J u = p_star * 1."""
    d = 1 / k + lam
    J = np.array([[d, w_h / k], [w_r / k, d]])
    return np.linalg.solve(J, p_star * np.ones(2))

def run(u0, w_r, steps):
    u = np.array(u0, float); path = [u.copy()]
    for _ in range(steps):
        g = np.array(slopes(u[0], u[1], w_r))
        u = u - eta * g                       # simultaneous step: both use the same round's pushes
        path.append(u.copy())
    return np.array(path)

# ---------------------------------------------------------------- checks printed for the reader
for lab, w_r in CASES:
    ub = equilibrium(w_r)
    gn = slopes(*ub, w_r); ga = analytic_slopes(0.3, -0.7, w_r); gnum = slopes(0.3, -0.7, w_r)
    print(f"{lab}: equilibrium u_h = {ub[0]:.4f} N, u_r = {ub[1]:.4f} N, p = {(ub.sum())/k:.4f} m;"
          f" slopes there = ({gn[0]:.1e}, {gn[1]:.1e});"
          f" numeric vs analytic slope gap = {max(abs(gnum[0]-ga[0]), abs(gnum[1]-ga[1])):.1e}")

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(2, 3, figsize=(11.5, 7.6))
fig.subplots_adjust(left=0.1, right=0.99, top=0.91, bottom=0.07, wspace=0.22, hspace=0.38)
for r, (lab, w_r) in enumerate(CASES):
    ub = equilibrium(w_r)
    lo_h, hi_h, lo_r, hi_r = ub[0] - 2.4, ub[0] + 2.4, ub[1] - 2.4, ub[1] + 2.4
    UH, UR = np.meshgrid(np.linspace(lo_h, hi_h, 240), np.linspace(lo_r, hi_r, 240))

    # Columns 1-2: each partner's own loss, the direction it controls, and its best-response line
    for c, (F, col, who, ctrl) in enumerate([(f_h, HUMAN, "Human's loss $f_h$", "h"),
                                             (f_r, ROBOT, "Robot's loss $f_r$", "r")]):
        ax = axs[r, c]
        Z = F(UH, UR, w_r)
        ax.contour(UH, UR, Z, levels=np.quantile(Z, [0.02, 0.06, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8]), colors=col, linewidths=1.4)
        # best-response line: where this partner's own slope is zero
        G = np.array([[slopes(a, b, w_r)[0 if ctrl == "h" else 1] for a in UH[0, ::8]] for b in UR[::8, 0]])
        ax.contour(UH[::8, ::8], UR[::8, ::8], G, levels=[0], colors=col, linestyles="--", linewidths=1.6)
        ax.scatter(*ub, marker="*", s=200, color=NAVY, zorder=5)
        if ctrl == "h":
            ax.annotate("", xy=(ub[0] + 1.7, lo_r + 0.4), xytext=(ub[0] + 0.5, lo_r + 0.4), arrowprops=dict(arrowstyle="<|-|>", color=NAVY, lw=2.2))
        else:
            ax.annotate("", xy=(hi_h - 0.4, ub[1] - 0.5), xytext=(hi_h - 0.4, ub[1] - 1.7), arrowprops=dict(arrowstyle="<|-|>", color=NAVY, lw=2.2))
        ax.set_title(who, color=col, fontsize=14, weight="bold")

    # Column 3: the gradient field each partner follows, and simultaneous gradient updates
    ax = axs[r, 2]
    gs = np.linspace(0, 1, 26)
    XS, YS = np.meshgrid(lo_h + (hi_h - lo_h) * gs, lo_r + (hi_r - lo_r) * gs)
    GH, GR = slopes(XS, YS, w_r)
    ax.streamplot(XS, YS, -GH, -GR, color=LIGHT, density=0.75, linewidth=1, arrowsize=1)
    start = ub + (np.array([1.7, -1.3]) if r == 0 else np.array([0.45, 0.2]))
    path = run(start, w_r, 80 if r == 0 else 10)
    col = TEAL if r == 0 else ORANGE
    ax.plot(path[:, 0], path[:, 1], color=col, lw=2.3, marker="o", ms=4)
    ax.scatter(*path[0], color=col, s=60, zorder=5)
    ax.scatter(*ub, marker="*", s=200, color=NAVY, zorder=6)
    ax.set_title("Together: " + ("settles" if r == 0 else "spirals out"), color=NAVY, fontsize=14, weight="bold")

    for ax in axs[r]:
        ax.set_xlim(lo_h, hi_h); ax.set_ylim(lo_r, hi_r); ax.set_aspect("equal")
        ax.set_xlabel(r"human's push $u_h$ (N)", fontsize=11, color=HUMAN)
        ax.tick_params(labelsize=9)
        for sp in ax.spines.values(): sp.set_color("#C9D6E2")
    axs[r, 0].set_ylabel(lab + "\n" + r"robot's push $u_r$ (N)", fontsize=11, color=NAVY)
fig.suptitle(f"$k$ = {k:g} N/m,  $\\lambda$ = {lam:g} m/N,  $p^\\star$ = {p_star:g} m,  $w_h$ = {w_h:g},  $\\eta$ = {eta:g} N/m", fontsize=12, color=NAVY)
fig.savefig(OUT, dpi=220, bbox_inches="tight", pad_inches=0.05)
print("wrote", OUT)
