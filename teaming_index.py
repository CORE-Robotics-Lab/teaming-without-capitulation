#!/usr/bin/env python3
"""Teaming index from interaction logs.

Companion script for "Teaming Without Capitulation: Measuring How Human-AI
Teams Co-Adapt" (Gombolay, 2026). It carries out the recipe for the teaming index
step by step (Section 7.1 and Appendix F of the paper), so each printed
number can be checked against the paper.

Input: a CSV file with one row per time step and the columns
    t      time step (any increasing number)
    u_h    the human's contribution at that step (Step 1), or instead
    z_h    the human's action at that step (any label), mapped to a
           contribution by --phi or --estimate-phi
    u_r    the robot's (or agent's) contribution, or instead
    z_r    the robot's action
    y      optional: the shared outcome, needed only for --estimate-phi
    phase  optional: "solo_h" for the human's solo block (the agent holds
           still), "solo_r" for the agent's solo block, "team" (or blank)
           otherwise
    s_*    optional: any number of state columns, used as controls

Contributions (Step 1):
    --phi FILE        CSV with columns partner (h or r), action, phi: the
                      contribution of each action to the shared outcome
    --estimate-phi    fit the contributions from the change in y on
                      indicators of each partner's actions (Step 1b),
                      cross-fitted on alternating blocks of windows

Usage:
    python teaming_index.py log.csv --window 10 --b-star -0.909 -0.909
    python teaming_index.py log.csv --window 10 --no-accuracy
    python teaming_index.py actions.csv --window 50 --estimate-phi --b-star -0.909 -0.909
    python teaming_index.py example_log_repair.csv --b-star -0.909 -0.909
    python teaming_index.py --simulate              # reproduces Table 4
    python teaming_index.py --simulate-categorical  # reproduces the three-action example

The index is a proposal and has not been validated.
"""
import argparse
import csv
import sys

import numpy as np


# ----------------------------------------------------------------- step 1
def load_phi(path):
    """Read a table of contributions: partner (h or r), action, phi."""
    table = {"h": {}, "r": {}}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            table[r["partner"].strip()][r["action"].strip()] = float(r["phi"])
    return table


def most_frequent(z):
    labels, counts = np.unique(z, return_counts=True)
    return labels[np.argmax(counts)]


def fit_phi(z_h, z_r, dy, states=None, base=None):
    """Step 1b: regress the change in the shared outcome on action indicators.

    Each partner has one baseline action, with contribution zero (by default
    its most frequent action in the data given). A constant shift of a
    partner's contributions changes only the intercept of Step 3, so the
    choice of baseline does not affect the index, provided that the SAME
    baseline is used for every row (see contributions_crossfit).

    Only state-free contributions are estimated: states, if given, enter as
    additive controls, and the returned table has one number per action.
    """
    if base is None:
        base = {"h": most_frequent(z_h), "r": most_frequent(z_r)}
    cols, names = [], []
    for who, z in (("h", z_h), ("r", z_r)):
        labels = np.unique(z)
        if base[who] not in labels:
            raise ValueError("baseline action {!r} of partner {} does not occur in the "
                             "fitting data".format(base[who], who))
        for lab in labels:
            if lab != base[who]:
                cols.append((z == lab).astype(float))
                names.append((who, lab))
    X = np.column_stack(cols) if cols else np.zeros((len(dy), 0))
    if states is not None:
        X = np.column_stack([X, states])
    beta = regress(dy, X)
    table = {"h": {}, "r": {}}
    for who, z in (("h", z_h), ("r", z_r)):
        for lab in np.unique(z):
            table[who][lab] = 0.0
    for (who, lab), b in zip(names, beta[1:1 + len(names)]):
        table[who][lab] = float(b)
    return table


def apply_phi(table, who, z):
    return np.array([table[who][lab] for lab in z])


def contributions_crossfit(z_h, z_r, dy, block, states=None):
    """Fit phi on alternating blocks and apply it to the other blocks.

    One baseline action per partner, chosen from the whole log, is used in
    both folds, so the two folds share one coordinate origin. Rows whose
    outcome change is missing (NaN, e.g. the last row) are not used for
    fitting but still receive the contribution of their own action.
    """
    dy = np.asarray(dy, dtype=float)
    base = {"h": most_frequent(z_h), "r": most_frequent(z_r)}
    fold = (np.arange(len(dy)) // block) % 2
    u = np.zeros((len(dy), 2))
    for f in (0, 1):
        fit = (fold != f) & np.isfinite(dy)
        use = fold == f
        st = states[fit] if states is not None else None
        tab = fit_phi(z_h[fit], z_r[fit], dy[fit], st, base=base)
        for who, z, col in (("h", z_h, 0), ("r", z_r, 1)):
            missing = sorted(set(z[use]) - set(tab[who]))
            if missing:
                raise ValueError("partner {}: actions {} appear in one fold but not in "
                                 "the other, so their contributions cannot be cross-fitted"
                                 .format(who, missing))
            u[use, col] = apply_phi(tab, who, z[use])
    return u


# ----------------------------------------------------------------- step 2
def window_and_difference(u, window):
    """Average each quantity over windows of `window` steps, then difference."""
    if window < 1:
        raise ValueError("the window must be at least one step")
    u = np.asarray(u, dtype=float).reshape(len(u), -1)
    n = len(u) // window
    if n < 2:
        return u[:0], u[:0]
    means = u[: n * window].reshape(n, window, -1).mean(axis=1)
    return means[:-1], means[1:] - means[:-1]


# ----------------------------------------------------------------- step 3
def regress(dy, X, rcond=1e-10):
    """Least squares: dy = beta0 + X @ beta. Returns [beta0, beta1, ...].

    Raises ValueError when the coefficients are not identified: non-finite
    data, no more rows than coefficients, or a rank-deficient design (for
    example, a log with no variation, or a state column that duplicates a
    combination of the levels). The minimum-norm solution of a
    rank-deficient design is not an estimate and is never returned.
    """
    X = np.asarray(X, dtype=float).reshape(len(dy), -1)
    dy = np.asarray(dy, dtype=float)
    Z = np.column_stack([np.ones(len(X)), X])
    if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(dy))):
        raise ValueError("non-finite values in the regression data")
    if Z.shape[0] <= Z.shape[1]:
        raise ValueError("too few windows ({}) for {} coefficients".format(*Z.shape))
    sv = np.linalg.svd(Z, compute_uv=False)
    if sv[-1] <= rcond * sv[0]:
        raise ValueError("coefficients not identified: the regression design is rank "
                         "deficient (condition number {:.3g}); add variation or remove "
                         "redundant columns".format(sv[0] / max(sv[-1], 1e-300)))
    beta, *_ = np.linalg.lstsq(Z, dy, rcond=None)
    return beta


def team_coefficients(levels, changes, states=None):
    """Regress each partner's change on its own and its partner's level.

    Returns (beta_h, beta_r), each [beta0, beta1 (own), beta2 (partner)].
    """
    out = []
    for own, partner in ((0, 1), (1, 0)):
        X = levels[:, [own, partner]]
        if states is not None:
            X = np.column_stack([X, states])
        out.append(regress(changes[:, own], X)[:3])
    return out


def solo_beta1(levels, changes, who):
    """Solo block: regress the partner's change on its own level only."""
    return regress(changes[:, who], levels[:, [who]])[1]


# ----------------------------------------------------------------- steps 4-5
def teaming_index(beta_h, beta_r, beta1_solo, b_star=None, known_stopped=(False, False)):
    """Plug the coefficients into the formulas of Section 7.1 (Equations 67-72).

    known_stopped: for each partner (h, r), True only when it is known, by
    intervention or by identification under the base model, that the partner
    stopped adapting (Appendix G, "Undefined parts"). A small fitted
    coefficient is never taken as evidence of stopping.

    A part whose denominator is zero or non-finite is undefined (NaN), never
    zero. The index is 0 when the gate is 0 or when a defined part is 0;
    otherwise it is undefined (NaN) whenever any part is undefined.
    """
    nan = float("nan")
    b1 = np.array([beta_h[1], beta_r[1]], dtype=float)   # own-level coefficients
    b2 = np.array([beta_h[2], beta_r[2]], dtype=float)   # partner-level coefficients
    solo = np.asarray(beta1_solo, dtype=float)
    if not any(known_stopped) and not (np.all(np.isfinite(b1)) and np.all(np.isfinite(b2))):
        raise ValueError("non-finite fitted coefficients: the gate and the index cannot be evaluated")
    if any(known_stopped):                       # convention of Appendix G, "Undefined parts"
        b = [nan if k else (-b2[i] / b1[i] if b1[i] != 0 else nan)
             for i, k in enumerate(known_stopped)]
        return dict(b_h=b[0], b_r=b[1], C=nan, L=0.0, M=nan, Q=nan, G=0, I=0.0)

    def ratio(num, den):
        return num / den if np.isfinite(num) and np.isfinite(den) and den != 0 else nan

    b = np.array([ratio(-b2[i], b1[i]) for i in (0, 1)])          # best-response slopes
    C = min(1.0, *np.abs(b)) if np.all(np.isfinite(b)) else nan
    lr = [ratio(abs(b1[i]), abs(solo[i])) for i in (0, 1)]
    L = min(1.0, *lr) if np.all(np.isfinite(lr)) else nan
    if b_star is not None:
        star = np.asarray(b_star, dtype=float)
        omega = np.array([ratio(b[i], star[i]) for i in (0, 1)])   # fractions of correct
    else:
        omega = b.copy()                          # no correct slope: omega_i = b_i
    denom = abs(omega[0]) + abs(omega[1])
    M = 1 - abs(omega[0] - omega[1]) / denom if np.isfinite(denom) and denom > 0 else nan
    if b_star is not None and np.all(np.isfinite(omega)):
        Q = min(1 - abs(o - 1) / (abs(o) + 1) for o in omega)
    else:
        Q = nan
    G = 1 if (b1[0] < 0 and b1[1] < 0 and np.all(np.isfinite(b)) and b[0] * b[1] < 1) else 0
    parts = [C, L, M] + ([Q] if b_star is not None else [])
    defined = [p for p in parts if np.isfinite(p)]
    if G == 0 or any(p <= 0 for p in defined):
        index = 0.0
    elif len(defined) < len(parts):
        index = nan
    else:
        index = float(np.prod(parts)) ** (1 / len(parts))
    return dict(b_h=b[0], b_r=b[1], C=C, L=L, M=M,
                Q=Q if b_star is not None else nan, G=G, I=index)


# ----------------------------------------------------------------- CSV input
def run_on_csv(path, window, b_star, phi=None, estimate_phi=False):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))           # kept in file (acquisition) order
    if not rows:
        raise ValueError("the log is empty")
    if not all(np.isfinite(float(r["t"])) for r in rows):
        raise ValueError("non-finite values in column t")

    def phase(r):
        p = r.get("phase", "").strip().lower()
        return p if p.startswith("solo") else "team"

    # Contiguous blocks, in file order: a new block starts when the session,
    # the phase, or a non-increasing t (a clock reset) begins a new stretch.
    # Outcome changes, windows, and differences are formed only within a block.
    block, b, prev = [], 0, None
    for r in rows:
        key = (r.get("session", ""), phase(r), float(r["t"]))
        if prev is not None and (key[0] != prev[0] or key[1] != prev[1] or key[2] <= prev[2]):
            b += 1
        block.append(b)
        prev = key
    block = np.array(block)
    state_cols = [c for c in rows[0] if c.startswith("s_")]
    if "u_h" not in rows[0]:                     # actions: map to contributions
        z_h = np.array([r["z_h"].strip() for r in rows])
        z_r = np.array([r["z_r"].strip() for r in rows])
        if phi is not None:
            u = np.column_stack([apply_phi(phi, "h", z_h), apply_phi(phi, "r", z_r)])
        elif estimate_phi:
            y = np.array([float(r["y"]) for r in rows])
            dy = np.append(y[1:] - y[:-1], np.nan)
            last = np.append(block[1:] != block[:-1], True)
            dy[last] = np.nan                     # each block's last row has no outcome change
            st = np.array([[float(r[c]) for c in state_cols] for r in rows]) if state_cols else None
            u = contributions_crossfit(z_h, z_r, dy, max(window, 50), st)
        else:
            sys.exit("the log has actions (z_h, z_r): give --phi FILE or --estimate-phi")
        for r, (uh, ur) in zip(rows, u):
            r["u_h"], r["u_r"] = uh, ur

    cols = ["u_h", "u_r"] + state_cols

    def arr(rs):
        return np.array([[float(r[c]) for c in cols] for r in rs])

    def runs(keep):
        """The blocks whose phase satisfies keep, each in file order."""
        return [[rows[i] for i in np.flatnonzero(block == k)]
                for k in np.unique(block) if keep(rows[np.flatnonzero(block == k)[0]])]

    def windowed(keep):
        parts = [window_and_difference(arr(run), window) for run in runs(keep)]
        parts = [(lv, ch) for lv, ch in parts if len(lv)]
        if not parts:
            raise ValueError("no complete windows in the selected rows")
        return (np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]))

    levels, changes = windowed(lambda r: phase(r) == "team")
    states = levels[:, 2:] if state_cols else None
    beta_h, beta_r = team_coefficients(levels[:, :2], changes[:, :2], states)
    beta1_solo = []
    for who, tag in ((0, "solo_h"), (1, "solo_r")):
        if any(phase(r) == tag for r in rows):   # a real solo block
            sl, sc = windowed(lambda r, tag=tag: phase(r) == tag)
            beta1_solo.append(solo_beta1(sl, sc, who))
        else:                                    # early-team baseline: first fifth of the
            k = max(10, len(levels) // 5)        # team phase, same two-partner regression
            st = states[:k] if states is not None else None
            early = team_coefficients(levels[:k, :2], changes[:k, :2], st)
            beta1_solo.append(early[who][1])
    return beta_h, beta_r, teaming_index(beta_h, beta_r, beta1_solo, b_star)


# ----------------------------------------------------------------- simulation
K, LAM, PSTAR = 1.0, 0.1, 1.0
D = 1 / K + LAM
B_STAR = [-1 / (1 + K * LAM)] * 2               # correct best-response slopes


def slopes(u, case):
    """Slopes g = (g_h, g_r) of the pushing team under each scenario."""
    wh, wr = case.get("wh", 1.0), case.get("wr", 1.0)
    uh, ur = u
    if case.get("adopt"):                        # human descends the robot's loss
        gh = wr * ((wr * uh + ur) / K - PSTAR)
    else:
        gh = D * uh + (wh / K) * ur - PSTAR
    gr = (wr / K) * uh + D * ur - PSTAR
    if case.get("gamma"):                        # curl-aware robot
        a = (wh / K - wr / K) / 2
        gr = gr + case["gamma"] * a * gh
    return np.array([gh, gr])


def simulate(case, steps=4000, eta=0.2, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    eta_team = np.array([0.0 if case.get("human_stops") else eta, eta])
    # solo block: each partner adapts while the other holds a fixed push
    solo = []
    for who in (0, 1):
        u = np.zeros(2)
        for _ in range(steps // 4):
            solo.append(u.copy())
            step = np.zeros(2)
            step[who] = -eta * slopes(u, case)[who]
            u = u + step + noise * rng.standard_normal(2) * np.eye(2)[who]
    solo = np.array(solo)
    team = []
    u = np.zeros(2)
    for _ in range(steps):
        team.append(u.copy())
        u = u - eta_team * slopes(u, case) + noise * rng.standard_normal(2)
    team = np.array(team)
    lv, ch = team[:-1], team[1:] - team[:-1]
    beta_h, beta_r = team_coefficients(lv, ch)
    n = len(solo) // 2
    b1 = []
    for who, blk in ((0, solo[:n]), (1, solo[n:])):
        b1.append(solo_beta1(blk[:-1], blk[1:] - blk[:-1], who))
    return teaming_index(beta_h, beta_r, b1, B_STAR)


SCENARIOS = [
    ("Repair (w_h = w_r = 1)", dict()),
    ("Robot misreads, team still circling (w_r = -2)", dict(wr=-2.0)),
    ("Human stops adapting", dict(wr=-2.0, human_stops=True)),
    ("Robot ignores the human (w_r = 0)", dict(wr=0.0)),
    ("Curl-aware teammate (gamma = 0.6)", dict(wr=-2.0, gamma=0.6)),
    ("Both discount the other by half", dict(wh=0.5, wr=0.5)),
    ("Then only the robot repairs (w_r = 1)", dict(wh=0.5, wr=1.0)),
]


# ----------------------------------------------------------------- categorical example
# Three actions with different contributions to the shared outcome (progress):
# "add" a part (1.0), "inspect" (0.5), "wait" (0). Each partner reaches its
# intended contribution with its own mix of actions: the human mostly
# inspects, and the robot mostly adds.
PHI_TRUE = {"add": 1.0, "inspect": 0.5, "wait": 0.0}
MIX = {"h": (0.4, 1.2), "r": (0.9, 0.2)}         # P(add), P(inspect) per unit intent


def act(v, who, rng, W):
    pa, pi = MIX[who]
    v = float(np.clip(v, 0.0, 1.0 / (pa + pi) - 1e-9))
    p = np.array([pa * v, pi * v, 1 - (pa + pi) * v])
    return rng.choice(np.array(["add", "inspect", "wait"]), size=W, p=p)


def simulate_categorical(rounds=600, W=200, eta=0.2, noise=0.05, seed=0):
    """Pushing-team dynamics on intended contributions, realized as actions."""
    rng = np.random.default_rng(seed)
    rows = []                                    # (phase, z_h, z_r, dy)

    def play(v, phase):
        zh, zr = act(v[0], "h", rng, W), act(v[1], "r", rng, W)
        dy = (np.vectorize(PHI_TRUE.get)(zh) + np.vectorize(PHI_TRUE.get)(zr)
              + 0.05 * rng.standard_normal(W))
        rows.extend(zip([phase] * W, zh, zr, dy))
        return np.array([np.mean([PHI_TRUE[z] for z in zh]),
                         np.mean([PHI_TRUE[z] for z in zr])])

    case = dict()                                # repair: correct models
    for who, phase in ((0, "solo_h"), (1, "solo_r")):
        v = np.full(2, 0.476)
        for _ in range(rounds // 4):
            seen = play(v, phase)
            step = np.zeros(2)
            step[who] = -eta * slopes(np.where(np.arange(2) == who, v, seen), case)[who]
            v = v + step + noise * rng.standard_normal(2) * np.eye(2)[who]
    v = np.full(2, 0.476)
    for _ in range(rounds):
        seen = play(v, "team")
        g = slopes(np.array([v[0], seen[1]]), case)[0], slopes(np.array([seen[0], v[1]]), case)[1]
        v = v - eta * np.array(g) + noise * rng.standard_normal(2)
    phase = np.array([r[0] for r in rows]); zh = np.array([r[1] for r in rows])
    zr = np.array([r[2] for r in rows]); dy = np.array([r[3] for r in rows])
    return phase, zh, zr, dy, W


def index_from_u(u, phase, W):
    team = u[phase == "team"]
    lv, ch = window_and_difference(team, W)
    beta_h, beta_r = team_coefficients(lv, ch)
    b1 = []
    for who, tag in ((0, "solo_h"), (1, "solo_r")):
        sl, sc = window_and_difference(u[phase == tag], W)
        b1.append(solo_beta1(sl, sc, who))
    return teaming_index(beta_h, beta_r, b1, B_STAR)


def categorical_report(seeds=20):
    """Three encodings of the same categorical logs, over several seeds."""
    names = ("Known contributions (phi)", "Estimated contributions (cross-fitted)",
             "Indicator of 'add' only")
    out = {n: [] for n in names}
    P = {"h": PHI_TRUE, "r": PHI_TRUE}
    for seed in range(seeds):
        phase, zh, zr, dy, W = simulate_categorical(seed=seed)
        if seed == 0:
            tab = fit_phi(zh, zr, dy)
            print("estimated contributions, seed 0 (shifted so that wait = 0):")
            for who in ("h", "r"):
                base = tab[who]["wait"]
                print("  {}: ".format(who) + ", ".join(
                    "{}={:.3f}".format(k, tab[who][k] - base) for k in ("add", "inspect", "wait")))
        encodings = (np.column_stack([apply_phi(P, "h", zh), apply_phi(P, "r", zr)]),
                     contributions_crossfit(zh, zr, dy, W),
                     np.column_stack([(zh == "add").astype(float), (zr == "add").astype(float)]))
        for n, u in zip(names, encodings):
            out[n].append(index_from_u(u, phase, W))
    print("mean (SD) over {} seeds; correct best-response slope = {:.3f}".format(seeds, B_STAR[0]))
    for n in names:
        res = out[n]
        cell = lambda k: "{:6.2f} ({:.2f})".format(np.mean([r[k] for r in res]), np.std([r[k] for r in res]))
        print("{:<40s} I={}  b_h={}  b_r={}".format(n, cell("I"), cell("b_h"), cell("b_r")))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--b-star", type=float, nargs=2, metavar=("B_H", "B_R"))
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--simulate-categorical", action="store_true")
    ap.add_argument("--phi", metavar="FILE")
    ap.add_argument("--estimate-phi", action="store_true")
    args = ap.parse_args()
    fmt = "{:<48s} C={C:5.2f} L={L:5.2f} M={M:5.2f} Q={Q:5.2f} G={G} I={I:5.2f}"
    if args.simulate:
        for name, case in SCENARIOS:
            print(fmt.format(name, **simulate(case)))
        return
    if args.simulate_categorical:
        categorical_report()
        return
    if not args.csv:
        ap.error("give a CSV file or --simulate")
    b_star = None if args.no_accuracy else args.b_star
    if b_star is None and not args.no_accuracy:
        sys.exit("give --b-star B_H B_R (correct best-response slopes) or --no-accuracy")
    phi = load_phi(args.phi) if args.phi else None
    beta_h, beta_r, res = run_on_csv(args.csv, args.window, b_star, phi, args.estimate_phi)
    print("human:  beta0={:.4f} beta1={:.4f} beta2={:.4f}".format(*beta_h))
    print("robot:  beta0={:.4f} beta1={:.4f} beta2={:.4f}".format(*beta_r))
    print("best-response slopes: b_h={b_h:.3f} b_r={b_r:.3f}".format(**res))
    print(fmt.format("teaming index", **res))


if __name__ == "__main__":
    main()
