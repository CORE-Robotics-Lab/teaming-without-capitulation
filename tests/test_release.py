"""Release checks for teaming_index.py. Run from the repository root:
    python tests/test_release.py
Exits with status 1 if any check fails."""
import csv, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import teaming_index as m

failures = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)

def rejects(call):
    try:
        call()
    except ValueError:
        return True
    return False

def repair_trace(n=100, start=(0.0, 0.5), eta=0.2):
    u, seq = np.array(start), []
    for _ in range(n):
        seq.append(u.copy()); u = u - eta * m.slopes(u, {})
    return np.asarray(seq)

beta = [0.2, -0.22, -0.2]
REF = (1 / 1.1) ** 0.25

# Published numbers
check("Table 4 estimated column (seed 0)",
      [round(m.simulate(c)["I"], 2) for _, c in m.SCENARIOS] == [0.97, 0, 0, 0, 0, 0.73, 0.68])
# Identification
u = np.full((40, 2), 0.5)
check("constant log is rejected", rejects(lambda: m.team_coefficients(u[:-1], np.diff(u, axis=0))))
t = np.arange(100); u = np.c_[0.4 + 0.3 * 0.8**t, 0.5 + 0.2 * 0.9**t]; s = (u[:, 0] - u[:, 1])[:, None]
check("redundant state column is rejected",
      rejects(lambda: m.team_coefficients(u[:-1], np.diff(u, axis=0), s[:-1])))
# Undefined parts stay undefined
for label, solo in (("zero", [0.0, 0.0]), ("NaN", [np.nan, np.nan])):
    r = m.teaming_index(beta, beta, solo, m.B_STAR)
    check(label + " solo baseline gives undefined L and I", np.isnan(r["L"]) and np.isnan(r["I"]))
r = m.teaming_index(beta, beta, [-0.22, -0.22], [0, 0])
check("zero reference slope gives undefined index", np.isnan(r["I"]))
r = m.teaming_index([0.2, -0.22, 0], [0.2, -0.22, 0], [-0.22, -0.22], m.B_STAR)
check("zero omega denominator gives undefined M", np.isnan(r["M"]) and r["I"] == 0)
r = m.teaming_index(1e-8 * np.array(beta), 1e-8 * np.array(beta), [-0.22e-8] * 2, m.B_STAR)
check("small positive rates are not treated as stopped", np.isclose(r["I"], REF))
r = m.teaming_index(beta, beta, [-0.22, -0.22], m.B_STAR, known_stopped=(True, False))
check("known stopped partner: L = G = I = 0, C/M/Q undefined",
      r["I"] == 0 and r["L"] == 0 and np.isnan(r["C"]) and np.isnan(r["M"]))
# Cross-fitting uses one origin
W, zh, zr, rng = 20, [], [], np.random.default_rng(193)
for n in range(20):
    h = np.array(["add"] * (16 if n % 2 == 0 else 4) + ["wait"] * (4 if n % 2 == 0 else 16))
    r_ = np.array(["add"] * 7 + ["wait"] * 13); rng.shuffle(h); rng.shuffle(r_)
    zh.extend(h); zr.extend(r_)
zh, zr = np.array(zh), np.array(zr); truth = np.c_[zh == "add", zr == "add"].astype(float)
est = m.contributions_crossfit(zh, zr, truth.sum(1), W)
check("cross-fitted contributions share one origin", np.all(np.ptp(est - truth, axis=0) < 1e-10))
# CSV path: early-team baseline and phase boundaries
seq = repair_trace()
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "nosolo.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "u_h", "u_r"])
        for i, (a, b) in enumerate(seq): w.writerow([i, a, b])
    check("no-solo log keeps the reference index", np.isclose(m.run_on_csv(p, 1, m.B_STAR)[2]["I"], REF))
    p = os.path.join(d, "phases.csv")
    rng = np.random.default_rng(5)
    noisy = seq + 0.01 * rng.standard_normal(seq.shape)
    solo = np.c_[rng.uniform(0, 1, 30), np.full(30, 60.0)]
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "u_h", "u_r", "phase"])
        for i, (a, b) in enumerate(noisy[:50]): w.writerow([i, a, b, "team"])
        for i, (a, b) in enumerate(solo): w.writerow([50 + i, a, b, "solo_h"])
        for i, (a, b) in enumerate(noisy[50:]): w.writerow([80 + i, a, b, "team"])
    bh, br, _ = m.run_on_csv(p, 1, None)
    parts = [m.window_and_difference(noisy[:50], 1), m.window_and_difference(noisy[50:], 1)]
    eh, er = m.team_coefficients(np.vstack([q[0] for q in parts]), np.vstack([q[1] for q in parts]))
    check("team windows never cross the solo interruption",
          np.allclose(bh, eh) and np.allclose(br, er))

# Sessions and clock resets: file order is kept, blocks never mix
s1, s2 = repair_trace(60, (0.0, 0.5)), repair_trace(60, (0.9, 0.1))
with tempfile.TemporaryDirectory() as d:
    for label, with_session in (("named sessions with local clocks", True), ("anonymous clock reset", False)):
        p = os.path.join(d, "sess.csv")
        with open(p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "u_h", "u_r"] + (["session"] if with_session else []))
            for sid, tr in (("a", s1), ("b", s2)):
                for i, (a, b) in enumerate(tr):
                    w.writerow([i, a, b] + ([sid] if with_session else []))
        bh, br, res = m.run_on_csv(p, 1, m.B_STAR)
        check(label + ": exact coefficients and reference index",
              np.allclose(bh, [0.2, -0.22, -0.2]) and np.allclose(br, [0.2, -0.22, -0.2])
              and np.isclose(res["I"], REF))
    # Cumulative outcome that restarts at a session boundary; additive binary actions
    rng = np.random.default_rng(11)
    p = os.path.join(d, "acts.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "z_h", "z_r", "y", "session"])
        for sid in ("a", "b"):
            y = 0.0
            for i in range(400):
                zh = "add" if rng.random() < 0.3 + 0.4 * ((i // 50) % 2) else "wait"
                zr = "add" if rng.random() < 0.5 else "wait"
                w.writerow([i, zh, zr, y, sid])
                y += (zh == "add") + 0.5 * (zr == "add")
    rows = list(csv.DictReader(open(p)))
    zh = np.array([r["z_h"] for r in rows]); zr = np.array([r["z_r"] for r in rows])
    y = np.array([float(r["y"]) for r in rows]); sess = np.array([r["session"] for r in rows])
    dy = np.append(y[1:] - y[:-1], np.nan); dy[np.append(sess[1:] != sess[:-1], True)] = np.nan
    est = m.contributions_crossfit(zh, zr, dy, 50)
    truth = np.c_[(zh == "add") * 1.0, (zr == "add") * 0.5]
    check("outcome reset at a session boundary does not corrupt contributions",
          np.all(np.ptp(est - truth, axis=0) < 1e-9))
    check("last row of each block gets its own action's contribution",
          np.isclose(est[-1, 0] - est[0, 0], truth[-1, 0] - truth[0, 0]))
    seen = {}
    orig = m.contributions_crossfit
    def spy(zh_, zr_, dy_, block, states=None):
        seen["dy"] = dy_.copy(); return orig(zh_, zr_, dy_, block, states)
    m.contributions_crossfit = spy
    try:
        m.run_on_csv(p, 50, m.B_STAR, estimate_phi=True)
    except ValueError:
        pass
    finally:
        m.contributions_crossfit = orig
    check("CSV loader forms outcome changes only within a session",
          "dy" in seen and np.allclose(seen["dy"], dy, equal_nan=True))
# Non-finite coefficients are rejected, not scored
check("non-finite coefficient is rejected",
      rejects(lambda: m.teaming_index([0.2, np.nan, -0.2], beta, [-0.22, -0.22], m.B_STAR)))

print("\n{} failed".format(len(failures)) if failures else "\nall checks passed")
sys.exit(1 if failures else 0)
