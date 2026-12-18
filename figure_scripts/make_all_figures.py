"""Regenerate every figure in the paper with one command.

Run:  python make_all_figures.py [output_dir]     (default: ./figures_out)
Then: python verify_figures.py figures_out ../figures   (compares against the paper's PNGs)

Tested with Python 3, numpy 2.5.3, matplotlib 3.11.2. Pixel-identical output needs the same
matplotlib version and fonts; the printed numbers do not depend on either.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures_out"))
os.makedirs(OUT, exist_ok=True)
JOBS = [("Figure 1", "fig1_pushing_team.py",    [OUT]),
        ("Figure 2", "fig2_bowls.py",           [os.path.join(OUT, "bowls.png")])]
for name, script, args in JOBS:
    print(f"\n=== {name}: {script}")
    subprocess.run([sys.executable, os.path.join(HERE, script), *args], check=True, cwd=OUT)
print(f"\nAll figures written to {OUT}")
