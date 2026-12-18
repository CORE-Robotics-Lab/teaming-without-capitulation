"""Check that regenerated figures match the paper's figures pixel for pixel.

Run:  python verify_figures.py NEW_DIR REFERENCE_DIR
REFERENCE_DIR holds the paper's PNGs (the figures/ folder of the paper's source).
Prints, for each figure: image size, SHA-256 of the decoded pixels, and the largest
per-channel pixel difference (0 means identical). Exits with status 1 if any figure
is missing, has a different size, or differs in any pixel; pixel identity is
expected only with the library versions listed in figure_scripts/README.md.
"""
import hashlib, os, sys
import numpy as np
from PIL import Image

if len(sys.argv) != 3:
    sys.exit(__doc__)
new_dir, ref_dir = sys.argv[1], sys.argv[2]
NAMES = ["setup_1d.png", "push_bubbles.png", "bowls.png"]
ok = True
for n in NAMES:
    if not (os.path.isfile(os.path.join(new_dir, n)) and os.path.isfile(os.path.join(ref_dir, n))):
        print(f"{n:26s} MISSING")
        ok = False
        continue
    A = np.asarray(Image.open(os.path.join(new_dir, n)).convert("RGBA")).astype(int)
    B = np.asarray(Image.open(os.path.join(ref_dir, n)).convert("RGBA")).astype(int)
    same_shape = A.shape == B.shape
    diff = int(np.abs(A - B).max()) if same_shape else None
    ha = hashlib.sha256(A.astype(np.uint8).tobytes()).hexdigest()[:16]
    hb = hashlib.sha256(B.astype(np.uint8).tobytes()).hexdigest()[:16]
    status = "IDENTICAL" if diff == 0 else "DIFFERENT"
    ok &= diff == 0
    print(f"{n:26s} {str(A.shape):16s} new {ha}  paper {hb}  max pixel diff = {diff}  {status}")
print("\nALL FIGURES IDENTICAL" if ok else "\nSOME FIGURES DIFFER (check matplotlib version and fonts)")
sys.exit(0 if ok else 1)
