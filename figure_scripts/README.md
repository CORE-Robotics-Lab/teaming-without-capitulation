# Figure scripts

One script per figure. Each script computes the data it needs and draws the figure.

| Figure | Script | What the data are |
|---|---|---|
| 1 | `fig1_pushing_team.py` | Illustrations only (schematic and cartoon), drawn with matplotlib shapes; no data |
| 2 | `fig2_bowls.py` | Computed from the model: losses, best-response lines, simultaneous gradient steps |

    python make_all_figures.py figures_out            # regenerate everything
    python verify_figures.py figures_out ../figures   # pixel-compare against the paper's PNGs; exits 1 on any difference

Tested with NumPy 2.5.3, Matplotlib 3.11.2, and Pillow 13.0.0: all three PNGs regenerate pixel-identical
(max pixel difference 0). Other matplotlib versions or fonts can shift pixels; the numbers
each script prints do not change.
