# teaming-without-capitulation

Code and data for "Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt".

| File | Contents |
|---|---|
| `teaming_index.py` | Computes the teaming index (Section 7.1, Appendix F) from an interaction log, and reruns the paper's simulations |
| `example_log_repair.csv` | Example log of continuous pushes (repair team) |
| `example_log_actions.csv`, `example_phi.csv` | Example log of categorical actions and the contribution of each action |
| `figure_scripts/` | One script per figure; see its README |
| `figures/` | The paper's figure PNGs, the reference for `figure_scripts/verify_figures.py` |
| `tests/test_release.py` | Release checks: published numbers, identification, undefined parts, cross-fitting, phase boundaries |

License: MIT (see `LICENSE`).

Requirements: Python 3.10 or later and NumPy; the figure scripts also need Matplotlib and Pillow.
Tested with Python 3.13.18, NumPy 2.5.3, Matplotlib 3.11.2, and Pillow 13.0.0.

## Reproducing the paper's numbers

    python teaming_index.py --simulate               # Table 4, estimated-index column (seed 0)
    python teaming_index.py --simulate-categorical   # Appendix G, categorical worked example (seeds 0-19)
    python teaming_index.py example_log_repair.csv --window 1 --b-star -0.909 -0.909
    python tests/test_release.py                     # exits with status 1 if any check fails

Each simulation uses NumPy's default_rng with the seeds shown. In the categorical simulation, each partner's
intended contribution changes once per window of 200 actions. In the "human stops adapting" case, the human's
step size is zero but exploration noise still moves the human's push; that case is a process with no systematic
adaptation, not the exactly constant push of Proposition 1.

The categorical simulation updates each partner's intention with the other partner's realized window average,
and its action probabilities clip each intention to the largest contribution the partner's mix of actions can
realize (0.625 for the human, 0.909 for the robot). Over the 20 seeds, the clip binds in about 13% of the
human's team windows and 0.6% of the robot's, so the categorical numbers are a descriptive diagnostic against
the nominal linear reference slope, -0.909, not an exact recovery of the latent coefficients.

## What the script does and does not do

- Every regression checks that its coefficients are identified. A log with no variation, too few windows, or a
  redundant column is rejected with an error rather than scored.
- A part whose denominator is zero or undefined is reported as `nan`, never as zero. The index is 0 when the
  gate is 0 or a defined part is 0, and `nan` otherwise if any part is undefined.
- A partner is treated as stopped only when the caller says so (`known_stopped` in `teaming_index`); a small
  fitted coefficient is never taken as evidence of stopping.
- Rows are used in file order (the order of acquisition) and are never re-sorted. A new block starts at a change of
  the optional `session` column, a change of phase, or a `t` that does not increase (a clock reset). Outcome
  changes, windows, and differences are formed only within a block.
- Without a solo block, the baseline is the own-level coefficient of the same two-partner regression on the first
  fifth of the team phase (an early-team baseline).
- `--estimate-phi` estimates one contribution per action (state columns enter only as additive controls), with
  one baseline action per partner shared by both cross-fitting folds.
- The script does not estimate the step sizes, test stability at the actual step sizes, or recover the model
  parameters; Appendix G of the paper gives those calculations.
