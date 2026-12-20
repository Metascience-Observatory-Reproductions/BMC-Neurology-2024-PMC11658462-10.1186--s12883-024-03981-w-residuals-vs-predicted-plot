"""Supporting observations for Supplementary Figure 1 ("Residuals vs Predicted Values").

Reads the dots (the CSV written by extract_figure_points.py), axes.csv, and the replay kit's
published_values.csv. Uses the NumPy re-implementation of R's generator in replay.py.
Run: python checks.py   (needs numpy)
"""
import csv
from pathlib import Path

import numpy as np

from replay import DATA, TOL, generate, r_set_seed, rnorm_std

HERE = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    px = np.array([float(r["predicted_value"]) for r in rows])
    py = np.array([float(r["residual"]) for r in rows])
    xpt = np.array([float(r["x_pt"]) for r in rows])
    ax = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    fitted, resid = generate()
    z = rnorm_std(r_set_seed(123), 3100)       # set.seed(123); rnorm(3100)

    print("1. Reading the PDF.")
    print(f"   {len(rows)} filled dots in the plotting panel of Supplementary Figure 1 (page 1). "
          f"Axis calibration from {sum(a['axis'] == 'x' for a in ax)} x ticks and "
          f"{sum(a['axis'] == 'y' for a in ax)} y ticks; largest tick residual "
          f"{max(abs(float(a['residual_pt'])) for a in ax):.4f} pt.")

    print("2. Unconstrained fits (no recipe assumed).")
    A = np.c_[np.ones(100), z[:100]]
    (a, b), *_ = np.linalg.lstsq(A, px, rcond=None)
    print(f"   Predicted Values vs draws 0-99:  {a:.5f} + {b:.5f} z, largest misfit "
          f"{np.abs(px - A @ [a, b]).max():.5f}")
    e = z[100:200]
    A = np.c_[np.ones(100), z[:100], e]
    (c0, c1, c2), *_ = np.linalg.lstsq(A, py, rcond=None)
    print(f"   Residuals vs draws 0-99 and 100-199: {c0:.5f} + {c1:.5f} z[0:100] + {c2:.5f} z[100:200], "
          f"largest misfit {np.abs(py - A @ [c0, c1, c2]).max():.5f}")
    xm, em = z[:100] - z[:100].mean(), e - e.mean()
    beta_e = np.sum(xm * em) / np.sum(xm ** 2)
    print(f"   lm(y ~ x) with y = k x + c + noise has slope k {beta_e:+.5f} and intercept c "
          f"{e.mean() - beta_e * z[:100].mean():+.5f}; the plotted slope and intercept give k = "
          f"{b - beta_e:.4f} and c = {a - (e.mean() - beta_e * z[:100].mean()):.4f}. Residuals of lm() are "
          f"e - mean(e) {-beta_e:+.5f} (x - mean(x)): coefficients 1 and {-beta_e:.5f}, as fitted above.")

    print("3. Controls: other start positions of the same stream (0-3000).")
    best = []
    for s in range(0, 3001):
        best.append(abs(np.corrcoef(px, z[s:s + 100])[0, 1]))
    best = np.array(best)
    order = np.argsort(-best)
    print(f"   |correlation| of Predicted Values with 100 consecutive draws: {best[0]:.7f} at start 0; "
          f"highest at any other start: {best[order[1] if order[0] == 0 else order[0]]:.3f}.")
    cy = np.array([abs(np.corrcoef(py, z[s:s + 100])[0, 1]) for s in range(0, 3001)])
    o = np.argsort(-cy)
    print(f"   Residuals: {cy[100]:.4f} at start 100 (the noise draws; the rest is the x term), "
          f"highest at any other start: {cy[o[1] if o[0] == 100 else o[0]]:.3f}.")

    print("4. What the dots show.")
    print(f"   Plotted residuals: mean {py.mean():.5f}, correlation with Predicted Values "
          f"{np.corrcoef(px, py)[0, 1]:.5f} (both 0 for least-squares residuals), "
          f"range {py.min():.3f} to {py.max():.3f}; Predicted Values range {px.min():.3f} to {px.max():.3f}.")
    print(f"   100 dots; the paper's cohort is n = 527, split 369 (training) and 158 (test).")
    print(f"   {int(np.sum(np.abs(py) > 1))} of 100 residuals are larger than 1 in absolute value; a response "
          f"residual (outcome 0/1 minus a predicted probability) of a model of ICU-AW yes/no lies between -1 and 1.")

    print("5. The screen's replay kit.")
    kit = list(csv.DictReader(open(HERE / "rngdetect_replay_kit" / "published_values.csv", encoding="utf-8"))) \
        if (HERE / "rngdetect_replay_kit" / "published_values.csv").exists() else \
        list(csv.DictReader(open(HERE.parent / "forensic_review_rng" / "replay" / "published_values.csv", encoding="utf-8")))
    vals = np.array([float(r["published"]) for r in kit])
    found = sum(np.abs(xpt - v).min() < 0.001 for v in vals)
    print(f"   {found} of {len(vals)} kit values ({len(set(r['block'] for r in kit))} blocks, x coordinates in pt) "
          f"are x coordinates of dots extracted here.")

    print(f"\nAll 200 coordinates within {TOL} axis units: "
          f"{bool(np.all(np.abs(px - fitted) <= TOL) and np.all(np.abs(py - resid) <= TOL))}")


if __name__ == "__main__":
    main()
