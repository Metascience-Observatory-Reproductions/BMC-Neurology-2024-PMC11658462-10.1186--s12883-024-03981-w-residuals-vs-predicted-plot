"""Draw Supplementary Figure 1 ("Residuals vs Predicted Values") next to the generated values.

The article and its supplement are CC BY-NC-ND 4.0, which does not allow sharing adapted material.
The committed image therefore does not draw on the published figure:
  - left: the figure as published (page 1 of Supplementary Material 1), unmodified;
  - right: a replot in the same page coordinates, made from the dot positions measured in the PDF
    (extract_figure_points.py) and the figure's own tick marks (axes.csv), with
      a red ring at every published dot that replay.py reproduces,
      a black + at the generated value (fitted and residual of lm(y ~ x)), converted to page
      coordinates with the same tick calibration,
      a grey ring at any published dot that is not reproduced (none here).
Writes overlays/figure_S1_overlay.png, and, for local reference only, the same markers drawn on the
published figure in sources/overlays_local/figure_S1_overlay_on_published.png (not committed).
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import DATA, TOL

import fetch_sources

fetch_sources.fetch()   # downloads what this script reads into sources/, if it is not there

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "12883_2024_3981_MOESM1_ESM.pdf"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
CLIP = fitz.Rect(88, 118, 508, 538)   # the whole figure: title, panel, tick labels and axis titles
RED, GREY = "#d62728", "0.55"


def main():
    OUT.mkdir(exist_ok=True)
    cmp_ = {r["dot"]: r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
    ax_rows = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    cal = {}
    for a in ("x", "y"):
        lab = [float(r["label"]) for r in ax_rows if r["axis"] == a]
        pos = [float(r["position_pt"]) for r in ax_rows if r["axis"] == a]
        cal[a] = np.polyfit(lab, pos, 1)                         # pt = slope * value + intercept
    dots = []
    for r in csv.DictReader(open(DATA, encoding="utf-8")):
        c = cmp_[r["dot"]]
        gx, gy = float(c["predicted_value_generated"]), float(c["residual_generated"])
        ok = (abs(float(c["predicted_value_published"]) - gx) <= TOL
              and abs(float(c["residual_published"]) - gy) <= TOL)
        dots.append({"x": float(r["x_pt"]), "y": float(r["y_pt"]), "ok": ok,
                     "gx": np.polyval(cal["x"], gx), "gy": np.polyval(cal["y"], gy),
                     "d": max(abs(float(c["predicted_value_diff"])), abs(float(c["residual_diff"])))})
    rep = [d for d in dots if d["ok"]]
    other = [d for d in dots if not d["ok"]]

    page = fitz.open(PDF)[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=CLIP)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    ext = [CLIP.x0, CLIP.x1, CLIP.y1, CLIP.y0]
    title = (f"Supplementary Figure 1: {len(rep)} of {len(dots)} dots reproduced by "
             f"R set.seed(123); x <- rnorm(100); y <- 2*x + rnorm(100); lm(y ~ x)")

    def markers(ax):
        ax.scatter([d["x"] for d in other], [d["y"] for d in other], s=34, facecolors="none",
                   edgecolors=GREY, linewidths=0.8)
        ax.scatter([d["x"] for d in rep], [d["y"] for d in rep], s=34, facecolors="none",
                   edgecolors=RED, linewidths=0.8)
        ax.scatter([d["gx"] for d in rep], [d["gy"] for d in rep], s=18, marker="+", color="black",
                   linewidths=0.7)
        ax.text(CLIP.x1 - 150, np.polyval(cal["y"], 3.35),
                "x: fitted(lm(y ~ x)), x = draws 0-99\ny: residuals(lm(y ~ x)), y = 2x + draws 100-199\n"
                "fitted = -0.1028 + 1.9475 x",
                fontsize=6.5, color=RED, va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=0.5, alpha=0.92))

    def replot(ax):
        """The figure's frame rebuilt from axes.csv, with the measured dots; no published pixels."""
        xl = [float(r["position_pt"]) for r in ax_rows if r["axis"] == "x"]
        yl = [float(r["position_pt"]) for r in ax_rows if r["axis"] == "y"]
        p0x, p1x = np.polyval(cal["x"], -5.04), np.polyval(cal["x"], 4.59)
        p0y, p1y = np.polyval(cal["y"], -2.17), np.polyval(cal["y"], 3.55)   # the published panel edges
        ax.add_patch(plt.Rectangle((p0x, p1y), p1x - p0x, p0y - p1y, fc="#ebebeb", ec="none", zorder=0))
        for v in xl:
            ax.plot([v, v], [p0y, p1y], color="white", lw=1.0, zorder=0.5)
        for v in yl:
            ax.plot([p0x, p1x], [v, v], color="white", lw=1.0, zorder=0.5)
        for r in ax_rows:
            p = float(r["position_pt"])
            if r["axis"] == "x":
                ax.text(p, p0y + 7, f"{float(r['label']):.1f}", ha="center", va="top", fontsize=7)
            else:
                ax.text(p0x - 4, p, f"{float(r['label']):g}", ha="right", va="center", fontsize=7)
        ax.plot([p0x, p1x], [np.polyval(cal["y"], 0)] * 2, color="red", lw=0.8, zorder=0.6)
        ax.scatter([d["x"] for d in dots], [d["y"] for d in dots], s=7, color="black", zorder=1)
        ax.text((p0x + p1x) / 2, p0y + 14, "Predicted Values", ha="center", va="top", fontsize=8)
        ax.text(p0x - 20, (p0y + p1y) / 2, "Residuals", rotation=90, ha="right", va="center", fontsize=8)

    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value (fitted, residual)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=GREY, label="published dot, not reproduced"),
    ]
    worst = max(d["d"] for d in rep)

    def figure(right_on_published):
        fig, axes = plt.subplots(1, 2, figsize=(14, 7.6), dpi=200)
        for ax in axes:
            ax.set_xlim(CLIP.x0, CLIP.x1)
            ax.set_ylim(CLIP.y1, CLIP.y0)
            ax.set_aspect("equal")
            ax.axis("off")
        axes[0].imshow(img, extent=ext, interpolation="lanczos")
        axes[0].set_title("Supplementary Figure 1 as published (unmodified)", fontsize=10)
        if right_on_published:
            axes[1].imshow(img, extent=ext, interpolation="lanczos")
            axes[1].set_title("same figure, markers added", fontsize=10)
        else:
            replot(axes[1])
            axes[1].set_title("replotted from the dot positions measured in the PDF", fontsize=10)
        markers(axes[1])
        fig.suptitle(title, fontsize=10.5)
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False,
                   bbox_to_anchor=(0.5, 0.035))
        fig.text(0.5, 0.015, f"max |published - generated| in this figure: {worst:.5f} axis units "
                 f"(tolerance {TOL})", ha="center", fontsize=8, color="0.3")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.03)
        return fig

    fig = figure(False)
    fig.savefig(OUT / "figure_S1_overlay.png")
    plt.close(fig)
    loc = HERE / "sources" / "overlays_local"
    loc.mkdir(exist_ok=True)
    fig = figure(True)
    fig.savefig(loc / "figure_S1_overlay_on_published.png")
    plt.close(fig)
    print(f"wrote overlays/figure_S1_overlay.png ({len(rep)} of {len(dots)} dots reproduced) "
          f"and sources/overlays_local/figure_S1_overlay_on_published.png")


if __name__ == "__main__":
    main()
