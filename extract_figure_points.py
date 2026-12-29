"""Read the plotted points of Supplementary Figure 1 ("Residuals vs Predicted Values") from
Supplementary Material 1 (sources/12883_2024_3981_MOESM1_ESM.pdf, page 1).

The figure is vector graphics. Each dot is a filled black circle drawn as four Bezier curves; its
centre is the midpoint of the circle's leftmost and rightmost (x) and top and bottom (y) points.
The axes are calibrated from the figure's own tick marks and tick labels (x: -5.0, -2.5, 0.0, 2.5;
y: -2 to 3), by a least-squares line through the ticks of each axis.

Writes
  BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot.csv
      dot (drawing order, 1-100), x_pt, y_pt (PDF page coordinates, y downwards),
      predicted_value (x axis "Predicted Values"), residual (y axis "Residuals")
  axes.csv   the tick marks used: axis, label, position_pt, fitted_pt, residual_pt
Needs PyMuPDF and NumPy.
"""
import csv
from pathlib import Path

import fitz
import numpy as np

import fetch_sources

fetch_sources.fetch()   # downloads what this script reads into sources/, if it is not there

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "12883_2024_3981_MOESM1_ESM.pdf"
NAME = "BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot"


def main():
    page = fitz.open(PDF)[0]
    drawings = page.get_drawings()
    spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]]

    # the plotting panel: the grey background rectangle (fill about 0.92)
    panel = [d for d in drawings if d["type"] == "f" and d.get("fill") and abs(d["fill"][0] - 0.922) < 0.01][0]["rect"]

    # dots: filled black circles (one line + four curves) inside the panel
    dots = []
    for d in drawings:
        items = d["items"]
        if d.get("fill") != (0.0, 0.0, 0.0) or [i[0] for i in items] != ["l", "c", "c", "c", "c"]:
            continue
        pts = np.array([[p.x, p.y] for it in items[1:] for p in (it[1], it[4])])
        cx = (pts[:, 0].min() + pts[:, 0].max()) / 2
        cy = (pts[:, 1].min() + pts[:, 1].max()) / 2
        if panel.contains(fitz.Point(cx, cy)):
            dots.append((cx, cy))

    # tick marks: short dark-grey strokes just outside the panel
    def label_near(x, y):
        best = min(spans, key=lambda s: (((s["bbox"][0] + s["bbox"][2]) / 2 - x) ** 2
                                         + ((s["bbox"][1] + s["bbox"][3]) / 2 - y) ** 2))
        return float(best["text"].strip())

    xt, yt = [], []
    for d in drawings:
        if d["type"] != "s" or d.get("color") is None or abs(d["color"][0] - 0.2) > 0.01:
            continue
        r = d["rect"]
        if r.width < 0.01 and r.y0 >= panel.y1 - 0.01:             # x tick below the panel
            xt.append((label_near(r.x0, r.y1 + 6), r.x0))
        elif r.height < 0.01 and r.x1 <= panel.x0 + 0.01:          # y tick left of the panel
            yt.append((label_near(r.x0 - 6, r.y0), r.y0))

    rows_ax = []
    calib = {}
    for axis, ticks in (("x", sorted(xt)), ("y", sorted(yt))):
        lab = np.array([t[0] for t in ticks])
        pos = np.array([t[1] for t in ticks])
        slope, icpt = np.polyfit(lab, pos, 1)                       # pt = icpt + slope * value
        calib[axis] = (icpt, slope)
        for l, p in zip(lab, pos):
            f = icpt + slope * l
            rows_ax.append({"axis": axis, "label": l, "position_pt": f"{p:.4f}",
                            "fitted_pt": f"{f:.4f}", "residual_pt": f"{p - f:.4f}"})

    with open(HERE / "axes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows_ax[0]))
        w.writeheader()
        w.writerows(rows_ax)

    out = []
    for k, (cx, cy) in enumerate(dots, start=1):
        px = (cx - calib["x"][0]) / calib["x"][1]
        py = (cy - calib["y"][0]) / calib["y"][1]
        out.append({"dot": k, "x_pt": f"{cx:.4f}", "y_pt": f"{cy:.4f}",
                    "predicted_value": f"{px:.5f}", "residual": f"{py:.5f}"})
    with open(HERE / f"{NAME}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} dots; x ticks {sorted(t[0] for t in xt)}; y ticks {sorted(t[0] for t in yt)}")
    print(f"x: {calib['x'][1]:.4f} pt per unit; y: {calib['y'][1]:.4f} pt per unit; "
          f"largest tick residual {max(abs(float(r['residual_pt'])) for r in rows_ax):.4f} pt")


if __name__ == "__main__":
    main()
