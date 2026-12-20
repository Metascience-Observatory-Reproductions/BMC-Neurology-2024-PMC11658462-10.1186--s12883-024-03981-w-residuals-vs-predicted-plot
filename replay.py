"""Regenerate the 100 dots of Supplementary Figure 1 ("Residuals vs Predicted Values") with R's
set.seed(123); rnorm(), and compare them with the dots plotted in the published figure.

Paper: Guo Y, Shan W, Xiang J. "Predictive modeling of ICU-AW inflammatory factors based on machine
learning". BMC Neurology 24, 483 (2024). https://doi.org/10.1186/s12883-024-03981-w

The published values are the positions of the 100 dots in Supplementary Figure 1 of Supplementary
Material 1, read from the PDF's vector graphics and converted to axis units with the figure's own
tick marks by extract_figure_points.py (the CSV next to this script). The recipe is:

    set.seed(123)
    x <- rnorm(100)               # draws 0-99
    y <- 2 * x + rnorm(100)       # draws 100-199
    model <- lm(y ~ x)
    Predicted Values (x axis) = fitted(model)
    Residuals        (y axis) = residuals(model)

A dot position has no printed digits. The tick marks themselves deviate from a straight-line
calibration by up to 0.032 pt (axes.csv), i.e. 0.0008 units on the x axis and 0.0005 units on the
y axis. The comparison uses TOL = 0.002 axis units (0.08 pt on the x axis, 0.13 pt on the y axis,
under 5% of the 3.2 pt dot diameter).

R's generator is implemented from its documented algorithm (set.seed scrambling, Mersenne Twister,
two uniforms per normal, Wichura's AS241 inverse normal); `Rscript replay.R` gives the same numbers
from R itself.

Run:  python replay.py     (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot.csv"
TOL = 0.002           # axis units; see the docstring


# ---------------------------------------------------------------- R's RNG, in NumPy -------
def r_set_seed(seed):
    """R's set.seed(seed) for the default Mersenne-Twister: scramble, then load the state."""
    s = seed & 0xFFFFFFFF
    for _ in range(50):
        s = (69069 * s + 1) & 0xFFFFFFFF
    words = []
    for _ in range(625):
        s = (69069 * s + 1) & 0xFFFFFFFF
        words.append(s)
    key = np.array(words[1:], dtype=np.uint32)   # words[0] is R's dummy[0] (mti), reset to 624
    rs = np.random.RandomState()
    rs.set_state(("MT19937", key, 624, 0, 0.0))
    return rs


def unif_rand(rs, n):
    """n uniforms in (0, 1) as R's unif_rand(): 32-bit word * 2^-32, nudged off 0 and 1."""
    w = rs.randint(0, 2**32, size=n, dtype=np.uint32).astype(np.float64)
    u = w * 2.3283064365386963e-10
    i32 = 2.328306437080797e-10
    return np.where(u <= 0.0, 0.5 * i32, np.where(1.0 - u <= 0.0, 1.0 - 0.5 * i32, u))


def _poly(coefs, x):
    r = 0.0
    for c in reversed(coefs):
        r = r * x + c
    return r


def qnorm(p):
    """Wichura's AS241 (PPND16), as in R's qnorm()."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * _poly([3.3871328727963666080, 1.3314166789178437745e+2, 1.9715909503065514427e+3,
                          1.3731693765509461125e+4, 4.5921953931549871457e+4, 6.7265770927008700853e+4,
                          3.3430575583588128105e+4, 2.5090809287301226727e+3], r) / \
            _poly([1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2, 5.3941960214247511077e+3,
                   2.1213794301586595867e+4, 3.9307895800092710610e+4, 2.8729085735721942674e+4,
                   5.2264952788528545610e+3], r)
    r = p if q < 0 else 1.0 - p
    r = np.sqrt(-np.log(r))
    if r <= 5.0:
        r -= 1.6
        val = _poly([1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550,
                     3.64784832476320460504, 1.27045825245236838258, 2.41780725177450611770e-1,
                     2.27238449892691845833e-2, 7.74545014278341407640e-4], r) / \
            _poly([1.0, 2.05319162663775882187, 1.67638483018380384940, 6.89767334985100004550e-1,
                   1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4,
                   1.05075007164441684324e-9], r)
    else:
        r -= 5.0
        val = _poly([6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580,
                     2.96560571828504891230e-1, 2.65321895265761230930e-2, 1.24266094738807843860e-3,
                     2.71155556874348757815e-5, 2.01033439929228813265e-7], r) / \
            _poly([1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
                   7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7,
                   2.04426310338993978564e-15], r)
    return -val if q < 0 else val


def rnorm_std(rs, n):
    """n standard normals as R's default 'Inversion': two uniforms per normal."""
    big = 134217728.0
    out = np.empty(n)
    for k in range(n):
        u1, u2 = unif_rand(rs, 2)
        u = float(int(big * u1)) + u2
        out[k] = qnorm(u / big)
    return out


# ---------------------------------------------------------------- the recipe ---------------
def generate():
    rs = r_set_seed(123)
    x = rnorm_std(rs, 100)                  # x <- rnorm(100)
    y = 2.0 * x + rnorm_std(rs, 100)        # y <- 2 * x + rnorm(100)
    # lm(y ~ x): ordinary least squares
    b1 = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b0 = y.mean() - b1 * x.mean()
    fitted = b0 + b1 * x
    resid = y - fitted
    return fitted, resid


def main():
    fitted, resid = generate()
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert len(rows) == 100
    out, ok, worst = [], [0, 0], [0.0, 0.0]
    for r in rows:
        k = int(r["dot"]) - 1                       # dot k is row k of the data (drawing order)
        rec = {"dot": r["dot"], "draw_x": k, "draw_noise": 100 + k}
        for j, (col, gen) in enumerate((("predicted_value", fitted[k]), ("residual", resid[k]))):
            pub = float(r[col])
            d = pub - float(gen)
            ok[j] += abs(d) <= TOL
            worst[j] = max(worst[j], abs(d))
            rec.update({f"{col}_published": r[col], f"{col}_generated": repr(float(gen)),
                        f"{col}_diff": "0" if d == 0 else f"{d:.2e}"})
        out.append(rec)
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"Predicted Values (x): {ok[0]} of 100 dots within {TOL} of fitted(lm(y ~ x)); largest |diff| {worst[0]:.5f}")
    print(f"Residuals (y):        {ok[1]} of 100 dots within {TOL} of residuals(lm(y ~ x)); largest |diff| {worst[1]:.5f}")
    n_ok = sum(ok)
    print(f"\n{n_ok} of 200 dot coordinates (100 dots, both axes) of Supplementary Figure 1 within {TOL} "
          f"axis units of set.seed(123) rnorm() and lm()")
    sys.exit(0 if n_ok == 200 else 1)


if __name__ == "__main__":
    main()
