# Regenerate the 100 dots of Supplementary Figure 1 ("Residuals vs Predicted Values") with R's own
# generator and lm(). Same recipe and tolerance as replay.py. Base R only; exits non-zero on any
# mismatch. Run: Rscript replay.R
csv <- "BMC-Neurology-2024-PMC11658462-10.1186--s12883-024-03981-w-residuals-vs-predicted-plot.csv"
TOL <- 0.002   # axis units; a dot position in a PDF has no printed digits (see replay.py)

set.seed(123)
x <- rnorm(100)
y <- 2 * x + rnorm(100)
model <- lm(y ~ x)

d <- read.csv(csv, stringsAsFactors = FALSE)
stopifnot(nrow(d) == 100)
dx <- d$predicted_value - fitted(model)[d$dot]
dy <- d$residual - residuals(model)[d$dot]
cat(sprintf("Predicted Values (x): %d of 100 dots within %g of fitted(lm(y ~ x)); largest |diff| %.5f\n",
            sum(abs(dx) <= TOL), TOL, max(abs(dx))))
cat(sprintf("Residuals (y):        %d of 100 dots within %g of residuals(lm(y ~ x)); largest |diff| %.5f\n",
            sum(abs(dy) <= TOL), TOL, max(abs(dy))))
cat(sprintf("lm(y ~ x) coefficients: intercept %.5f, slope %.5f\n", coef(model)[1], coef(model)[2]))
ok <- sum(abs(dx) <= TOL) + sum(abs(dy) <= TOL)
cat(sprintf("\n%d of 200 dot coordinates (100 dots, both axes) of Supplementary Figure 1 within %g axis units of set.seed(123) rnorm() and lm()\n",
            ok, TOL))
quit(status = if (ok == 200) 0 else 1)
