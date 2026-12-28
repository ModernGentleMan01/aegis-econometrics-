# AEGIS Econometrics

A small Python toolkit for reproducible cross-sectional econometrics and teaching. It wraps NumPy, pandas, SciPy and statsmodels rather than implementing a new statistical engine. This is an early independent project, not the private AEGIS application.

## Quick start

Requires Python 3.11 or later. Install dependencies with `python -m pip install -r requirements.txt`, run the synthetic example with `python econometrics.py`, and run tests with `python -m pytest -q`.

```python
from econometrics import run_analysis, format_report
print(format_report(run_analysis()))
```

For your own numeric pandas DataFrame, use `run_analysis(df, target_col="y", feature_cols=["x1", "x2"])`.

## Features

Descriptive statistics, Pearson correlations, OLS with classical and HC3 standard errors, confidence intervals, VIF, Breusch-Pagan, White, Jarque-Bera and Shapiro-Wilk diagnostics. Input validation rejects missing/nonfinite data, constant variables and rank-deficient designs.

## Limitations

This initial release is intended for educational cross-sectional analysis, not causal inference or production-critical decisions. Time series, panel models and instrumental variables are not supported. White tests require sufficient auxiliary regression degrees of freedom; small or degenerate samples can yield undefined diagnostic statistics. HC3 inference follows statsmodels defaults. Shapiro-Wilk p-values may be inaccurate above 5,000 observations. Synthetic data is not empirical evidence. No external adoption is claimed.

## Contributing

See CONTRIBUTING.md. Proposed licence: MIT, subject to the maintainer confirming rights before publication.
