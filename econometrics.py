"""Standalone econometric analysis module for household consumption modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera


class EconometricValidationError(ValueError):
    """Raised when input data fails econometric validation checks."""


@dataclass(frozen=True)
class RegressionSummary:
    """Structured summary of an estimated OLS regression model."""

    cov_type: str
    coefficients: pd.DataFrame
    rsquared: float
    rsquared_adj: float
    f_statistic: float
    f_pvalue: float
    aic: float
    bic: float
    nobs: int
    df_resid: float


def generate_household_dataset(n_obs: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic household consumption dataset."""
    if n_obs < 1:
        raise EconometricValidationError("n_obs must be a positive integer.")

    rng = np.random.default_rng(seed)
    income = np.clip(rng.normal(loc=60.0, scale=15.0, size=n_obs), 15.0, None)
    household_size = rng.integers(1, 6, size=n_obs).astype(float)
    age_head = rng.integers(22, 70, size=n_obs).astype(float)
    noise = rng.normal(loc=0.0, scale=4.0, size=n_obs)

    consumption = 12.0 + 0.65 * income + 2.8 * household_size - 0.08 * age_head + noise

    return pd.DataFrame(
        {
            "consumption": consumption,
            "income": income,
            "household_size": household_size,
            "age_head": age_head,
        }
    )


def validate_inputs(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
) -> tuple[pd.Series, pd.DataFrame]:
    """Validate input DataFrame for missing values, constants, sample size, and multicollinearity."""
    if not isinstance(df, pd.DataFrame):
        raise EconometricValidationError("Input data must be a pandas DataFrame.")
    if df.empty:
        raise EconometricValidationError("Input DataFrame is empty.")
    if not feature_cols:
        raise EconometricValidationError("At least one feature column must be specified.")
    if target_col in feature_cols:
        raise EconometricValidationError("Target column cannot also be a feature column.")

    required_cols = [target_col, *feature_cols]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise EconometricValidationError(f"Missing required columns: {missing_cols}")

    subset = df[required_cols].copy()
    for col in required_cols:
        if not pd.api.types.is_numeric_dtype(subset[col]):
            raise EconometricValidationError(f"Column '{col}' must be numeric.")

    if subset.isna().any().any():
        bad_cols = subset.columns[subset.isna().any()].tolist()
        raise EconometricValidationError(f"Missing (NaN) values detected in columns: {bad_cols}")

    values = subset.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise EconometricValidationError("Non-finite (inf/-inf) values detected in input data.")

    for col in required_cols:
        if subset[col].nunique(dropna=False) <= 1 or np.isclose(subset[col].std(ddof=0), 0.0, atol=1e-12):
            raise EconometricValidationError(f"Constant variable detected: '{col}' has zero variance.")

    n_obs = len(subset)
    n_features = len(feature_cols)
    # Require at least k + 2 observations for positive residual degrees of freedom and n >= 3 for Shapiro-Wilk.
    min_obs = max(n_features + 2, 3)
    if n_obs < min_obs:
        raise EconometricValidationError(
            f"Insufficient observations: got {n_obs}, require at least {min_obs} for {n_features} features."
        )

    y = subset[target_col].astype(float)
    x_df = subset[feature_cols].astype(float)
    x_with_const = sm.add_constant(x_df, has_constant="add").to_numpy(dtype=float)
    if np.linalg.matrix_rank(x_with_const) < x_with_const.shape[1]:
        raise EconometricValidationError("Perfect multicollinearity detected in design matrix.")

    return y, x_df


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for all numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    summary = numeric_df.describe().T
    summary["skewness"] = numeric_df.skew()
    summary["kurtosis"] = numeric_df.kurtosis()
    return summary


def compute_pearson_correlations(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute Pearson correlation matrix and associated two-sided p-values."""
    numeric_df = df.select_dtypes(include=[np.number])
    cols = numeric_df.columns.tolist()
    r_mat = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols, dtype=float)
    p_mat = pd.DataFrame(np.zeros((len(cols), len(cols))), index=cols, columns=cols, dtype=float)

    for i, col_i in enumerate(cols):
        for j in range(i + 1, len(cols)):
            col_j = cols[j]
            r_val, p_val = stats.pearsonr(numeric_df[col_i], numeric_df[col_j])
            r_mat.loc[col_i, col_j] = r_val
            r_mat.loc[col_j, col_i] = r_val
            p_mat.loc[col_i, col_j] = p_val
            p_mat.loc[col_j, col_i] = p_val

    return {"r": r_mat, "p_value": p_mat}


def _extract_regression_summary(result: Any, cov_type: str) -> RegressionSummary:
    """Extract standardized coefficient table and fit statistics from a statsmodels result."""
    conf_int = result.conf_int()
    coef_table = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "t_stat": result.tvalues,
            "p_value": result.pvalues,
            "ci_lower": conf_int[0],
            "ci_upper": conf_int[1],
        }
    )
    return RegressionSummary(
        cov_type=cov_type,
        coefficients=coef_table,
        rsquared=float(result.rsquared),
        rsquared_adj=float(result.rsquared_adj),
        f_statistic=float(result.fvalue),
        f_pvalue=float(result.f_pvalue),
        aic=float(result.aic),
        bic=float(result.bic),
        nobs=int(result.nobs),
        df_resid=float(result.df_resid),
    )


def fit_ols_models(y: pd.Series, x_df: pd.DataFrame) -> dict[str, Any]:
    """Fit OLS regression with classical and HC3 robust standard errors."""
    x_design = sm.add_constant(x_df, has_constant="add")
    classical_res = sm.OLS(y, x_design).fit()
    hc3_res = sm.OLS(y, x_design).fit(cov_type="HC3")

    return {
        "classical": _extract_regression_summary(classical_res, "nonrobust"),
        "hc3": _extract_regression_summary(hc3_res, "HC3"),
        "_classical_result": classical_res,
        "_x_design": x_design,
    }


def compute_diagnostics(classical_result: Any, x_design: pd.DataFrame) -> dict[str, Any]:
    """Compute VIF, Breusch-Pagan, White, Jarque-Bera, and Shapiro-Wilk diagnostics."""
    x_arr = x_design.to_numpy(dtype=float)
    feature_names = [col for col in x_design.columns if col != "const"]
    vif_rows = []
    for idx, col in enumerate(x_design.columns):
        if col == "const":
            continue
        vif_rows.append({"feature": col, "vif": float(variance_inflation_factor(x_arr, idx))})
    vif_df = pd.DataFrame(vif_rows) if vif_rows else pd.DataFrame(columns=["feature", "vif"])

    resid = np.asarray(classical_result.resid, dtype=float)
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(resid, x_arr)
    w_lm, w_lm_p, w_f, w_f_p = het_white(resid, x_arr)
    jb_stat, jb_p, jb_skew, jb_kurt = jarque_bera(resid)
    sw_stat, sw_p = stats.shapiro(resid)

    return {
        "vif": vif_df,
        "breusch_pagan": {
            "lm_stat": float(bp_lm),
            "lm_pvalue": float(bp_lm_p),
            "f_stat": float(bp_f),
            "f_pvalue": float(bp_f_p),
        },
        "white": {
            "lm_stat": float(w_lm),
            "lm_pvalue": float(w_lm_p),
            "f_stat": float(w_f),
            "f_pvalue": float(w_f_p),
        },
        "jarque_bera": {
            "statistic": float(jb_stat),
            "pvalue": float(jb_p),
            "skewness": float(jb_skew),
            "kurtosis": float(jb_kurt),
        },
        "shapiro_wilk": {
            "statistic": float(sw_stat),
            "pvalue": float(sw_p),
        },
    }


def run_analysis(
    df: pd.DataFrame | None = None,
    target_col: str = "consumption",
    feature_cols: list[str] | None = None,
    n_obs: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full econometric analysis pipeline."""
    if df is None:
        df = generate_household_dataset(n_obs=n_obs, seed=seed)
    if feature_cols is None:
        feature_cols = ["income", "household_size", "age_head"]

    y, x_df = validate_inputs(df, target_col=target_col, feature_cols=feature_cols)
    descriptive = compute_descriptive_stats(df[[target_col, *feature_cols]])
    correlations = compute_pearson_correlations(df[[target_col, *feature_cols]])
    ols_models = fit_ols_models(y, x_df)
    diagnostics = compute_diagnostics(ols_models["_classical_result"], ols_models["_x_design"])

    return {
        "dataset": df,
        "descriptive_stats": descriptive,
        "correlations": correlations,
        "classical": ols_models["classical"],
        "hc3": ols_models["hc3"],
        "diagnostics": diagnostics,
    }


def format_report(results: dict[str, Any]) -> str:
    """Format analysis results into a concise human-readable report."""
    lines: list[str] = []
    lines.append("=== DESCRIPTIVE STATISTICS ===")
    lines.append(results["descriptive_stats"].round(4).to_string())
    lines.append("\n=== PEARSON CORRELATIONS (r) ===")
    lines.append(results["correlations"]["r"].round(4).to_string())
    lines.append("\n=== PEARSON CORRELATIONS (p-values) ===")
    lines.append(results["correlations"]["p_value"].round(4).to_string())

    for key, label in [("classical", "OLS (CLASSICAL SE)"), ("hc3", "OLS (HC3 ROBUST SE)")]:
        summary: RegressionSummary = results[key]
        lines.append(f"\n=== {label} ===")
        lines.append(summary.coefficients.round(4).to_string())
        lines.append(
            f"R2={summary.rsquared:.4f} | Adj_R2={summary.rsquared_adj:.4f} | "
            f"F={summary.f_statistic:.4f} (p={summary.f_pvalue:.4g}) | "
            f"AIC={summary.aic:.4f} | BIC={summary.bic:.4f} | n={summary.nobs}"
        )

    diag = results["diagnostics"]
    lines.append("\n=== DIAGNOSTIC TESTS ===")
    lines.append("VIF:")
    lines.append(diag["vif"].round(4).to_string(index=False))
    bp = diag["breusch_pagan"]
    wh = diag["white"]
    jb = diag["jarque_bera"]
    sw = diag["shapiro_wilk"]
    lines.append(f"Breusch-Pagan: LM={bp['lm_stat']:.4f} (p={bp['lm_pvalue']:.4f}), F={bp['f_stat']:.4f} (p={bp['f_pvalue']:.4f})")
    lines.append(f"White:         LM={wh['lm_stat']:.4f} (p={wh['lm_pvalue']:.4f}), F={wh['f_stat']:.4f} (p={wh['f_pvalue']:.4f})")
    lines.append(f"Jarque-Bera:   JB={jb['statistic']:.4f} (p={jb['pvalue']:.4f}), skew={jb['skewness']:.4f}, kurt={jb['kurtosis']:.4f}")
    lines.append(f"Shapiro-Wilk:  W={sw['statistic']:.4f} (p={sw['pvalue']:.4f})")
    return "\n".join(lines)


if __name__ == "__main__":
    analysis_results = run_analysis()
    print(format_report(analysis_results))
