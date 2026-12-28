"""Automated tests for the standalone econometric analysis module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from econometrics import (
    EconometricValidationError,
    compute_descriptive_stats,
    compute_diagnostics,
    compute_pearson_correlations,
    fit_ols_models,
    generate_household_dataset,
    run_analysis,
    validate_inputs,
)


def test_dataset_reproducibility_and_shape() -> None:
    df1 = generate_household_dataset(n_obs=100, seed=42)
    df2 = generate_household_dataset(n_obs=100, seed=42)
    pd.testing.assert_frame_equal(df1, df2)
    assert df1.shape == (100, 4)
    assert list(df1.columns) == ["consumption", "income", "household_size", "age_head"]


def test_descriptive_stats_and_pearson_known_values() -> None:
    # Orthogonal predictors with known mean, std, and Pearson r = 0.
    df = pd.DataFrame(
        {
            "y": [2.0, 4.0, 6.0, 8.0],
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [1.0, -1.0, -1.0, 1.0],
        }
    )
    desc = compute_descriptive_stats(df)
    assert desc.loc["y", "mean"] == pytest.approx(5.0)
    assert desc.loc["x1", "std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))

    corr = compute_pearson_correlations(df)
    assert corr["r"].loc["y", "x1"] == pytest.approx(1.0)
    assert corr["p_value"].loc["y", "x1"] == pytest.approx(0.0, abs=1e-12)
    assert corr["r"].loc["x1", "x2"] == pytest.approx(0.0, abs=1e-12)
    assert corr["p_value"].loc["x1", "x2"] == pytest.approx(1.0, abs=1e-12)


class TestNoiselessCoefficientRecovery:
    """Tests for exact OLS coefficient recovery on noiseless data (no residual diagnostics)."""

    def test_exact_noiseless_recovery_and_fit_metrics(self) -> None:
        rng = np.random.default_rng(123)
        x1 = rng.normal(10.0, 3.0, size=50)
        x2 = rng.uniform(-5.0, 5.0, size=50)
        # Exact linear DGP: y = 5.0 + 2.0 * x1 - 3.0 * x2
        y = 5.0 + 2.0 * x1 - 3.0 * x2
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

        y_vec, x_df = validate_inputs(df, "y", ["x1", "x2"])
        ols = fit_ols_models(y_vec, x_df)

        for key in ("classical", "hc3"):
            summary = ols[key]
            assert summary.coefficients.loc["const", "coef"] == pytest.approx(5.0, abs=1e-10)
            assert summary.coefficients.loc["x1", "coef"] == pytest.approx(2.0, abs=1e-10)
            assert summary.coefficients.loc["x2", "coef"] == pytest.approx(-3.0, abs=1e-10)
            assert summary.rsquared == pytest.approx(1.0, abs=1e-12)
            assert summary.rsquared_adj == pytest.approx(1.0, abs=1e-12)
            assert summary.nobs == 50
            assert summary.df_resid == 47.0
            assert list(summary.coefficients.columns) == [
                "coef",
                "std_err",
                "t_stat",
                "p_value",
                "ci_lower",
                "ci_upper",
            ]


class TestResidualDiagnostics:
    """Tests for VIF, heteroskedasticity (BP/White), and normality (JB/Shapiro-Wilk) diagnostics."""

    def test_vif_orthogonal_vs_collinear(self) -> None:
        # Orthogonal features have VIF == 1.0
        x1 = np.array([1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 2.0, -2.0])
        x2 = np.array([1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
        y = 1.0 + 2.0 * x1 + 3.0 * x2 + np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.2, -0.2])
        df_orth = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
        res_orth = run_analysis(df_orth, target_col="y", feature_cols=["x1", "x2"])
        vif_orth = res_orth["diagnostics"]["vif"].set_index("feature")["vif"]
        assert vif_orth["x1"] == pytest.approx(1.0, abs=1e-10)
        assert vif_orth["x2"] == pytest.approx(1.0, abs=1e-10)

        # Near-collinear features have high VIF (> 10)
        rng = np.random.default_rng(7)
        base = rng.normal(0.0, 1.0, size=100)
        near_dup = base + rng.normal(0.0, 0.05, size=100)
        y_col = 2.0 * base + rng.normal(0.0, 1.0, size=100)
        df_col = pd.DataFrame({"y": y_col, "x1": base, "x2": near_dup})
        res_col = run_analysis(df_col, target_col="y", feature_cols=["x1", "x2"])
        vif_col = res_col["diagnostics"]["vif"].set_index("feature")["vif"]
        assert vif_col["x1"] > 10.0
        assert vif_col["x2"] > 10.0

    def test_heteroskedasticity_detected_and_hc3_differs_from_classical(self) -> None:
        rng = np.random.default_rng(99)
        n = 200
        x = np.linspace(1.0, 20.0, n)
        # Strong heteroskedastic variance proportional to x^2
        eps = rng.normal(0.0, 1.0, size=n) * (x ** 1.5)
        y = 3.0 + 1.5 * x + eps
        df = pd.DataFrame({"y": y, "x": x})

        res = run_analysis(df, target_col="y", feature_cols=["x"])
        bp = res["diagnostics"]["breusch_pagan"]
        wh = res["diagnostics"]["white"]
        assert bp["lm_pvalue"] < 0.01
        assert wh["lm_pvalue"] < 0.01

        se_classical = res["classical"].coefficients.loc["x", "std_err"]
        se_hc3 = res["hc3"].coefficients.loc["x", "std_err"]
        assert not np.isclose(se_classical, se_hc3, rtol=0.05)

    def test_non_normality_detected_by_jb_and_shapiro(self) -> None:
        rng = np.random.default_rng(2026)
        n = 150
        x = rng.normal(0.0, 1.0, size=n)
        # Strongly right-skewed exponential noise (centered)
        skewed_noise = rng.exponential(scale=2.0, size=n) - 2.0
        y = 1.0 + 2.0 * x + skewed_noise
        df = pd.DataFrame({"y": y, "x": x})

        res = run_analysis(df, target_col="y", feature_cols=["x"])
        jb = res["diagnostics"]["jarque_bera"]
        sw = res["diagnostics"]["shapiro_wilk"]
        assert jb["pvalue"] < 0.01
        assert sw["pvalue"] < 0.01


class TestInputValidation:
    """Tests for error handling on invalid inputs."""

    def test_missing_values_raise(self) -> None:
        df = generate_household_dataset(20, seed=42)
        df.loc[0, "income"] = np.nan
        with pytest.raises(EconometricValidationError, match="Missing"):
            validate_inputs(df, "consumption", ["income", "household_size", "age_head"])

    def test_non_finite_values_raise(self) -> None:
        df = generate_household_dataset(20, seed=42)
        df.loc[1, "consumption"] = np.inf
        with pytest.raises(EconometricValidationError, match="Non-finite"):
            validate_inputs(df, "consumption", ["income", "household_size", "age_head"])

    def test_constant_variable_raises(self) -> None:
        df = generate_household_dataset(20, seed=42)
        df["household_size"] = 3.0
        with pytest.raises(EconometricValidationError, match="Constant variable"):
            validate_inputs(df, "consumption", ["income", "household_size", "age_head"])

    def test_insufficient_observations_raise(self) -> None:
        df = generate_household_dataset(3, seed=42)
        with pytest.raises(EconometricValidationError, match="Insufficient observations"):
            validate_inputs(df, "consumption", ["income", "household_size", "age_head"])

    def test_perfect_multicollinearity_raises(self) -> None:
        df = generate_household_dataset(30, seed=42)
        df["income_copy"] = 2.0 * df["income"] + df["household_size"]
        with pytest.raises(EconometricValidationError, match="Perfect multicollinearity"):
            validate_inputs(df, "consumption", ["income", "household_size", "income_copy"])

    def test_empty_dataframe_raises(self) -> None:
        df = pd.DataFrame(columns=["consumption", "income"])
        with pytest.raises(EconometricValidationError, match="empty"):
            validate_inputs(df, "consumption", ["income"])


def test_end_to_end_default_pipeline() -> None:
    results = run_analysis()
    assert results["classical"].nobs == 100
    assert results["hc3"].nobs == 100
    assert np.isfinite(results["classical"].aic)
    assert np.isfinite(results["classical"].bic)
    assert results["diagnostics"]["vif"].shape == (3, 2)
