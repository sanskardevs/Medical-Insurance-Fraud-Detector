"""Patsy design construction and Statsmodels billed-charge regression."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from patsy import build_design_matrices, dmatrices
from scipy.stats import chi2
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence
from threadpoolctl import threadpool_limits


REQUIRED_CHARGE_FORMULA = "billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity"
FORMULA_COLUMNS = ("billed_amt", "specialty", "cpt_code", "patient_complexity")


@dataclass
class PatsyDesign:
    train_frame: pd.DataFrame
    y_train: pd.DataFrame
    X_train: pd.DataFrame
    design_info: Any
    schema: dict[str, Any]
    metadata: dict[str, Any]


@dataclass
class ChargeOLSFit:
    result: Any
    design: PatsyDesign
    robust_result: Any
    training_predictions: pd.DataFrame
    metadata: dict[str, Any]


def prepare_charge_frame(lines: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate the exact Unit II variables and point-in-time complexity feature."""
    missing = sorted(set(FORMULA_COLUMNS) - set(lines.columns))
    if missing:
        raise ValueError(f"Required formula fields are missing: {missing}")
    frame = lines.copy()
    before = len(frame)
    if {"service_date", "complexity_feature_asof"}.issubset(frame.columns):
        service_date = pd.to_datetime(frame["service_date"], errors="coerce")
        feature_asof = pd.to_datetime(frame["complexity_feature_asof"], errors="coerce")
        invalid_asof = feature_asof.isna() | service_date.isna() | (feature_asof >= service_date)
        if invalid_asof.any():
            raise ValueError(f"Patient complexity is not known strictly before service on {int(invalid_asof.sum())} Track C lines.")
    for column in ("billed_amt", "patient_complexity"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["specialty"] = frame["specialty"].astype("string")
    frame["cpt_code"] = frame["cpt_code"].astype("string")
    needed = list(FORMULA_COLUMNS)
    valid = frame[needed].notna().all(axis=1) & np.isfinite(frame["billed_amt"]) & np.isfinite(frame["patient_complexity"])
    result = frame.loc[valid].copy()
    result["specialty"] = result["specialty"].astype(str)
    result["cpt_code"] = result["cpt_code"].astype(str)
    if result.empty:
        raise ValueError("No complete rows remain for the required billed-charge formula.")
    return result, {
        "input_rows": int(before),
        "complete_model_rows": int(len(result)),
        "excluded_missing_or_invalid_rows": int(before - len(result)),
        "missing_data_policy": "exclude rows missing any required formula variable; no held-out imputation or hidden-label filtering",
        "complexity_asof_check": "every modeled row has complexity_feature_asof strictly before service_date",
    }


def create_training_design(lines: pd.DataFrame) -> PatsyDesign:
    """Build the exact formula matrix and freeze training categorical levels."""
    train_frame, handling = prepare_charge_frame(lines)
    specialty_levels = sorted(train_frame["specialty"].unique().tolist())
    code_levels = sorted(train_frame["cpt_code"].unique().tolist())
    train_frame["specialty"] = pd.Categorical(train_frame["specialty"], categories=specialty_levels, ordered=False)
    train_frame["cpt_code"] = pd.Categorical(train_frame["cpt_code"], categories=code_levels, ordered=False)
    y_train, X_train = dmatrices(
        REQUIRED_CHARGE_FORMULA,
        train_frame,
        return_type="dataframe",
        NA_action="raise",
    )
    observed_pairs = sorted({(str(a), str(b)) for a, b in zip(train_frame["specialty"], train_frame["cpt_code"])})
    columns = X_train.columns.astype(str).tolist()
    interaction_columns = [name for name in columns if ":" in name]
    all_combinations = len(specialty_levels) * len(code_levels)
    metadata = {
        **handling,
        "formula": REQUIRED_CHARGE_FORMULA,
        "training_rows": int(len(X_train)),
        "matrix_rows": int(X_train.shape[0]),
        "matrix_columns": int(X_train.shape[1]),
        "feature_names": columns,
        "categorical_levels": {"specialty": specialty_levels, "cpt_code": code_levels},
        "categorical_level_counts": {"specialty": len(specialty_levels), "cpt_code": len(code_levels)},
        "contrast_coding": "Patsy default Treatment contrasts with alphabetically first training level as the reference for each C() factor",
        "intercept_present": "Intercept" in columns,
        "interaction_column_count": len(interaction_columns),
        "interaction_columns": interaction_columns,
        "observed_training_specialty_code_pairs": len(observed_pairs),
        "possible_training_level_combinations": all_combinations,
        "training_pair_coverage_fraction": len(observed_pairs) / all_combinations if all_combinations else 0.0,
        "observed_training_pairs": [list(pair) for pair in observed_pairs],
        "formula_variables_grain": "one synthetic submitted claim line per observation",
        "code_status": "fictional DEMO codes; not licensed CPT/HCPCS",
    }
    return PatsyDesign(train_frame, y_train, X_train, X_train.design_info,
                       {"specialty_levels": specialty_levels, "cpt_code_levels": code_levels,
                        "specialty_reference": specialty_levels[0], "cpt_code_reference": code_levels[0],
                        "formula": REQUIRED_CHARGE_FORMULA, "feature_names": columns,
                        "observed_pairs": [list(pair) for pair in observed_pairs]}, metadata)


def build_heldout_design(
    lines: pd.DataFrame,
    design_info: Any,
    schema: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Use training design_info for held-out rows and flag unseen categories/pairs."""
    frame, handling = prepare_charge_frame(lines)
    specialty_levels = set(schema["specialty_levels"])
    code_levels = set(schema["cpt_code_levels"])
    known_categories = frame["specialty"].isin(specialty_levels) & frame["cpt_code"].isin(code_levels)
    category_unknown = ~known_categories
    observed_pairs = {tuple(pair) for pair in schema["observed_pairs"]}
    frame["_combination_seen_in_training"] = [
        (str(s), str(c)) in observed_pairs if known else False
        for s, c, known in zip(frame["specialty"], frame["cpt_code"], known_categories)
    ]
    scored = frame.loc[known_categories].copy()
    scored["specialty"] = pd.Categorical(scored["specialty"], categories=schema["specialty_levels"], ordered=False)
    scored["cpt_code"] = pd.Categorical(scored["cpt_code"], categories=schema["cpt_code_levels"], ordered=False)
    if len(scored):
        X = build_design_matrices([design_info], scored, return_type="dataframe", NA_action="raise")[0]
        X = X.reindex(columns=schema["feature_names"], fill_value=0.0)
    else:
        X = pd.DataFrame(columns=schema["feature_names"], index=scored.index, dtype=float)
    scored["_prediction_status"] = np.where(
        scored["_combination_seen_in_training"], "SUPPORTED_TRAINING_COMBINATION", "UNSEEN_TRAINING_SPECIALTY_CODE_COMBINATION"
    )
    status = pd.Series(index=frame.index, dtype="object")
    status.loc[category_unknown] = "UNKNOWN_CATEGORY_UNSCORABLE"
    status.loc[scored.index] = scored["_prediction_status"]
    return scored, status, X, {
        **handling,
        "heldout_rows": int(len(frame)),
        "scorable_known_category_rows": int(len(scored)),
        "unknown_category_rows": int(category_unknown.sum()),
        "unseen_specialty_code_combination_rows": int((~scored["_combination_seen_in_training"]).sum()),
        "unsupported_pair_policy": "prediction is produced using the frozen design but excluded from primary regression metrics and explicitly flagged",
    }


def fit_charge_ols(
    train_lines: pd.DataFrame,
    *,
    thread_limit: int = 2,
) -> ChargeOLSFit:
    """Fit full supplied training design, HC3 covariance and training influence diagnostics."""
    design = create_training_design(train_lines)
    n, p = design.X_train.shape
    dense_bytes = int(n * p * np.dtype(np.float64).itemsize)
    metadata = {
        **design.metadata,
        "dense_design_matrix_estimated_bytes": dense_bytes,
        "estimated_peak_working_bytes_at_3x_design": dense_bytes * 3,
        "fit_method": "Statsmodels OLS pseudoinverse using the numerical SVD path",
        "thread_limit": int(thread_limit),
        "training_sampling": "none; all eligible chronological training lines are used",
    }
    start = time.perf_counter()
    with threadpool_limits(limits=thread_limit):
        # Statsmodels' QR path computes an additional dense pseudoinverse for
        # influence diagnostics. The default SVD pseudoinverse path avoids that
        # duplicate factorization and matches the reference OLS API.
        result = sm.OLS(design.y_train, design.X_train, missing="raise").fit(method="pinv")
        robust_result = result.get_robustcov_results(cov_type="HC3")
        influence = OLSInfluence(result)
        studentized = np.asarray(influence.resid_studentized_internal, dtype=np.float64)
    elapsed = time.perf_counter() - start
    residual_scale = math.sqrt(float(result.mse_resid)) if np.isfinite(result.mse_resid) and result.mse_resid > 0 else 0.0
    fitted = np.asarray(result.fittedvalues, dtype=np.float64).reshape(-1)
    actual = design.y_train.iloc[:, 0].to_numpy(dtype=np.float64)
    residual = actual - fitted
    train_predictions = _prediction_frame(design.train_frame, fitted, residual, residual_scale)
    train_predictions["internally_studentized_training_residual"] = studentized
    metadata.update({
        "matrix_rank": int(result.model.rank),
        "matrix_rank_deficient": bool(result.model.rank < p),
        "condition_number": float(result.condition_number),
        "residual_scale_training_sqrt_mse": residual_scale,
        "ols_training_seconds": float(elapsed),
        "training_influence": {
            "internally_studentized_mean": float(np.nanmean(studentized)),
            "internally_studentized_std": float(np.nanstd(studentized)),
            "absolute_internal_studentized_over_3": int(np.count_nonzero(np.abs(studentized) > 3)),
            "influence_source": "Statsmodels OLSInfluence on training observations only",
        },
        "robust_standard_errors": "HC3 heteroskedasticity-consistent covariance for coefficient inference",
    })
    design.metadata.update(metadata)
    return ChargeOLSFit(result, design, robust_result, train_predictions, metadata)


def _prediction_frame(frame: pd.DataFrame, expected: np.ndarray, residual: np.ndarray, scale: float) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for column in ("source", "claim_id", "line_id", "provider_id", "patient_id", "service_date", "submission_date"):
        if column in frame:
            out[column] = frame[column]
    out["actual_billed_amt"] = pd.to_numeric(frame["billed_amt"], errors="coerce").to_numpy(dtype=np.float64)
    out["expected_billed_amt"] = expected
    out["raw_residual"] = residual
    out["training_residual_scale"] = float(scale)
    out["scaled_residual"] = residual / scale if scale > 0 else np.nan
    out["positive_charge_residual"] = np.maximum(residual, 0.0)
    out["residual_signal_interpretation"] = "positive charge deviation; review signal only, not confirmed upcoding"
    if "specialty" in frame:
        out["specialty"] = frame["specialty"].astype(str).to_numpy()
    if "cpt_code" in frame:
        out["cpt_code"] = frame["cpt_code"].astype(str).to_numpy()
    return out.reset_index(drop=True)


def predict_charge_ols(
    fit: ChargeOLSFit,
    lines: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict on supported held-out combinations using training-frozen coding/scale."""
    scored, status, X, handling = build_heldout_design(lines, fit.design.design_info, fit.design.schema)
    if len(scored):
        expected = np.asarray(fit.result.predict(X), dtype=np.float64).reshape(-1)
        actual = pd.to_numeric(scored["billed_amt"], errors="coerce").to_numpy(dtype=np.float64)
        residual = actual - expected
        out = _prediction_frame(scored, expected, residual, float(fit.metadata["residual_scale_training_sqrt_mse"]))
        out["prediction_status"] = scored["_prediction_status"].to_numpy()
        out["training_combination_supported"] = scored["_combination_seen_in_training"].to_numpy(dtype=bool)
    else:
        out = pd.DataFrame(columns=["claim_id", "line_id", "expected_billed_amt", "actual_billed_amt", "raw_residual", "scaled_residual", "prediction_status", "training_combination_supported"])
    return out, handling


def regression_metrics(predictions: pd.DataFrame, *, include_unseen_pairs: bool = False) -> dict[str, Any]:
    """Score charge prediction; never mixes charge metrics with fraud classification."""
    if predictions.empty:
        return {"sample_count": 0, "mae": math.nan, "rmse": math.nan, "r_squared": math.nan}
    eligible = predictions
    if not include_unseen_pairs and "training_combination_supported" in eligible:
        eligible = eligible.loc[eligible["training_combination_supported"]]
    if eligible.empty:
        return {"sample_count": 0, "mae": math.nan, "rmse": math.nan, "r_squared": math.nan}
    y = eligible["actual_billed_amt"].to_numpy(dtype=np.float64)
    p = eligible["expected_billed_amt"].to_numpy(dtype=np.float64)
    return {
        "sample_count": int(len(eligible)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(math.sqrt(mean_squared_error(y, p))),
        "r_squared": float(r2_score(y, p)) if len(y) > 1 else math.nan,
        "included_unseen_specialty_code_pairs": bool(include_unseen_pairs),
    }


def heteroskedasticity_diagnostic(actual: Any, predicted: Any) -> dict[str, Any]:
    """Breusch-Pagan score test on held-out squared errors versus fitted charge."""
    y = np.asarray(actual, dtype=np.float64).reshape(-1)
    p = np.asarray(predicted, dtype=np.float64).reshape(-1)
    valid = np.isfinite(y) & np.isfinite(p)
    if int(valid.sum()) < 10 or np.ptp(p[valid]) == 0:
        return {"test": "Breusch-Pagan with fitted charge as variance regressor", "status": "NOT_EVALUABLE", "sample_count": int(valid.sum())}
    residual = y[valid] - p[valid]
    exog = sm.add_constant(p[valid], has_constant="add")
    lm, lm_p, f_stat, f_p = het_breuschpagan(residual, exog)
    return {
        "test": "Breusch-Pagan score test using fitted billed charge as the variance regressor",
        "sample_count": int(valid.sum()),
        "lm_statistic": float(lm),
        "lm_pvalue": float(lm_p),
        "f_statistic": float(f_stat),
        "f_pvalue": float(f_p),
        "interpretation": "small p-value is evidence that residual variance changes with fitted charge; diagnostic only",
    }


def serialize_charge_artifact(fit: ChargeOLSFit, destination: Path | str) -> dict[str, Any]:
    """Persist formula/schema/coefficients as JSON, without pickling Patsy design_info."""
    params = np.asarray(fit.result.params, dtype=np.float64).reshape(-1)
    robust_se = np.asarray(fit.robust_result.bse, dtype=np.float64).reshape(-1)
    artifact = {
        "artifact_type": "patsy_statsmodels_ols_reconstructable_json",
        "formula": REQUIRED_CHARGE_FORMULA,
        "schema": fit.design.schema,
        "coefficients": dict(zip(fit.design.schema["feature_names"], params.tolist())),
        "robust_hc3_standard_errors": dict(zip(fit.design.schema["feature_names"], robust_se.tolist())),
        "residual_scale_training_sqrt_mse": float(fit.metadata["residual_scale_training_sqrt_mse"]),
        "r_squared": float(fit.result.rsquared),
        "adjusted_r_squared": float(fit.result.rsquared_adj),
        "matrix_rank": int(fit.result.model.rank),
        "condition_number": float(fit.result.condition_number),
        "prediction_policy": "Patsy design_info is reconstructed from frozen training category levels; unknown categories are not scored",
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return artifact


def reconstruct_design_info(schema: dict[str, Any]) -> Any:
    """Rebuild Patsy contrast design from persisted ordered training categories."""
    specialties = schema["specialty_levels"]
    codes = schema["cpt_code_levels"]
    probe = pd.DataFrame({
        "specialty": pd.Categorical([specialties[0]], categories=specialties),
        "cpt_code": pd.Categorical([codes[0]], categories=codes),
        "patient_complexity": [0.0],
    })
    formula_rhs = REQUIRED_CHARGE_FORMULA.split("~", 1)[1].strip()
    design = patsy.dmatrix(formula_rhs, probe, return_type="dataframe")
    if design.columns.astype(str).tolist() != schema["feature_names"]:
        raise ValueError("Reconstructed Patsy columns do not match the saved model schema.")
    return design.design_info


def predict_from_saved_charge_artifact(artifact: dict[str, Any], lines: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Reconstruct design and predict from serialized coefficients for reload checks."""
    design_info = reconstruct_design_info(artifact["schema"])
    frame, handling = prepare_charge_frame(lines)
    specialty_levels = set(artifact["schema"]["specialty_levels"])
    code_levels = set(artifact["schema"]["cpt_code_levels"])
    keep = frame["specialty"].isin(specialty_levels) & frame["cpt_code"].isin(code_levels)
    scored = frame.loc[keep].copy()
    scored["specialty"] = pd.Categorical(scored["specialty"], categories=artifact["schema"]["specialty_levels"])
    scored["cpt_code"] = pd.Categorical(scored["cpt_code"], categories=artifact["schema"]["cpt_code_levels"])
    if scored.empty:
        return np.array([], dtype=np.float64), scored, {**handling, "unknown_category_rows": len(frame)}
    X = build_design_matrices([design_info], scored, return_type="dataframe")[0]
    X = X.reindex(columns=artifact["schema"]["feature_names"], fill_value=0.0)
    coef = np.asarray([artifact["coefficients"][name] for name in X.columns], dtype=np.float64)
    # np.dot avoids a NumPy 2.x Accelerate matmul floating-point-status warning
    # observed on this finite Fortran-ordered Patsy matrix on macOS ARM64.
    prediction = np.dot(X.to_numpy(dtype=np.float64, copy=False), coef)
    return prediction, scored, {**handling, "unknown_category_rows": int((~keep).sum())}
