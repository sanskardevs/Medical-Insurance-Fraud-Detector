"""Training-fold-only preprocessing shared by Unit II estimators."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] = (),
    *,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build numeric imputation/scaling and safe categorical encoding.

    The returned transformer is unfitted. Fit it only inside an estimator Pipeline
    using training rows. Unknown categorical values are ignored at transform time.
    """
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature is required.")
    overlap = sorted(set(numeric_features) & set(categorical_features))
    if overlap:
        raise ValueError(f"Features cannot be both numeric and categorical: {overlap}")
    transformers = []
    if numeric_features:
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), numeric_features))
    if categorical_features:
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical, categorical_features))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def make_trackc_categorical_encoder() -> ColumnTransformer:
    """Return an unfitted encoder for actual Track C categorical fields."""
    return build_preprocessor(
        numeric_features=(),
        categorical_features=("specialty", "cpt_code", "setting"),
        scale_numeric=False,
    )
