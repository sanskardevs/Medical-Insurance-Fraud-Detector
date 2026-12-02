# Unit II model evaluation

## Final D01 provider Average Precision comparison

The final Phase 7 comparison reuses the Phase 4 Logistic Regression, HistGradientBoosting and anomaly baselines; it adds the trained PyTorch MLP and Keras Autoencoder. The test set contains 811 providers, including 76 positive provider-level `PotentialFraud` labels. These are provider classification results, not individual claim fraud labels. Average Precision (AP) is a ranking metric and must not be described as accuracy.

| Model | Test AP | Evidence |
|---|---:|---|
| HistGradientBoosting | 0.7030 | `reports/phase4/provider_model_metrics.csv` |
| PyTorch MLP | 0.6655 | `reports/phase7/neural_model_metrics.csv` |
| Logistic Regression | 0.6542 | Phase 4 frozen baseline |
| Isolation Forest | 0.5034 | `reports/phase4/provider_model_metrics.csv` |
| Keras Autoencoder | 0.4935 | `reports/phase7/neural_model_metrics.csv` |
| Anomaly Ensemble | 0.3335 | `reports/phase4/provider_model_metrics.csv` |
| Local Outlier Factor | 0.1405 | `reports/phase4/provider_model_metrics.csv` |

The anomaly methods produce anomaly scores, not calibrated fraud probabilities. D01 is a retrospective provider-label experiment. Track C upcoding/phantom signals and the separate synthetic billing-ring experiment have weak predictive results; the graph-augmented billing-ring experiment is transductive. None of these evaluations establishes real-world claim-level fraud reliability.

## D01 provider classification

The target is D01 `PotentialFraud` at provider grain. The supplied provider-disjoint train, validation and test manifest is reused. Feature engineering summarizes the D01 labeled cohort observation window, including retrospective payment fields, because the source does not provide a usable point-in-time provider-label target. No provider label is copied to a claim or line. The original Kaggle test cohort is scored separately and has no evaluation metrics because its labels are unavailable.

Provider features are fitted only on training providers. Logistic Regression uses balanced class weights; HistGradientBoosting receives training-only balanced sample weights. Isolation Forest and novelty-mode LOF receive no target labels during fit. Higher anomaly scores mean more anomalous, not a calibrated fraud probability. Validation empirical CDFs normalize the anomaly scores, and the ensemble averages the two normalized values with equal weights.

The prevalence baseline uses the training prevalence as its constant score and a fixed 0.5 decision threshold. Other review thresholds maximize validation F1, with ties resolved toward the highest threshold. These thresholds and anomaly normalization maps are frozen before test scoring. Average Precision is the primary ranking metric for the imbalanced provider label; it is not trapezoidal PR-AUC. Classification reports include ROC-AUC, threshold metrics, confusion counts, specificity, review rate, and precision/recall at the top 10% review budget.

Providers are disjoint between partitions. Beneficiaries do overlap across provider partitions; their IDs and cross-provider aggregates are not model predictors. This leaves possible residual dependence and is disclosed in the split report.

## Track C submitted-charge regression

The observation is a synthetic claim line and the target is the submitted `billed_amt` in USD. The exact interaction formula includes specialty, fictional `DEMO` procedure code and point-in-time patient complexity. All eligible chronological training lines are used. Training-frozen Patsy categories and contrast columns create validation/test matrices. Unknown categories receive no prediction; unsupported known-level pairs are surfaced and excluded from primary regression scoring.

OLS residuals are `actual_billed_amt - expected_billed_amt`. Statsmodels influence diagnostics provide internally studentized training residuals. Held-out scaled residuals divide raw residuals by the square root of the training residual mean square; the model and scale are not refit on validation, test or external-profile rows. HC3 covariance is used for robust coefficient standard errors. MAE, RMSE and R-squared describe charge prediction only and must not be compared with provider fraud-classification metrics.

Residual histograms, actual-versus-predicted, fitted-versus-residual, Q-Q, and specialty-group plots are in `reports/phase4/figures/`. A Breusch–Pagan diagnostic checks whether held-out residual variance changes with fitted charge. A positive residual or a small diagnostic p-value is evidence for review or model limitation, not proof of upcoding.

## Synthetic upcoding and phantom-billing signals

Labels are loaded only after predictions for controlled synthetic evaluation. For upcoding, the positive scaled charge residual is evaluated against line labels and aggregated to claim grain using the maximum eligible line score and any-positive line label; the aggregated line label is checked against the provided claim label. Thresholds are selected separately on validation at each grain.

For phantom billing, the Unit I documentation rule uses only documentation observable by the line submission cutoff. It emits a missing/mismatched-documentation review signal; missing documentation is not treated as proof that the service did not occur. Evaluation compares the rule-only signal, the statistical residual signal and their configured combined review signal. Residuals alone cannot establish phantom billing.

The main chronological test uses thresholds selected only on main validation. Provider-group holdout is a separate robustness split. The external synthetic profile is generated by the same simulator family and uses frozen main-model settings and thresholds; results measure simulation robustness only. Neither is real-world adjudicated validation.

See `reports/phase4/provider_model_metrics.csv`, `regression_metrics.csv`, `synthetic_subtype_metrics.csv`, `threshold_selection.json`, `residual_diagnostics.json` and `execution_summary.md` for actual results.
