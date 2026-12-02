# Phase 4 execution summary — Unit II

**Profile:** `main`  
**Generated (UTC):** 2026-12-02T14:51:57.701398+00:00  
**Assignment authority:** the professor’s original Assignment 36 document remains unavailable; the supplied blueprint is provisional.

## Environment and dependencies

- macOS ARM64, Apple M5, 16 GiB RAM; Python 3.12.16 in `.venv-phase2`.
- NumPy 2.2.6, Pandas 2.3.3, SciPy 1.18.1, Patsy 1.0.3, Statsmodels 0.15.0, scikit-learn 1.9.1, Joblib 1.6.0.
- `pip check` passed and import/signature smoke tests passed. PySpark, TensorFlow/Keras and PyTorch were not installed.
- Reproducible Unit II settings are in `configs/unit2.yaml` (SHA-256 `96c2307c44d1a7a368f91cdd74c1e0b26c94064fa2ad12b726a3b34821e18757`).

## Data and split coverage

- D01 labeled cohort: 558,211 claim headers, 5,410 provider feature rows; PotentialFraud remains a provider-level target.
- D01 provider splits: `{"test": {"positive_count": 76, "provider_count": 811}, "train": {"positive_count": 354, "provider_count": 3787}, "validation": {"positive_count": 76, "provider_count": 812}}`. Original unlabeled test: 135,392 claims and 1,353 providers; no evaluation metrics were computed for that cohort.
- D01 features summarize the retrospective claim window 2008-11-27 through 2009-12-31. Payment fields are reimbursement, not submitted charges.
- Track C formula: `billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity`. Main synthetic input has 86,667 chronological training lines, 601 columns, rank 601; the training matrix covers 600/600 specialty-code combinations.
- Track C procedure identifiers use fictional DEMO codes. D07/D08 are not used for supervised training or independent validation because their labels/feature timestamps do not support that claim.

## Charge regression results

| Profile / split | Lines | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|---:|
| main / chronological / train | 86,667 | 132.928 | 200.589 | 0.2682 |
| main / chronological / validation | 19,565 | 134.703 | 200.501 | 0.2616 |
| main / chronological / test | 15,775 | 134.468 | 200.966 | 0.2594 |
| main / provider_group_holdout / train | 85,334 | 133.092 | 200.740 | 0.2685 |
| main / provider_group_holdout / validation | 18,620 | 135.473 | 198.802 | 0.2662 |
| main / provider_group_holdout / test | 18,053 | 133.769 | 202.222 | 0.2519 |
| external_validation / frozen_main_model / external_validation | 24,485 | 137.930 | 211.308 | 0.2308 |

- OLS runtime: 82.578s; estimated dense matrix size: 416,694,936 bytes.
- Training residual scale: 201.287702. Internally studentized residuals are training-only; held-out residuals use that frozen scale.
- Validation heteroskedasticity diagnostic: `{"f_pvalue": 3.8851382815496304e-122, "f_statistic": 560.2330351766253, "interpretation": "small p-value is evidence that residual variance changes with fitted charge; diagnostic only", "lm_pvalue": 1.797864156483824e-120, "lm_statistic": 544.6917656854761, "sample_count": 19565, "test": "Breusch-Pagan score test using fitted billed charge as the variance regressor"}`.

## D01 provider classification and anomaly detection

| Model | Test AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Balanced acc. | Review rate | Validation threshold | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| majority_prevalence_baseline | 0.0937 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.9063 | 0.5000 | 0.0000 | 0.5 | 735/0/76/0 |
| logistic_regression | 0.6542 | 0.9400 | 0.5327 | 0.7500 | 0.6230 | 0.9149 | 0.8410 | 0.1319 | 0.707133282424689 | 685/50/19/57 |
| hist_gradient_boosting | 0.7030 | 0.9341 | 0.6104 | 0.6184 | 0.6144 | 0.9273 | 0.7888 | 0.0949 | 0.6090932071056808 | 705/30/29/47 |
| isolation_forest | 0.5034 | 0.8962 | 0.5238 | 0.2895 | 0.3729 | 0.9088 | 0.6311 | 0.0518 | 0.9347290640394089 | 715/20/54/22 |
| lof_novelty | 0.1405 | 0.6303 | 0.1228 | 0.5395 | 0.2000 | 0.5956 | 0.5704 | 0.4118 | 0.562807881773399 | 442/293/35/41 |
| anomaly_ensemble | 0.3335 | 0.8277 | 0.2708 | 0.6842 | 0.3881 | 0.7978 | 0.7469 | 0.2367 | 0.6619458128078818 | 595/140/24/52 |

Fit runtime by model: hist_gradient_boosting 1.034s; isolation_forest 0.156s; lof_novelty 0.053s; logistic_regression 0.044s.
- 534 estimator fit warning(s) were captured in D01 model metadata. All validation/test scores passed finite-value checks; `runtime_warning_diagnostic.json` records that the transformed training matrix and product were finite and `@` matched `np.dot` on this host.

Average Precision is the primary ranking metric. Scores from Isolation Forest, LOF and their ensemble are anomaly scores, not fraud probabilities. Logistic Regression and HistGradientBoosting scores are also not separately calibrated.

## Synthetic subtype review signals

| Split / grain | Target | Signal | AP | Precision | Recall | Accuracy | Review rate | TN / FP / FN / TP | Threshold source |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| chronological / validation / line | is_upcoding | positive_charge_residual | 0.0187 | 0.0334 | 0.1014 | 0.9421 | 0.0458 | 18402/867/266/30 | main chronological validation labels only |
| chronological / validation / line | is_phantom_billing | unit1_documentation_rule | 0.0536 | 0.0557 | 0.9508 | 0.7820 | 0.2302 | 15048/4253/13/251 | main chronological validation labels only |
| chronological / validation / line | is_phantom_billing | statistical_charge_residual | 0.0178 | 0.0156 | 0.2841 | 0.7490 | 0.2451 | 14580/4721/189/75 | main chronological validation labels only |
| chronological / validation / line | is_phantom_billing | combined_observable_review | 0.0600 | 0.0557 | 0.9508 | 0.7820 | 0.2302 | 15048/4253/13/251 | main chronological validation labels only |
| chronological / validation / claim | is_upcoding | positive_charge_residual | 0.0232 | 0.0392 | 0.1182 | 0.9301 | 0.0558 | 14846/857/261/35 | chronological validation claim labels only |
| chronological / validation / claim | is_phantom_billing | unit1_documentation_rule | 0.0569 | 0.0590 | 0.9508 | 0.7490 | 0.2659 | 11732/4003/13/251 | chronological validation claim labels only |
| chronological / validation / claim | is_phantom_billing | statistical_charge_residual | 0.0209 | 0.0190 | 0.3144 | 0.7206 | 0.2733 | 11446/4289/181/83 | chronological validation claim labels only |
| chronological / validation / claim | is_phantom_billing | combined_observable_review | 0.0637 | 0.0590 | 0.9508 | 0.7490 | 0.2659 | 11732/4003/13/251 | chronological validation claim labels only |
| chronological / test / line | is_upcoding | positive_charge_residual | 0.0179 | 0.0248 | 0.0729 | 0.9407 | 0.0460 | 14821/707/229/18 | main chronological validation lines only |
| chronological / test / line | is_phantom_billing | unit1_documentation_rule | 0.0564 | 0.0594 | 0.9319 | 0.7793 | 0.2335 | 12075/3465/16/219 | main chronological validation lines only |
| chronological / test / line | is_phantom_billing | statistical_charge_residual | 0.0152 | 0.0167 | 0.2809 | 0.7426 | 0.2508 | 11649/3891/169/66 | main chronological validation lines only |
| chronological / test / line | is_phantom_billing | combined_observable_review | 0.0586 | 0.0594 | 0.9319 | 0.7793 | 0.2335 | 12075/3465/16/219 | main chronological validation lines only |
| chronological / test / claim | is_upcoding | positive_charge_residual | 0.0218 | 0.0290 | 0.0850 | 0.9283 | 0.0559 | 12003/703/226/21 | main chronological validation claims only |
| chronological / test / claim | is_phantom_billing | unit1_documentation_rule | 0.0604 | 0.0633 | 0.9362 | 0.7476 | 0.2682 | 9464/3254/15/220 | main chronological validation claims only |
| chronological / test / claim | is_phantom_billing | statistical_charge_residual | 0.0187 | 0.0202 | 0.3064 | 0.7174 | 0.2755 | 9221/3497/163/72 | main chronological validation claims only |
| chronological / test / claim | is_phantom_billing | combined_observable_review | 0.0632 | 0.0633 | 0.9362 | 0.7476 | 0.2682 | 9464/3254/15/220 | main chronological validation claims only |
| provider_group_holdout / validation / line | is_upcoding | positive_charge_residual | 0.0275 | 0.0667 | 0.0473 | 0.9762 | 0.0105 | 18163/182/262/13 | main provider_group_holdout validation labels only |
| provider_group_holdout / validation / line | is_phantom_billing | unit1_documentation_rule | 0.0543 | 0.0559 | 0.9606 | 0.7783 | 0.2343 | 14248/4118/10/244 | main provider_group_holdout validation labels only |
| provider_group_holdout / validation / line | is_phantom_billing | statistical_charge_residual | 0.0148 | 0.0180 | 0.2638 | 0.7936 | 0.2000 | 14709/3657/187/67 | main provider_group_holdout validation labels only |
| provider_group_holdout / validation / line | is_phantom_billing | combined_observable_review | 0.0596 | 0.0718 | 0.3543 | 0.9287 | 0.0673 | 17202/1164/164/90 | main provider_group_holdout validation labels only |
| provider_group_holdout / validation / claim | is_upcoding | positive_charge_residual | 0.0318 | 0.0404 | 0.1309 | 0.9283 | 0.0584 | 14135/856/239/36 | chronological validation claim labels only |
| provider_group_holdout / validation / claim | is_phantom_billing | unit1_documentation_rule | 0.0576 | 0.0593 | 0.9606 | 0.7457 | 0.2696 | 11140/3872/10/244 | chronological validation claim labels only |
| provider_group_holdout / validation / claim | is_phantom_billing | statistical_charge_residual | 0.0176 | 0.0225 | 0.1496 | 0.8778 | 0.1105 | 13363/1649/216/38 | chronological validation claim labels only |
| provider_group_holdout / validation / claim | is_phantom_billing | combined_observable_review | 0.0628 | 0.0739 | 0.3583 | 0.9146 | 0.0806 | 13872/1140/163/91 | chronological validation claim labels only |
| provider_group_holdout / test / line | is_upcoding | positive_charge_residual | 0.0208 | 0.0429 | 0.0287 | 0.9720 | 0.0116 | 17538/201/305/9 | main provider_group_holdout validation lines only |
| provider_group_holdout / test / line | is_phantom_billing | unit1_documentation_rule | 0.0547 | 0.0579 | 0.9269 | 0.7818 | 0.2305 | 13872/3921/19/241 | main provider_group_holdout validation lines only |
| provider_group_holdout / test / line | is_phantom_billing | statistical_charge_residual | 0.0163 | 0.0136 | 0.1962 | 0.7842 | 0.2070 | 14107/3686/209/51 | main provider_group_holdout validation lines only |
| provider_group_holdout / test / line | is_phantom_billing | combined_observable_review | 0.0576 | 0.0578 | 0.2692 | 0.9263 | 0.0671 | 16652/1141/190/70 | main provider_group_holdout validation lines only |
| provider_group_holdout / test / claim | is_upcoding | positive_charge_residual | 0.0252 | 0.0296 | 0.0764 | 0.9269 | 0.0550 | 13616/786/290/24 | main provider_group_holdout validation claims only |
| provider_group_holdout / test / claim | is_phantom_billing | unit1_documentation_rule | 0.0599 | 0.0625 | 0.9423 | 0.7494 | 0.2662 | 10783/3673/15/245 | main provider_group_holdout validation claims only |
| provider_group_holdout / test / claim | is_phantom_billing | statistical_charge_residual | 0.0198 | 0.0160 | 0.1000 | 0.8755 | 0.1104 | 12858/1598/234/26 | main provider_group_holdout validation claims only |
| provider_group_holdout / test / claim | is_phantom_billing | combined_observable_review | 0.0629 | 0.0617 | 0.2808 | 0.9118 | 0.0805 | 13345/1111/187/73 | main provider_group_holdout validation claims only |
| frozen_main_model / external_validation / line | is_upcoding | positive_charge_residual | 0.0240 | 0.0312 | 0.0857 | 0.9284 | 0.0551 | 22689/1306/448/42 | main chronological validation; no external threshold selection |
| frozen_main_model / external_validation / line | is_phantom_billing | unit1_documentation_rule | 0.0655 | 0.0683 | 0.9452 | 0.7779 | 0.2373 | 18651/5414/23/397 | main chronological validation; no external threshold selection |
| frozen_main_model / external_validation / line | is_phantom_billing | statistical_charge_residual | 0.0162 | 0.0151 | 0.2333 | 0.7253 | 0.2656 | 17661/6404/322/98 | main chronological validation; no external threshold selection |
| frozen_main_model / external_validation / line | is_phantom_billing | combined_observable_review | 0.0624 | 0.0683 | 0.9452 | 0.7779 | 0.2373 | 18651/5414/23/397 | main chronological validation; no external threshold selection |
| frozen_main_model / external_validation / claim | is_upcoding | positive_charge_residual | 0.0306 | 0.0367 | 0.1000 | 0.9137 | 0.0667 | 18225/1285/441/49 | main chronological validation claim labels; frozen before external simulation |
| frozen_main_model / external_validation / claim | is_phantom_billing | unit1_documentation_rule | 0.0693 | 0.0721 | 0.9452 | 0.7436 | 0.2752 | 14474/5106/23/397 | main chronological validation claim labels; frozen before external simulation |
| frozen_main_model / external_validation / claim | is_phantom_billing | statistical_charge_residual | 0.0201 | 0.0184 | 0.2571 | 0.6968 | 0.2929 | 13829/5751/312/108 | main chronological validation claim labels; frozen before external simulation |
| frozen_main_model / external_validation / claim | is_phantom_billing | combined_observable_review | 0.0662 | 0.0721 | 0.9452 | 0.7436 | 0.2752 | 14474/5106/23/397 | main chronological validation claim labels; frozen before external simulation |

Track C metrics are controlled synthetic simulation results. The external profile was generated independently by the same simulator family, so it is not real-world external validation. Missing documentation and high positive charge residuals only raise review signals; neither establishes phantom billing or upcoding.

## Persistence, tests and preservation

- Model artifact count: 27 files under `models/unit2`; see `model_artifact_manifest.json`. Reload predictions matched the saved Statsmodels/Patsy schema and scikit-learn pipelines.
- The pre-implementation regression baseline passed all 69 existing tests.
- Final unittest suite passed: Ran 82 tests in 44.584s; see `test_results.txt`.
- Raw source checksum and archive-member verification are in `preservation_verification.json`; historical Phase 1–3 datasets and reports were compared with the Phase 4 snapshot.

## Scope and limitations

- D01 is a retrospective provider classification task, not a prospective claim-level pre-payment model. Reimbursement is never substituted for billed charges.
- D01 providers are split disjointly, but beneficiaries overlap between partitions. Beneficiary IDs and shared patient aggregates are not model predictors.
- Provider-level PotentialFraud labels are not copied to claims. Synthetic line/claim labels remain separate from operational prediction outputs.
- Unit III, Unit IV and Unit V, including the 40-million-line run, Spark/deep-learning models, API and frontend, remain pending.

## Reproduction

```bash
source .venv-phase2/bin/activate
python run_pipeline.py --unit 2 --profile pilot
python run_pipeline.py --unit 2 --profile main
PYTHONPATH=src python -m unittest discover -s tests -v
python -m pip check
```
