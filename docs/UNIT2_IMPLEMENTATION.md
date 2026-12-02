# Unit II implementation

## Scope and authority

Unit II implements the professor's original Assignment 36 requirements (course compendium page 25; six marks under the page 1 rubric). Phase 4 recorded Unit II work at that time; Units III–V were completed later. Historical Phase 4 measurements remain unchanged. The API and frontend are not implemented.

## Separate data tracks

**Track A — D01 Kaggle.** `PotentialFraud` is a provider-level label. `features.py` produces one source-scoped row per provider from claim headers, diagnosis slots and ICD-9-CM procedure slots. Claim, beneficiary and provider identifiers remain join keys and are excluded from `D01_FEATURE_COLUMNS`. The feature set uses retrospective reimbursements and deductibles; it is therefore a retrospective provider-classification experiment. It is not a pre-payment claim model. Provider specialty, billed claim lines and CPT/HCPCS codes are not fabricated.

**Track B — D07/D08.** These samples are not used to fit or claim independent validation for Unit II. D07 has no phantom-billing positives. D08 labels are statistical and the member-complexity feature does not have a verified point-in-time timestamp. Both limitations are recorded in the Phase 1 source audit.

**Track C — custom synthetic claims.** The main chronological training partition fits the charge model. Validation alone selects review thresholds. Test evaluates the frozen model. A separate provider-group holdout experiment checks robustness. The independently simulated external profile uses the main model and main validation thresholds; it is simulation robustness evidence, not real-world external validation. The procedure codes are fictional `DEMO` codes.

## Modules and execution

- `payer_audit.features` builds D01 provider aggregates and the feature dictionary.
- `payer_audit.preprocessing` builds training-fitted numeric imputation/scaling and safe categorical encoding.
- `payer_audit.statistics` validates formula columns and feature timestamps, constructs the exact Patsy design, fits Statsmodels OLS with HC3 inference, and computes training and held-out residual diagnostics.
- `payer_audit.anomaly` builds label-free Isolation Forest and novelty-mode LOF pipelines and validation empirical-CDF score normalization.
- `payer_audit.classifier` builds the Logistic Regression and HistGradientBoosting pipelines.
- `payer_audit.evaluation` selects validation thresholds, reports classification metrics, and aggregates line scores to claims with maximum-score / any-positive-label rules.
- `scripts/run_unit2_statistics.py` writes Track C charge predictions, diagnostics and synthetic subtype metrics.
- `scripts/run_unit2_models.py` writes D01 provider predictions, model metrics and model artifacts.
- `run_pipeline.py` dispatches the existing Unit I implementation and Unit II scripts without downloading data, regenerating profiles or starting servers.

The required model formula is:

```text
billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity
```

Patsy training levels and contrast columns are frozen for held-out matrices. Unknown category levels are left unscored. Known levels in a specialty/code pair absent from training are flagged and excluded from primary regression metrics. Patient complexity is accepted only when its `complexity_feature_asof` timestamp is strictly before service.

`configs/unit2.yaml` records the random seed, split policy, estimator settings, formula, residual-scale policy, review-signal weights, and output constraints. Fitted sklearn estimators are saved with joblib under `models/unit2/`; only trusted local artifacts should be loaded. The Statsmodels/Patsy model is saved as JSON with ordered terms and frozen category levels; design information is reconstructed and checked after reload.

## Commands

```bash
source .venv-phase2/bin/activate
python run_pipeline.py --unit 1 --profile pilot
python run_pipeline.py --unit 2 --profile pilot
python run_pipeline.py --unit 2 --profile main
python run_pipeline.py --unit all --profile pilot
PYTHONPATH=src python -m unittest discover -s tests -v
python -m pip check
```

`--unit all` runs only implemented units I and II. Units III–V are reported as pending.

## Machine-readable output

Operational outputs live under `data/processed/unit2/` and contain source, model version, observation grain, split and cutoff, expected/actual submitted charges, residuals, anomaly/classifier scores, review thresholds/statuses and evidence provenance. Evaluation labels are joined only after predictions for metrics and are not written into operational prediction outputs. Provider predictions remain provider-grain; Track C outputs are line- or claim-grain.

See [MODEL_EVALUATION.md](MODEL_EVALUATION.md) for metric definitions and interpretation, and [the Phase 4 execution summary](../reports/phase4/execution_summary.md) for the measured main-profile results.
