# Unit I audit rules and interpretations

The engine creates review evidence and data-quality findings. It does not adjudicate claims or prove fraud.

| Rule family | Supported input | Result behavior |
|---|---|---|
| Schema and identifiers | One source/cohort's normalized claims, providers, beneficiaries and genuine lines | Missing required fields, duplicate keys and invalid associations are `INVALID`; supported checks with valid keys are `PASS`. |
| Dates | Claim service period, line service date and source-supplied submission date | Reversed service periods or submission before service end are `INVALID`. Missing optional source dates remain unknown. |
| Amount and currency | Source-supplied reimbursement and billed amounts, evaluated separately | Negative, nonnumeric, nonfinite or mixed-currency values are `INVALID`. Missing billed charges are `NOT_EVALUABLE`; reimbursement is never substituted. |
| Claim/line reconciliation | Track C integer-cent totals only | Exact cent matches are `PASS`; mismatches are `INVALID`. Other sources are `NOT_EVALUABLE` for this check. |
| Repeated billing fingerprint | Provider, patient, service date, procedure/category, units, amount, currency and setting | Repeated observable fingerprints are `REVIEW`; the summary states whether the window is a retrospective batch or a point-in-time cutoff. Repeated services can be legitimate. |
| Service documentation | Track C `service_documentation_demo`, which contains observable evidence | Missing, late-at-cutoff or mismatched evidence is `REVIEW`. It is never treated as proof that a service did not occur. No hidden occurrence table is read. |
| Procedure code reference | Track C DEMO catalog only | Fictional DEMO codes are checked against their fictional catalog. D01 ICD-9 slots, D07 categories and D08 source-reported codes are `NOT_EVALUABLE` against that catalog. |
| Peer lookup | Same-source Track C specialty/code/setting and compatible nonfuture reference year | Attaches synthetic charge/support fields for description only. The result is marked retrospective. It does not calculate a peer score. |
| Procedure-pair rules | Track C fictional `coding_rules_demo` | Rule starts are inclusive and deletion dates are exclusive. Matching pairs are `REVIEW`; a modifier may require review but never establishes an exception. Missing/unsupported evidence is `NOT_EVALUABLE`. |
| Official NCCI | No licensed official reference is present | Always reported as unavailable. Fictional demo results are never called CMS NCCI edits. |

## Procedure-pair outcomes

- `APPLICABLE_INCOMPATIBLE_PAIR`: active fictional pair, correct setting, no modifier indicator permitting modifier review; batch status is `REVIEW` and strict demo mode raises `NCCIProcedureEditError`.
- `MODIFIER_REVIEW_REQUIRED`: the fixture permits modifier review and modifier evidence is present; status is `REVIEW` pending human examination.
- `MODIFIER_EVIDENCE_MISSING`, `MISSING_PROCEDURE_OR_DATE`, `WRONG_SETTING`, `FUTURE_EFFECTIVE_RULE`, `EXPIRED_RULE`, `UNSUPPORTED_CODE_SYSTEM` and `OFFICIAL_REFERENCE_UNAVAILABLE`: status is `NOT_EVALUABLE`.
- `NO_APPLICABLE_EDIT`: status is `PASS` for the supported fictional table only. It does not mean the line is otherwise valid.

## Point-in-time semantics

With `--audit-cutoff YYYY-MM-DD`, a record is eligible only when the relevant service date is on or before the inclusive cutoff. Duplicate signals also require a known submission date on or before the cutoff when that field exists; rows with unknown submission time are excluded from that signal and counted in its evidence. Documentation with `observed_at` after the cutoff is unavailable at that time. Equal timestamps are included consistently.

Without a cutoff, the engine explicitly labels repeated-billing and documentation checks as retrospective over the supplied source table. Provider claim counts and charge summaries are all-period descriptive statistics, not future-model features.
