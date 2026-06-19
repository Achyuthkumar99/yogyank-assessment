# Yogyank Training Script — Audit Memo

**Auditor:** ML Engineering Assessment Submission  
**Subject:** `broken_yogyank_training.py` (Draft v1)  
**Date:** 19 June 2026

---

## Executive Summary

The draft script reports a strong validation R² (~0.69) and concludes the model is "ready for production." That conclusion is not defensible. The script leaks future information, corrupts the training label with business policy, validates on a random row split that does not resemble future scoring, and saves only a raw model object with no preprocessing artifact or audit metadata.

The fixed baseline (`fixed_yogyank_training.py`) removes leakage, separates policy from the model, uses a temporal holdout, persists a full sklearn pipeline, and documents limitations honestly. Holdout R² drops to ~0.21 — a more realistic signal for review.

---

## 1. What Was Dangerous in the Original Script?

### 1.1 Future-outcome leakage (`defaulted_in_next_12_months`)

**Issue:** The column name explicitly describes a **future** event (default within the next 12 months). It is included as a model feature.

**Why it matters:** At scoring time, defaults that have not yet occurred are unknown. Training on this column teaches the model to use information that will not exist when SaakhSetu scores a new application. Correlation with `target_entitlement_score` is ~−0.48, so it materially inflates validation metrics. This is the single most severe issue.

**Trust impact:** Reported R² is optimistically biased. Removing this feature alone reduces random-split R² from ~0.69 to ~0.63 in a reproduction of the draft logic.

---

### 1.2 Business policy baked into the training label

**Issue:** Before training, the script subtracts 150 from `target_entitlement_score` when `pm_kisan_status == "No"`.

**Why it matters:**
- Policy and model learning are conflated. Auditors cannot tell which part of a score comes from a rule vs. learned patterns.
- `pm_kisan_status` is **also** used as a model feature, so the model may learn the policy twice (label shift + feature signal).
- The −150 penalty is undocumented in code beyond a print statement; no version, no approval trail.

**Trust impact:** The model is not learning a stable "base entitlement"; it learns a hybrid target that changes with ad hoc edits.

---

### 1.3 Random shuffle split (not future-scoring simulation)

**Issue:** `train_test_split(..., shuffle=True)` mixes `application_year` 2022–2024 across train and test.

**Why it matters:** Yogyank scores **new** applications in a later period. A random split evaluates interpolation within the same time window, not generalization to a future season. Year distribution in this dataset is uneven (2022: 1889, 2023: 1717, 2024: 1394 rows), so temporal drift in crops, districts, and macro conditions is ignored.

**Trust impact:** Validation simulates "another random farmer from the same pool," not "next season's applicants."

---

### 1.4 Preprocessing leakage and non-persistent encoding

**Issue:** `LabelEncoder` is fit on the **full** dataset before the train/test split (lines 37–39 occur before lines 42–44).

**Why it matters:** Test-set category distributions influence encoding. At inference, unseen categories would crash or map incorrectly. Only `xgboost_baseline.pkl` is saved — the encoder is discarded.

**Trust impact:** Reproducibility and safe deployment are impossible; validation metrics are slightly optimistic.

---

### 1.5 Inappropriate target framing and metrics

**Issue:** The script treats `target_entitlement_score` as a standard regression target and reports only R² with a celebratory comment ("Wow!").

**Why it matters:**
- Yogyank outputs an **Entitlement Score**, not a probability of default. R² alone does not assess rank stability, policy compliance, or reason-code consistency.
- No check for score bounds (observed range ~422–980), monotonicity expectations, or segment fairness.
- No comparison to a naive baseline (e.g., mean score).

**Trust impact:** A single high R² is mistaken for production readiness.

---

### 1.6 Missing data and feature timing undocumented

**Issue:** ~28% of rows have at least one missing value (1,390 / 5,000). No imputation strategy or missingness audit. Feature availability relative to the scoring date is not stated.

**Why it matters:** Silent NaN handling in XGBoost may work numerically but hides data-quality risk. Features like `ndvi_score`, `rainfall_deviation_pct`, and `annual_income_inr` may depend on computation windows that must be frozen before the scoring date.

**Trust impact:** Unknown whether features would exist in production at score time.

---

### 1.7 No model/policy separation, explainability, or versioning

**Issue:** No reason codes, no schema contract, no metadata (data version, git hash, hyperparameters log), no artifacts folder.

**Why it matters:** SaakhSetu requires auditable scoring. Regulators and internal reviewers need to answer "why was this score assigned?" The draft cannot.

**Trust impact:** Fails explainability and reproducibility requirements for an auditable engine.

---

### 1.8 Operational and communication risks

| Issue | Risk |
|-------|------|
| Comment: "Ready for production" | Premature deployment |
| `n_jobs=1` only | Minor; not a safety issue but limits reproducibility notes |
| No `if __name__` guard side effects | Low risk here, but no CLI/config separation |
| No random seed on pandas / numpy | Partial reproducibility |

---

## 2. What Did I Change?

| Area | Change | Improvement |
|------|--------|-------------|
| **Leakage control** | Removed `defaulted_in_next_12_months` from features; schema validation forbids it | Model uses only point-in-time inputs |
| **Policy separation** | `pm_kisan_status` is a **policy input only**; −150 penalty applied **after** `pipeline.predict()` | Rule is explicit, testable, and logged in `metadata.json` |
| **Validation** | Temporal holdout: train on 2022–2023, evaluate on 2024 | Better simulates scoring future applications |
| **Preprocessing** | sklearn `Pipeline` + `ColumnTransformer`: median/mode imputation, `OneHotEncoder(handle_unknown="ignore")` | Fit on train only; encoder saved with model |
| **Reproducibility** | `RANDOM_STATE=42`, versioned artifacts, `metadata.json` | Re-run and audit trail |
| **Explainability** | Threshold-based `reason_codes` + sample output in `artifacts/sample_reason_codes.json` | Stable, human-readable codes (not black-box only) |
| **Metrics** | MAE, RMSE, R² on train and holdout | Broader view; honest lower holdout R² (~0.21) |
| **Feature set** | Expanded to documented point-in-time columns; excluded IDs and labels | Richer baseline while documenting assumptions |

---

## 3. Validation Approach and Limitations

### Approach chosen

**Temporal holdout by `application_year`:** train on years &lt; 2024, evaluate on 2024.

**Rationale:** New farmer applications arrive in later seasons. Holding out the latest year asks whether patterns learned from 2022–2023 transfer to 2024 applicants — closer to production than a random 80/20 split.

### Limitations

1. **Single fold** — One holdout year; no rolling-origin or grouped validation by `farmer_id` (IDs are unique here, so grouping adds little on this sample).
2. **Synthetic target** — `target_entitlement_score` is a provided label without definition; we cannot verify it matches business entitlement rules.
3. **Feature timing assumptions** — See README. If `annual_income_inr` or `ndvi_score` were computed using post-application data, leakage could remain outside this script's control.
4. **Policy constant** — The −150 PM Kisan penalty is inherited from the draft; not validated against policy docs.
5. **Reason codes** — Threshold-based, not SHAP-based; coarse but stable.

### What I would not trust yet

**Holdout R² (~0.21) as a business KPI.** It indicates weak linear explainability of the synthetic target from available features under temporal split — useful for internal model comparison, not for claiming accurate entitlement estimation.

### What I would improve with more time

**Rolling temporal backtesting** (e.g., train on 2022 → validate 2023; train on 2022–2023 → validate 2024) plus calibration plots and score distribution stability checks by district and crop.

---

## 4. Issue Checklist (Original Script)

| # | Issue | Severity |
|---|-------|----------|
| 1 | `defaulted_in_next_12_months` used as feature | Critical |
| 2 | Policy applied to label before training | High |
| 3 | `pm_kisan_status` in both label hack and features | High |
| 4 | Random shuffle split | High |
| 5 | LabelEncoder fit before split | Medium |
| 6 | LabelEncoder not saved | Medium |
| 7 | No pipeline / preprocessing artifact | Medium |
| 8 | R² as sole metric | Medium |
| 9 | Missing value handling undocumented | Medium |
| 10 | Feature timing assumptions absent | Medium |
| 11 | No reason codes / explainability | Medium |
| 12 | No version metadata | Low |
| 13 | "Ready for production" claim | High (process) |
