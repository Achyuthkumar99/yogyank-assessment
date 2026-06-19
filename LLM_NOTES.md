# LLM / AI Tool Disclosure — LLM_NOTES.md

Per assessment policy, this document discloses use of AI coding tools during this submission.

---

## Tools Used

- **Cursor IDE** with built-in AI assistant (Claude-based agent)
- **Python runtime** for local verification (pandas, scikit-learn, xgboost)

No other persons were involved. No outsourcing.

---

## Where AI Tools Were Used

| Activity | AI involvement |
|----------|----------------|
| Reading and auditing `broken_yogyank_training.py` | AI-assisted code review |
| Drafting `fixed_yogyank_training.py` | AI-generated initial structure; human-directed design choices |
| Writing `audit_memo.md`, `README.md` | AI-drafted prose from audit findings |
| Running script and checking metrics | Executed locally by agent in terminal |
| Git commit structure | AI-suggested meaningful commit messages |

---

## Three Actual Prompts Used

### Prompt 1 (assessment brief — user message in Cursor)

```
1. Purpose
This assessment evaluates ML engineering judgment for an auditable scoring engine...
[full assessment instruction sheet including deliverables: fixed_yogyank_training.py,
audit_memo.md, README.md, LLM_NOTES.md, artifacts/]
```

### Prompt 2 (implicit via agent tool use)

The agent ran exploratory Python against the CSV:

```python
python -c "import pandas as pd; df=pd.read_csv('farmer_scoring_sample_yogyank_round1.csv'); ..."
```

to inspect shape, missingness, correlation of `defaulted_in_next_12_months` with target, and year distribution.

### Prompt 3 (leakage reproduction)

The agent reproduced draft-script metrics to quantify leakage impact:

```python
# WITH defaulted_in_next_12_months as feature → R2 ~0.69
# WITHOUT → R2 ~0.63 on random split
```

---

## Suggestions Accepted

| Suggestion | Action taken |
|------------|--------------|
| Remove `defaulted_in_next_12_months` from features | Excluded; documented as critical leakage |
| Separate PM Kisan −150 rule from model training | `apply_pm_kisan_policy()` post-predict |
| Use temporal split by `application_year` | Train &lt; 2024, holdout 2024 |
| Save sklearn Pipeline (not raw model) | `artifacts/yogyank_pipeline.pkl` |
| OneHotEncoder with `handle_unknown="ignore"` | Replaces LabelEncoder |
| Document feature timing assumptions in README | Table added |
| Honest lower metrics over inflated R² | Reported holdout R² ~0.21 |

---

## Suggestions Rejected or Corrected

| AI suggestion | Why rejected / correction |
|---------------|---------------------------|
| Keep `pm_kisan_status` as a model feature | **Rejected.** It is a policy lever in the draft; keeping it in the model obscures the explicit −150 rule. Moved to policy-only input. |
| Use random `train_test_split` for simplicity | **Rejected.** Assessment explicitly asks for validation that simulates future scoring; temporal holdout used instead. |
| Apply PM Kisan penalty to training labels before fit | **Rejected.** This was the draft's dangerous pattern; training uses raw `target_entitlement_score`, penalty applied only at scoring time. |
| Celebrate high R² in output | **Rejected.** Fixed script logs metrics neutrally; audit memo explains why draft R² was untrustworthy. |

**Specific example:** The draft script printed `Validation R2 Score: {score:.4f} (Wow!)`. The corrected script logs MAE/RMSE/R² without implying production readiness, and `audit_memo.md` explains the inflation mechanism.

---

## What I Personally Verified

| Item | Verification |
|------|--------------|
| **Leakage reasoning** | Confirmed `defaulted_in_next_12_months` is future-labeled; correlation −0.48 with target; removed from features |
| **Validation split** | Confirmed train=3606 rows (2022–2023), holdout=1394 rows (2024) in run output |
| **Preprocessing boundary** | Pipeline fit on `X_train` only; `ColumnTransformer` inside sklearn Pipeline |
| **Saved artifacts** | Ran `fixed_yogyank_training.py`; verified `artifacts/` contains pkl + 4 JSON files |
| **Reason-code logic** | Inspected `compute_reason_codes()` and `sample_reason_codes.json` output |
| **Run output** | Holdout: MAE 74.87, RMSE 94.89, R² 0.2137 |

---

## Ownership Statement

Design decisions (temporal validation, policy separation, feature assumptions, reason-code thresholds) were reviewed against the assessment rubric. AI accelerated drafting and exploration; conclusions and trade-offs are documented in `audit_memo.md` and defensible in review.
