# Task 3 — Professional Data Cleaning & Quality Engineering Pipeline

Reproducible, fully-audited cleaning pipeline that turns a deliberately messy
Titanic dataset (895 rows × 13 columns) into an analysis-ready dataset
(891 rows × 15 columns), with a reusable data-quality (DQ) reporting engine.

**Headline results (all computed from the data, never fabricated):**

| Metric | Value |
|---|---|
| Raw dataset | 895 rows × 13 cols (`data/raw/titanic_messy.csv`) |
| Clean dataset | 891 rows × 15 cols (`data/processed/cleaned_dataset.csv`) |
| Audit-log steps | 17 (every transformation logged with decision + rationale) |
| Nulls handled | 189 imputed (182 age, 4 fare, 3 embarked) + 7 range-anomaly nulls re-imputed |
| Duplicates removed | 3 exact rows + 1 duplicate ID = 4 rows |
| Outliers flagged (retained) | 115 fare, 11 age (IQR 1.5× fences, policy = flag) |
| DQ score | **95.4 / 100** (formula documented below) |
| Final validation | 12 / 12 checks pass |
| Test suite | 41 / 41 pass |
| Raw-file integrity | MD5 `625c1f2736b7484f2a608023569c4988` verified unchanged before & after pipeline |

---

## Project structure

```
DataAnalytics-L1-DataCleaning/
├── README.md
├── requirements.txt
├── config/
│   └── settings.py              # paths, dataset metadata, random seed
├── data/
│   ├── raw/
│   │   ├── titanic_raw_base.csv # pristine source (downloaded once)
│   │   └── titanic_messy.csv    # raw INPUT (never modified) — flaws injected for the exercise
│   └── processed/
│       └── cleaned_dataset.csv  # pipeline OUTPUT (891 × 15)
├── src/
│   ├── fetch_data.py            # downloads Titanic + injects documented flaws
│   ├── profiling.py             # schema, nulls, duplicates, categoricals, ranges, dates
│   ├── cleaning.py              # 20+ single-purpose ops + PipelineConfig + cleaning_pipeline
│   ├── validation.py            # schema/range/ID/categorical/null/date validators
│   └── reporting.py             # DQ report engine: figures, HTML, audit log, DQ score
├── notebooks/
│   └── data_cleaning_analysis.ipynb  # 10 sections, 14 code cells, executes 0 errors
├── outputs/
│   ├── figures/                 # missing_bar.png, missing_heatmap.png, outlier_boxplots.png
│   └── reports/
│       ├── data_quality_report.html   # self-contained (base64 figures)
│       ├── cleaning_audit_report.md   # 17-step human-readable audit
│       └── cleaning_audit_log.csv     # machine-readable audit log
└── tests/
    ├── conftest.py              # hand-computed fixtures
    ├── test_profiling.py        # 7 tests
    ├── test_cleaning.py         # ~20 tests
    └── test_validation.py       # 12 tests
```

## The dataset

Titanic passenger data (public domain, 891 canonical rows) from the
`datasciencedojo/datasets` repository, with **documented quality flaws injected**
by `src/fetch_data.py` so the pipeline has real work to do:

| Flaw | Example | Rows affected |
|---|---|---|
| Messy headers | `'Passenger_Id '` (trailing space), `SEX`, `p_class` | all 13 columns |
| Case/whitespace label variants | `' MALE '`, `'m'`, `'f'`, `'Cherbourg'` | 298 (sex), 892 (embarked) |
| Currency-formatted numerics | `'$7.25'`, `'£71.2833'` | 894 |
| Mixed date formats | `2022-01-15`, `15/01/2022`, `01-15-2022`, `January 15, 2022` | all |
| Impossible numeric values | age = -5 / 150 / 999, fare = $9999 | 7 |
| Missing values | age, fare, embarked, cabin (as in source) | 189 + 687 |
| Full-row duplicates | 3 appended copies | 3 |
| Duplicate IDs | 1 reused `Passenger_Id` with nulls | 1 |

Rebuild the raw file any time (idempotent):

```bash
.venv/bin/python src/fetch_data.py
```

## Pipeline (17 audited steps)

Each step is a single-purpose function in `src/cleaning.py`; the
`cleaning_pipeline` orchestrator applies them per `PipelineConfig` and writes an
`AuditEntry` (decision, rationale, before/after rows, affected count) for each:

1. **standardize_column_names** — canonical snake_case headers
2. **parse_currency_to_float** — strip `$`/`£`/commas from fare
3. **normalize_dates** — 4 formats → single datetime64 column
4. **normalize_categoricals ×2** — sex/embarked variants → canonical labels
5. **remove_out_of_range ×2** — age [0,100], fare [0,500] → *null* (impossible values, rows preserved)
6. **outlier[iqr] ×2** — fare/age flagged via 1.5×IQR, *policy=flag* (retained — extreme fares are genuine first-class tickets)
7. **impute ×3** — age→median (right-skewed), fare→median (monetary), embarked→mode (categorical)
8. **standardize_whitespace** — full_name/ticket/cabin
9. **validate_id_dtype** — passenger_id → int64
10. **remove_duplicate_rows** — 3 exact duplicates
11. **remove_duplicate_ids** — 1 duplicate ID (keep first)
12. **restore_integer_dtypes** — 4 count columns float→int64 after null removal

**Why these strategies (no blind deletion, no blanket mean-impute):**
- *Null, don't drop*, impossible ages/fares: the row is still 90% valid; nulling preserves it for imputation.
- *Median* for age/fare: both heavily right-skewed — mean would be pulled by the outliers we just flagged.
- *Mode* for embarked: categorical, no numeric strategy applies.
- *Flag, don't remove*, IQR outliers: a $512 fare is a real first-class suite, not an error.
- *Cabin left 77% null by design*: dropped in modeling contexts, never fabricated.

## DQ score (documented formula)

```
score = Σ weight_i × component_i          (all components capped at [0, 100])

completeness (0.30) = 100 − 2 × null%
uniqueness    (0.20) = 100 − 10 × dup%
validity      (0.20) = 100 − 5 × bad_numeric_cols − 5 × bad_date_cols
consistency   (0.15) = 100 − 3 × inconsistent_categoricals
accuracy      (0.15) = 100 − 5 × outlier_cols
```

Computed on the clean dataset: **95.4/100**
(completeness 89.7, uniqueness 100.0, validity 100.0, consistency 100.0, accuracy 90.0).
Weights are transparent inputs, not magic numbers — adjust in `src/reporting.py`.

## Running

```bash
# 1. Environment (uv) — or pip install -r requirements.txt
uv venv .venv && uv pip install -r requirements.txt

# 2. Rebuild raw data (optional; committed copy already present)
.venv/bin/python src/fetch_data.py

# 3. Run the full pipeline + generate all reports
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/data_cleaning_analysis.ipynb

# 4. Tests (41)
.venv/bin/python -m pytest tests/ -v
```

## Verification guarantees

- **Raw data unchanged** — notebook §9 reloads `data/raw/titanic_messy.csv`
  after the full pipeline and asserts equality; MD5 checked before/after runs.
- **Final dataset passes validation** — `run_all_validations` executes 12
  checks (schema, ID uniqueness, ranges, categoricals, nulls, dates); all pass.
- **Every number in reports is computed** — the HTML report, audit log and DQ
  score are all derived from the DataFrames at run time; nothing is hard-coded.
- **Tests use hand-computed fixtures** — e.g. the IQR test uses
  `[5,6,5,6,5,100]` where Q1=5, Q3=6 → fences [2.5, 7.5], so 100 is provably
  the only outlier.

## Key outputs

- `outputs/reports/data_quality_report.html` — schema profile, null heatmap,
  duplicate & outlier summaries, before/after comparison, embedded figures.
- `outputs/reports/cleaning_audit_report.md` — the 17-step log above, in full.
- `notebooks/data_cleaning_analysis.ipynb` — the whole story end-to-end:
  profiling → cleaning → validation → reporting → integrity check.
