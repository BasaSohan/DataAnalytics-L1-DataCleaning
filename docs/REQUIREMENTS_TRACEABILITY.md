# Task 3 — Requirements Traceability

Maps every task requirement to its implementation, output, and proof.

## Required features (14)

| # | Requirement | Implementation | Where to see it |
|---|---|---|---|
| 1 | Schema / structural profiling | `profiling.profile_schema` (dtype, n_unique, missing %, numeric/date/categorical inference per column) | Notebook §2; HTML report "Schema" table |
| 2 | Null count + pct per column | `profiling.null_report` (sorted by severity) + `null_heatmap_data` | Notebook §3; `outputs/figures/missing_bar.png`, `missing_heatmap.png` |
| 3 | Duplicate detection & removal | `profiling.duplicate_summary` (full-row + key-based), `cleaning.remove_duplicate_rows`, `cleaning.remove_duplicate_ids` | Audit steps 15–16 (3 + 1 rows removed); Notebook §5 |
| 4 | Dtype validation | `validation.validate_schema` with `_canonical_dtype` (int/float/object/datetime families); `cleaning.restore_integer_dtypes` | Notebook §8 validation table (schema check); final CSV dtypes int64/float64/str/bool |
| 5 | Invalid / range anomaly detection | `profiling.numeric_range_anomalies`, `cleaning.remove_out_of_range` (4 actions), `validation.range_check` | Audit steps 6–7 (4 age + 3 fare anomalies nulled); Notebook §4 |
| 6 | Inconsistent categorical detection | `profiling.detect_categorical_inconsistencies` (case/whitespace/synonym variants) | Notebook §4 (SEX: 5 variants, Embarked: 6 variants) |
| 7 | Date format normalization | `profiling.detect_date_formats`, `cleaning.normalize_dates` (per-value multi-format parse) | Audit step 3 (4 formats → datetime64); Notebook §4 |
| 8 | Numeric / monetary conversion | `cleaning.parse_currency_to_float` (strips `$`, `£`, commas, whitespace) | Audit step 2 (894 values converted); Notebook §4 |
| 9 | Column-specific missing-value treatment w/ justification | `cleaning.impute_numeric_column` (median/mean/mode/zero/constant) driven by per-column `imputations` config, each with written rationale in audit log | Audit steps 10–12 (age→median 182, fare→median 4, embarked→mode 3); README "Why these strategies" |
| 10 | IQR + z-score outlier identification | `cleaning.identify_outliers_iqr`, `cleaning.identify_outliers_zscore` | Notebook §6; `outputs/figures/outlier_boxplots.png` |
| 11 | Explicit retain/cap/remove outlier decisions | `cleaning.apply_outlier_policy` (`policy=flag/cap/remove`); config chose **flag** for fare (115) and age (11) with rationale | Audit steps 8–9; README strategy table |
| 12 | Label / format standardization | `cleaning.normalize_categoricals`, `cleaning.standardize_whitespace`, `cleaning.standardize_column_names` | Audit steps 1, 4, 5, 13 |
| 13 | ID & categorical validation | `validation.id_uniqueness_check`, `validation.categorical_validity`; `cleaning.validate_id_dtype` | Notebook §8 (unique_passenger_id ✓, categorical_sex ✓, categorical_embarked ✓) |
| 14 | CSV export | Notebook §9 → `data/processed/cleaned_dataset.csv` (891 × 15) | File on disk, reloaded & verified |

## Advanced engineering — reusable DQ reporting engine

| Requirement | Implementation | Where to see it |
|---|---|---|
| Column-level quality report | `reporting.column_quality_report` (dtype, nulls, uniques, per-column verdicts) | HTML report, per-column table |
| Missing-value heatmap | `reporting.plot_missing_heatmap` / `plot_missing_bar` | `outputs/figures/*.png`, embedded in HTML |
| Duplicate summary | `reporting.duplicate_report` | HTML "Duplicates" section; Notebook §5 |
| Outlier summary | `reporting.outlier_summary` (per-column IQR/z counts) | HTML "Outliers" section; Notebook §6 |
| Schema validation report | `reporting.schema_validation_report` | HTML + Notebook §8 (12/12 pass) |
| Before/after comparison | `reporting.before_after_comparison` (rows, cols, nulls, dupes, dtype counts) | HTML; Notebook §7 ("Clean shape: (891, 15) (was (895, 13))") |
| Cleaning audit log | `cleaning.AuditLog` / `AuditEntry`; `reporting.write_audit_log` | `outputs/reports/cleaning_audit_report.md` + `.csv` (17 steps, each with decision + rationale) |
| Documented DQ score, transparent calc | `reporting.calculate_dq_score` — weights & formula printed in output | Notebook §8 output (score 95.4; formula string in the dict); README formula block |

## Deliverables checklist

| Deliverable | Status |
|---|---|
| `notebooks/data_cleaning_analysis.ipynb` | ✅ 14 code cells, executes with 0 errors (clean-kernel nbconvert) |
| `src/profiling.py` | ✅ 8 public functions |
| `src/cleaning.py` | ✅ 20+ single-purpose ops + AuditLog + PipelineConfig + orchestrator |
| `src/validation.py` | ✅ 7 validators + `run_all_validations` rules engine |
| `src/reporting.py` | ✅ figures, HTML report, audit writer, DQ score |
| `data/raw/` | ✅ `titanic_messy.csv` (+ pristine `titanic_raw_base.csv`), MD5-verified unmodified |
| `data/processed/cleaned_dataset.csv` | ✅ 891 × 15 |
| `outputs/reports/data_quality_report.html` | ✅ self-contained, base64 figures |
| `outputs/reports/cleaning_audit_report.md` | ✅ 17 steps |
| `README.md` | ✅ with computed findings |
| `requirements.txt` | ✅ pandas, numpy, matplotlib, seaborn, jupyter, pytest |
| `tests/` | ✅ 41 tests, all passing |

## Constraint compliance

| Constraint | Proof |
|---|---|
| Raw dataset preserved unmodified | Notebook §9 reloads raw file post-pipeline and asserts equality; MD5 `625c1f2736b7484f2a608023569c4988` identical before/after execution |
| No credentials / secrets | Public-domain dataset from a public GitHub raw URL; no auth anywhere in source |
| Report numbers computed, never fabricated | Every report/score derives from DataFrames at runtime (`calculate_dq_score`, `null_report`, etc.); test expectations are hand-computed from fixture values |

## Test coverage by required area

| Area (required by task) | Tests |
|---|---|
| Null handling | `test_impute_numeric_median_strategy`, `test_impute_numeric_mode_strategy`, `test_impute_numeric_zero_strategy`, `test_no_nulls_check_*` |
| Duplicates | `test_remove_duplicate_rows_keeps_first`, `test_remove_duplicate_ids_keeps_first`, `test_duplicate_summary_*` |
| Categorical normalization | `test_normalize_categoricals_maps_variants`, `test_normalize_categoricals_unmapped_becomes_nan`, `test_detect_categorical_inconsistencies_returns_variants` |
| Data types | `test_restore_integer_dtypes_*`, `test_validate_schema_*`, `test_parse_currency_to_float_*` |
| Outlier treatment | `test_identify_outliers_iqr`, `test_remove_out_of_range_*` (null/cap/remove/flag actions) |
| Dates | `test_normalize_dates_mixed_formats`, `test_normalize_dates_unparseable_becomes_nat`, `test_date_validity_passes`, `test_mixed_date_summary_detects_formats` |
| End-to-end | `test_cleaning_pipeline_end_to_end`, `test_cleaning_pipeline_audit_log_captures_decisions` |

**Final counts: 41 tests, 41 passed. Notebook: 14/14 cells, 0 errors. Validations: 12/12. DQ score: 95.4/100.**
