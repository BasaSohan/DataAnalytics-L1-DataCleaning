# Cleaning Audit Log

**Generated:** 2026-12-13 20:57:48
**Total steps:** 17
**Rows before:** 895
**Rows after:** 891
**Total affected rows:** 2415

## Step-by-Step

| Step | Operation | Decision | Rationale | Before | After | Affected | Detail |
|------|-----------|----------|-----------|--------|-------|----------|--------|
| 1 | standardize_column_names | rename to canonical snake_case | Messy headers (spaces, mixed case, typos) break downstream joins | 895 | 895 | 0 | renamed ['Passenger_Id ', 'SURVIVED', 'p_class', 'Full Name', 'SEX', 'Age_yrs', 'Siblings_Spouse', 'Parents_Children', 'Ticket_Num', 'Fare_USD', 'Cabin_No', 'Embarked_Port', 'Joined_Date'] |
| 2 | parse_currency_to_float | convert 'fare' to float64 | Column carried currency symbols ('$','£') and stray spaces; numeric operations need clean floats | 895 | 895 | 894 |  |
| 3 | normalize_dates | parse 'joined_date' to datetime64 | Mixed date formats prevented time-series ops; unified to datetime | 895 | 895 | 1 | formats=['%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y', '%B %d, %Y'], NaT_after=1 |
| 4 | normalize_categoricals | map 'sex' variants to canonical | Inconsistent labels (case/whitespace/synonyms) inflate unique counts and break group-bys; canonical mapping unifies them | 895 | 895 | 298 | variants->canonical: [('male', 'male'), ('m', 'male'), ('female', 'female'), ('f', 'female')] |
| 5 | normalize_categoricals | map 'embarked' variants to canonical | Inconsistent labels (case/whitespace/synonyms) inflate unique counts and break group-bys; canonical mapping unifies them | 895 | 895 | 892 | variants->canonical: [('s', 'S'), ('southampton', 'S'), ('c', 'C'), ('cherbourg', 'C'), ('q', 'Q'), ('queenstown', 'Q')] |
| 6 | remove_out_of_range[null] | age -> null out-of-range | Ages < 0 or > 100 are impossible for Titanic passengers; nulling preserves row for other columns | 895 | 895 | 4 | policy=null (rationale: Ages < 0 or > 100 are impossible for Titanic passengers; nulling preserves row for other columns) |
| 7 | remove_out_of_range[null] | fare -> null out-of-range | Fare > 500 is a data entry error (e.g. $9999); nulling allows median imputation | 895 | 895 | 3 | policy=null (rationale: Fare > 500 is a data entry error (e.g. $9999); nulling allows median imputation) |
| 8 | outlier[iqr] | fare: flag 115 outliers | Extreme fares are valid first-class tickets; flag for analyst review | 895 | 895 | 115 | method=iqr, policy=flag |
| 9 | outlier[iqr] | age: flag 11 outliers | Older passengers are valid; flag but retain | 895 | 895 | 11 | method=iqr, policy=flag |
| 10 | impute_numeric | age: fill 182 nulls via median | Age is right-skewed; median robust to outliers. Preserves central tendency better than mean. | 895 | 895 | 182 | strategy=median, rationale=Age is right-skewed; median robust to outliers. Preserves central tendency better than mean. |
| 11 | impute_numeric | fare: fill 4 nulls via median | Fare is heavily right-skewed; median is standard for monetary imputation. | 895 | 895 | 4 | strategy=median, rationale=Fare is heavily right-skewed; median is standard for monetary imputation. |
| 12 | impute_numeric | embarked: fill 3 nulls via mode | Categorical column; mode (S=Southampton) is the most common embark port. | 895 | 895 | 3 | strategy=mode, rationale=Categorical column; mode (S=Southampton) is the most common embark port. |
| 13 | standardize_whitespace | strip ['full_name', 'ticket', 'cabin'] | Leading/trailing spaces create phantom distinct values | 895 | 895 | 0 |  |
| 14 | validate_id_dtype | drop rows with non-numeric passenger_id -> int64 | A valid pipeline needs a trustworthy primary key | 895 | 895 | 0 |  |
| 15 | remove_duplicate_rows | drop 3 exact duplicate rows | Exact duplicates (likely export/append artifacts) double-count events | 895 | 892 | 3 |  |
| 16 | remove_duplicate_ids | drop 1 duplicate passenger_ids (keep first) | One row per passenger; duplicate IDs corrupt per-customer analytics | 892 | 891 | 1 |  |
| 17 | restore_integer_dtypes | cast 4 columns back to int64 | Float dtype was forced by the (now-removed) null rows; restoring int64 matches the true semantics of count/flag columns | 891 | 891 | 4 | columns=['survived', 'pclass', 'siblings_spouse', 'parents_children'] |

---
*End of audit log*