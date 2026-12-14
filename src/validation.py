"""
Data validation: schema checks and business-rule validation.

Reusable validators return structured results (dict of issues + summary),
so they can be embedded in reports and driven by tests.
"""
from typing import Dict, List, Optional, Callable
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def validate_schema(
    df: pd.DataFrame,
    expected_columns: List[str],
    required: List[str] = None,
    expected_dtypes: Dict[str, str] = None
) -> Dict:
    """
    Check column presence, optionality, and dtypes.

    Args:
        df: DataFrame to validate
        expected_columns: columns that must exist
        required: subset of expected_columns that must be non-nullable
        expected_dtypes: optional {col: 'int64'|'float64'|'object'|'datetime64[ns]'}

    Returns:
        dict with 'is_valid', 'issues' (list of strings), and details.
    """
    issues = []

    missing = [c for c in expected_columns if c not in df.columns]
    unexpected = [c for c in df.columns if c not in expected_columns]
    if missing:
        issues.append(f"Missing required columns: {missing}")
    if unexpected:
        issues.append(f"Unexpected columns present: {unexpected}")

    for c in (required or []):
        if c in df.columns and df[c].isna().any():
            issues.append(f"Required column '{c}' has {df[c].isna().sum()} nulls")

    if expected_dtypes:
        for col, dtype in expected_dtypes.items():
            if col in df.columns:
                actual = _canonical_dtype(df[col].dtype)
                if actual != _canonical_dtype(dtype):
                    issues.append(f"Column '{col}' dtype is '{df[col].dtype}', expected '{dtype}'")

    is_valid = len(issues) == 0
    logger.info(f"Schema validation {'PASSED' if is_valid else 'FAILED'} ({len(issues)} issues)")
    return {
        'is_valid': is_valid,
        'issues': issues,
        'missing_columns': missing,
        'unexpected_columns': unexpected,
        'n_rows': len(df),
    }


def _canonical_dtype(dtype) -> str:
    d = str(dtype)
    if d.startswith('datetime64'):
        return 'datetime'
    if d in ('int64', 'int32', 'Int64', 'int16'):
        return 'int'
    if d in ('float64', 'float32', 'Float64'):
        return 'float'
    if d in ('object', 'string', 'category', 'str'):
        return 'object'
    return d


def range_check(
    df: pd.DataFrame,
    column: str,
    lower: float,
    upper: float,
    numeric_series: pd.Series = None
) -> Dict:
    """
    Count values outside [lower, upper]. `numeric_series` allows checking a
    column whose raw representation is non-numeric (e.g. string fares).
    """
    series = numeric_series if numeric_series is not None else pd.to_numeric(df[column], errors='coerce')
    low = (series < lower).sum()
    high = (series > upper).sum()
    in_range = series.between(lower, upper).sum()
    result = {
        'column': column,
        'lower': lower,
        'upper': upper,
        'below_lower': int(low),
        'above_upper': int(high),
        'out_of_range_total': int(low + high),
        'in_range': int(in_range),
        'pass': bool((low + high) == 0),
    }
    if not result['pass']:
        logger.warning(f"range_check {column}: {result['out_of_range_total']} out-of-range values")
    return result


def id_uniqueness_check(df: pd.DataFrame, id_column: str) -> Dict:
    """Verify an ID column has no duplicate values (after nulls removed)."""
    ids = df[id_column].dropna()
    dups = ids.duplicated().sum()
    result = {
        'id_column': id_column,
        'total': int(len(df)),
        'non_null': int(len(ids)),
        'nulls': int(df[id_column].isna().sum()),
        'duplicate_ids': int(dups),
        'duplicate_values': ids[ids.duplicated(keep=False)].drop_duplicates().tolist(),
        'pass': bool(dups == 0),
    }
    return result


def categorical_validity(
    df: pd.DataFrame,
    column: str,
    allowed_values: List[str]
) -> Dict:
    """
    Verify all non-null values in `column` belong to `allowed_values`.
    Comparison is case-sensitive; normalize first if needed.
    """
    s = df[column].dropna()
    allowed_str = [str(v) for v in allowed_values]
    invalid = s[~s.astype(str).isin(allowed_str)]
    return {
        'column': column,
        'allowed': allowed_values,
        'n_checked': int(len(s)),
        'invalid_count': int(len(invalid)),
        'invalid_values': invalid.value_counts().to_dict() if len(invalid) else {},
        'pass': len(invalid) == 0,
    }


def no_nulls_check(df: pd.DataFrame, columns: List[str]) -> Dict:
    """Check that specified columns contain no nulls."""
    counts = {c: int(df[c].isna().sum()) for c in columns if c in df.columns}
    missing_cols = [c for c in columns if c not in df.columns]
    total = sum(counts.values())
    return {
        'columns': counts,
        'total_nulls': total,
        'missing_columns': missing_cols,
        'pass': total == 0 and not missing_cols,
    }


def date_validity(df: pd.DataFrame, column: str) -> Dict:
    """Verify column parses as datetime and has no out-of-bounds dates."""
    s = pd.to_datetime(df[column], errors='coerce')
    n_unparsed = s.isna().sum()
    valid_range = s.between(pd.Timestamp('1900-01-01'), pd.Timestamp('2100-01-01'))
    return {
        'column': column,
        'n_rows': int(len(df)),
        'unparsed_dates': int(n_unparsed - df[column].isna().sum()),
        'nulls': int(df[column].isna().sum()),
        'out_of_1900_2100': int((~valid_range & s.notna()).sum()),
        'pass': bool(n_unparsed == 0),
    }


def run_all_validations(
    df: pd.DataFrame,
    rules: Dict,
) -> pd.DataFrame:
    """
    Run a battery of validations defined in `rules` and return a results table.

    `rules` keys:
      - 'expected_columns': List[str]
      - 'required_columns': List[str]
      - 'id_column': str
      - 'ranges': {col: (lower, upper, numeric_col_or_None)}
      - 'categorical': {col: [allowed values]}
      - 'no_nulls_columns': List[str]
      - 'date_columns': List[str]
    """
    results = []

    if 'expected_columns' in rules:
        res = validate_schema(df, rules['expected_columns'], rules.get('required_columns'))
        results.append({'check': 'schema', 'pass': res['is_valid'],
                        'detail': '; '.join(res['issues']) or 'OK'})

    if rules.get('id_column'):
        res = id_uniqueness_check(df, rules['id_column'])
        results.append({'check': f"unique_{rules['id_column']}", 'pass': res['pass'],
                        'detail': f"{res['duplicate_ids']} duplicate IDs"})

    for col, (lo, hi, num_col) in (rules.get('ranges') or {}).items():
        res = range_check(df, col, lo, hi,
                          numeric_series=pd.to_numeric(df[num_col], errors='coerce') if num_col else None)
        results.append({'check': f"range_{col}", 'pass': res['pass'],
                        'detail': f"{res['out_of_range_total']} out-of-range values"})

    for col, allowed in (rules.get('categorical') or {}).items():
        res = categorical_validity(df, col, allowed)
        results.append({'check': f"categorical_{col}", 'pass': res['pass'],
                        'detail': f"{res['invalid_count']} invalid values"})

    if rules.get('no_nulls_columns'):
        res = no_nulls_check(df, rules['no_nulls_columns'])
        results.append({'check': 'no_nulls', 'pass': res['pass'],
                        'detail': f"{res['total_nulls']} nulls in {list(res['columns'].keys())}"})

    for col in (rules.get('date_columns') or []):
        res = date_validity(df, col)
        results.append({'check': f"date_{col}", 'pass': res['pass'],
                        'detail': f"{res['unparsed_dates']} unparsed, {res['nulls']} nulls"})

    table = pd.DataFrame(results)
    passed = table['pass'].sum() if len(table) else 0
    logger.info(f"Validations: {passed}/{len(table)} passed")
    return table
