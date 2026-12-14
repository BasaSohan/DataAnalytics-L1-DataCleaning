"""
Dataset schema and structural profiling.

Provides:
- Column-level schema & type inference
- Null count / percentage per column
- Duplicate row detection (full-row and key-based)
- Value counts for categorical columns
- Numeric summary statistics & range anomalies
- Categorical value inconsistency detection (case, whitespace, synonyms)
- Date format heterogeneity detection
"""
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema & structure
# ---------------------------------------------------------------------------

def profile_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer and report the schema of each column.

    Returns a DataFrame with one row per column:
      - name, inferred dtype, n_unique, missing_pct, is_categorical, is_numeric,
        is_date, sample values
    """
    logger.info(f"Profiling schema of {df.shape[0]} rows x {df.shape[1]} columns")
    records = []
    for col in df.columns:
        s = df[col]
        n_unique = s.nunique(dropna=True)
        missing_pct = s.isna().mean() * 100
        dtype_str = str(s.dtype)

        is_numeric = pd.api.types.is_numeric_dtype(s)
        is_date = _looks_like_dates(s)
        # Categorical: string/object with modest cardinality relative to row count
        is_categorical = pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
        if is_categorical:
            cardinality_ratio = n_unique / max(len(df), 1)
            if cardinality_ratio > 0.5:
                is_categorical = False

        sample = [str(v) for v in s.dropna().head(3).tolist()]
        records.append({
            'column': col,
            'inferred_dtype': dtype_str,
            'n_unique': n_unique,
            'missing_count': int(s.isna().sum()),
            'missing_pct': round(missing_pct, 2),
            'is_numeric': bool(is_numeric),
            'is_date': bool(is_date),
            'is_categorical': bool(is_categorical),
            'sample_values': ' | '.join(sample) if sample else '',
        })
    return pd.DataFrame(records)


def _looks_like_dates(s: pd.Series, threshold: float = 0.6) -> bool:
    """Heuristic: try multiple formats; return True if >= threshold parse as dates."""
    s = s.dropna()
    if len(s) == 0:
        return False
    formats = ['%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y', '%B %d, %Y', '%Y/%m/%d', '%d-%m-%Y']
    sample = s.head(200)
    parsed = 0
    for fmt in formats:
        try:
            parsed = sample.apply(lambda v: pd.to_datetime(str(v), format=fmt)).notna().sum()
            if parsed / len(sample) >= threshold:
                return True
        except Exception:
            continue
    # Fallback: plain pd.to_datetime
    try:
        guessed = pd.to_datetime(sample, errors='coerce', infer_datetime_format=True)
        return (guessed.notna().sum() / len(sample)) >= threshold
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Nulls
# ---------------------------------------------------------------------------

def null_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column null count and percentage, sorted by severity."""
    rep = pd.DataFrame({
        'column': df.columns,
        'null_count': df.isna().sum().values,
        'null_pct': (df.isna().mean() * 100).round(2).values,
    })
    rep = rep.sort_values('null_pct', ascending=False).reset_index(drop=True)
    logger.info(f"Null report: {len(rep[rep['null_count'] > 0])} columns have nulls")
    return rep


def null_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean matrix of missingness (row x col) for heatmap rendering."""
    return df.isna()


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------

def duplicate_summary(df: pd.DataFrame, key_columns: List[str] = None) -> Dict:
    """
    Detect full-row duplicates and, if a key is provided, duplicate keys.

    Returns a dict with counts and example rows.
    """
    full_dups = df.duplicated(keep=False).sum()
    full_dups_removed = df.duplicated(keep='first').sum()

    result = {
        'full_duplicate_rows': int(full_dups),
        'full_duplicate_to_remove': int(full_dups_removed),
        'total_rows': int(len(df)),
        'key_duplicates': None,
    }

    if key_columns:
        missing = [c for c in key_columns if c not in df.columns]
        if missing:
            result['key_duplicates'] = {'error': f"missing key columns {missing}"}
        else:
            key_dup = df.duplicated(subset=key_columns, keep=False).sum()
            key_dup_removed = df.duplicated(subset=key_columns, keep='first').sum()
            result['key_duplicates'] = {
                'key_columns': key_columns,
                'duplicated_rows': int(key_dup),
                'to_remove': int(key_dup_removed),
                'example_keys': df.loc[df.duplicated(subset=key_columns, keep=False),
                                       key_columns].drop_duplicates().head(5).to_dict('records'),
            }
    logger.info(f"Duplicate summary: {full_dups_removed} full-row dups; "
                f"key dups: {result['key_duplicates'].get('to_remove', 'n/a') if result['key_duplicates'] else 'n/a'}")
    return result


# ---------------------------------------------------------------------------
# Value distribution & categorical inconsistency
# ---------------------------------------------------------------------------

def categorical_distribution(df: pd.DataFrame, column: str, top_n: int = 20) -> pd.Series:
    """Value counts for a column (incl. how NaN is handled separately)."""
    return df[column].value_counts(dropna=False).head(top_n)


def detect_categorical_inconsistencies(
    df: pd.DataFrame,
    column: str,
    canonical_map: Dict[str, str] = None
) -> pd.DataFrame:
    """
    Detect value forms that collapse to the same canonical concept via
    case-folding / whitespace trims, and report which raw variants exist.
    """
    s = df[column].fillna('__NA__').astype(str)
    variants = s.value_counts(dropna=False)
    rows = []
    for raw, count in variants.items():
        rows.append({'raw_value': raw, 'count': int(count),
                    'stripped': raw.strip(), 'lower': raw.lower().strip()})
    rep = pd.DataFrame(rows)

    if canonical_map is not None:
        rep['canonical'] = rep['raw_value'].map(
            lambda v: canonical_map.get(str(v).strip().lower(), 'UNKNOWN')
        )
        rep = rep.sort_values(['canonical', 'count'], ascending=[True, False])
    return rep


# ---------------------------------------------------------------------------
# Numeric / range anomalies
# ---------------------------------------------------------------------------

def numeric_range_anomalies(
    df: pd.DataFrame,
    column: str,
    lower: float = None,
    upper: float = None,
    numeric_col: str = None
) -> pd.DataFrame:
    """
    Return rows where `column` falls outside [lower, upper].
    If `numeric_col` is given, `column` may be a non-numeric string series and
    the value will be pulled from `numeric_col` after conversion.
    """
    if numeric_col:
        series = pd.to_numeric(df[numeric_col], errors='coerce')
    else:
        series = pd.to_numeric(df[column], errors='coerce')

    mask = (series < lower) | (series > upper) if (lower is not None or upper is not None) else pd.Series(False, index=df.index)
    return df.loc[mask]


# ---------------------------------------------------------------------------
# Date format detection
# ---------------------------------------------------------------------------

def detect_date_formats(s: pd.Series, sample_size: int = 500) -> List[Dict]:
    """Attempt to parse a series with candidate formats; report which fit."""
    s = s.dropna().astype(str)
    head = s.head(sample_size)
    candidates = [
        '%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y', '%B %d, %Y',
        '%Y/%m/%d', '%d-%m-%Y', '%Y-%m-%d %H:%M:%S',
    ]
    report = []
    for fmt in candidates:
        try:
            parsed = pd.to_datetime(head, format=fmt, errors='coerce')
            match_pct = parsed.notna().mean() * 100
            report.append({'format': fmt, 'match_pct': round(match_pct, 1)})
        except Exception:
            report.append({'format': fmt, 'match_pct': 0.0})
    report.sort(key=lambda r: r['match_pct'], reverse=True)
    logger.info(f"Date format candidates: {report[:3]}")
    return report


def mixed_date_summary(s: pd.Series) -> pd.DataFrame:
    """How many distinct date-format styles are present in a column."""
    detected = detect_date_formats(s)
    styles = [d['format'] for d in detected if d['match_pct'] > 0]
    return pd.DataFrame({'format_detected': styles,
                         'match_pct': [d['match_pct'] for d in detected if d['match_pct'] > 0]})
