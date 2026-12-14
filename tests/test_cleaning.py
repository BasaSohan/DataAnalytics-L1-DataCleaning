"""Unit tests for cleaning operations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cleaning import (
    parse_currency_to_float,
    normalize_dates,
    normalize_categoricals,
    remove_out_of_range,
    identify_outliers_iqr,
    impute_numeric_column,
    remove_duplicate_rows,
    remove_duplicate_ids,
    restore_integer_dtypes,
    standardize_column_names,
    cleaning_pipeline,
    PipelineConfig,
)


# ---------------------------------------------------------------------------
# parse_currency_to_float
# ---------------------------------------------------------------------------

def test_parse_currency_to_float_handles_symbols():
    """Convert $, £, whitespace, plain strings to float."""
    s = pd.Series(['$7.25', '£14.4542', ' 53.10 ', '7.925', np.nan])
    out = parse_currency_to_float(s)
    assert out.iloc[0] == pytest.approx(7.25)
    assert out.iloc[1] == pytest.approx(14.4542)
    assert out.iloc[2] == pytest.approx(53.10)
    assert out.iloc[3] == pytest.approx(7.925)
    assert pd.isna(out.iloc[4])


def test_parse_currency_to_float_handles_invalid():
    """Non-numeric strings become NaN, not errors."""
    s = pd.Series(['$7.25', 'N/A', 'unknown', ''])
    out = parse_currency_to_float(s)
    assert out.iloc[0] == pytest.approx(7.25)
    assert pd.isna(out.iloc[1])
    assert pd.isna(out.iloc[2])
    assert pd.isna(out.iloc[3])


# ---------------------------------------------------------------------------
# normalize_dates
# ---------------------------------------------------------------------------

def test_normalize_dates_mixed_formats():
    """Parse multiple date formats to datetime64."""
    s = pd.Series(['2022-01-15', '15/01/2022', '01-15-2022', 'January 15, 2022', np.nan])
    out = normalize_dates(s, ['%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y', '%B %d, %Y'])
    assert pd.api.types.is_datetime64_any_dtype(out)  # datetime64[ns] on older pandas, [us] on 3.x
    assert all(v == pd.Timestamp('2022-01-15') for v in out.dropna())
    assert pd.isna(out.iloc[4])


def test_normalize_dates_unparseable_becomes_nat():
    """Unparseable dates become NaT, not errors."""
    s = pd.Series(['2022-01-15', 'not-a-date', np.nan])
    out = normalize_dates(s, ['%Y-%m-%d'])
    assert pd.api.types.is_datetime64_any_dtype(out)
    assert out.iloc[0] == pd.Timestamp('2022-01-15')
    assert pd.isna(out.iloc[1])
    assert pd.isna(out.iloc[2])


# ---------------------------------------------------------------------------
# normalize_categoricals
# ---------------------------------------------------------------------------

def test_normalize_categoricals_maps_variants():
    """Map raw categorical variants to canonical values (case/space insensitive)."""
    df = pd.DataFrame({'col': [' MALE ', 'm', 'Female', 'f', 'female', np.nan]})
    cmap = {'male': 'male', 'm': 'male', 'f': 'female', 'female': 'female'}
    out, n_changed = normalize_categoricals(df, 'col', cmap)
    # Mapped values: ' MALE '->male, 'm'->male, 'Female'->female, 'f'->female,
    # 'female'->female, NaN stays NaN.
    assert out['col'].dropna().tolist() == ['male', 'male', 'female', 'female', 'female']
    assert out['col'].isna().tolist() == [False] * 5 + [True]
    # n_changed counts positions where the mapped value differs from the raw
    # (stripped/lowercased) string: only 'm'->'male' and 'f'->'female'.
    # NaN is preserved by pandas 3.x str dtype, so the NaN slot is unchanged.
    assert n_changed == 2


def test_normalize_categoricals_unmapped_becomes_nan():
    """Unmapped variants become NaN."""
    df = pd.DataFrame({'col': [' MALE ', 'unknown']})
    cmap = {'male': 'male'}
    out, _ = normalize_categoricals(df, 'col', cmap)
    assert out['col'].iloc[1] is np.nan or pd.isna(out['col'].iloc[1])


# ---------------------------------------------------------------------------
# remove_out_of_range
# ---------------------------------------------------------------------------

def test_remove_out_of_range_null_action():
    """action='null' sets out-of-range to NaN."""
    df = pd.DataFrame({'col': [10, 50, 150, 200, -5]})
    out, n, _ = remove_out_of_range(df, 'col', lower=0, upper=100, action='null')
    assert n == 3  # 150, 200 above upper; -5 below lower
    assert pd.isna(out['col'].iloc[2])
    assert pd.isna(out['col'].iloc[3])
    assert pd.isna(out['col'].iloc[4])
    assert out['col'].iloc[0] == 10
    assert out['col'].iloc[1] == 50


def test_remove_out_of_range_cap_action():
    """action='cap' clips values to bounds."""
    df = pd.DataFrame({'col': [10, 50, 150, 200, -5]})
    out, n, _ = remove_out_of_range(df, 'col', lower=0, upper=100, action='cap')
    assert n == 3
    assert out['col'].iloc[2] == 100  # 150 clipped to upper
    assert out['col'].iloc[3] == 100  # 200 clipped to upper
    assert out['col'].iloc[4] == 0    # -5 clipped to lower


def test_remove_out_of_range_remove_action():
    """action='remove' drops out-of-range rows."""
    df = pd.DataFrame({'col': [10, 50, 150, 200, -5]})
    out, n, _ = remove_out_of_range(df, 'col', lower=0, upper=100, action='remove')
    assert n == 3  # 150, 200, -5 dropped
    assert len(out) == 2
    assert list(out['col']) == [10, 50]


def test_remove_out_of_range_flag_action():
    """action='flag' adds boolean column without dropping."""
    df = pd.DataFrame({'col': [10, 150, 200]})
    out, n, mask = remove_out_of_range(df, 'col', lower=0, upper=100, action='flag')
    assert n == 2
    assert 'col_out_of_range' in out.columns
    assert list(out['col_out_of_range']) == [False, True, True]


# ---------------------------------------------------------------------------
# identify_outliers_iqr
# ---------------------------------------------------------------------------

def test_identify_outliers_iqr():
    """IQR 1.5x fences flag extreme values."""
    s = pd.Series([5, 6, 5, 6, 5, 100])
    mask = identify_outliers_iqr(s, k=1.5)
    # Linear interpolation: Q1=5.0, Q3=6.0, IQR=1.0 -> fences [2.5, 7.5]
    # 100 is the only outlier
    assert int(mask.sum()) == 1
    assert bool(mask.iloc[5])
    assert not mask.iloc[0]


# ---------------------------------------------------------------------------
# impute_numeric_column
# ---------------------------------------------------------------------------

def test_impute_numeric_median_strategy():
    """Median strategy fills with median of non-null values."""
    df = pd.DataFrame({'col': [10.0, 20.0, np.nan, 40.0]})
    out, n = impute_numeric_column(df, 'col', strategy='median')
    assert n == 1
    assert out['col'].iloc[2] == 20.0  # median of [10, 20, 40]


def test_impute_numeric_mode_strategy():
    """Mode strategy fills with most frequent value (works for categorical)."""
    df = pd.DataFrame({'col': ['a', 'b', 'a', np.nan, 'c']})
    out, n = impute_numeric_column(df, 'col', strategy='mode')
    assert n == 1
    assert out['col'].iloc[3] == 'a'  # mode is 'a'


def test_impute_numeric_zero_strategy():
    """Zero strategy fills with 0."""
    df = pd.DataFrame({'col': [10.0, np.nan, 30.0]})
    out, n = impute_numeric_column(df, 'col', strategy='zero')
    assert n == 1
    assert out['col'].iloc[1] == 0.0


# ---------------------------------------------------------------------------
# remove_duplicate_rows
# ---------------------------------------------------------------------------

def test_remove_duplicate_rows_keeps_first():
    """Full-row duplicates removed, first kept."""
    df = pd.DataFrame({'a': [1, 2, 2, 3], 'b': [4, 5, 5, 6]})
    out, removed = remove_duplicate_rows(df)
    assert removed == 1
    assert len(out) == 3
    assert list(out['a']) == [1, 2, 3]


# ---------------------------------------------------------------------------
# remove_duplicate_ids
# ---------------------------------------------------------------------------

def test_remove_duplicate_ids_keeps_first():
    """Duplicate IDs removed, first occurrence kept."""
    df = pd.DataFrame({'id': [1, 2, 2, 3], 'val': [10, 20, 30, 40]})
    out, removed = remove_duplicate_ids(df, 'id')
    assert removed == 1
    assert len(out) == 3
    assert list(out['id']) == [1, 2, 3]
    # The first occurrence (val=20) is kept, second (val=30) dropped
    assert out.loc[out['id'] == 2, 'val'].iloc[0] == 20


# ---------------------------------------------------------------------------
# restore_integer_dtypes
# ---------------------------------------------------------------------------

def test_restore_integer_dtypes_no_nulls():
    """Float columns with no nulls cast back to int64."""
    df = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
    out, n = restore_integer_dtypes(df, ['a', 'b'])
    assert n == 2
    assert out['a'].dtype == 'int64'
    assert out['b'].dtype == 'int64'


def test_restore_integer_dtypes_skips_nulls():
    """Columns with nulls remain float."""
    df = pd.DataFrame({'a': [1.0, 2.0, np.nan], 'b': [4.0, 5.0, 6.0]})
    out, n = restore_integer_dtypes(df, ['a', 'b'])
    assert n == 1  # only 'b' restored
    assert out['a'].dtype == 'float64'
    assert out['b'].dtype == 'int64'


# ---------------------------------------------------------------------------
# standardize_column_names
# ---------------------------------------------------------------------------

def test_standardize_column_names_strips_whitespace():
    """Column names with surrounding whitespace are stripped."""
    df = pd.DataFrame(columns=[' col1 ', 'col2', ' col3 '])
    out = standardize_column_names(df, {})
    assert list(out.columns) == ['col1', 'col2', 'col3']


# ---------------------------------------------------------------------------
# cleaning_pipeline integration test
# ---------------------------------------------------------------------------

def test_cleaning_pipeline_end_to_end(messy_df, cfg):
    """Full pipeline produces expected shape, dtypes, and no nulls in key cols."""
    clean, audit = cleaning_pipeline(messy_df, cfg)

    # Shape: 5 rows (4 full-row unique + 1 duplicate removed by dedup_id if any)
    assert len(clean) == 5

    # Key columns have no nulls
    for col in ['passenger_id', 'survived', 'pclass', 'sex', 'age', 'fare', 'embarked', 'joined_date']:
        assert clean[col].isna().sum() == 0, f"{col} has nulls"

    # Integer columns are int64
    for col in ['passenger_id', 'survived', 'pclass', 'siblings_spouse', 'parents_children']:
        assert clean[col].dtype == 'int64', f"{col} dtype is {clean[col].dtype}"

    # Flag columns exist and are bool
    assert 'fare_outlier' in clean.columns
    assert 'age_outlier' in clean.columns
    assert clean['fare_outlier'].dtype == 'bool'
    assert clean['age_outlier'].dtype == 'bool'

    # Audit log has entries
    audit_df = audit.to_dataframe()
    assert len(audit_df) > 5  # at least rename, currency, dates, categoricals, range, outliers, impute, whitespace, id, dedup


def test_cleaning_pipeline_audit_log_captures_decisions(messy_df, cfg):
    """Audit log records decisions with rationale."""
    clean, audit = cleaning_pipeline(messy_df, cfg)
    audit_df = audit.to_dataframe()

    # Check some key operations are logged
    ops = set(audit_df['operation'])
    assert 'standardize_column_names' in ops
    assert 'parse_currency_to_float' in ops
    assert 'normalize_dates' in ops
    assert 'normalize_categoricals' in ops
    assert 'remove_out_of_range[null]' in ops
    assert any('outlier' in o for o in ops)
    assert 'impute_numeric' in ops
    assert 'restore_integer_dtypes' in ops
    assert 'remove_duplicate_rows' in ops
    assert 'remove_duplicate_ids' in ops

    # Each entry has rationale
    assert audit_df['rationale'].notna().all()
    assert (audit_df['rationale'].str.len() > 0).all()

