"""Unit tests for profiling module."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from profiling import (
    profile_schema, null_report, duplicate_summary,
    detect_categorical_inconsistencies, mixed_date_summary
)


def test_profile_schema_returns_dataframe_with_expected_columns(messy_df):
    """profile_schema returns a DataFrame with documented columns."""
    schema_df = profile_schema(messy_df)
    expected_cols = ['column', 'inferred_dtype', 'n_unique', 'missing_count',
                     'missing_pct', 'is_numeric', 'is_date', 'is_categorical', 'sample_values']
    assert list(schema_df.columns) == expected_cols
    assert len(schema_df) == len(messy_df.columns)


def test_profile_schema_detects_numeric_categorical(messy_df):
    """profile_schema correctly classifies numeric and categorical columns."""
    schema_df = profile_schema(messy_df).set_index('column')
    assert schema_df.loc['Age_yrs', 'is_numeric'] == True
    assert schema_df.loc['SURVIVED', 'is_numeric'] == True
    # Cabin_No: 2 distinct values out of 5 rows (40% < 50% cardinality threshold)
    # -> classified categorical; SEX in this tiny fixture has 5/5 distinct raw
    # variants and is deliberately NOT treated as a low-cardinality categorical.
    assert schema_df.loc['Cabin_No', 'is_categorical'] == True
    assert schema_df.loc['Cabin_No', 'is_numeric'] == False


def test_null_report_sorted_by_severity(messy_df):
    """null_report sorts by null_pct descending."""
    nulls_df = null_report(messy_df)
    assert nulls_df['null_pct'].is_monotonic_decreasing


def test_duplicate_summary_full_row(messy_df):
    """duplicate_summary counts full-row duplicates."""
    dupe = duplicate_summary(messy_df)
    assert dupe['total_rows'] == 5
    assert dupe['full_duplicate_rows'] == 0
    assert dupe['full_duplicate_to_remove'] == 0


def test_duplicate_summary_key_based(messy_df):
    """duplicate_summary with key_columns counts ID duplicates."""
    dupe = duplicate_summary(messy_df, key_columns=['Passenger_Id'])
    assert dupe['key_duplicates']['duplicated_rows'] == 0
    assert dupe['key_duplicates']['to_remove'] == 0


def test_detect_categorical_inconsistencies_returns_variants(messy_df):
    """detect_categorical_inconsistencies exposes raw variants."""
    rep = detect_categorical_inconsistencies(messy_df, 'SEX')
    assert 'raw_value' in rep.columns
    assert 'stripped' in rep.columns
    assert 'lower' in rep.columns
    # Should detect ' MALE ', 'm', 'f' etc.
    assert len(rep) >= 3


def test_mixed_date_summary_detects_formats(messy_df):
    """mixed_date_summary identifies multiple date formats."""
    summary = mixed_date_summary(messy_df['Joined_Date'])
    assert 'format_detected' in summary.columns
    assert len(summary) >= 2  # at least Y-m-d and dd/mm/yyyy

