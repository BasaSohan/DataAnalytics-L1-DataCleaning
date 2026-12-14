"""Unit tests for validation module."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from validation import (
    validate_schema, range_check, id_uniqueness_check,
    categorical_validity, no_nulls_check, date_validity, run_all_validations
)


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Cleaned-style DataFrame for validation tests."""
    rows = [
        dict(passenger_id=1, survived=0, pclass=3, full_name='Braund, Mr. Owen Harris',
             sex='male', age=22.0, siblings_spouse=1, parents_children=0,
             ticket='A/5 21171', fare=7.25, cabin=np.nan,
             embarked='S', joined_date=pd.Timestamp('2022-01-15')),
        dict(passenger_id=2, survived=1, pclass=1, full_name='Cumings, Mrs. John Bradley',
             sex='female', age=38.0, siblings_spouse=1, parents_children=0,
             ticket='PC 17599', fare=71.2833, cabin='C85',
             embarked='C', joined_date=pd.Timestamp('2022-01-15')),
        dict(passenger_id=3, survived=1, pclass=3, full_name='Heikkinen, Miss. Laina',
             sex='female', age=26.0, siblings_spouse=0, parents_children=0,
             ticket='STON/O2. 3101282', fare=7.925, cabin=np.nan,
             embarked='S', joined_date=pd.Timestamp('2022-01-15')),
    ]
    df = pd.DataFrame(rows)
    df['passenger_id'] = df['passenger_id'].astype(int)
    df['survived'] = df['survived'].astype(int)
    df['pclass'] = df['pclass'].astype(int)
    df['siblings_spouse'] = df['siblings_spouse'].astype(int)
    df['parents_children'] = df['parents_children'].astype(int)
    df['joined_date'] = pd.to_datetime(df['joined_date'])
    return df


def test_validate_schema_passes_on_clean(clean_df):
    """Schema validation passes when all columns match."""
    expected = ['passenger_id', 'survived', 'pclass', 'full_name', 'sex',
                'age', 'siblings_spouse', 'parents_children', 'ticket',
                'fare', 'cabin', 'embarked', 'joined_date']
    required = ['passenger_id', 'survived', 'pclass', 'sex', 'age', 'fare', 'embarked']
    dtypes = {
        'passenger_id': 'int64', 'survived': 'int64', 'pclass': 'int64',
        'full_name': 'object', 'sex': 'object', 'age': 'float64',
        'siblings_spouse': 'int64', 'parents_children': 'int64',
        'ticket': 'object', 'fare': 'float64', 'cabin': 'object',
        'embarked': 'object', 'joined_date': 'datetime64[ns]',
    }
    res = validate_schema(clean_df, expected, required, dtypes)
    assert res['is_valid'] is True
    assert res['issues'] == []


def test_validate_schema_fails_on_missing(clean_df):
    """Missing required columns are detected."""
    expected = ['passenger_id', 'survived', 'nonexistent']
    res = validate_schema(clean_df, expected)
    assert res['is_valid'] is False
    assert any('Missing required columns' in i for i in res['issues'])


def test_validate_schema_fails_on_dtype_mismatch(clean_df):
    """Wrong dtypes are detected."""
    dtypes = {'age': 'int64'}  # actually float64
    res = validate_schema(clean_df, list(clean_df.columns), expected_dtypes=dtypes)
    assert res['is_valid'] is False
    assert any("dtype is 'float64', expected 'int64'" in i for i in res['issues'])


def test_range_check_passes(clean_df):
    """range_check passes when all values in bounds."""
    res = range_check(clean_df, 'age', 0, 100)
    assert res['pass'] is True
    assert res['out_of_range_total'] == 0


def test_range_check_fails_on_out_of_bounds():
    """range_check catches out-of-bounds values."""
    df = pd.DataFrame({'col': [10, 50, 150, -5]})
    res = range_check(df, 'col', 0, 100)
    assert res['pass'] is False
    assert res['below_lower'] == 1  # -5
    assert res['above_upper'] == 1  # 150


def test_id_uniqueness_check_passes(clean_df):
    """Unique IDs pass."""
    res = id_uniqueness_check(clean_df, 'passenger_id')
    assert res['pass'] is True
    assert res['duplicate_ids'] == 0


def test_id_uniqueness_check_fails_on_duplicate():
    """Duplicate IDs are detected."""
    df = pd.DataFrame({'id': [1, 2, 2, 3]})
    res = id_uniqueness_check(df, 'id')
    assert res['pass'] is False
    assert res['duplicate_ids'] == 1
    assert 2 in res['duplicate_values']


def test_categorical_validity_passes(clean_df):
    """Valid categorical values pass."""
    res = categorical_validity(clean_df, 'sex', ['male', 'female'])
    assert res['pass'] is True
    assert res['invalid_count'] == 0


def test_categorical_validity_fails_on_invalid():
    """Invalid categorical values are detected."""
    df = pd.DataFrame({'col': ['a', 'b', 'c', 'invalid']})
    res = categorical_validity(df, 'col', ['a', 'b', 'c'])
    assert res['pass'] is False
    assert res['invalid_count'] == 1
    assert 'invalid' in res['invalid_values']


def test_no_nulls_check_passes(clean_df):
    """no_nulls_check passes when columns have no nulls."""
    res = no_nulls_check(clean_df, ['passenger_id', 'survived', 'age'])
    assert res['pass'] is True
    assert res['total_nulls'] == 0


def test_no_nulls_check_fails(clean_df):
    """no_nulls_check fails when columns have nulls."""
    df = clean_df.copy()
    df.loc[0, 'age'] = np.nan
    res = no_nulls_check(df, ['age'])
    assert res['pass'] is False
    assert res['total_nulls'] == 1


def test_date_validity_passes(clean_df):
    """Valid dates pass."""
    res = date_validity(clean_df, 'joined_date')
    assert res['pass'] is True
    assert res['unparsed_dates'] == 0


def test_run_all_validations_returns_table(clean_df):
    """run_all_validations produces a results DataFrame."""
    rules = {
        'expected_columns': list(clean_df.columns),
        'required_columns': ['passenger_id', 'survived', 'pclass'],
        'id_column': 'passenger_id',
        'ranges': {'age': (0, 100, None), 'fare': (0, 500, None)},
        'categorical': {'sex': ['male', 'female'], 'embarked': ['S', 'C', 'Q']},
        'no_nulls_columns': ['passenger_id', 'survived', 'pclass'],
        'date_columns': ['joined_date'],
    }
    table = run_all_validations(clean_df, rules)
    assert isinstance(table, pd.DataFrame)
    assert 'check' in table.columns
    assert 'pass' in table.columns
    assert table['pass'].all()

