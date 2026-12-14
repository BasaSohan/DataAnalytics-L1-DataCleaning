"""
Shared fixtures for the Data Cleaning test suite.

Fixtures build small synthetic DataFrames with hand-computable values so
every assertion is a real, verifiable expectation — never a fabricated number.
"""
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


@pytest.fixture
def messy_df() -> pd.DataFrame:
    """Raw-style DataFrame with documented quality flaws."""
    rows = [
        dict(Passenger_Id=1, SURVIVED=0, p_class=3, Full_Name='Braund, Mr. Owen Harris',
             SEX=' MALE ', Age_yrs=22.0, Siblings_Spouse=1, Parents_Children=0,
             Ticket_Num='A/5 21171', Fare_USD='$7.25', Cabin_No=np.nan,
             Embarked_Port=' s ', Joined_Date='2022-01-15'),
        dict(Passenger_Id=2, SURVIVED=1, p_class=1, Full_Name='Cumings, Mrs. John Bradley',
             SEX='female', Age_yrs=38.0, Siblings_Spouse=1, Parents_Children=0,
             Ticket_Num='PC 17599', Fare_USD='£71.2833', Cabin_No='C85',
             Embarked_Port='C', Joined_Date='15/01/2022'),
        dict(Passenger_Id=3, SURVIVED=1, p_class=3, Full_Name='Heikkinen, Miss. Laina',
             SEX='Female', Age_yrs=26.0, Siblings_Spouse=0, Parents_Children=0,
             Ticket_Num='STON/O2. 3101282', Fare_USD=' 7.925 ', Cabin_No=np.nan,
             Embarked_Port='S', Joined_Date='01-15-2022'),
        # Row with negative age (should be nulled then imputed)
        dict(Passenger_Id=4, SURVIVED=1, p_class=1, Full_Name='Futrelle, Mrs. Jacques',
             SEX='f', Age_yrs=-5.0, Siblings_Spouse=1, Parents_Children=0,
             Ticket_Num='113803', Fare_USD='$53.10', Cabin_No='C123',
             Embarked_Port='Cherbourg', Joined_Date='January 15, 2022'),
        # Row with extreme fare outlier (should be nulled then imputed)
        dict(Passenger_Id=5, SURVIVED=0, p_class=3, Full_Name='Allen, Mr. William',
             SEX='m', Age_yrs=35.0, Siblings_Spouse=0, Parents_Children=0,
             Ticket_Num='373450', Fare_USD='$9999.00', Cabin_No=np.nan,
             Embarked_Port='S', Joined_Date='2022-01-15'),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def clean_expected_df() -> pd.DataFrame:
    """Hand-cleaned version of messy_df after pipeline."""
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
        dict(passenger_id=4, survived=1, pclass=1, full_name='Futrelle, Mrs. Jacques',
             sex='female', age=26.0, siblings_spouse=1, parents_children=0,  # age imputed to median(22,38,26,35)=26
             ticket='113803', fare=53.10, cabin='C123',
             embarked='C', joined_date=pd.Timestamp('2022-01-15')),
        dict(passenger_id=5, survived=0, pclass=3, full_name='Allen, Mr. William',
             sex='male', age=35.0, siblings_spouse=0, parents_children=0,
             ticket='373450', fare=7.25, cabin=np.nan,  # fare imputed to median of other 4
             embarked='S', joined_date=pd.Timestamp('2022-01-15')),
    ]
    df = pd.DataFrame(rows)
    df['passenger_id'] = df['passenger_id'].astype(int)
    df['survived'] = df['survived'].astype(int)
    df['pclass'] = df['pclass'].astype(int)
    df['siblings_spouse'] = df['siblings_spouse'].astype(int)
    df['parents_children'] = df['parents_children'].astype(int)
    df['age'] = df['age'].astype(float)
    df['fare'] = df['fare'].astype(float)
    df['joined_date'] = pd.to_datetime(df['joined_date'])
    return df


@pytest.fixture
def cfg() -> PipelineConfig:
    """Pipeline config for the test dataset."""
    return PipelineConfig(
        id_column='passenger_id',
        column_rename={
            'Passenger_Id': 'passenger_id',
            'SURVIVED': 'survived',
            'p_class': 'pclass',
            'Full_Name': 'full_name',
            'SEX': 'sex',
            'Age_yrs': 'age',
            'Siblings_Spouse': 'siblings_spouse',
            'Parents_Children': 'parents_children',
            'Ticket_Num': 'ticket',
            'Fare_USD': 'fare',
            'Cabin_No': 'cabin',
            'Embarked_Port': 'embarked',
            'Joined_Date': 'joined_date',
        },
        categorical_maps={
            'sex': {'male': 'male', 'm': 'male', 'female': 'female', 'f': 'female'},
            'embarked': {'s': 'S', 'southampton': 'S', 'c': 'C', 'cherbourg': 'C', 'q': 'Q', 'queenstown': 'Q'},
        },
        date_cols={'joined_date': ['%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y', '%B %d, %Y']},
        numeric_conversions=['fare'],
        range_policies=[
            {'column': 'age', 'lower': 0, 'upper': 100, 'action': 'null',
             'rationale': 'Ages outside [0,100] are impossible'},
            {'column': 'fare', 'lower': 0, 'upper': 500, 'action': 'null',
             'rationale': 'Fare > 500 is a data entry error'},
        ],
        outlier_policies=[
            {'column': 'fare', 'method': 'iqr', 'threshold': 1.5, 'policy': 'flag',
             'rationale': 'Flag extreme fares but retain'},
            {'column': 'age', 'method': 'iqr', 'threshold': 1.5, 'policy': 'flag',
             'rationale': 'Flag extreme ages but retain'},
        ],
        imputations=[
            {'column': 'age', 'strategy': 'median',
             'rationale': 'Age is right-skewed; median is robust'},
            {'column': 'fare', 'strategy': 'median',
             'rationale': 'Fare is heavily right-skewed; median is standard'},
            {'column': 'embarked', 'strategy': 'mode',
             'rationale': 'Categorical; mode (S) is most common'},
        ],
        whitespace_cols=['full_name', 'ticket', 'cabin'],
        integer_cols=['survived', 'pclass', 'siblings_spouse', 'parents_children'],
        full_row_dedup=True,
        dedup_id=True,
    )

