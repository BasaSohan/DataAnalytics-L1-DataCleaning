"""
Script to fetch the classic Titanic dataset and inject realistic data quality issues
to form a documented messy dataset for testing the cleaning pipeline.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import urllib.request

RAW_DIR = Path(__file__).resolve().parents[1] / 'data' / 'raw'
DEST_PATH = RAW_DIR / 'titanic_messy.csv'

# Public URL for original Titanic dataset (Stanford / GitHub raw)
URL = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'


def create_messy_dataset() -> Path:
    """
    Download clean Titanic dataset and introduce real-world quality flaws:
    - Messy column names (mixed case, spaces, typos)
    - Inconsistent categorical labels ('MALE', 'm', 'male', 'Female', 'f ')
    - Currency symbols in numeric column ('$7.25', '£14.4542', ' 53.10 ')
    - Negative & impossible age values (-5, 150, 999)
    - Mixed date formats in a date column ('2023-01-15', '15/01/2023', '01-15-2023')
    - Duplicate rows (full duplicates + duplicate IDs)
    - Extra trailing/leading spaces
    - Unnecessary/redundant columns
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    logger_msg = f"Fetching Titanic dataset from {URL}..."
    print(logger_msg)

    tmp_path = RAW_DIR / 'titanic_raw_base.csv'
    urllib.request.urlretrieve(URL, tmp_path)
    df = pd.read_csv(tmp_path)

    np.random.seed(42)

    # 1. Rename columns to messy naming conventions
    col_map = {
        'PassengerId': 'Passenger_Id ',  # trailing space
        'Survived': 'SURVIVED',           # uppercase
        'Pclass': 'p_class',             # snake_case with underscore
        'Name': 'Full Name',             # title space
        'Sex': 'SEX',                    # uppercase
        'Age': 'Age_yrs',                # suffix
        'SibSp': 'Siblings_Spouse',      # descriptive rename
        'Parch': 'Parents_Children',     # descriptive rename
        'Ticket': 'Ticket_Num',
        'Fare': 'Fare_USD',              # suffix
        'Cabin': 'Cabin_No',
        'Embarked': 'Embarked_Port',
    }
    df = df.rename(columns=col_map)

    # 2. Inconsistent categorical labels in 'SEX'
    sex_variations = ['male', 'Male', ' MALE ', 'm', 'female', 'Female', 'FEMALE', ' f ']
    df['SEX'] = [
        'MALE' if str(s).lower().startswith('m') and i % 3 == 0 else
        'm' if str(s).lower().startswith('m') and i % 3 == 1 else
        'male' if str(s).lower().startswith('m') else
        'FEMALE' if i % 3 == 0 else
        ' f ' if i % 3 == 1 else
        'Female'
        for i, s in enumerate(df['SEX'])
    ]

    # 3. Currency symbols & spaces in 'Fare_USD'
    formatted_fares = []
    for i, f in enumerate(df['Fare_USD']):
        if pd.isna(f):
            formatted_fares.append(f)
        elif i % 5 == 0:
            formatted_fares.append(f"${f:.2f}")
        elif i % 5 == 1:
            formatted_fares.append(f"£{f:.4f}")
        elif i % 5 == 2:
            formatted_fares.append(f" {f:.2f} ")
        elif i % 100 == 7:  # Outlier anomaly value
            formatted_fares.append("$9999.00")
        else:
            formatted_fares.append(str(f))
    df['Fare_USD'] = formatted_fares

    # 4. Range anomalies in 'Age_yrs' (negative ages, impossible ages)
    df.loc[10, 'Age_yrs'] = -5.0
    df.loc[50, 'Age_yrs'] = -1.0
    df.loc[150, 'Age_yrs'] = 150.0
    df.loc[300, 'Age_yrs'] = 999.0

    # 5. Add a mixed date column ('Joined_Date')
    dates = pd.date_range('2022-01-01', '2023-12-31', len(df))
    formatted_dates = []
    for i, d in enumerate(dates):
        if i % 4 == 0:
            formatted_dates.append(d.strftime('%Y-%m-%d'))
        elif i % 4 == 1:
            formatted_dates.append(d.strftime('%d/%m/%Y'))
        elif i % 4 == 2:
            formatted_dates.append(d.strftime('%m-%d-%Y'))
        else:
            formatted_dates.append(d.strftime('%B %d, %Y'))
    df['Joined_Date'] = formatted_dates

    # 6. Inconsistent categorical labels in 'Embarked_Port'
    port_map = {
        'S': ['S', 'Southampton', ' s ', 'SOUTHAMPTON'],
        'C': ['C', 'Cherbourg', 'c', 'CHERBOURG'],
        'Q': ['Q', 'Queenstown', ' q ', 'QUEENSTOWN'],
    }
    new_embarked = []
    for i, val in enumerate(df['Embarked_Port']):
        if pd.isna(val):
            new_embarked.append(val)
        else:
            options = port_map.get(val, [val])
            new_embarked.append(options[i % len(options)])
    df['Embarked_Port'] = new_embarked

    # 7. Inject full row duplicates (3 full duplicates)
    dupe_rows = df.iloc[[5, 12, 100]].copy()
    df = pd.concat([df, dupe_rows], ignore_index=True)

    # 8. Inject duplicate IDs (duplicate Passenger_Id with different data)
    df.loc[894, 'Passenger_Id '] = 5  # duplicate ID of row 4

    # Save messy dataset
    df.to_csv(DEST_PATH, index=False)
    print(f"Messy dataset generated: {DEST_PATH} ({len(df)} rows, {len(df.columns)} columns)")
    return DEST_PATH


if __name__ == '__main__':
    create_messy_dataset()
