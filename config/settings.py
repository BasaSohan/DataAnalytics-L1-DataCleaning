"""
Central configuration for data cleaning pipeline.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Paths
RAW_DATA = PROJECT_ROOT / 'data' / 'raw' / 'titanic_messy.csv'
PROCESSED_DATA = PROJECT_ROOT / 'data' / 'processed' / 'cleaned_dataset.csv'
FIGURES_DIR = PROJECT_ROOT / 'outputs' / 'figures'
REPORTS_DIR = PROJECT_ROOT / 'outputs' / 'reports'

# Reproducibility
RANDOM_SEED = 42

# Dataset provenance
DATASET = {
    'name': 'Messy Titanic Dataset',
    'source': 'Derived from classic Titanic dataset (Kaggle/OpenML) with introduced real-world quality flaws',
    'raw_rows': 891,
    'raw_columns': 12,
    'license': 'Public domain (CC0)',
    'description': 'Real Titanic dataset injected with authentic data quality flaws: '
                   'casing inconsistencies, mixed dates, string currency symbols, '
                   'negative/impossible ages, out-of-range fares, duplicates, '
                   'and missing values across multiple columns.',
}
