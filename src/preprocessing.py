"""
preprocessing.py
UIDAI Hackathon - Data Loading & Cleaning Module
"""

import os
import pandas as pd
import numpy as np


BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(BASE_PATH, 'data', 'processed')


def load_data(sample_size: int = None):
    """
    Load all three processed CSVs.

    Args:
        sample_size: If set, loads only this many rows per file (useful for dev/testing).

    Returns:
        Tuple of (df_enrollment, df_demographic, df_biometric)
    """
    nrows = sample_size if sample_size else None

    df_enrollment  = pd.read_csv(os.path.join(DATA_PATH, 'enrollment_combined.csv'),  nrows=nrows)
    df_demographic = pd.read_csv(os.path.join(DATA_PATH, 'demographic_combined.csv'), nrows=nrows)
    df_biometric   = pd.read_csv(os.path.join(DATA_PATH, 'biometric_combined.csv'),   nrows=nrows)

    print(f"  Loaded  enrollment : {len(df_enrollment):>10,} rows")
    print(f"  Loaded  demographic: {len(df_demographic):>10,} rows")
    print(f"  Loaded  biometric  : {len(df_biometric):>10,} rows")

    return df_enrollment, df_demographic, df_biometric


def clean_enrollment(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich enrollment dataframe."""
    df = df.copy()

    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['date'])

    df['total_enrollments'] = (
        df['age_0_5'].fillna(0) +
        df['age_5_17'].fillna(0) +
        df['age_18_greater'].fillna(0)
    )

    df['year']        = df['date'].dt.year
    df['month']       = df['date'].dt.month
    df['quarter']     = df['date'].dt.quarter
    df['day_of_week'] = df['date'].dt.dayofweek

    df['state'] = df['state'].str.strip().str.title()
    df = df.drop_duplicates()
    return df


def clean_demographic(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich demographic updates dataframe."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['date'])

    df['total_updates'] = (
        df['demo_age_5_17'].fillna(0) +
        df['demo_age_17_'].fillna(0)
    )

    df['year']    = df['date'].dt.year
    df['month']   = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['state']   = df['state'].str.strip().str.title()
    df = df.drop_duplicates()
    return df


def clean_biometric(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich biometric updates dataframe."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['date'])

    df['total_updates'] = (
        df['bio_age_5_17'].fillna(0) +
        df['bio_age_17_'].fillna(0)
    )

    df['year']    = df['date'].dt.year
    df['month']   = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['state']   = df['state'].str.strip().str.title()
    df = df.drop_duplicates()
    return df


def load_and_clean(sample_size: int = None):
    """One-call convenience: load + clean all three datasets."""
    print("\n  Loading raw data...")
    df_e, df_d, df_b = load_data(sample_size=sample_size)

    print("  Cleaning datasets...")
    df_e = clean_enrollment(df_e)
    df_d = clean_demographic(df_d)
    df_b = clean_biometric(df_b)

    print(f"  Date range : {df_e['date'].min().date()} to {df_e['date'].max().date()}")
    print(f"  States     : {df_e['state'].nunique()}")
    print(f"  Districts  : {df_e['district'].nunique():,}")
    print(f"  Total enrol: {df_e['total_enrollments'].sum():,.0f}")
    return df_e, df_d, df_b


if __name__ == '__main__':
    df_e, df_d, df_b = load_and_clean()