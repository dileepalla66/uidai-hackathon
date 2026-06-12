"""
models.py
UIDAI Hackathon - Predictive Modelling Module
Linear Regression trend forecast + Isolation Forest anomaly detection.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11

BASE_PATH   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUTPUT_PATH = os.path.join(BASE_PATH, 'outputs', 'figures')
os.makedirs(OUTPUT_PATH, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TREND FORECAST  (Linear Regression)
# ─────────────────────────────────────────────────────────────────────────────
def train_forecast_model(df_enrollment: pd.DataFrame,
                         forecast_months: int = 6) -> dict:
    """
    Fit a LinearRegression on monthly totals and forecast N months ahead.

    Returns a dict with model metrics and forecast values.
    """
    monthly = df_enrollment.groupby(
        df_enrollment['date'].dt.to_period('M')
    )['total_enrollments'].sum()
    monthly.index = monthly.index.to_timestamp()
    monthly_data = monthly.reset_index()
    monthly_data.columns = ['date', 'enrollments']
    monthly_data['month_num'] = range(len(monthly_data))

    # Train / test split (80 / 20)
    train_size = max(int(len(monthly_data) * 0.8), 2)
    train = monthly_data.iloc[:train_size]
    test  = monthly_data.iloc[train_size:]

    model = LinearRegression()
    model.fit(train[['month_num']], train['enrollments'])

    # Evaluate on test set (if we have enough data)
    if len(test) >= 2:
        y_pred = model.predict(test[['month_num']])
        r2  = round(r2_score(test['enrollments'], y_pred), 3)
        mae = round(mean_absolute_error(test['enrollments'], y_pred), 0)
    else:
        r2, mae = None, None

    # Forecast future months
    last_month = monthly_data['month_num'].max()
    future_nums = np.arange(last_month + 1, last_month + 1 + forecast_months)
    future_dates = pd.date_range(
        start=monthly_data['date'].max() + pd.DateOffset(months=1),
        periods=forecast_months, freq='MS'
    )
    future_vals = model.predict(future_nums.reshape(-1, 1))

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(16, 7))

    ax.plot(monthly_data['date'], monthly_data['enrollments'],
            marker='o', linewidth=2.5, markersize=5, color='#2E86AB',
            label='Actual Enrollments')

    if len(test) >= 2:
        ax.plot(test['date'], y_pred, '--', color='#E76F51', linewidth=2,
                label='Model Fit (Test)')

    ax.plot(future_dates, future_vals, marker='s', linestyle='--',
            linewidth=2.5, markersize=7, color='#06A77D',
            label=f'{forecast_months}-Month Forecast')
    ax.fill_between(future_dates, future_vals * 0.85, future_vals * 1.15,
                    alpha=0.2, color='#06A77D', label='Confidence Band (±15%)')

    ax.set_title('Enrollment Trend Forecast (Linear Regression)',
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax.set_ylabel('Total Enrollments', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '07_prediction.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    return {
        'r2':  r2,
        'mae': int(mae) if mae is not None else None,
        'forecast': {
            str(d.date()): round(float(v), 0)
            for d, v in zip(future_dates, future_vals)
        },
        'trend_direction': 'upward' if model.coef_[0] > 0 else 'downward',
        'monthly_change':  round(float(model.coef_[0]), 0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. ANOMALY DETECTION  (Isolation Forest)
# ─────────────────────────────────────────────────────────────────────────────
def detect_anomalies(df_enrollment: pd.DataFrame,
                     contamination: float = 0.05) -> dict:
    """
    Use Isolation Forest to flag unusual enrollment records.

    Args:
        df_enrollment: Cleaned enrollment dataframe.
        contamination: Expected fraction of anomalies (default 5 %).

    Returns:
        Dict with anomaly count, affected states, and sample records.
    """
    features = ['total_enrollments', 'age_0_5', 'age_5_17', 'age_18_greater']
    X = df_enrollment[features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso_forest = IsolationForest(contamination=contamination,
                                 random_state=42, n_jobs=-1)
    df_enrollment = df_enrollment.copy()
    df_enrollment['anomaly'] = iso_forest.fit_predict(X_scaled)
    df_enrollment['anomaly_score'] = iso_forest.score_samples(X_scaled)

    anomalies = df_enrollment[df_enrollment['anomaly'] == -1]

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 7))
    normal = df_enrollment[df_enrollment['anomaly'] == 1]

    ax.scatter(normal['date'], normal['total_enrollments'],
               c='#2E86AB', alpha=0.4, s=10, label='Normal')
    ax.scatter(anomalies['date'], anomalies['total_enrollments'],
               c='#D62828', alpha=0.8, s=40, marker='x',
               linewidths=1.5, label=f'Anomaly ({len(anomalies):,})')
    ax.set_title('Anomaly Detection in Daily Enrollment Records',
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax.set_ylabel('Total Enrollments', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '10_anomaly_detection.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    top_anomaly_states = (
        anomalies.groupby('state')['total_enrollments'].sum()
        .sort_values(ascending=False).head(5)
    )

    return {
        'total_anomalies':       len(anomalies),
        'anomaly_pct':           round(len(anomalies) / len(df_enrollment) * 100, 2),
        'top_anomaly_states':    top_anomaly_states.to_dict(),
        'max_anomaly_enrolment': int(anomalies['total_enrollments'].max()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────
def run_all_models(df_e: pd.DataFrame, forecast_months: int = 6) -> dict:
    """Run forecast + anomaly detection and return combined results."""
    print("\n  Running predictive models...")
    results = {}
    results['forecast']  = train_forecast_model(df_e, forecast_months)
    results['anomalies'] = detect_anomalies(df_e)
    print(f"    Forecast trend   : {results['forecast']['trend_direction']}")
    print(f"    Anomalies found  : {results['anomalies']['total_anomalies']:,} "
          f"({results['anomalies']['anomaly_pct']}%)")
    print("  Model figures saved to outputs/figures/")
    return results


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import load_and_clean
    df_e, df_d, df_b = load_and_clean()
    run_all_models(df_e)