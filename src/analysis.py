"""
analysis.py
UIDAI Hackathon - Analysis & Visualisation Module
All 8 analyses from the hackathon notebook, refactored as callable functions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11

BASE_PATH   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUTPUT_PATH = os.path.join(BASE_PATH, 'outputs', 'figures')
os.makedirs(OUTPUT_PATH, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TIME SERIES TREND
# ─────────────────────────────────────────────────────────────────────────────
def plot_monthly_trend(df_enrollment: pd.DataFrame) -> dict:
    """Plot monthly enrollment trend and return key insights."""
    monthly = df_enrollment.groupby(
        df_enrollment['date'].dt.to_period('M')
    )['total_enrollments'].sum()
    monthly.index = monthly.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(monthly.index, monthly.values, marker='o', linewidth=2.5,
            markersize=5, color='#2E86AB')
    ax.fill_between(monthly.index, monthly.values, alpha=0.3, color='#2E86AB')
    ax.set_title('Monthly Enrollment Trend Over Time', fontsize=18,
                 fontweight='bold', pad=20)
    ax.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax.set_ylabel('Total Enrollments', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '01_monthly_trend.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    return {
        'peak_month': monthly.idxmax().strftime('%B %Y'),
        'peak_value': int(monthly.max()),
        'low_month':  monthly.idxmin().strftime('%B %Y'),
        'low_value':  int(monthly.min()),
        'variation_pct': round(
            (monthly.max() - monthly.min()) / monthly.min() * 100, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. SEASONALITY
# ─────────────────────────────────────────────────────────────────────────────
MONTH_LABELS = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']

def plot_seasonality(df_enrollment: pd.DataFrame) -> dict:
    """Bar chart of average enrollments per calendar month."""
    seasonal = df_enrollment.groupby('month')['total_enrollments'].mean()

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#EE6C4D' if x == seasonal.max() else '#3D5A80' for x in seasonal.values]
    bars = ax.bar(seasonal.index, seasonal.values, color=colors,
                  edgecolor='black', linewidth=1.2)
    ax.set_title('Average Enrollments by Month (Seasonality)', fontsize=18,
                 fontweight='bold', pad=20)
    ax.set_xlabel('Month', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Enrollments', fontsize=14, fontweight='bold')
    ax.set_xticks(seasonal.index)
    ax.set_xticklabels([MONTH_LABELS[m-1] for m in seasonal.index])
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    for bar, val in zip(bars, seasonal.values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:,.0f}', ha='center', va='bottom', fontsize=9,
                fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '02_seasonality.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    return {
        'peak_month': MONTH_LABELS[int(seasonal.idxmax()) - 1],
        'low_month':  MONTH_LABELS[int(seasonal.idxmin()) - 1],
        'variation_pct': round(
            (seasonal.max() - seasonal.min()) / seasonal.mean() * 100, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. STATE-WISE COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
def plot_state_comparison(df_enrollment: pd.DataFrame) -> dict:
    """Top-15 and Bottom-10 state enrollment charts."""
    state_totals = (
        df_enrollment.groupby('state')['total_enrollments']
        .sum().sort_values(ascending=False)
    )

    # Top 15
    fig, ax = plt.subplots(figsize=(14, 9))
    top15 = state_totals.head(15)
    bars = ax.barh(range(len(top15)), top15.values, color='#06A77D',
                   edgecolor='black', linewidth=1)
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15.index, fontsize=11)
    ax.set_title('Top 15 States by Total Enrollments', fontsize=18,
                 fontweight='bold', pad=20)
    ax.set_xlabel('Total Enrollments', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax.invert_yaxis()
    for bar, val in zip(bars, top15.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2.,
                f' {val:,.0f}', ha='left', va='center', fontsize=9,
                fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '03_top_states.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    # Bottom 10
    fig, ax = plt.subplots(figsize=(14, 8))
    bottom10 = state_totals.tail(10)
    bars = ax.barh(range(len(bottom10)), bottom10.values, color='#D62828',
                   edgecolor='black', linewidth=1)
    ax.set_yticks(range(len(bottom10)))
    ax.set_yticklabels(bottom10.index, fontsize=11)
    ax.set_title('Bottom 10 States — Need Intervention', fontsize=18,
                 fontweight='bold', pad=20)
    ax.set_xlabel('Total Enrollments', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax.invert_yaxis()
    for bar, val in zip(bars, bottom10.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2.,
                f' {val:,.0f}', ha='left', va='center', fontsize=9,
                fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '04_bottom_states.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    avg = state_totals.mean()
    underperforming = state_totals[state_totals < avg * 0.6]
    gap_pct = round(
        (state_totals.iloc[0] - state_totals.iloc[-1]) / state_totals.iloc[0] * 100, 1)

    return {
        'top_state':   state_totals.index[0],
        'top_value':   int(state_totals.iloc[0]),
        'bottom_state': state_totals.index[-1],
        'bottom_value': int(state_totals.iloc[-1]),
        'gap_pct':     gap_pct,
        'underperforming_count': len(underperforming),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. AGE GROUP DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
def plot_age_distribution(df_enrollment: pd.DataFrame) -> dict:
    """Pie chart of enrollments split by age group."""
    age_distribution = {
        '0-5 years':  int(df_enrollment['age_0_5'].sum()),
        '5-17 years': int(df_enrollment['age_5_17'].sum()),
        '18+ years':  int(df_enrollment['age_18_greater'].sum()),
    }

    fig, ax = plt.subplots(figsize=(10, 10))
    colors = ['#F4A261', '#E76F51', '#2A9D8F']
    ax.pie(age_distribution.values(), labels=age_distribution.keys(),
           autopct='%1.1f%%', startangle=90, colors=colors,
           explode=(0.05, 0.05, 0.05), shadow=True,
           textprops={'fontsize': 14, 'fontweight': 'bold'})
    ax.set_title('Enrollment Distribution by Age Group', fontsize=18,
                 fontweight='bold', pad=20)
    total = sum(age_distribution.values())
    legend_labels = [f'{k}: {v:,}' for k, v in age_distribution.items()]
    ax.legend(legend_labels, loc='best', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '05_age_distribution.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    return {k: {'count': v, 'pct': round(v/total*100, 1)}
            for k, v in age_distribution.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 5. YEAR-OVER-YEAR GROWTH
# ─────────────────────────────────────────────────────────────────────────────
def plot_yoy_growth(df_enrollment: pd.DataFrame) -> dict:
    """Year-over-year growth bar chart."""
    yearly = df_enrollment.groupby('year')['total_enrollments'].sum()
    yoy_growth = yearly.pct_change() * 100

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#06A77D' if x > 0 else '#D62828' for x in yoy_growth]
    bars = ax.bar(yoy_growth.index, yoy_growth.values, color=colors,
                  edgecolor='black', linewidth=1.2, width=0.6)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.set_title('Year-over-Year Growth Rate (%)', fontsize=18,
                 fontweight='bold', pad=20)
    ax.set_xlabel('Year', fontsize=14, fontweight='bold')
    ax.set_ylabel('Growth Rate (%)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    for bar, val in zip(bars, yoy_growth.values):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:+.1f}%', ha='center',
                    va='bottom' if val > 0 else 'top',
                    fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '06_yoy_growth.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    return {int(yr): round(g, 1)
            for yr, g in yoy_growth.items() if not np.isnan(g)}


# ─────────────────────────────────────────────────────────────────────────────
# 6. STATE CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
def plot_state_clusters(df_enrollment: pd.DataFrame, n_clusters: int = 4) -> dict:
    """KMeans clustering of states by enrollment behaviour."""
    state_features = df_enrollment.groupby('state').agg(
        total=('total_enrollments', 'sum'),
        avg=('total_enrollments', 'mean'),
        std=('total_enrollments', 'std'),
        age_0_5=('age_0_5', 'sum'),
        age_5_17=('age_5_17', 'sum'),
        age_18plus=('age_18_greater', 'sum'),
    ).fillna(0).reset_index()

    scaler = StandardScaler()
    feat_cols = ['total', 'avg', 'std', 'age_0_5', 'age_5_17', 'age_18plus']
    scaled = scaler.fit_transform(state_features[feat_cols])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    state_features['cluster'] = kmeans.fit_predict(scaled)

    colors_map = {0: '#E76F51', 1: '#2A9D8F', 2: '#F4A261', 3: '#264653'}
    fig, ax = plt.subplots(figsize=(14, 10))
    for cl in range(n_clusters):
        cd = state_features[state_features['cluster'] == cl]
        ax.scatter(cd['total'], cd['avg'],
                   label=f'Cluster {cl} ({len(cd)} states)',
                   s=200, alpha=0.7, edgecolors='black', linewidth=1.5,
                   color=colors_map.get(cl, '#888'))
        for _, row in cd.iterrows():
            ax.annotate(row['state'], (row['total'], row['avg']),
                        fontsize=7, alpha=0.7,
                        xytext=(4, 4), textcoords='offset points')
    ax.set_xlabel('Total Enrollments', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Enrollments', fontsize=14, fontweight='bold')
    ax.set_title('State Clustering by Enrollment Patterns', fontsize=18,
                 fontweight='bold', pad=20)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '08_state_clusters.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    result = {}
    for cl in range(n_clusters):
        cd = state_features[state_features['cluster'] == cl]
        result[cl] = {
            'states': cd['state'].tolist(),
            'avg_total': round(cd['total'].mean()),
        }
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 7. UPDATE-TO-ENROLLMENT RATIO
# ─────────────────────────────────────────────────────────────────────────────
def plot_update_ratio(df_enrollment: pd.DataFrame,
                      df_demographic: pd.DataFrame) -> dict:
    """States ranked by demographic update-to-enrollment ratio."""
    enroll_by_state = df_enrollment.groupby('state')['total_enrollments'].sum()
    demo_by_state   = df_demographic.groupby('state')['total_updates'].sum()

    update_ratio = pd.DataFrame(
        {'enrollments': enroll_by_state, 'updates': demo_by_state}
    ).fillna(0)
    update_ratio['ratio'] = (
        update_ratio['updates'] / update_ratio['enrollments'].replace(0, np.nan) * 100
    ).fillna(0)
    update_ratio = update_ratio.sort_values('ratio', ascending=False)

    fig, ax = plt.subplots(figsize=(14, 9))
    top15 = update_ratio.head(15)
    bars = ax.barh(range(len(top15)), top15['ratio'].values,
                   color='#9B2226', edgecolor='black', linewidth=1)
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15.index, fontsize=11)
    ax.set_title('Top 15 States by Update-to-Enrollment Ratio', fontsize=18,
                 fontweight='bold', pad=20)
    ax.set_xlabel('Update Ratio (%)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax.invert_yaxis()
    for bar, val in zip(bars, top15['ratio'].values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2.,
                f' {val:.1f}%', ha='left', va='center', fontsize=9,
                fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, '09_update_ratio.png'), dpi=300,
                bbox_inches='tight')
    plt.close()

    q75 = update_ratio['ratio'].quantile(0.75)
    return {
        'avg_ratio': round(update_ratio['ratio'].mean(), 1),
        'highest_state': update_ratio.index[0],
        'highest_ratio': round(update_ratio['ratio'].iloc[0], 1),
        'high_update_states': int((update_ratio['ratio'] > q75).sum()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL
# ─────────────────────────────────────────────────────────────────────────────
def run_all_analyses(df_e: pd.DataFrame,
                     df_d: pd.DataFrame,
                     df_b: pd.DataFrame) -> dict:
    """Execute all 7 analysis functions and return a consolidated insights dict."""
    print("\n  Running all analyses...")
    insights = {}
    insights['time_series']   = plot_monthly_trend(df_e)
    insights['seasonality']   = plot_seasonality(df_e)
    insights['state_compare'] = plot_state_comparison(df_e)
    insights['age_dist']      = plot_age_distribution(df_e)
    insights['yoy_growth']    = plot_yoy_growth(df_e)
    insights['clusters']      = plot_state_clusters(df_e)
    insights['update_ratio']  = plot_update_ratio(df_e, df_d)
    print("  All figures saved to outputs/figures/")
    return insights


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import load_and_clean
    df_e, df_d, df_b = load_and_clean()
    run_all_analyses(df_e, df_d, df_b)