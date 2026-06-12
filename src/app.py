"""
app.py
UIDAI Hackathon — Streamlit Dashboard
Run: streamlit run app.py
"""

import os, sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from preprocessing import load_and_clean

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UIDAI Hackathon Dashboard",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F0F4F8; }
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 5px solid #0D3B66;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #0D3B66; }
    .metric-label { font-size: 0.85rem; color: #666; margin-top: 4px; }
    .section-header {
        background: linear-gradient(135deg, #0D3B66, #06A77D);
        color: white;
        padding: 12px 20px;
        border-radius: 8px;
        margin: 20px 0 10px 0;
        font-size: 1.1rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: white;
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Data loading (cached) ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_data():
    df_e, df_d, df_b = load_and_clean()
    return df_e, df_d, df_b


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/thumb/4/41/UIDAI_logo.png/220px-UIDAI_logo.png",
             width=140)
    st.markdown("## 🇮🇳 UIDAI Hackathon")
    st.markdown("**Aadhaar Enrollment Analytics**")
    st.divider()

    with st.spinner("Loading datasets..."):
        df_e, df_d, df_b = get_data()

    st.success(f"✅ Data loaded")
    st.caption(f"**Enrollment rows:** {len(df_e):,}")
    st.caption(f"**Date range:** {df_e['date'].min().date()} → {df_e['date'].max().date()}")
    st.divider()

    # Filters
    st.markdown("### 🔍 Filters")
    all_states = sorted(df_e['state'].unique().tolist())
    selected_states = st.multiselect(
        "Filter by State",
        options=all_states,
        default=[],
        placeholder="All states"
    )
    date_range = st.date_input(
        "Date Range",
        value=(df_e['date'].min().date(), df_e['date'].max().date()),
        min_value=df_e['date'].min().date(),
        max_value=df_e['date'].max().date(),
    )
    st.divider()
    st.caption("UIDAI Hackathon 2025")

# ── Apply filters ─────────────────────────────────────────────────────────────
df_filtered = df_e.copy()
if selected_states:
    df_filtered = df_filtered[df_filtered['state'].isin(selected_states)]
if len(date_range) == 2:
    df_filtered = df_filtered[
        (df_filtered['date'].dt.date >= date_range[0]) &
        (df_filtered['date'].dt.date <= date_range[1])
    ]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='background: linear-gradient(135deg,#0D3B66,#06A77D);
            padding:24px 32px; border-radius:12px; margin-bottom:20px;'>
    <h1 style='color:white; margin:0; font-size:2rem;'>🇮🇳 UIDAI Aadhaar Enrollment Dashboard</h1>
    <p style='color:#B0E0D8; margin:6px 0 0 0; font-size:1rem;'>
        Hackathon Analytics · March – December 2025
    </p>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
total_e   = int(df_filtered['total_enrollments'].sum())
total_d   = int(df_d['total_updates'].sum())
total_b   = int(df_b['total_updates'].sum())
n_states  = df_filtered['state'].nunique()
n_dist    = df_filtered['district'].nunique()
age_0_5_pct = round(df_filtered['age_0_5'].sum() / df_filtered['total_enrollments'].sum() * 100, 1)

col1, col2, col3, col4, col5, col6 = st.columns(6)
for col, val, label in [
    (col1, f"{total_e:,}",    "Total Enrollments"),
    (col2, str(n_states),     "States"),
    (col3, f"{n_dist:,}",     "Districts"),
    (col4, f"{total_d:,}",    "Demo. Updates"),
    (col5, f"{total_b:,}",    "Bio. Updates"),
    (col6, f"{age_0_5_pct}%", "Age 0-5 Share"),
]:
    col.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{val}</div>
        <div class='metric-label'>{label}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📈 Trends",
    "🗺️ State Analysis",
    "👶 Demographics",
    "🤖 Forecast & Anomalies",
    "🔵 Clustering",
    "🔄 Update Ratios",
])

NAVY  = "#0D3B66"
TEAL  = "#06A77D"
CORAL = "#E76F51"

# ════════════════════════════════════════════════════════
# TAB 1 — TRENDS
# ════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("<div class='section-header'>📈 Monthly Enrollment Trend</div>",
                unsafe_allow_html=True)

    monthly = df_filtered.groupby(
        df_filtered['date'].dt.to_period('M')
    )['total_enrollments'].sum().reset_index()
    monthly['date'] = monthly['date'].dt.to_timestamp()
    monthly.columns = ['date', 'enrollments']

    fig = px.area(monthly, x='date', y='enrollments',
                  title='Monthly Enrollment Trend',
                  color_discrete_sequence=[TEAL],
                  markers=True)
    fig.update_traces(line_width=2.5, marker_size=6)
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Date', yaxis_title='Enrollments',
        hovermode='x unified', height=420,
        title_font_size=16,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Seasonality
    st.markdown("<div class='section-header'>🌊 Seasonality Pattern</div>",
                unsafe_allow_html=True)
    MONTHS = ['Jan','Feb','Mar','Apr','May','Jun',
              'Jul','Aug','Sep','Oct','Nov','Dec']
    seasonal = df_filtered.groupby('month')['total_enrollments'].mean().reset_index()
    seasonal['month_name'] = seasonal['month'].apply(lambda x: MONTHS[x-1])
    fig2 = px.bar(seasonal, x='month_name', y='total_enrollments',
                  title='Average Enrollments by Month',
                  color='total_enrollments',
                  color_continuous_scale=['#B0C4DE', NAVY],
                  text='total_enrollments')
    fig2.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
    fig2.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Month', yaxis_title='Avg Enrollments',
        coloraxis_showscale=False, height=400,
    )
    st.plotly_chart(fig2, use_container_width=True)


# ════════════════════════════════════════════════════════
# TAB 2 — STATE ANALYSIS
# ════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("<div class='section-header'>🗺️ State-wise Enrollment Comparison</div>",
                unsafe_allow_html=True)

    state_totals = (df_filtered.groupby('state')['total_enrollments']
                    .sum().reset_index()
                    .sort_values('total_enrollments', ascending=False))

    c1, c2 = st.columns(2)
    with c1:
        top15 = state_totals.head(15)
        fig = px.bar(top15, x='total_enrollments', y='state',
                     orientation='h', title='Top 15 States',
                     color='total_enrollments',
                     color_continuous_scale=['#B0E0D8', TEAL],
                     text='total_enrollments')
        fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
        fig.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            yaxis={'categoryorder': 'total ascending'},
            coloraxis_showscale=False, height=500,
            xaxis_title='Total Enrollments', yaxis_title='',
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        bottom10 = state_totals[state_totals['total_enrollments'] > 0].tail(10)
        fig = px.bar(bottom10, x='total_enrollments', y='state',
                     orientation='h', title='Bottom 10 States',
                     color='total_enrollments',
                     color_continuous_scale=['#FFCCCC', CORAL],
                     text='total_enrollments')
        fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
        fig.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            yaxis={'categoryorder': 'total ascending'},
            coloraxis_showscale=False, height=500,
            xaxis_title='Total Enrollments', yaxis_title='',
        )
        st.plotly_chart(fig, use_container_width=True)

    # Treemap
    st.markdown("<div class='section-header'>🗺️ Enrollment Treemap</div>",
                unsafe_allow_html=True)
    fig_tree = px.treemap(
        state_totals, path=['state'], values='total_enrollments',
        color='total_enrollments',
        color_continuous_scale=['#EBF8F5', NAVY],
        title='Enrollment Share by State',
    )
    fig_tree.update_layout(height=450)
    st.plotly_chart(fig_tree, use_container_width=True)


# ════════════════════════════════════════════════════════
# TAB 3 — DEMOGRAPHICS
# ════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("<div class='section-header'>👶 Age Group Distribution</div>",
                unsafe_allow_html=True)

    age_vals = {
        '0–5 years':  int(df_filtered['age_0_5'].sum()),
        '5–17 years': int(df_filtered['age_5_17'].sum()),
        '18+ years':  int(df_filtered['age_18_greater'].sum()),
    }

    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(
            names=list(age_vals.keys()),
            values=list(age_vals.values()),
            title='Enrollment by Age Group',
            color_discrete_sequence=[TEAL, CORAL, NAVY],
            hole=0.4,
        )
        fig.update_traces(textinfo='percent+label', pull=[0.05, 0.05, 0.05])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            x=list(age_vals.keys()),
            y=list(age_vals.values()),
            title='Age Group Volumes',
            color=list(age_vals.keys()),
            color_discrete_sequence=[TEAL, CORAL, NAVY],
            text=list(age_vals.values()),
        )
        fig.update_traces(texttemplate='%{text:,}', textposition='outside')
        fig.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            showlegend=False, height=400,
            xaxis_title='Age Group', yaxis_title='Total Enrollments',
        )
        st.plotly_chart(fig, use_container_width=True)

    # Age trend over time
    st.markdown("<div class='section-header'>📊 Age Group Trend Over Time</div>",
                unsafe_allow_html=True)
    age_monthly = df_filtered.groupby(df_filtered['date'].dt.to_period('M')).agg(
        age_0_5=('age_0_5', 'sum'),
        age_5_17=('age_5_17', 'sum'),
        age_18plus=('age_18_greater', 'sum'),
    ).reset_index()
    age_monthly['date'] = age_monthly['date'].dt.to_timestamp()

    FILL_COLORS = {
        'age_0_5':    None,
        'age_5_17':   'rgba(230,111,81,0.15)',
        'age_18plus': 'rgba(13,59,102,0.15)',
    }
    fig = go.Figure()
    for col, name, color in [
        ('age_0_5',   '0–5 years',  TEAL),
        ('age_5_17',  '5–17 years', CORAL),
        ('age_18plus','18+ years',  NAVY),
    ]:
        fig.add_trace(go.Scatter(
            x=age_monthly['date'], y=age_monthly[col],
            name=name, mode='lines+markers',
            line=dict(color=color, width=2),
            fill='tonexty' if col != 'age_0_5' else None,
            fillcolor=FILL_COLORS[col],
        ))
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        title='Age Group Enrollments Over Time',
        xaxis_title='Date', yaxis_title='Enrollments',
        hovermode='x unified', height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════
# TAB 4 — FORECAST & ANOMALIES
# ════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("<div class='section-header'>📉 6-Month Enrollment Forecast</div>",
                unsafe_allow_html=True)

    monthly_m = df_filtered.groupby(
        df_filtered['date'].dt.to_period('M')
    )['total_enrollments'].sum()
    monthly_m.index = monthly_m.index.to_timestamp()
    mdf = monthly_m.reset_index()
    mdf.columns = ['date', 'enrollments']
    mdf['month_num'] = range(len(mdf))

    model = LinearRegression()
    model.fit(mdf[['month_num']], mdf['enrollments'])

    last = mdf['month_num'].max()
    future_nums = np.arange(last + 1, last + 7)
    future_dates = pd.date_range(
        start=mdf['date'].max() + pd.DateOffset(months=1),
        periods=6, freq='MS'
    )
    future_vals = model.predict(future_nums.reshape(-1, 1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=mdf['date'], y=mdf['enrollments'],
        name='Actual', mode='lines+markers',
        line=dict(color=TEAL, width=2.5),
        marker=dict(size=6),
    ))
    fig.add_trace(go.Scatter(
        x=list(future_dates), y=future_vals,
        name='Forecast', mode='lines+markers',
        line=dict(color=CORAL, width=2.5, dash='dash'),
        marker=dict(size=8, symbol='square'),
    ))
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates)[::-1],
        y=list(future_vals * 1.15) + list(future_vals * 0.85)[::-1],
        fill='toself', fillcolor='rgba(230,111,81,0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        name='Confidence Band (±15%)',
    ))
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        title='Enrollment Trend Forecast (Linear Regression)',
        xaxis_title='Date', yaxis_title='Enrollments',
        hovermode='x unified', height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Forecast table
    fc_df = pd.DataFrame({
        'Month': [d.strftime('%B %Y') for d in future_dates],
        'Projected Enrollments': [f"{int(v):,}" for v in future_vals],
    })
    st.dataframe(fc_df, use_container_width=True, hide_index=True)

    # Anomaly detection
    st.markdown("<div class='section-header'>🚨 Anomaly Detection (Isolation Forest)</div>",
                unsafe_allow_html=True)

    with st.spinner("Running anomaly detection..."):
        features = ['total_enrollments', 'age_0_5', 'age_5_17', 'age_18_greater']
        X = df_filtered[features].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
        df_anom = df_filtered.copy()
        df_anom['anomaly'] = iso.fit_predict(X_scaled)

    normal   = df_anom[df_anom['anomaly'] == 1]
    anomalies = df_anom[df_anom['anomaly'] == -1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", f"{len(df_anom):,}")
    c2.metric("Anomalies Found", f"{len(anomalies):,}")
    c3.metric("Anomaly Rate", f"{len(anomalies)/len(df_anom)*100:.2f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normal['date'], y=normal['total_enrollments'],
        mode='markers', name='Normal',
        marker=dict(color=TEAL, size=3, opacity=0.4),
    ))
    fig.add_trace(go.Scatter(
        x=anomalies['date'], y=anomalies['total_enrollments'],
        mode='markers', name='Anomaly',
        marker=dict(color=CORAL, size=7, symbol='x', opacity=0.9),
    ))
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        title='Daily Enrollment Anomalies',
        xaxis_title='Date', yaxis_title='Total Enrollments',
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════
# TAB 5 — CLUSTERING
# ════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("<div class='section-header'>🔵 State Clustering (KMeans)</div>",
                unsafe_allow_html=True)

    n_clusters = st.slider("Number of Clusters", min_value=2, max_value=6, value=4)

    state_feat = df_filtered.groupby('state').agg(
        total=('total_enrollments', 'sum'),
        avg=('total_enrollments', 'mean'),
        std=('total_enrollments', 'std'),
        age_0_5=('age_0_5', 'sum'),
        age_5_17=('age_5_17', 'sum'),
        age_18plus=('age_18_greater', 'sum'),
    ).fillna(0).reset_index()

    scaler = StandardScaler()
    feat_cols = ['total', 'avg', 'std', 'age_0_5', 'age_5_17', 'age_18plus']
    scaled = scaler.fit_transform(state_feat[feat_cols])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    state_feat['cluster'] = kmeans.fit_predict(scaled).astype(str)

    fig = px.scatter(
        state_feat, x='total', y='avg',
        color='cluster', text='state',
        title=f'State Clusters (k={n_clusters})',
        size='total', size_max=40,
        color_discrete_sequence=px.colors.qualitative.Bold,
        hover_data=['total', 'avg', 'std'],
    )
    fig.update_traces(textposition='top center', textfont_size=9)
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Total Enrollments',
        yaxis_title='Average Daily Enrollments',
        height=550,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Cluster summary table
    st.markdown("**Cluster Summary**")
    cluster_summary = (state_feat.groupby('cluster')
                       .agg(states=('state', 'count'),
                            avg_total=('total', 'mean'),
                            avg_daily=('avg', 'mean'))
                       .round(0).reset_index())
    cluster_summary.columns = ['Cluster', 'No. of States', 'Avg Total', 'Avg Daily']
    st.dataframe(cluster_summary, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════
# TAB 6 — UPDATE RATIOS
# ════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("<div class='section-header'>🔄 Update-to-Enrollment Ratio</div>",
                unsafe_allow_html=True)

    enroll_by_state = df_filtered.groupby('state')['total_enrollments'].sum()
    demo_by_state   = df_d.groupby('state')['total_updates'].sum()
    bio_by_state    = df_b.groupby('state')['total_updates'].sum()

    ratio_df = pd.DataFrame({
        'enrollments': enroll_by_state,
        'demo_updates': demo_by_state,
        'bio_updates': bio_by_state,
    }).fillna(0).reset_index()
    ratio_df['demo_ratio'] = (
        ratio_df['demo_updates'] / ratio_df['enrollments'].replace(0, np.nan) * 100
    ).fillna(0)
    ratio_df['bio_ratio'] = (
        ratio_df['bio_updates'] / ratio_df['enrollments'].replace(0, np.nan) * 100
    ).fillna(0)
    ratio_df = ratio_df.sort_values('demo_ratio', ascending=False)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            ratio_df.head(15), x='demo_ratio', y='state',
            orientation='h',
            title='Top 15 — Demographic Update Ratio (%)',
            color='demo_ratio',
            color_continuous_scale=['#FFF0E8', CORAL],
            text='demo_ratio',
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            yaxis={'categoryorder': 'total ascending'},
            coloraxis_showscale=False, height=480,
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        ratio_df_b = ratio_df.sort_values('bio_ratio', ascending=False)
        fig = px.bar(
            ratio_df_b.head(15), x='bio_ratio', y='state',
            orientation='h',
            title='Top 15 — Biometric Update Ratio (%)',
            color='bio_ratio',
            color_continuous_scale=['#E8F8F5', TEAL],
            text='bio_ratio',
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            yaxis={'categoryorder': 'total ascending'},
            coloraxis_showscale=False, height=480,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Scatter — demo vs bio ratio
    st.markdown("<div class='section-header'>📊 Demographic vs Biometric Update Ratio</div>",
                unsafe_allow_html=True)
    fig = px.scatter(
        ratio_df, x='demo_ratio', y='bio_ratio',
        text='state', size='enrollments', size_max=35,
        color='enrollments',
        color_continuous_scale=['#B0E0D8', NAVY],
        title='Demographic vs Biometric Update Ratio by State',
        hover_data=['enrollments', 'demo_updates', 'bio_updates'],
    )
    fig.update_traces(textposition='top center', textfont_size=8)
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis_title='Demographic Update Ratio (%)',
        yaxis_title='Biometric Update Ratio (%)',
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center style='color:#888; font-size:0.8rem;'>"
    "UIDAI Hackathon 2025 · Aadhaar Enrollment Analytics Dashboard"
    "</center>",
    unsafe_allow_html=True,
)