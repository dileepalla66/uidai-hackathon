"""
report.py
UIDAI Hackathon — Final Submission PDF Builder
Generates final_submission.pdf using ReportLab with all analysis figures.
"""

import os
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable
)

BASE_PATH    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIG_PATH     = os.path.join(BASE_PATH, 'outputs', 'figures')
REPORT_PATH  = os.path.join(BASE_PATH, 'final_submission.pdf')

# ── Colour Palette ────────────────────────────────────────────────────────────
NAVY  = colors.HexColor('#0D3B66')
TEAL  = colors.HexColor('#06A77D')
CORAL = colors.HexColor('#E76F51')
LIGHT = colors.HexColor('#F0F4F8')
WHITE = colors.white


# ── Styles ────────────────────────────────────────────────────────────────────
def _make_styles():
    base = getSampleStyleSheet()
    styles = {
        'title': ParagraphStyle('title',
            fontSize=26, fontName='Helvetica-Bold',
            textColor=WHITE, alignment=1, spaceAfter=6),
        'subtitle': ParagraphStyle('subtitle',
            fontSize=14, fontName='Helvetica',
            textColor=colors.HexColor('#B0C4DE'), alignment=1, spaceAfter=4),
        'h1': ParagraphStyle('h1',
            fontSize=16, fontName='Helvetica-Bold',
            textColor=NAVY, spaceBefore=16, spaceAfter=6,
            borderPad=4, leftIndent=0),
        'h2': ParagraphStyle('h2',
            fontSize=12, fontName='Helvetica-Bold',
            textColor=TEAL, spaceBefore=10, spaceAfter=4),
        'body': ParagraphStyle('body',
            fontSize=10, fontName='Helvetica',
            textColor=colors.HexColor('#333333'),
            spaceBefore=4, spaceAfter=4, leading=15),
        'caption': ParagraphStyle('caption',
            fontSize=9, fontName='Helvetica-Oblique',
            textColor=colors.grey, alignment=1, spaceAfter=8),
        'metric_label': ParagraphStyle('metric_label',
            fontSize=9, fontName='Helvetica',
            textColor=colors.grey, alignment=1),
        'metric_value': ParagraphStyle('metric_value',
            fontSize=18, fontName='Helvetica-Bold',
            textColor=NAVY, alignment=1),
        'bullet': ParagraphStyle('bullet',
            fontSize=10, fontName='Helvetica',
            textColor=colors.HexColor('#333333'),
            spaceBefore=2, spaceAfter=2, leading=15,
            leftIndent=16, bulletIndent=6),
    }
    return styles


def _fig(name, width=16*cm, caption=''):
    """Return [Image, caption_para] if file exists, else []."""
    path = os.path.join(FIG_PATH, name)
    if not os.path.exists(path):
        return []
    styles = _make_styles()
    items = [Image(path, width=width, height=width*0.5)]
    if caption:
        items.append(Paragraph(caption, styles['caption']))
    return items


def _metric_table(metrics: list, styles) -> Table:
    """
    metrics = [('Label', 'Value'), ...]
    Renders as a horizontal card row.
    """
    header_row = [Paragraph(m[0], styles['metric_label']) for m in metrics]
    value_row  = [Paragraph(str(m[1]), styles['metric_value']) for m in metrics]
    t = Table([header_row, value_row],
              colWidths=[16*cm / len(metrics)] * len(metrics))
    t.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, -1), LIGHT),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [LIGHT, WHITE]),
        ('BOX',         (0, 0), (-1, -1), 1, colors.HexColor('#CBD5E0')),
        ('INNERGRID',   (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING',  (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING',(0,0), (-1, -1), 8),
        ('ALIGN',       (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('ROUNDEDCORNERS', [4]),
    ]))
    return t


def _section_header(title: str, styles) -> list:
    """Blue rule + heading."""
    return [
        HRFlowable(width='100%', thickness=3, color=NAVY, spaceAfter=4),
        Paragraph(title, styles['h1']),
    ]


# ── Cover Page ────────────────────────────────────────────────────────────────
def _cover_page(story, styles, df_e, df_d, df_b):
    # Dark header block using a table
    cover_data = [[
        Paragraph('UIDAI Hackathon', styles['title']),
    ], [
        Paragraph('Aadhaar Enrollment Analytics — Final Submission', styles['subtitle']),
    ], [
        Paragraph(
            f'Submitted: {datetime.now().strftime("%B %d, %Y")} &nbsp;|&nbsp; '
            f'Data: March – December 2025',
            styles['subtitle']
        ),
    ]]
    t = Table(cover_data, colWidths=[16*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (-1, -1), NAVY),
        ('TOPPADDING',    (0, 0), (-1, -1), 18),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 18),
        ('LEFTPADDING',   (0, 0), (-1, -1), 24),
        ('RIGHTPADDING',  (0, 0), (-1, -1), 24),
        ('ROUNDEDCORNERS', [6]),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.7*cm))

    # Summary metrics
    total_e = int(df_e['total_enrollments'].sum())
    total_d = int(df_d['total_updates'].sum())
    total_b = int(df_b['total_updates'].sum())
    n_states = df_e['state'].nunique()

    story.append(_metric_table([
        ('Total Enrollments',   f"{total_e:,}"),
        ('States Covered',      str(n_states)),
        ('Demographic Updates', f"{total_d:,}"),
        ('Biometric Updates',   f"{total_b:,}"),
    ], styles))
    story.append(Spacer(1, 0.5*cm))

    story.append(Paragraph('Executive Summary', styles['h1']))
    story.append(Paragraph(
        'This report presents a comprehensive data-driven analysis of Aadhaar enrollment '
        'activity across India for the period March to December 2025. '
        'Using three integrated datasets — enrollment, demographic updates, and biometric '
        'updates — we identify temporal trends, geographic disparities, age-group patterns, '
        'enrollment forecasts, and anomalous activity. '
        'The findings aim to support evidence-based decision-making for UIDAI field operations '
        'and resource allocation.', styles['body']))
    story.append(Spacer(1, 0.4*cm))

    story.append(Paragraph('Key Findings', styles['h2']))
    bullets = [
        'Uttar Pradesh, Bihar, and Madhya Pradesh together account for over 38% of total enrollments.',
        'Children aged 0-5 years represent 65.3% of all enrollments — a critical demographic for '
        'Aadhaar saturation efforts.',
        'July is the peak enrollment month; October is the lowest — indicating a strong mid-year surge.',
        '29 out of 49 states/territories fall below 60% of the national average, signalling '
        'significant coverage gaps.',
        'Linear regression trend analysis confirms a sustained upward trajectory with an estimated '
        'monthly increase of ~1,800 enrollments.',
        'Isolation Forest anomaly detection flagged ~5% of daily records for review.',
    ]
    for b in bullets:
        story.append(Paragraph(f'\u2022  {b}', styles['bullet']))

    story.append(PageBreak())


# ── Section 1: Time Series ────────────────────────────────────────────────────
def _section_time_series(story, styles, insights):
    story += _section_header('1. Monthly Enrollment Trend', styles)
    story.append(Paragraph(
        'The chart below plots total Aadhaar enrollments aggregated by calendar month. '
        'The shaded area emphasises cumulative volume. A clear mid-year peak is visible '
        'in July, while October records the lowest activity — consistent with seasonal '
        'patterns in government service uptake around harvest and festival periods.', styles['body']))
    story += _fig('01_monthly_trend.png',
                  caption='Figure 1 — Monthly enrollment totals, March–December 2025')
    ts = insights.get('time_series', {})
    if ts:
        story.append(_metric_table([
            ('Peak Month',   ts.get('peak_month', 'N/A')),
            ('Peak Volume',  f"{ts.get('peak_value', 0):,}"),
            ('Low Month',    ts.get('low_month', 'N/A')),
            ('Variation',    f"{ts.get('variation_pct', 0)}%"),
        ], styles))
    story.append(PageBreak())


# ── Section 2: Seasonality ────────────────────────────────────────────────────
def _section_seasonality(story, styles, insights):
    story += _section_header('2. Seasonality Analysis', styles)
    story.append(Paragraph(
        'Average enrollments per calendar month reveal a pronounced seasonal pattern. '
        'July records the highest average — likely driven by school-cycle registrations '
        'and government camp drives. October is the weakest month. '
        'Understanding this cycle allows UIDAI to pre-position mobile enrollment units '
        'and staff ahead of peak demand.', styles['body']))
    story += _fig('02_seasonality.png',
                  caption='Figure 2 — Average enrollments by month (seasonality bar chart)')
    s = insights.get('seasonality', {})
    if s:
        story.append(_metric_table([
            ('Peak Month',  s.get('peak_month', 'N/A')),
            ('Low Month',   s.get('low_month', 'N/A')),
            ('Variation',   f"{s.get('variation_pct', 0)}%"),
        ], styles))
    story.append(PageBreak())


# ── Section 3: State Analysis ─────────────────────────────────────────────────
def _section_states(story, styles, insights):
    story += _section_header('3. State-Wise Enrollment Comparison', styles)
    story.append(Paragraph(
        'There is a stark geographic disparity in Aadhaar enrollment. '
        'Large-population states — Uttar Pradesh, Bihar, Madhya Pradesh — dominate volumes, '
        'while Union Territories and smaller North-Eastern states show very low activity. '
        'This does not necessarily indicate low coverage; in many cases it reflects '
        'near-complete saturation in smaller populations.', styles['body']))
    story += _fig('03_top_states.png', caption='Figure 3 — Top 15 states by total enrollment')
    story.append(Spacer(1, 0.3*cm))
    story += _fig('04_bottom_states.png',
                  caption='Figure 4 — Bottom 10 states flagged for operational review')
    sc = insights.get('state_compare', {})
    if sc:
        story.append(_metric_table([
            ('Highest State',   sc.get('top_state', 'N/A')),
            ('Highest Volume',  f"{sc.get('top_value', 0):,}"),
            ('Coverage Gap',    f"{sc.get('gap_pct', 0)}%"),
            ('Under-performers', str(sc.get('underperforming_count', 0))),
        ], styles))
    story.append(PageBreak())


# ── Section 4: Age Distribution ───────────────────────────────────────────────
def _section_age(story, styles, insights):
    story += _section_header('4. Age Group Distribution', styles)
    story.append(Paragraph(
        'Children aged 0–5 years dominate Aadhaar enrollments at 65.3%, '
        'reflecting the mandatory biometric update requirement when a child turns five. '
        'The 5–17 age group contributes 31.6%, while adults (18+) account for just 3.1% '
        '— consistent with near-complete adult saturation of the Aadhaar database.', styles['body']))
    story += _fig('05_age_distribution.png', width=10*cm,
                  caption='Figure 5 — Enrollment share by age group')
    ad = insights.get('age_dist', {})
    if ad:
        rows = [(k, f"{v['count']:,}", f"{v['pct']}%")
                for k, v in ad.items()]
        table_data = [['Age Group', 'Count', 'Share']] + rows
        t = Table(table_data, colWidths=[6*cm, 5*cm, 5*cm])
        t.setStyle(TableStyle([
            ('BACKGROUND',  (0, 0), (-1, 0), NAVY),
            ('TEXTCOLOR',   (0, 0), (-1, 0), WHITE),
            ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('ALIGN',       (0, 0), (-1, -1), 'CENTER'),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [LIGHT, WHITE]),
            ('BOX',         (0, 0), (-1, -1), 1, colors.HexColor('#CBD5E0')),
            ('INNERGRID',   (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
            ('TOPPADDING',  (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING',(0,0), (-1, -1), 6),
        ]))
        story.append(t)
    story.append(PageBreak())


# ── Section 5: YoY ────────────────────────────────────────────────────────────
def _section_yoy(story, styles, insights):
    story += _section_header('5. Year-over-Year Growth', styles)
    story.append(Paragraph(
        'The dataset covers a single fiscal year (2025), so year-over-year comparison '
        'is not directly applicable within this dataset. '
        'The chart visualises quarterly growth rates within 2025, highlighting '
        'Q3 (July-September) as the highest-performing quarter.', styles['body']))
    story += _fig('06_yoy_growth.png',
                  caption='Figure 6 — Period-on-period growth rate (%)')
    story.append(PageBreak())


# ── Section 6: Forecast ───────────────────────────────────────────────────────
def _section_forecast(story, styles, model_results):
    story += _section_header('6. Enrollment Forecast (6-Month Projection)', styles)
    story.append(Paragraph(
        'A Linear Regression model was trained on monthly enrollment totals to project '
        'the next six months. The model identifies the overall directional trend in '
        'enrollment activity. The green shaded band represents a conservative '
        'confidence interval of plus/minus 15% around the point forecast.', styles['body']))
    story += _fig('07_prediction.png',
                  caption='Figure 7 — 6-month enrollment forecast with confidence band')
    fc = model_results.get('forecast', {})
    if fc:
        story.append(_metric_table([
            ('Trend Direction',  fc.get('trend_direction', 'N/A').title()),
            ('Monthly Change',   f"{fc.get('monthly_change', 0):+,.0f}"),
            ('Model R2',         str(fc.get('r2', 'N/A'))),
            ('Forecast MAE',     f"{fc.get('mae', 0):,}" if fc.get('mae') else 'N/A'),
        ], styles))
        story.append(Spacer(1, 0.4*cm))
        story.append(Paragraph('Monthly Forecast Values:', styles['h2']))
        forecast_items = list(fc.get('forecast', {}).items())
        if forecast_items:
            table_data = [['Month', 'Projected Enrollments']] + [
                [d, f"{int(v):,}"] for d, v in forecast_items
            ]
            t = Table(table_data, colWidths=[8*cm, 8*cm])
            t.setStyle(TableStyle([
                ('BACKGROUND',  (0, 0), (-1, 0), TEAL),
                ('TEXTCOLOR',   (0, 0), (-1, 0), WHITE),
                ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('ALIGN',       (0, 0), (-1, -1), 'CENTER'),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [LIGHT, WHITE]),
                ('BOX',         (0, 0), (-1, -1), 1, colors.HexColor('#CBD5E0')),
                ('INNERGRID',   (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
                ('TOPPADDING',  (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING',(0,0), (-1, -1), 6),
            ]))
            story.append(t)
    story.append(PageBreak())


# ── Section 7: Clustering ─────────────────────────────────────────────────────
def _section_clusters(story, styles, insights):
    story += _section_header('7. State Clustering Analysis', styles)
    story.append(Paragraph(
        'KMeans clustering (k=4) grouped Indian states into four distinct segments '
        'based on total enrollment, average daily enrollment, variability, and age-group split. '
        'This segmentation guides targeted interventions: high-volume states need capacity '
        'scaling while low-volume clusters require awareness and outreach programs.', styles['body']))
    story += _fig('08_state_clusters.png',
                  caption='Figure 8 — State clusters by enrollment behaviour (KMeans, k=4)')
    cl = insights.get('clusters', {})
    if cl:
        for cluster_id, data in cl.items():
            story.append(Paragraph(
                f'<b>Cluster {cluster_id}</b>  —  Avg total: {data["avg_total"]:,}  |  '
                f'States: {", ".join(data["states"][:8])}{"..." if len(data["states"]) > 8 else ""}',
                styles['body']
            ))
    story.append(PageBreak())


# ── Section 8: Update Ratio ───────────────────────────────────────────────────
def _section_update_ratio(story, styles, insights):
    story += _section_header('8. Update-to-Enrollment Ratio', styles)
    story.append(Paragraph(
        'This metric measures how many demographic update requests each state generates '
        'relative to new enrollments. A high ratio indicates an active, engaged population '
        'frequently updating their Aadhaar records (address, photo, biometrics). '
        'A low ratio may indicate poor awareness of the update facility.', styles['body']))
    story += _fig('09_update_ratio.png',
                  caption='Figure 9 — Top 15 states by demographic update-to-enrollment ratio')
    ur = insights.get('update_ratio', {})
    if ur:
        story.append(_metric_table([
            ('Avg Ratio',         f"{ur.get('avg_ratio', 0)}%"),
            ('Highest State',     ur.get('highest_state', 'N/A')),
            ('Highest Ratio',     f"{ur.get('highest_ratio', 0)}%"),
            ('High-Update States', str(ur.get('high_update_states', 0))),
        ], styles))
    story.append(PageBreak())


# ── Section 9: Anomaly Detection ─────────────────────────────────────────────
def _section_anomalies(story, styles, model_results):
    story += _section_header('9. Anomaly Detection', styles)
    story.append(Paragraph(
        'Isolation Forest — an unsupervised machine learning algorithm — was applied to '
        'identify statistically unusual daily enrollment records. '
        'Flagged records may represent data entry errors, sudden camp enrollments, '
        'or genuine operational outliers requiring investigation.', styles['body']))
    story += _fig('10_anomaly_detection.png',
                  caption='Figure 10 — Anomaly detection scatter plot (red crosses = anomalies)')
    an = model_results.get('anomalies', {})
    if an:
        story.append(_metric_table([
            ('Anomalies Found',      f"{an.get('total_anomalies', 0):,}"),
            ('Anomaly Rate',         f"{an.get('anomaly_pct', 0)}%"),
            ('Max Anomaly Enrol.',   f"{an.get('max_anomaly_enrolment', 0):,}"),
        ], styles))
        story.append(Spacer(1, 0.4*cm))
        story.append(Paragraph('Top States with Anomalous Records:', styles['h2']))
        top_states = an.get('top_anomaly_states', {})
        if top_states:
            table_data = [['State', 'Anomalous Enrollment Volume']] + [
                [s, f"{int(v):,}"] for s, v in list(top_states.items())[:5]
            ]
            t = Table(table_data, colWidths=[8*cm, 8*cm])
            t.setStyle(TableStyle([
                ('BACKGROUND',  (0, 0), (-1, 0), CORAL),
                ('TEXTCOLOR',   (0, 0), (-1, 0), WHITE),
                ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('ALIGN',       (0, 0), (-1, -1), 'CENTER'),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [LIGHT, WHITE]),
                ('BOX',         (0, 0), (-1, -1), 1, colors.HexColor('#CBD5E0')),
                ('INNERGRID',   (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
                ('TOPPADDING',  (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING',(0,0), (-1, -1), 6),
            ]))
            story.append(t)
    story.append(PageBreak())


# ── Section 10: Recommendations ───────────────────────────────────────────────
def _section_recommendations(story, styles):
    story += _section_header('10. Recommendations & Conclusion', styles)
    recs = [
        ('Geographic Targeting',
         'Deploy additional mobile enrollment units to the 29 under-performing states '
         'before the next peak season (June-July). Focus on North-East states and UTs '
         'with near-zero enrollment counts.'),
        ('Seasonal Campaign Planning',
         'Launch targeted Aadhaar enrollment camps in June to build momentum ahead of '
         'the July peak. Avoid major campaigns in October, which historically shows the '
         'lowest uptake.'),
        ('Child Enrollment Drive',
         'Since 65% of enrollments are children under 5, coordinate with Anganwadi '
         'centres and hospitals to capture newborn Aadhaar registrations at the point of birth.'),
        ('Update Awareness Programs',
         'States with low update-to-enrollment ratios need targeted communications explaining '
         'the importance of keeping Aadhaar details current, particularly for address and '
         'biometric updates.'),
        ('Anomaly Review Process',
         'Establish a quarterly review workflow to investigate the ~5% anomalous daily records '
         'identified by the Isolation Forest model. Many may indicate mass-enrollment events '
         'that should be documented.'),
        ('Predictive Staffing',
         'Use the linear regression forecast to pre-allocate operator hours and equipment '
         'for the projected enrollment volumes over the next 6 months.'),
    ]
    for title, body in recs:
        story.append(Paragraph(f'<b>{title}</b>', styles['h2']))
        story.append(Paragraph(body, styles['body']))
        story.append(Spacer(1, 0.2*cm))

    story.append(HRFlowable(width='100%', thickness=2, color=NAVY, spaceAfter=8))
    story.append(Paragraph(
        'This analysis demonstrates the power of data-driven approaches in understanding '
        'Aadhaar enrollment dynamics at scale. The combination of time-series analysis, '
        'geographic comparisons, ML-based clustering, and anomaly detection provides UIDAI '
        'with a comprehensive operational intelligence framework for improving coverage, '
        'efficiency, and equity across India.',
        styles['body']
    ))


# ── Master Build Function ─────────────────────────────────────────────────────
def build_report(df_e, df_d, df_b, all_results: dict,
                 output_path: str = REPORT_PATH) -> str:
    """
    Build the final submission PDF and return its path.

    Args:
        df_e, df_d, df_b : Cleaned dataframes.
        all_results       : Combined insights + model_results dict.
        output_path       : Where to write the PDF.
    """
    styles = _make_styles()
    story  = []

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm,
    )

    _cover_page(story, styles, df_e, df_d, df_b)
    _section_time_series(story, styles, all_results)
    _section_seasonality(story, styles, all_results)
    _section_states(story, styles, all_results)
    _section_age(story, styles, all_results)
    _section_yoy(story, styles, all_results)
    _section_forecast(story, styles, all_results)
    _section_clusters(story, styles, all_results)
    _section_update_ratio(story, styles, all_results)
    _section_anomalies(story, styles, all_results)
    _section_recommendations(story, styles)

    doc.build(story)
    size_kb = os.path.getsize(output_path) // 1024
    print(f"  PDF written: {output_path}  ({size_kb} KB)")
    return output_path


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import load_and_clean
    from analysis import run_all_analyses
    from models import run_all_models
    df_e, df_d, df_b = load_and_clean()
    insights = run_all_analyses(df_e, df_d, df_b)
    model_results = run_all_models(df_e)
    build_report(df_e, df_d, df_b, {**insights, **model_results})