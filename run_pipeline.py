"""
run_pipeline.py
UIDAI Hackathon — Master Pipeline Script
Run this single file to:
  1. Load & clean all datasets
  2. Generate all 8 analysis figures
  3. Run forecast + anomaly detection models
  4. Produce the final submission PDF report

Usage:
    python run_pipeline.py
    python run_pipeline.py --sample 50000   # dev/fast mode
"""

import argparse
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))

from preprocessing import load_and_clean
from analysis import run_all_analyses
from models import run_all_models
from report import build_report


def parse_args():
    p = argparse.ArgumentParser(description='UIDAI Hackathon Pipeline')
    p.add_argument('--sample', type=int, default=None,
                   help='Load only N rows per dataset (faster dev run)')
    p.add_argument('--no-report', action='store_true',
                   help='Skip PDF report generation')
    return p.parse_args()


def main():
    print("=" * 60)
    print("         UIDAI HACKATHON — FULL PIPELINE")
    print("=" * 60)

    args = parse_args()

    # Step 1 — Load & clean
    print("\n[1/3] Loading & cleaning data...")
    df_e, df_d, df_b = load_and_clean(sample_size=args.sample)

    # Step 2 — Analysis
    print("\n[2/3] Running analysis & generating figures...")
    insights = run_all_analyses(df_e, df_d, df_b)

    # Step 3 — Models
    print("\n[3/3] Running predictive models...")
    model_results = run_all_models(df_e)

    # Step 4 — Report
    if not args.no_report:
        print("\n[4/4] Building final submission PDF...")
        all_results = {**insights, **model_results}
        report_path = build_report(df_e, df_d, df_b, all_results)
        print(f"\n  Submission PDF: {report_path}")

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("  Figures  → outputs/figures/")
    print("  Report   → final_submission.pdf")
    print("=" * 60)


if __name__ == '__main__':
    main()