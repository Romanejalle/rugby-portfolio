"""
Generate All Visualizations for Phase 2 - Tackles & Meters Prediction
======================================================================

Automatically loads all saved results and generates publication-quality figures.

Required files (in results/metrics/):
- model_comparison_{target}_{group}.csv (8 files)
- optimization_report_{target}_{group}.json (8 files)
- predictions_{target}_{group}_fold2.csv (8 files)
- feature_importance_{target}_{group}.csv (8 files)
- phase2_final_metrics.csv

Output: All figures saved to results/figures/

"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.visualization import (
    plot_model_comparison_4models,
    plot_feature_selection_impact,
    plot_predictions_vs_actual,
    plot_residuals_analysis,
    plot_feature_importance,
    plot_summary_dashboard_phase2,
    FIGURES_DIR
)

# Paths
METRICS_DIR = Path(__file__).parent / 'results' / 'metrics'

print("="*80)
print("GENERATE ALL VISUALIZATIONS - PHASE 2")
print("="*80)
print(f"\nLoading data from: {METRICS_DIR}")
print(f"Saving figures to: {FIGURES_DIR}\n")

# ============================================================================
# LOAD ALL DATA
# ============================================================================

print("[1/5] Loading data files...")

try:
    # Model comparisons (8 files)
    model_comparisons = {}
    for target in ['tackles', 'meters']:
        for group in ['forwards', 'backs']:
            key = f'{target}_{group}'
            model_comparisons[key] = pd.read_csv(METRICS_DIR / f'model_comparison_{key}.csv')
    print("  ✓ Model comparison files loaded (8 files)")
    
    # Optimization reports (8 files)
    opt_reports = {}
    for target in ['tackles', 'meters']:
        for group in ['forwards', 'backs']:
            key = f'{target}_{group}'
            with open(METRICS_DIR / f'optimization_report_{key}.json', 'r') as f:
                opt_reports[key] = json.load(f)
    print("  ✓ Optimization reports loaded (8 files)")
    
    # Predictions (8 files)
    predictions = {}
    for target in ['tackles', 'meters']:
        for group in ['forwards', 'backs']:
            key = f'{target}_{group}'
            predictions[key] = pd.read_csv(METRICS_DIR / f'predictions_{key}_fold2.csv')
    print("  ✓ Predictions files loaded (8 files)")
    
    # Feature importance (8 files)
    feature_importance = {}
    for target in ['tackles', 'meters']:
        for group in ['forwards', 'backs']:
            key = f'{target}_{group}'
            feature_importance[key] = pd.read_csv(METRICS_DIR / f'feature_importance_{key}.csv')
    print("  ✓ Feature importance files loaded (8 files)")
    
    # Final metrics
    final_metrics = pd.read_csv(METRICS_DIR / 'phase2_final_metrics.csv')
    print("  ✓ Final metrics loaded")
    
except FileNotFoundError as e:
    print(f"\n❌ ERROR: Missing file - {e}")
    print("\nMake sure you've run train_phase2.py first!")
    sys.exit(1)

print("\n✓ All data files loaded successfully (33 files)\n")

# ============================================================================
# GENERATE VISUALIZATIONS
# ============================================================================

print("="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

figure_count = 0

# ------------------------------------------------------------------------
# 1-8. Model Comparison (4 models) - ONE PER TARGET-GROUP
# ------------------------------------------------------------------------
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        figure_count += 1
        key = f'{target}_{group}'
        print(f"\n[{figure_count}/21] Creating model comparison ({target} - {group})...")
        plot_model_comparison_4models(model_comparisons[key], target, group)

# ------------------------------------------------------------------------
# 9-16. Feature Selection Impact - ONE PER TARGET-GROUP
# ------------------------------------------------------------------------
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        figure_count += 1
        key = f'{target}_{group}'
        print(f"\n[{figure_count}/21] Creating feature selection impact ({target} - {group})...")
        plot_feature_selection_impact(opt_reports[key], target, group)

# ------------------------------------------------------------------------
# 17-24. Predictions vs Actual - ONE PER TARGET-GROUP
# ------------------------------------------------------------------------
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        figure_count += 1
        key = f'{target}_{group}'
        print(f"\n[{figure_count}/21] Creating predictions vs actual ({target} - {group})...")
        
        # Get metrics
        row = final_metrics[(final_metrics['Target'] == target) & 
                           (final_metrics['Group'] == group)].iloc[0]
        
        plot_predictions_vs_actual(
            y_true=predictions[key]['y_true'].values,
            y_pred=predictions[key]['y_pred'].values,
            target=target,
            group=group,
            test_r2=row['Test_R2'],
            test_mae=row['Test_MAE']
        )

# ------------------------------------------------------------------------
# 25-32. Residuals Analysis - ONE PER TARGET-GROUP
# ------------------------------------------------------------------------
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        figure_count += 1
        key = f'{target}_{group}'
        print(f"\n[{figure_count}/21] Creating residuals analysis ({target} - {group})...")
        plot_residuals_analysis(
            y_true=predictions[key]['y_true'].values,
            y_pred=predictions[key]['y_pred'].values,
            target=target,
            group=group
        )

# ------------------------------------------------------------------------
# 33-40. Feature Importance - ONE PER TARGET-GROUP
# ------------------------------------------------------------------------
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        figure_count += 1
        key = f'{target}_{group}'
        print(f"\n[{figure_count}/21] Creating feature importance ({target} - {group})...")
        
        # Determine top_n based on final features
        row = final_metrics[(final_metrics['Target'] == target) & 
                           (final_metrics['Group'] == group)].iloc[0]
        top_n = row['N_Features_Final']
        
        plot_feature_importance(feature_importance[key], target, group, top_n=top_n)

# ------------------------------------------------------------------------
# 41. Summary Dashboard
# ------------------------------------------------------------------------
figure_count += 1
print(f"\n[{figure_count}/{figure_count}] Creating summary dashboard...")
plot_summary_dashboard_phase2(final_metrics)

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("VISUALIZATION GENERATION COMPLETE")
print("="*80)

print(f"\nAll figures saved to: {FIGURES_DIR}")

print("\nGenerated files (33 figures):")

count = 1
print("\nModel Comparison (8 figures):")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  {count:2d}. model_comparison_{target}_{group}.png")
        count += 1

print("\nFeature Selection Impact (8 figures):")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  {count:2d}. feature_selection_impact_{target}_{group}.png")
        count += 1

print("\nPredictions vs Actual (8 figures):")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  {count:2d}. predictions_vs_actual_{target}_{group}.png")
        count += 1

print("\nResiduals Analysis (8 figures):")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  {count:2d}. residuals_analysis_{target}_{group}.png")
        count += 1

print("\nFeature Importance (8 figures):")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  {count:2d}. feature_importance_{target}_{group}.png")
        count += 1

print("\nSummary (1 figure):")
print(f"  {count:2d}. phase2_summary_dashboard.png")

print("\n✓ Ready for inclusion in thesis report")

print("\n" + "="*80)