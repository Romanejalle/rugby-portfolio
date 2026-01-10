"""
Generate All Visualizations for Phase 1 - Points Prediction
===========================================================

"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json

sys.path.insert(0, 'src')

from visualization import (
    plot_model_comparison,
    plot_feature_selection_impact,
    plot_predictions_vs_actual,
    plot_residuals_analysis,
    plot_feature_importance,
    plot_summary_dashboard,
    FIGURES_DIR
)

METRICS_DIR = Path('results/metrics')

print("="*70)
print("GENERATE ALL VISUALIZATIONS - PHASE 1")
print("="*70)
print(f"\nLoading data from: {METRICS_DIR}")
print(f"Saving figures to: {FIGURES_DIR}\n")

# ============================================================================
# LOAD DATA
# ============================================================================

print("[1/5] Loading data files...")

try:
    # Model comparisons
    model_comparisons = {}
    for group in ['forwards', 'backs']:
        model_comparisons[group] = pd.read_csv(METRICS_DIR / f'model_comparison_{group}.csv')
    print("  ✓ Model comparison files loaded")
    
    # Optimization reports
    opt_reports = {}
    for group in ['forwards', 'backs']:
        with open(METRICS_DIR / f'optimization_report_{group}.json', 'r') as f:
            opt_reports[group] = json.load(f)
    print("  ✓ Optimization reports loaded")
    
    # Predictions
    predictions = {}
    for group in ['forwards', 'backs']:
        predictions[group] = pd.read_csv(METRICS_DIR / f'predictions_{group}_fold2.csv')
    print("  ✓ Predictions files loaded")
    
    # Feature importance
    feature_importance = {}
    for group in ['forwards', 'backs']:
        feature_importance[group] = pd.read_csv(METRICS_DIR / f'feature_importance_{group}.csv')
    print("  ✓ Feature importance files loaded")
    
    # Final metrics
    final_metrics = pd.read_csv(METRICS_DIR / 'phase1_final_metrics.csv')
    print("  ✓ Final metrics loaded")
    
except FileNotFoundError as e:
    print(f"\n❌ ERROR: Missing file - {e}")
    print("\nMake sure you've run train_phase1.py first!")
    sys.exit(1)

print("\n✓ All data files loaded successfully\n")

# ============================================================================
# GENERATE VISUALIZATIONS
# ============================================================================

print("="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

figure_count = 0

# 1-2. Model Comparison
for group in ['forwards', 'backs']:
    figure_count += 1
    print(f"\n[{figure_count}/11] Creating model comparison ({group})...")
    plot_model_comparison(model_comparisons[group], group)

# 3-4. Feature Selection Impact
for group in ['forwards', 'backs']:
    figure_count += 1
    print(f"\n[{figure_count}/11] Creating feature selection impact ({group})...")
    plot_feature_selection_impact(opt_reports[group], group)

# 5-6. Predictions vs Actual
for group in ['forwards', 'backs']:
    figure_count += 1
    print(f"\n[{figure_count}/11] Creating predictions vs actual ({group})...")
    
    row = final_metrics[final_metrics['Group'] == group].iloc[0]
    
    plot_predictions_vs_actual(
        y_true=predictions[group]['y_true'].values,
        y_pred=predictions[group]['y_pred'].values,
        group=group,
        test_r2=row['Test_R2'],
        test_mae=row['Test_MAE']
    )

# 7-8. Residuals Analysis
for group in ['forwards', 'backs']:
    figure_count += 1
    print(f"\n[{figure_count}/11] Creating residuals analysis ({group})...")
    plot_residuals_analysis(
        y_true=predictions[group]['y_true'].values,
        y_pred=predictions[group]['y_pred'].values,
        group=group
    )

# 9-10. Feature Importance
for group in ['forwards', 'backs']:
    figure_count += 1
    print(f"\n[{figure_count}/11] Creating feature importance ({group})...")
    
    row = final_metrics[final_metrics['Group'] == group].iloc[0]
    top_n = row['N_Features_Final']
    
    plot_feature_importance(feature_importance[group], group, top_n=top_n)

# 11. Summary Dashboard
figure_count += 1
print(f"\n[{figure_count}/11] Creating summary dashboard...")
plot_summary_dashboard(final_metrics)

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("VISUALIZATION GENERATION COMPLETE")
print("="*70)

print(f"\nAll figures saved to: {FIGURES_DIR}")

print("\nGenerated files (11 figures):")
print("\n  1. model_comparison_forwards.png")
print("  2. model_comparison_backs.png")
print("  3. feature_selection_impact_forwards.png")
print("  4. feature_selection_impact_backs.png")
print("  5. predictions_vs_actual_forwards.png")
print("  6. predictions_vs_actual_backs.png")
print("  7. residuals_analysis_forwards.png")
print("  8. residuals_analysis_backs.png")
print("  9. feature_importance_forwards.png")
print(" 10. feature_importance_backs.png")
print(" 11. phase1_summary_dashboard.png")

print("\n✓ Ready for thesis inclusion")
print("="*70)