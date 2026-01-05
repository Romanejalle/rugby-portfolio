"""
Generate all visualizations for Phase 2 - Multi-KPI Prediction

Generates publication-quality figures for:
- Tackles prediction (forwards & backs)
- Meters prediction (forwards & backs)
- Comparative analysis

Author: Romane Jalle
Date: January 2026
"""

import sys
sys.path.insert(0, '.')

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

from src.visualization import (
    plot_predictions_vs_actual,
    plot_residuals_analysis,
    plot_feature_importance,
    plot_kpi_comparison,
    plot_phase2_summary_dashboard,
    FIGURES_DIR
)

print("="*80)
print("PHASE 2 - VISUALIZATION GENERATION")
print("="*80)
print(f"\nOutput directory: {FIGURES_DIR}")

METRICS_DIR = Path('results/metrics')

# ============================================================================
# LOAD METRICS AND PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("LOADING METRICS AND PREDICTIONS")
print("="*80)

# Load tackles metrics
with open(METRICS_DIR / 'tackles_training_report.json', 'r') as f:
    tackles_report = json.load(f)

tackles_metrics = {
    'forwards': tackles_report['forwards']['metrics'],
    'backs': tackles_report['backs']['metrics']
}

# Load meters metrics
with open(METRICS_DIR / 'meters_training_report.json', 'r') as f:
    meters_report = json.load(f)

meters_metrics = {
    'forwards': meters_report['forwards']['metrics'],
    'backs': meters_report['backs']['metrics']
}

print("✓ Metrics loaded")

# Load predictions
tackles_pred_fwd = pd.read_csv(METRICS_DIR / 'predictions_tackles_forwards_fold2.csv')
tackles_pred_bck = pd.read_csv(METRICS_DIR / 'predictions_tackles_backs_fold2.csv')
meters_pred_fwd = pd.read_csv(METRICS_DIR / 'predictions_meters_forwards_fold2.csv')
meters_pred_bck = pd.read_csv(METRICS_DIR / 'predictions_meters_backs_fold2.csv')

print("✓ Predictions loaded")

# Load feature importance
tackles_imp_fwd = pd.read_csv(METRICS_DIR / 'feature_importance_tackles_forwards.csv')
tackles_imp_bck = pd.read_csv(METRICS_DIR / 'feature_importance_tackles_backs.csv')
meters_imp_fwd = pd.read_csv(METRICS_DIR / 'feature_importance_meters_forwards.csv')
meters_imp_bck = pd.read_csv(METRICS_DIR / 'feature_importance_meters_backs.csv')

print("✓ Feature importance loaded")

# ============================================================================
# GENERATE TACKLES VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("GENERATING TACKLES VISUALIZATIONS")
print("="*80)

# 1. Predictions vs Actual - Forwards
print("\n[1/8] Tackles Forwards: Predictions vs Actual...")
fig = plot_predictions_vs_actual(
    tackles_pred_fwd['y_true'].values,
    tackles_pred_fwd['y_pred'].values,
    "Tackles",
    "forwards"
)
fig.savefig(FIGURES_DIR / 'tackles_predictions_vs_actual_forwards.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: tackles_predictions_vs_actual_forwards.png")

# 2. Predictions vs Actual - Backs
print("\n[2/8] Tackles Backs: Predictions vs Actual...")
fig = plot_predictions_vs_actual(
    tackles_pred_bck['y_true'].values,
    tackles_pred_bck['y_pred'].values,
    "Tackles",
    "backs"
)
fig.savefig(FIGURES_DIR / 'tackles_predictions_vs_actual_backs.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: tackles_predictions_vs_actual_backs.png")

# 3. Residuals Analysis - Forwards
print("\n[3/8] Tackles Forwards: Residuals Analysis...")
fig = plot_residuals_analysis(
    tackles_pred_fwd['y_true'].values,
    tackles_pred_fwd['y_pred'].values,
    "Tackles",
    "forwards"
)
fig.savefig(FIGURES_DIR / 'tackles_residuals_analysis_forwards.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: tackles_residuals_analysis_forwards.png")

# 4. Residuals Analysis - Backs
print("\n[4/8] Tackles Backs: Residuals Analysis...")
fig = plot_residuals_analysis(
    tackles_pred_bck['y_true'].values,
    tackles_pred_bck['y_pred'].values,
    "Tackles",
    "backs"
)
fig.savefig(FIGURES_DIR / 'tackles_residuals_analysis_backs.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: tackles_residuals_analysis_backs.png")

# 5. Feature Importance - Forwards
print("\n[5/8] Tackles Forwards: Feature Importance...")
fig = plot_feature_importance(tackles_imp_fwd, "Tackles", "forwards", top_n=12)
fig.savefig(FIGURES_DIR / 'tackles_feature_importance_forwards.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: tackles_feature_importance_forwards.png")

# 6. Feature Importance - Backs
print("\n[6/8] Tackles Backs: Feature Importance...")
fig = plot_feature_importance(tackles_imp_bck, "Tackles", "backs", top_n=12)
fig.savefig(FIGURES_DIR / 'tackles_feature_importance_backs.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: tackles_feature_importance_backs.png")

# ============================================================================
# GENERATE METERS VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("GENERATING METERS VISUALIZATIONS")
print("="*80)

# 7. Predictions vs Actual - Forwards
print("\n[1/8] Meters Forwards: Predictions vs Actual...")
fig = plot_predictions_vs_actual(
    meters_pred_fwd['y_true'].values,
    meters_pred_fwd['y_pred'].values,
    "Meters",
    "forwards"
)
fig.savefig(FIGURES_DIR / 'meters_predictions_vs_actual_forwards.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: meters_predictions_vs_actual_forwards.png")

# 8. Predictions vs Actual - Backs
print("\n[2/8] Meters Backs: Predictions vs Actual...")
fig = plot_predictions_vs_actual(
    meters_pred_bck['y_true'].values,
    meters_pred_bck['y_pred'].values,
    "Meters",
    "backs"
)
fig.savefig(FIGURES_DIR / 'meters_predictions_vs_actual_backs.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: meters_predictions_vs_actual_backs.png")

# 9. Residuals Analysis - Forwards
print("\n[3/8] Meters Forwards: Residuals Analysis...")
fig = plot_residuals_analysis(
    meters_pred_fwd['y_true'].values,
    meters_pred_fwd['y_pred'].values,
    "Meters",
    "forwards"
)
fig.savefig(FIGURES_DIR / 'meters_residuals_analysis_forwards.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: meters_residuals_analysis_forwards.png")

# 10. Residuals Analysis - Backs
print("\n[4/8] Meters Backs: Residuals Analysis...")
fig = plot_residuals_analysis(
    meters_pred_bck['y_true'].values,
    meters_pred_bck['y_pred'].values,
    "Meters",
    "backs"
)
fig.savefig(FIGURES_DIR / 'meters_residuals_analysis_backs.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: meters_residuals_analysis_backs.png")

# 11. Feature Importance - Forwards
print("\n[5/8] Meters Forwards: Feature Importance...")
fig = plot_feature_importance(meters_imp_fwd, "Meters", "forwards", top_n=12)
fig.savefig(FIGURES_DIR / 'meters_feature_importance_forwards.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: meters_feature_importance_forwards.png")

# 12. Feature Importance - Backs
print("\n[6/8] Meters Backs: Feature Importance...")
fig = plot_feature_importance(meters_imp_bck, "Meters", "backs", top_n=12)
fig.savefig(FIGURES_DIR / 'meters_feature_importance_backs.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: meters_feature_importance_backs.png")

# ============================================================================
# GENERATE COMPARATIVE VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("GENERATING COMPARATIVE VISUALIZATIONS")
print("="*80)

# 13. KPI Comparison
print("\n[1/2] KPI Comparison (Tackles vs Meters)...")
fig = plot_kpi_comparison(tackles_metrics, meters_metrics)
fig.savefig(FIGURES_DIR / 'kpi_comparison.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: kpi_comparison.png")

# 14. Phase 2 Summary Dashboard
print("\n[2/2] Phase 2 Summary Dashboard...")
fig = plot_phase2_summary_dashboard(tackles_metrics, meters_metrics)
fig.savefig(FIGURES_DIR / 'phase2_summary_dashboard.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("✓ Saved: phase2_summary_dashboard.png")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("VISUALIZATION GENERATION COMPLETE")
print("="*80)

figure_count = len(list(FIGURES_DIR.glob('*.png')))
print(f"\nGenerated {figure_count} figures in {FIGURES_DIR}/")

print("\nFigures generated:")
print("\nTACKLES (6 figures):")
print("  - tackles_predictions_vs_actual_forwards.png")
print("  - tackles_predictions_vs_actual_backs.png")
print("  - tackles_residuals_analysis_forwards.png")
print("  - tackles_residuals_analysis_backs.png")
print("  - tackles_feature_importance_forwards.png")
print("  - tackles_feature_importance_backs.png")

print("\nMETERS (6 figures):")
print("  - meters_predictions_vs_actual_forwards.png")
print("  - meters_predictions_vs_actual_backs.png")
print("  - meters_residuals_analysis_forwards.png")
print("  - meters_residuals_analysis_backs.png")
print("  - meters_feature_importance_forwards.png")
print("  - meters_feature_importance_backs.png")

print("\nCOMPARATIVE (2 figures):")
print("  - kpi_comparison.png")
print("  - phase2_summary_dashboard.png")

print("\n" + "="*80)
print("All visualizations ready for thesis/presentation!")
print("="*80)