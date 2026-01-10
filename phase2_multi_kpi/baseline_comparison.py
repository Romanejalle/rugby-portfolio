"""
Baseline Comparison for Phase 2 - Tackles & Meters Prediction
==============================================================

Compares our ML models against simple baselines to quantify improvement.

"""

import sys
sys.path.insert(0, 'src')

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

from src.data_loader import load_and_split_data, load_raw_data, clean_data
from src.feature_engineering import engineer_features, split_by_position_group

# Load data
print("="*70)
print("BASELINE COMPARISON - PHASE 2 (TACKLES & METERS)")
print("="*70)

splits = load_and_split_data()
full_df = clean_data(load_raw_data())
train_raw, test_raw = splits['fold2']

# Load our model results
METRICS_DIR = Path('results/metrics')
FIGURES_DIR = Path('results/figures')
final_metrics = pd.read_csv(METRICS_DIR / 'phase2_final_metrics.csv')

results = []

for target in ['tackles', 'meters']:
    print(f"\n{'='*70}")
    print(f"TARGET: {target.upper()}")
    print(f"{'='*70}")
    
    train_df, test_df = engineer_features(train_raw, test_raw, full_df, target=target)
    train_groups = split_by_position_group(train_df)
    test_groups = split_by_position_group(test_df)
    
    target_col = f'{target}_per_80min'
    lag1_col = f'{target}_per_80min_lag1'
    
    for group in ['forwards', 'backs']:
        print(f"\n{'='*50}")
        print(f"{target.upper()} - {group.upper()}")
        print(f"{'='*50}")
        
        y_train = train_groups[group][target_col].values
        y_test = test_groups[group][target_col].values
        
        # Get lag1 feature
        y_lag1 = test_groups[group][lag1_col].values
        
        # ================================================================
        # BASELINE 1: Predict mean of training set
        # ================================================================
        y_pred_mean = np.full_like(y_test, y_train.mean())
        
        r2_mean = r2_score(y_test, y_pred_mean)
        mae_mean = mean_absolute_error(y_test, y_pred_mean)
        
        print(f"\n[BASELINE 1] Predict Training Mean ({y_train.mean():.2f})")
        print(f"  R²:  {r2_mean:.3f}")
        print(f"  MAE: {mae_mean:.2f}")
        
        # ================================================================
        # BASELINE 2: Predict last season value (lag1)
        # ================================================================
        r2_lag1 = r2_score(y_test, y_lag1)
        mae_lag1 = mean_absolute_error(y_test, y_lag1)
        
        print(f"\n[BASELINE 2] Predict Last Season (lag1)")
        print(f"  R²:  {r2_lag1:.3f}")
        print(f"  MAE: {mae_lag1:.2f}")
        
        # ================================================================
        # OUR MODEL
        # ================================================================
        our_metrics = final_metrics[
            (final_metrics['Target'] == target) & 
            (final_metrics['Group'] == group)
        ].iloc[0]
        our_r2 = our_metrics['Test_R2']
        our_mae = our_metrics['Test_MAE']
        our_model = our_metrics['Best_Model']
        
        print(f"\n[OUR MODEL] {our_model}")
        print(f"  R²:  {our_r2:.3f}")
        print(f"  MAE: {our_mae:.2f}")
        
        # ================================================================
        # IMPROVEMENT
        # ================================================================
        improvement_vs_mean = our_r2 - r2_mean
        improvement_vs_lag1 = our_r2 - r2_lag1
        
        print(f"\n[IMPROVEMENT]")
        print(f"  vs Mean Baseline:  {improvement_vs_mean:+.3f} R²")
        print(f"  vs Lag1 Baseline:  {improvement_vs_lag1:+.3f} R²")
        
        # Verdict
        if improvement_vs_lag1 > 0.05:
            verdict = " ML adds significant value"
        elif improvement_vs_lag1 > -0.05:
            verdict = "≈ ML comparable to lag1"
        else:
            verdict = " Lag1 baseline is better"
        
        print(f"\n  → {verdict}")
        
        results.append({
            'Target': target,
            'Group': group,
            'Baseline_Mean_R2': r2_mean,
            'Baseline_Lag1_R2': r2_lag1,
            'Baseline_Lag1_MAE': mae_lag1,
            'Model': our_model,
            'Model_R2': our_r2,
            'Model_MAE': our_mae,
            'Improvement_vs_Lag1': improvement_vs_lag1,
            'Verdict': verdict
        })

# ================================================================
# SUMMARY TABLE
# ================================================================
print("\n" + "="*70)
print("SUMMARY TABLE")
print("="*70)

results_df = pd.DataFrame(results)
print("\n")
summary_cols = ['Target', 'Group', 'Baseline_Lag1_R2', 'Model_R2', 'Improvement_vs_Lag1', 'Verdict']
print(results_df[summary_cols].to_string(index=False))

# Save results
output_path = METRICS_DIR / 'baseline_comparison.csv'
results_df.to_csv(output_path, index=False)
print(f"\n✓ Results saved to: {output_path}")

# ================================================================
# OVERALL CONCLUSION
# ================================================================
print("\n" + "="*70)
print("OVERALL CONCLUSION - PHASE 2")
print("="*70)

wins = len(results_df[results_df['Improvement_vs_Lag1'] > 0.05])
ties = len(results_df[(results_df['Improvement_vs_Lag1'] >= -0.05) & (results_df['Improvement_vs_Lag1'] <= 0.05)])
losses = len(results_df[results_df['Improvement_vs_Lag1'] < -0.05])

print(f"\n  ML wins (>+0.05 R²):     {wins}/4")
print(f"  ML ties (±0.05 R²):      {ties}/4")
print(f"  Lag1 wins (<-0.05 R²):   {losses}/4")

# ================================================================
# VISUALIZATION
# ================================================================
print("\n" + "="*70)
print("GENERATING VISUALIZATION")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

colors = {'Mean Baseline': '#95a5a6', 'Lag1 Baseline': '#3498db', 'Our Model': '#e74c3c'}

for i, target in enumerate(['tackles', 'meters']):
    for j, group in enumerate(['forwards', 'backs']):
        ax = axes[i, j]
        row = results_df[(results_df['Target'] == target) & (results_df['Group'] == group)].iloc[0]
        
        models = ['Mean Baseline', 'Lag1 Baseline', 'Our Model']
        r2_values = [row['Baseline_Mean_R2'], row['Baseline_Lag1_R2'], row['Model_R2']]
        
        bars = ax.bar(models, r2_values, 
                     color=[colors[m] for m in models],
                     edgecolor='black', linewidth=1.2, alpha=0.85)
        
        ax.set_ylabel('R² Score', fontsize=11, fontweight='bold')
        ax.set_title(f'{target.capitalize()} - {group.capitalize()}', fontsize=13, fontweight='bold')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylim(min(-0.15, min(r2_values) - 0.1), max(r2_values) + 0.15)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, r2_values):
            va = 'bottom' if val >= 0 else 'top'
            ax.text(bar.get_x() + bar.get_width()/2., val,
                   f'{val:.3f}', ha='center', va=va, fontsize=10, fontweight='bold')
        
        # Add improvement annotation
        improvement = row['Improvement_vs_Lag1']
        color = 'green' if improvement > 0 else 'red'
        sign = '+' if improvement > 0 else ''
        ax.annotate(f'{sign}{improvement:.3f} vs Lag1', 
                   xy=(2, row['Model_R2']), 
                   xytext=(2, row['Model_R2'] + 0.08),
                   ha='center', fontsize=10, fontweight='bold', color=color)

plt.suptitle('Phase 2 - Baseline Comparison (Tackles & Meters Prediction)', 
            fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()

filepath = FIGURES_DIR / 'baseline_comparison.png'
plt.savefig(filepath, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {filepath}")
plt.close()

print("\n Phase 2 baseline comparison complete!")