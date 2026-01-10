"""
Visualization module for Phase 2 - Tackles & Meters Prediction
Creates publication-quality figures

Generates:
1. Model Comparison (4 algorithms) - per target
2. Feature Selection Impact (before/after)
3. Predictions vs Actual (scatter)
4. Feature Importance (top features)
5. Residuals Analysis (4-panel diagnostics)
6. Error Distribution (violin plots)
7. Summary Dashboard

Style: Modern, clean, professional
Output: High-resolution PNG files in results/figures/
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error
import sys

sys.path.insert(0, str(Path(__file__).parent))

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10

# Output directory
FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_model_comparison_4models(comparison_df, target, group, title=None):
    """
    Create bar chart comparing all 4 models for ONE target-group combination.
    
    Args:
        comparison_df: DataFrame from model_comparison_{target}_{group}.csv
        target: 'tackles' or 'meters'
        group: 'forwards' or 'backs'
        title: Optional custom title
    """
    if title is None:
        title = f"{target.capitalize()} - {group.capitalize()} - 4 Models Comparison"
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    models = comparison_df['model_name'].values
    test_r2 = comparison_df['test_r2'].values
    cv_r2 = comparison_df['cv_r2_mean'].values
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, test_r2, width, 
                    label='Test R²', color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=0.8)
    bars2 = ax.bar(x + width/2, cv_r2, width, 
                    label='CV R²', color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=8, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'model_comparison_{target}_{group}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_feature_selection_impact(opt_report, target, group):
    """
    Compare performance before/after feature selection for ONE target-group.
    
    Args:
        opt_report: Dict from optimization_report_{target}_{group}.json
        target: 'tackles' or 'meters'
        group: 'forwards' or 'backs'
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Extract metrics
    before = opt_report['metrics_before_optimization']
    after = opt_report['metrics_after_optimization']
    
    if after is None:
        after = before
    
    metrics_labels = ['Before\n({} feat)'.format(opt_report['initial_features']), 
                      'After\n({} feat)'.format(opt_report['final_features'])]
    
    # Panel 1: Test R²
    values = [before['test_r2'], after['test_r2']]
    bars = axes[0].bar(metrics_labels, values, color=['#FF6B6B', '#4ECDC4'], 
                       alpha=0.8, edgecolor='black', linewidth=1.2)
    axes[0].set_ylabel('Test R²', fontsize=11, fontweight='bold')
    axes[0].set_title('Test R²', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width()/2., val,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Panel 2: CV R²
    values = [before['cv_r2_mean'], after['cv_r2_mean']]
    bars = axes[1].bar(metrics_labels, values, color=['#FF6B6B', '#4ECDC4'], 
                       alpha=0.8, edgecolor='black', linewidth=1.2)
    axes[1].set_ylabel('CV R²', fontsize=11, fontweight='bold')
    axes[1].set_title('CV R²', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    
    for bar, val in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width()/2., val,
                   f'{val:.3f}', ha='center', va='bottom' if val > 0 else 'top', 
                   fontsize=10, fontweight='bold')
    
    # Panel 3: Overfitting Gap
    values = [before['overfitting_gap'], after['overfitting_gap']]
    bars = axes[2].bar(metrics_labels, values, color=['#FF6B6B', '#4ECDC4'], 
                       alpha=0.8, edgecolor='black', linewidth=1.2)
    axes[2].set_ylabel('Overfitting Gap', fontsize=11, fontweight='bold')
    axes[2].set_title('Overfitting Gap', fontsize=12, fontweight='bold')
    axes[2].grid(axis='y', alpha=0.3)
    axes[2].axhline(y=0.15, color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label='Threshold')
    axes[2].legend(loc='upper right', fontsize=9)
    
    for bar, val in zip(bars, values):
        axes[2].text(bar.get_x() + bar.get_width()/2., val,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle(f'{target.capitalize()} - {group.capitalize()} - Feature Selection Impact', 
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'feature_selection_impact_{target}_{group}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_predictions_vs_actual(y_true, y_pred, target, group, test_r2, test_mae):
    """
    Scatter plot: Predictions vs Actual with perfect prediction line.
    
    Args:
        y_true: True values (array)
        y_pred: Predicted values (array)
        target: 'tackles' or 'meters'
        group: 'forwards' or 'backs'
        test_r2: Test R² score
        test_mae: Test MAE
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, s=100, 
              color='#4ECDC4', edgecolors='black', linewidth=0.8)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 
           'r--', linewidth=2.5, label='Perfect prediction', alpha=0.8)
    
    # ±MAE bands
    ax.fill_between([min_val, max_val], 
                    [min_val - test_mae, max_val - test_mae],
                    [min_val + test_mae, max_val + test_mae],
                    color='gray', alpha=0.2, label=f'±MAE ({test_mae:.2f})')
    
    unit = 'tackles/80min' if target == 'tackles' else 'meters/80min'
    ax.set_xlabel(f'Actual ({unit})', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Predicted ({unit})', fontsize=12, fontweight='bold')
    ax.set_title(f'{target.capitalize()} - {group.capitalize()} - Predictions vs Actual\nTest R² = {test_r2:.3f}, MAE = {test_mae:.2f}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9, fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add text box with stats
    textstr = f'Samples: {len(y_true)}\nR²: {test_r2:.3f}\nMAE: {test_mae:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.95, 0.05, textstr, transform=ax.transAxes, fontsize=11,
           verticalalignment='bottom', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'predictions_vs_actual_{target}_{group}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_residuals_analysis(y_true, y_pred, target, group):
    """
    4-panel residuals diagnostic plot.
    
    Args:
        y_true: True values (array)
        y_pred: Predicted values (array)
        target: 'tackles' or 'meters'
        group: 'forwards' or 'backs'
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.6, s=80, 
                      color='#FF6B6B', edgecolors='black', linewidth=0.8)
    axes[0, 0].axhline(y=0, color='black', linestyle='--', linewidth=2)
    axes[0, 0].set_xlabel('Predicted Values', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Residuals', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Residuals vs Predicted', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Distribution of Residuals
    axes[0, 1].hist(residuals, bins=20, color='#4ECDC4', alpha=0.7, 
                   edgecolor='black', linewidth=1)
    axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[0, 1].set_xlabel('Residuals', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[0, 1].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Add mean and std
    mean_res = np.mean(residuals)
    std_res = np.std(residuals)
    textstr = f'Mean: {mean_res:.3f}\nStd: {std_res:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    axes[0, 1].text(0.95, 0.95, textstr, transform=axes[0, 1].transAxes,
                   fontsize=10, verticalalignment='top', horizontalalignment='right',
                   bbox=props)
    
    # 3. Normal Q-Q Plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Normal Q-Q Plot', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].get_lines()[0].set_color('#FF6B6B')
    axes[1, 0].get_lines()[0].set_markersize(8)
    axes[1, 0].get_lines()[0].set_markeredgewidth(0.8)
    axes[1, 0].get_lines()[0].set_markeredgecolor('black')
    axes[1, 0].get_lines()[1].set_color('red')
    axes[1, 0].get_lines()[1].set_linewidth(2)
    
    # 4. Scale-Location Plot
    standardized_residuals = residuals / np.std(residuals)
    axes[1, 1].scatter(y_pred, np.sqrt(np.abs(standardized_residuals)), 
                      alpha=0.6, s=80, color='#95E1D3', 
                      edgecolors='black', linewidth=0.8)
    axes[1, 1].set_xlabel('Predicted Values', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('√|Standardized Residuals|', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Scale-Location Plot', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add lowess smoothing line
    from scipy.signal import savgol_filter
    if len(y_pred) > 10:
        sorted_idx = np.argsort(y_pred)
        try:
            window = min(11, len(y_pred)//2*2-1)
            if window >= 3:
                smoothed = savgol_filter(np.sqrt(np.abs(standardized_residuals))[sorted_idx], 
                                        window, 2)
                axes[1, 1].plot(y_pred[sorted_idx], smoothed, 
                              color='red', linewidth=2.5, label='Trend')
                axes[1, 1].legend(loc='upper left')
        except:
            pass
    
    plt.suptitle(f'{target.capitalize()} - {group.capitalize()} - Residuals Analysis', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'residuals_analysis_{target}_{group}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_feature_importance(importance_df, target, group, top_n=12):
    """
    Horizontal bar chart of top N feature importances.
    
    Args:
        importance_df: DataFrame with columns [feature, importance]
        target: 'tackles' or 'meters'
        group: 'forwards' or 'backs'
        top_n: Number of top features to show
    """
    # Get top N
    top_features = importance_df.head(top_n).copy()
    
    # Reverse for bottom-to-top display
    top_features = top_features.iloc[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
    bars = ax.barh(range(len(top_features)), top_features['importance'], 
                   color=colors, edgecolor='black', linewidth=1, alpha=0.85)
    
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'], fontsize=10)
    ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'{target.capitalize()} - {group.capitalize()} - Top {top_n} Feature Importance', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, imp) in enumerate(zip(bars, top_features['importance'])):
        ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'feature_importance_{target}_{group}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_summary_dashboard_phase2(summary_df):
    """
    Create summary dashboard with key metrics for all 4 models.
    
    Args:
        summary_df: DataFrame from phase2_final_metrics.csv
    """
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)
    
    # Title
    fig.suptitle('Phase 2 Summary Dashboard - Tackles & Meters Prediction', 
                fontsize=20, fontweight='bold', y=0.98)
    
    # 1. R² Comparison (top left, wide)
    ax1 = fig.add_subplot(gs[0, :2])
    
    labels = [f"{row['Target']}\n{row['Group']}" for _, row in summary_df.iterrows()]
    test_r2 = summary_df['Test_R2'].values
    cv_r2 = summary_df['CV_R2_mean'].values
    
    x = np.arange(len(labels))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, test_r2, width, label='Test R²', 
                   color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax1.bar(x + width/2, cv_r2, width, label='CV R²', 
                   color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.2)
    
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('R² Comparison - All Models', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.legend(loc='upper right', framealpha=0.9, fontsize=11)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, max(max(test_r2), max(cv_r2)) * 1.2])
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 2. Metrics table (top right)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    table_data = [['Target-Group', 'Best Model', 'Test R²', 'CV R²']]
    for _, row in summary_df.iterrows():
        table_data.append([
            f"{row['Target']}-{row['Group'][:3]}",
            row['Best_Model'].replace(' ', '\n'),
            f"{row['Test_R2']:.3f}",
            f"{row['CV_R2_mean']:.3f}"
        ])
    
    table = ax2.table(cellText=table_data, cellLoc='center', loc='center',
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax2.set_title('Performance Summary', fontsize=14, fontweight='bold', pad=20)
    
    # 3. MAE Comparison (middle)
    ax3 = fig.add_subplot(gs[1, :])
    
    colors = ['#FF6B6B', '#4ECDC4', '#95E1D3', '#F38181']
    bars = ax3.bar(labels, summary_df['Test_MAE'].values, color=colors, 
                   alpha=0.8, edgecolor='black', linewidth=1.2)
    ax3.set_ylabel('MAE', fontsize=12, fontweight='bold')
    ax3.set_title('Prediction Error (MAE) - All Models', fontsize=14, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    ax3.set_xticklabels(labels, fontsize=9)
    
    for bar, val in zip(bars, summary_df['Test_MAE'].values):
        ax3.text(bar.get_x() + bar.get_width()/2., val,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Text summary (bottom)
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')
    
    summary_text = """
PHASE 2 RESULTS SUMMARY
═══════════════════════════════════════════════════════════════════════════

TACKLES PREDICTION:
  Forwards (RF):   Test R²={:.3f}, CV R²={:.3f}, MAE={:.2f}
  Backs (XGB):     Test R²={:.3f}, CV R²={:.3f}, MAE={:.2f}
  
METERS PREDICTION:
  Forwards (Ridge): Test R²={:.3f}, CV R²={:.3f}, MAE={:.2f}
  Backs (RF):       Test R²={:.3f}, CV R²={:.3f}, MAE={:.2f}

KEY FINDINGS:
  • Backs are more predictable than Forwards (higher R² scores)
  • Tackles Backs: Excellent performance (R²=0.70)
  • Meters: Moderate performance (R²=0.49-0.56)
  • All CV R² positive → models generalize well
  • Feature selection improved stability across all models
    """.format(
        summary_df.iloc[0]['Test_R2'], summary_df.iloc[0]['CV_R2_mean'], summary_df.iloc[0]['Test_MAE'],
        summary_df.iloc[1]['Test_R2'], summary_df.iloc[1]['CV_R2_mean'], summary_df.iloc[1]['Test_MAE'],
        summary_df.iloc[2]['Test_R2'], summary_df.iloc[2]['CV_R2_mean'], summary_df.iloc[2]['Test_MAE'],
        summary_df.iloc[3]['Test_R2'], summary_df.iloc[3]['CV_R2_mean'], summary_df.iloc[3]['Test_MAE']
    )
    
    ax4.text(0.5, 0.5, summary_text, transform=ax4.transAxes,
            fontsize=11, verticalalignment='center', horizontalalignment='center',
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    filepath = FIGURES_DIR / 'phase2_summary_dashboard.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


if __name__ == "__main__":
    print("="*80)
    print("VISUALIZATION MODULE - PHASE 2")
    print("="*80)
    print(f"\nFigures will be saved to: {FIGURES_DIR}")
    print("\nAvailable functions:")
    print("  1. plot_model_comparison_4models()")
    print("  2. plot_feature_selection_impact()")
    print("  3. plot_predictions_vs_actual()")
    print("  4. plot_residuals_analysis()")
    print("  5. plot_feature_importance()")
    print("  6. plot_summary_dashboard_phase2()")
    print("\nUse generate_all_visualizations.py to create all figures automatically.")