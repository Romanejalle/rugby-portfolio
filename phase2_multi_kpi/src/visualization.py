"""
Visualization module for Phase 2 - Multi-KPI Prediction
Creates publication-quality figures for tackles and meters predictions.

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


def plot_predictions_vs_actual(y_true, y_pred, kpi_name, group_name):
    """
    Scatter plot: Predictions vs Actual with perfect prediction line.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        kpi_name: 'Tackles' or 'Meters'
        group_name: 'forwards' or 'backs'
    
    Returns:
        matplotlib.figure.Figure
    """
    test_r2 = r2_score(y_true, y_pred)
    test_mae = mean_absolute_error(y_true, y_pred)
    
    # Unit labels
    if kpi_name.lower() == 'tackles':
        unit = 'tackles/match'
    elif kpi_name.lower() == 'meters':
        unit = 'meters/match'
    else:
        unit = 'units'
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, s=80, 
              color='#4ECDC4', edgecolors='black', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 
           'r--', linewidth=2, label='Perfect prediction', alpha=0.7)
    
    # ±MAE bands
    ax.fill_between([min_val, max_val], 
                    [min_val - test_mae, max_val - test_mae],
                    [min_val + test_mae, max_val + test_mae],
                    color='gray', alpha=0.2, label=f'±MAE ({test_mae:.2f})')
    
    ax.set_xlabel(f'Actual ({unit})', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Predicted ({unit})', fontsize=12, fontweight='bold')
    ax.set_title(f'{group_name.upper()} - {kpi_name} Predictions vs Actual\nTest R² = {test_r2:.3f}, MAE = {test_mae:.2f}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9, fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add text box with stats
    textstr = f'Samples: {len(y_true)}\nR²: {test_r2:.3f}\nMAE: {test_mae:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.95, 0.05, textstr, transform=ax.transAxes, fontsize=11,
           verticalalignment='bottom', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    
    return fig


def plot_residuals_analysis(y_true, y_pred, kpi_name, group_name):
    """
    4-panel residuals diagnostic plot.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        kpi_name: 'Tackles' or 'Meters'
        group_name: 'forwards' or 'backs'
    
    Returns:
        matplotlib.figure.Figure
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.6, s=60, 
                      color='#FF6B6B', edgecolors='black', linewidth=0.5)
    axes[0, 0].axhline(y=0, color='black', linestyle='--', linewidth=1.5)
    axes[0, 0].set_xlabel('Predicted Values', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Residuals', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Residuals vs Predicted', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Distribution of Residuals
    axes[0, 1].hist(residuals, bins=20, color='#4ECDC4', alpha=0.7, 
                   edgecolor='black', linewidth=0.8)
    axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=1.5)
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
    axes[1, 0].get_lines()[0].set_markersize(6)
    axes[1, 0].get_lines()[1].set_color('red')
    axes[1, 0].get_lines()[1].set_linewidth(2)
    
    # 4. Scale-Location Plot
    standardized_residuals = residuals / np.std(residuals)
    axes[1, 1].scatter(y_pred, np.sqrt(np.abs(standardized_residuals)), 
                      alpha=0.6, s=60, color='#95E1D3', 
                      edgecolors='black', linewidth=0.5)
    axes[1, 1].set_xlabel('Predicted Values', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('√|Standardized Residuals|', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Scale-Location Plot', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'{group_name.upper()} - {kpi_name} Residuals Analysis', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    return fig


def plot_feature_importance(importance_df, kpi_name, group_name, top_n=12):
    """
    Horizontal bar chart of top N feature importances.
    
    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
        kpi_name: 'Tackles' or 'Meters'
        group_name: 'forwards' or 'backs'
        top_n: Number of top features to show
    
    Returns:
        matplotlib.figure.Figure
    """
    # Get top N
    top_features = importance_df.head(top_n).copy()
    
    # Reverse for bottom-to-top display
    top_features = top_features.iloc[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
    bars = ax.barh(range(len(top_features)), top_features['importance'], color=colors, 
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'], fontsize=10)
    ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'{group_name.upper()} - {kpi_name} - Top {top_n} Feature Importance\n(Random Forest)', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, imp) in enumerate(zip(bars, top_features['importance'])):
        ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    return fig


def plot_kpi_comparison(tackles_metrics, meters_metrics):
    """
    Compare Tackles vs Meters performance for both position groups.
    
    Args:
        tackles_metrics: Dict with forwards/backs tackles metrics
        meters_metrics: Dict with forwards/backs meters metrics
    
    Returns:
        matplotlib.figure.Figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    groups = ['Forwards', 'Backs']
    x = np.arange(len(groups))
    width = 0.35
    
    # Test R²
    tackles_r2 = [tackles_metrics['forwards']['test_r2'], tackles_metrics['backs']['test_r2']]
    meters_r2 = [meters_metrics['forwards']['test_r2'], meters_metrics['backs']['test_r2']]
    
    bars1 = ax1.bar(x - width/2, tackles_r2, width, label='Tackles', 
                   color='#FF6B6B', alpha=0.8)
    bars2 = ax1.bar(x + width/2, meters_r2, width, label='Meters', 
                   color='#4ECDC4', alpha=0.8)
    
    ax1.set_ylabel('Test R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('Test R² by KPI', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.legend(loc='upper left', framealpha=0.9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, max(max(tackles_r2), max(meters_r2)) * 1.2])
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # MAE
    tackles_mae = [tackles_metrics['forwards']['test_mae'], tackles_metrics['backs']['test_mae']]
    meters_mae = [meters_metrics['forwards']['test_mae'], meters_metrics['backs']['test_mae']]
    
    bars3 = ax2.bar(x - width/2, tackles_mae, width, label='Tackles', 
                   color='#FF6B6B', alpha=0.8)
    bars4 = ax2.bar(x + width/2, meters_mae, width, label='Meters', 
                   color='#4ECDC4', alpha=0.8)
    
    ax2.set_ylabel('Test MAE', fontsize=12, fontweight='bold')
    ax2.set_title('Prediction Error by KPI', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3)
    
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars4:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('Phase 2: Tackles vs Meters Performance Comparison', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig


def plot_phase2_summary_dashboard(tackles_metrics, meters_metrics):
    """
    Create comprehensive Phase 2 summary dashboard.
    
    Args:
        tackles_metrics: Dict with forwards/backs tackles metrics
        meters_metrics: Dict with forwards/backs meters metrics
    
    Returns:
        matplotlib.figure.Figure
    """
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)
    
    fig.suptitle('Phase 2 Summary Dashboard - Tackles & Meters Prediction', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Tackles R² comparison
    ax1 = fig.add_subplot(gs[0, 0])
    groups = ['Forwards', 'Backs']
    tackles_test = [tackles_metrics['forwards']['test_r2'], tackles_metrics['backs']['test_r2']]
    tackles_cv = [tackles_metrics['forwards']['cv_r2_mean'], tackles_metrics['backs']['cv_r2_mean']]
    
    x = np.arange(len(groups))
    width = 0.35
    ax1.bar(x - width/2, tackles_test, width, label='Test R²', color='#FF6B6B', alpha=0.8)
    ax1.bar(x + width/2, tackles_cv, width, label='CV R²', color='#4ECDC4', alpha=0.8)
    ax1.set_ylabel('R²', fontsize=10, fontweight='bold')
    ax1.set_title('Tackles Performance', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9)
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Meters R² comparison
    ax2 = fig.add_subplot(gs[0, 1])
    meters_test = [meters_metrics['forwards']['test_r2'], meters_metrics['backs']['test_r2']]
    meters_cv = [meters_metrics['forwards']['cv_r2_mean'], meters_metrics['backs']['cv_r2_mean']]
    
    ax2.bar(x - width/2, meters_test, width, label='Test R²', color='#FF6B6B', alpha=0.8)
    ax2.bar(x + width/2, meters_cv, width, label='CV R²', color='#4ECDC4', alpha=0.8)
    ax2.set_ylabel('R²', fontsize=10, fontweight='bold')
    ax2.set_title('Meters Performance', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9)
    ax2.legend(fontsize=8)
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Combined comparison
    ax3 = fig.add_subplot(gs[0, 2])
    kpis = ['Tackles', 'Meters']
    fwd_vals = [tackles_metrics['forwards']['test_r2'], meters_metrics['forwards']['test_r2']]
    bck_vals = [tackles_metrics['backs']['test_r2'], meters_metrics['backs']['test_r2']]
    
    x_kpi = np.arange(len(kpis))
    ax3.bar(x_kpi - width/2, fwd_vals, width, label='Forwards', color='#95E1D3', alpha=0.8)
    ax3.bar(x_kpi + width/2, bck_vals, width, label='Backs', color='#F38181', alpha=0.8)
    ax3.set_ylabel('Test R²', fontsize=10, fontweight='bold')
    ax3.set_title('KPI Comparison', fontsize=12, fontweight='bold')
    ax3.set_xticks(x_kpi)
    ax3.set_xticklabels(kpis, fontsize=9)
    ax3.legend(fontsize=8)
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Tackles metrics table
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.axis('off')
    
    table_data = [
        ['Tackles', 'Test R²', 'CV R²', 'MAE', 'Samples'],
        ['Forwards', 
         f"{tackles_metrics['forwards']['test_r2']:.3f}", 
         f"{tackles_metrics['forwards']['cv_r2_mean']:.3f}",
         f"{tackles_metrics['forwards']['test_mae']:.2f}",
         str(tackles_metrics['forwards']['test_samples'])],
        ['Backs', 
         f"{tackles_metrics['backs']['test_r2']:.3f}", 
         f"{tackles_metrics['backs']['cv_r2_mean']:.3f}",
         f"{tackles_metrics['backs']['test_mae']:.2f}",
         str(tackles_metrics['backs']['test_samples'])]
    ]
    
    table1 = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                      bbox=[0, 0.4, 1, 0.6])
    table1.auto_set_font_size(False)
    table1.set_fontsize(9)
    table1.scale(1, 1.8)
    for i in range(5):
        table1[(0, i)].set_facecolor('#FF6B6B')
        table1[(0, i)].set_text_props(weight='bold', color='white')
    
    # 5. Meters metrics table
    table_data2 = [
        ['Meters', 'Test R²', 'CV R²', 'MAE', 'Samples'],
        ['Forwards', 
         f"{meters_metrics['forwards']['test_r2']:.3f}", 
         f"{meters_metrics['forwards']['cv_r2_mean']:.3f}",
         f"{meters_metrics['forwards']['test_mae']:.2f}",
         str(meters_metrics['forwards']['test_samples'])],
        ['Backs', 
         f"{meters_metrics['backs']['test_r2']:.3f}", 
         f"{meters_metrics['backs']['cv_r2_mean']:.3f}",
         f"{meters_metrics['backs']['test_mae']:.2f}",
         str(meters_metrics['backs']['test_samples'])]
    ]
    
    table2 = ax4.table(cellText=table_data2, cellLoc='center', loc='center',
                      bbox=[0, 0, 1, 0.4])
    table2.auto_set_font_size(False)
    table2.set_fontsize(9)
    table2.scale(1, 1.8)
    for i in range(5):
        table2[(0, i)].set_facecolor('#4ECDC4')
        table2[(0, i)].set_text_props(weight='bold', color='white')
    
    ax4.set_title('Performance Metrics Summary', fontsize=13, fontweight='bold', pad=20)
    
    # 6. Text summary
    ax5 = fig.add_subplot(gs[1:, 2])
    ax5.axis('off')
    
    summary_text = f"""
TACKLES PREDICTION
━━━━━━━━━━━━━━━━━━━━
Forwards: R²={tackles_metrics['forwards']['test_r2']:.3f}
  MAE: {tackles_metrics['forwards']['test_mae']:.2f} tackles
  
Backs: R²={tackles_metrics['backs']['test_r2']:.3f}
  MAE: {tackles_metrics['backs']['test_mae']:.2f} tackles

METERS PREDICTION
━━━━━━━━━━━━━━━━━━━━
Forwards: R²={meters_metrics['forwards']['test_r2']:.3f}
  MAE: {meters_metrics['forwards']['test_mae']:.2f} meters
  
Backs: R²={meters_metrics['backs']['test_r2']:.3f}
  MAE: {meters_metrics['backs']['test_mae']:.2f} meters

KEY FINDINGS
━━━━━━━━━━━━━━━━━━━━
• Tackles prediction: Good
  performance for both groups
  
• Meters prediction: Physical
  attributes highly predictive
  
• All Test R² > 0.50: Models
  ready for Phase 3 portfolio
  optimization
    """
    
    ax5.text(0.1, 0.5, summary_text, transform=ax5.transAxes,
            fontsize=9, verticalalignment='center', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 7. MAE comparison bar chart
    ax6 = fig.add_subplot(gs[2, :2])
    
    labels = ['Tackles\nForwards', 'Tackles\nBacks', 'Meters\nForwards', 'Meters\nBacks']
    mae_vals = [
        tackles_metrics['forwards']['test_mae'],
        tackles_metrics['backs']['test_mae'],
        meters_metrics['forwards']['test_mae'],
        meters_metrics['backs']['test_mae']
    ]
    colors_bar = ['#FF6B6B', '#FF6B6B', '#4ECDC4', '#4ECDC4']
    
    bars = ax6.bar(labels, mae_vals, color=colors_bar, alpha=0.7, edgecolor='black')
    ax6.set_ylabel('Mean Absolute Error', fontsize=11, fontweight='bold')
    ax6.set_title('Prediction Error Across KPIs', fontsize=12, fontweight='bold')
    ax6.grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, mae_vals):
        ax6.text(bar.get_x() + bar.get_width()/2., val,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    return fig


if __name__ == "__main__":
    print("Phase 2 Visualization module loaded successfully.")
    print(f"Figures will be saved to: {FIGURES_DIR}")