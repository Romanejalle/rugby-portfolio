"""
Visualization module for Phase 1 - Points Prediction
Creates publication-quality figures for master thesis.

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


def plot_model_comparison(results_df, title="Model Performance Comparison - Fold 2"):
    """
    Create grouped bar chart comparing all models.
    
    Args:
        results_df: DataFrame with columns [Group, Model, CV_R2, Test_R2]
        title: Plot title
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # FORWARDS
    forwards_data = results_df[results_df['Group'] == 'forwards']
    
    x = np.arange(len(forwards_data))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, forwards_data['Test_R2'], width, 
                    label='Test R²', color='#FF6B6B', alpha=0.8)
    bars2 = ax1.bar(x + width/2, forwards_data['CV_R2'], width, 
                    label='CV R²', color='#4ECDC4', alpha=0.8)
    
    ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('FORWARDS', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(forwards_data['Model'], rotation=45, ha='right')
    ax1.legend(loc='upper left', framealpha=0.9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)
    
    # BACKS
    backs_data = results_df[results_df['Group'] == 'backs']
    
    x = np.arange(len(backs_data))
    
    bars3 = ax2.bar(x - width/2, backs_data['Test_R2'], width, 
                    label='Test R²', color='#FF6B6B', alpha=0.8)
    bars4 = ax2.bar(x + width/2, backs_data['CV_R2'], width, 
                    label='CV R²', color='#4ECDC4', alpha=0.8)
    
    ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax2.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax2.set_title('BACKS', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(backs_data['Model'], rotation=45, ha='right')
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels on bars
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)
    for bar in bars4:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / 'model_comparison.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_predictions_vs_actual(y_true, y_pred, group_name, test_r2, test_mae):
    """
    Scatter plot: Predictions vs Actual with perfect prediction line.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        group_name: 'forwards' or 'backs'
        test_r2: Test R² score
        test_mae: Test MAE
    """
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
    
    ax.set_xlabel('Actual (points/80min)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted (points/80min)', fontsize=12, fontweight='bold')
    ax.set_title(f'{group_name.upper()} - Predictions vs Actual\nTest R² = {test_r2:.3f}, MAE = {test_mae:.2f}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9, fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add text box with stats
    textstr = f'Samples: {len(y_true)}\nR²: {test_r2:.3f}\nMAE: {test_mae:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.95, 0.05, textstr, transform=ax.transAxes, fontsize=11,
           verticalalignment='bottom', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'predictions_vs_actual_{group_name}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_residuals_analysis(y_true, y_pred, group_name):
    """
    4-panel residuals diagnostic plot.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        group_name: 'forwards' or 'backs'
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
    
    # 4. Scale-Location Plot (sqrt of standardized residuals vs predicted)
    standardized_residuals = residuals / np.std(residuals)
    axes[1, 1].scatter(y_pred, np.sqrt(np.abs(standardized_residuals)), 
                      alpha=0.6, s=60, color='#95E1D3', 
                      edgecolors='black', linewidth=0.5)
    axes[1, 1].set_xlabel('Predicted Values', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('√|Standardized Residuals|', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Scale-Location Plot', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add lowess smoothing line
    from scipy.signal import savgol_filter
    if len(y_pred) > 10:
        sorted_idx = np.argsort(y_pred)
        try:
            smoothed = savgol_filter(np.sqrt(np.abs(standardized_residuals))[sorted_idx], 
                                    min(11, len(y_pred)//2*2-1), 2)
            axes[1, 1].plot(y_pred[sorted_idx], smoothed, 
                          color='red', linewidth=2, label='Trend')
            axes[1, 1].legend(loc='upper left')
        except:
            pass
    
    plt.suptitle(f'{group_name.upper()} - Residuals Analysis', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'residuals_analysis_{group_name}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_feature_importance(importance_dict, group_name, top_n=12):
    """
    Horizontal bar chart of top N feature importances.
    
    Args:
        importance_dict: Dict with feature names as keys, importance as values
        group_name: 'forwards' or 'backs'
        top_n: Number of top features to show
    """
    # Sort by importance
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, importances = zip(*sorted_features)
    
    # Reverse for bottom-to-top display
    features = features[::-1]
    importances = importances[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
    bars = ax.barh(range(len(features)), importances, color=colors, 
                   edgecolor='black', linewidth=0.8, alpha=0.85)
    
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'{group_name.upper()} - Top {top_n} Feature Importance\n(Random Forest)', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, imp) in enumerate(zip(bars, importances)):
        ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = FIGURES_DIR / f'feature_importance_{group_name}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_fold_comparison(fold_comparison_df):
    """
    Compare Fold 1 vs Fold 2 performance.
    
    Args:
        fold_comparison_df: DataFrame with Fold 1 and Fold 2 results
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # FORWARDS
    forwards = fold_comparison_df[fold_comparison_df['Group'] == 'forwards']
    
    x = np.arange(2)
    width = 0.35
    
    fold1_fwd = forwards[forwards['Fold'] == 'fold1'].iloc[0]
    fold2_fwd = forwards[forwards['Fold'] == 'fold2'].iloc[0]
    
    bars1 = ax1.bar(x - width/2, [fold1_fwd['CV_R2'], fold2_fwd['CV_R2']], 
                    width, label='CV R²', color='#4ECDC4', alpha=0.8)
    bars2 = ax1.bar(x + width/2, [fold1_fwd['Test_R2'], fold2_fwd['Test_R2']], 
                    width, label='Test R²', color='#FF6B6B', alpha=0.8)
    
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('FORWARDS - Fold Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Fold 1\n(32 samples)', 'Fold 2\n(68 samples)'], fontsize=11)
    ax1.legend(loc='upper left', framealpha=0.9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=10, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # BACKS
    backs = fold_comparison_df[fold_comparison_df['Group'] == 'backs']
    
    fold1_bck = backs[backs['Fold'] == 'fold1'].iloc[0]
    fold2_bck = backs[backs['Fold'] == 'fold2'].iloc[0]
    
    bars3 = ax2.bar(x - width/2, [fold1_bck['CV_R2'], fold2_bck['CV_R2']], 
                    width, label='CV R²', color='#4ECDC4', alpha=0.8)
    bars4 = ax2.bar(x + width/2, [fold1_bck['Test_R2'], fold2_bck['Test_R2']], 
                    width, label='Test R²', color='#FF6B6B', alpha=0.8)
    
    ax2.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax2.set_title('BACKS - Fold Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Fold 1\n(32 samples)', 'Fold 2\n(76 samples)'], fontsize=11)
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=10, fontweight='bold')
    for bar in bars4:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('Fold 1 vs Fold 2 Performance Comparison', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / 'fold_comparison.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_error_distribution(forwards_errors, backs_errors):
    """
    Compare error distributions for forwards vs backs.
    
    Args:
        forwards_errors: Array of prediction errors for forwards
        backs_errors: Array of prediction errors for backs
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Violin + Box plot for forwards
    parts1 = ax1.violinplot([forwards_errors], positions=[1], widths=0.7,
                            showmeans=True, showmedians=True)
    for pc in parts1['bodies']:
        pc.set_facecolor('#FF6B6B')
        pc.set_alpha(0.7)
    
    ax1.boxplot([forwards_errors], positions=[1], widths=0.3, 
               patch_artist=True, boxprops=dict(facecolor='#4ECDC4', alpha=0.7))
    
    ax1.set_ylabel('Prediction Error (points/80min)', fontsize=12, fontweight='bold')
    ax1.set_title('FORWARDS - Error Distribution', fontsize=14, fontweight='bold')
    ax1.set_xticks([1])
    ax1.set_xticklabels(['Forwards'])
    ax1.grid(axis='y', alpha=0.3)
    ax1.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    
    # Add stats
    textstr = f'Mean: {np.mean(forwards_errors):.3f}\nMedian: {np.median(forwards_errors):.3f}\nStd: {np.std(forwards_errors):.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax1.text(0.95, 0.95, textstr, transform=ax1.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    # Violin + Box plot for backs
    parts2 = ax2.violinplot([backs_errors], positions=[1], widths=0.7,
                            showmeans=True, showmedians=True)
    for pc in parts2['bodies']:
        pc.set_facecolor('#FF6B6B')
        pc.set_alpha(0.7)
    
    ax2.boxplot([backs_errors], positions=[1], widths=0.3, 
               patch_artist=True, boxprops=dict(facecolor='#4ECDC4', alpha=0.7))
    
    ax2.set_ylabel('Prediction Error (points/80min)', fontsize=12, fontweight='bold')
    ax2.set_title('BACKS - Error Distribution', fontsize=14, fontweight='bold')
    ax2.set_xticks([1])
    ax2.set_xticklabels(['Backs'])
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    
    # Add stats
    textstr = f'Mean: {np.mean(backs_errors):.3f}\nMedian: {np.median(backs_errors):.3f}\nStd: {np.std(backs_errors):.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax2.text(0.95, 0.95, textstr, transform=ax2.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    plt.suptitle('Prediction Error Distribution by Position Group', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / 'error_distribution.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_summary_dashboard(forwards_metrics, backs_metrics):
    """
    Create summary dashboard with key metrics.
    
    Args:
        forwards_metrics: Dict with forwards metrics
        backs_metrics: Dict with backs metrics
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle('Phase 1 Summary Dashboard - Points Prediction', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # 1. R² Comparison (top left, wide)
    ax1 = fig.add_subplot(gs[0, :2])
    groups = ['Forwards', 'Backs']
    test_r2 = [forwards_metrics['test_r2'], backs_metrics['test_r2']]
    cv_r2 = [forwards_metrics['cv_r2'], backs_metrics['cv_r2']]
    
    x = np.arange(len(groups))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, test_r2, width, label='Test R²', 
                   color='#FF6B6B', alpha=0.8)
    bars2 = ax1.bar(x + width/2, cv_r2, width, label='CV R²', 
                   color='#4ECDC4', alpha=0.8)
    
    ax1.set_ylabel('R² Score', fontsize=11, fontweight='bold')
    ax1.set_title('R² Comparison', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.legend(loc='upper right', framealpha=0.9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, max(max(test_r2), max(cv_r2)) * 1.2])
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 2. Metrics table (top right)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    table_data = [
        ['Metric', 'Forwards', 'Backs'],
        ['Test R²', f"{forwards_metrics['test_r2']:.3f}", f"{backs_metrics['test_r2']:.3f}"],
        ['CV R²', f"{forwards_metrics['cv_r2']:.3f}", f"{backs_metrics['cv_r2']:.3f}"],
        ['MAE', f"{forwards_metrics['mae']:.2f}", f"{backs_metrics['mae']:.2f}"],
        ['Samples', str(forwards_metrics['n']), str(backs_metrics['n'])]
    ]
    
    table = ax2.table(cellText=table_data, cellLoc='center', loc='center',
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold')
    
    ax2.set_title('Performance Metrics', fontsize=13, fontweight='bold', pad=20)
    
    # 3. MAE Comparison (middle left)
    ax3 = fig.add_subplot(gs[1, 0])
    mae_values = [forwards_metrics['mae'], backs_metrics['mae']]
    colors = ['#FF6B6B', '#4ECDC4']
    bars = ax3.bar(groups, mae_values, color=colors, alpha=0.8, edgecolor='black')
    ax3.set_ylabel('MAE (points/80min)', fontsize=11, fontweight='bold')
    ax3.set_title('Prediction Error', fontsize=13, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, mae_values):
        ax3.text(bar.get_x() + bar.get_width()/2., val,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Sample sizes (middle center)
    ax4 = fig.add_subplot(gs[1, 1])
    n_values = [forwards_metrics['n'], backs_metrics['n']]
    bars = ax4.bar(groups, n_values, color=['#95E1D3', '#F38181'], alpha=0.8, edgecolor='black')
    ax4.set_ylabel('Number of Samples', fontsize=11, fontweight='bold')
    ax4.set_title('Test Set Size', fontsize=13, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, n_values):
        ax4.text(bar.get_x() + bar.get_width()/2., val,
                str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 5. Text summary (middle right + bottom)
    ax5 = fig.add_subplot(gs[1:, 2])
    ax5.axis('off')
    
    summary_text = f"""
FORWARDS
━━━━━━━━━━━━━━━━
Test R²: {forwards_metrics['test_r2']:.3f}
CV R²: {forwards_metrics['cv_r2']:.3f}
MAE: {forwards_metrics['mae']:.2f} pts
Test samples: {forwards_metrics['n']}

Interpretation:
- R² = {forwards_metrics['test_r2']:.1%} variance explained
- Model acceptable for rare
  events (opportunistic tries)
- CV R² low but positive

BACKS
━━━━━━━━━━━━━━━━
Test R²: {backs_metrics['test_r2']:.3f}
CV R²: {backs_metrics['cv_r2']:.3f}
MAE: {backs_metrics['mae']:.2f} pts
Test samples: {backs_metrics['n']}

Interpretation:
- R² = {backs_metrics['test_r2']:.1%} variance explained
- Excellent performance
- Kicking = predictable skill
- Robust CV validation
    """
    
    ax5.text(0.1, 0.5, summary_text, transform=ax5.transAxes,
            fontsize=10, verticalalignment='center', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 6. Comparison bar (bottom left, wide)
    ax6 = fig.add_subplot(gs[2, :2])
    
    metrics_names = ['Test R²', 'CV R²']
    forwards_vals = [forwards_metrics['test_r2'], forwards_metrics['cv_r2']]
    backs_vals = [backs_metrics['test_r2'], backs_metrics['cv_r2']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    ax6.bar(x - width/2, forwards_vals, width, label='Forwards', 
           color='#FF6B6B', alpha=0.8)
    ax6.bar(x + width/2, backs_vals, width, label='Backs', 
           color='#4ECDC4', alpha=0.8)
    
    ax6.set_ylabel('R² Score', fontsize=11, fontweight='bold')
    ax6.set_title('Forwards vs Backs Performance', fontsize=13, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(metrics_names)
    ax6.legend(loc='upper right', framealpha=0.9)
    ax6.grid(axis='y', alpha=0.3)
    ax6.axhline(y=0.3, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Threshold (0.3)')
    
    filepath = FIGURES_DIR / 'phase1_summary_dashboard.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


if __name__ == "__main__":
    print("Visualization module loaded successfully.")
    print(f"Figures will be saved to: {FIGURES_DIR}")