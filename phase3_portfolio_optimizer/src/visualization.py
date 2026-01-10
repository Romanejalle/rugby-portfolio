"""
Visualization for Phase 3 - Portfolio Optimization
===================================================

Creates visualizations for portfolio analysis.

"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

FIGURES_DIR = Path(__file__).parent.parent / 'results' / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_strategy_comparison(results_pred, results_true):
    """
    Compare the 3 strategies: Performance vs Risk.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    strategies = ['SAFE', 'BALANCED', 'AGGRESSIVE']
    colors = {'SAFE': '#2ecc71', 'BALANCED': '#f39c12', 'AGGRESSIVE': '#e74c3c'}
    markers = {'pred': 'o', 'true': 's'}
    
    for strategy in strategies:
        # ML Predictions
        perf_pred = results_pred[strategy]['metrics']['total_performance']
        risk_pred = results_pred[strategy]['metrics']['total_risk']
        ax.scatter(risk_pred, perf_pred, c=colors[strategy], marker='o', s=200, 
                   label=f'{strategy} (ML)', edgecolors='black', linewidth=2)
        
        # True values
        perf_true = results_true[strategy]['metrics']['total_performance']
        risk_true = results_true[strategy]['metrics']['total_risk']
        ax.scatter(risk_true, perf_true, c=colors[strategy], marker='s', s=200,
                   label=f'{strategy} (True)', edgecolors='black', linewidth=2, alpha=0.6)
        
        # Connect with arrow
        ax.annotate('', xy=(risk_true, perf_true), xytext=(risk_pred, perf_pred),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
    
    ax.set_xlabel('Total Risk (lower = safer)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Performance (higher = better)', fontsize=12, fontweight='bold')
    ax.set_title('Portfolio Strategies: Performance vs Risk\n(Circles=ML, Squares=True)', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = FIGURES_DIR / 'strategy_comparison.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_overlap_analysis(comparison_df):
    """
    Bar chart showing overlap percentages.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    strategies = comparison_df['strategy'].tolist()
    overlaps = comparison_df['overlap_pct'].tolist()
    
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    bars = ax.bar(strategies, overlaps, color=colors, edgecolor='black', linewidth=2, alpha=0.85)
    
    ax.set_ylabel('Overlap (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Strategy', fontsize=12, fontweight='bold')
    ax.set_title('Portfolio Overlap: ML Predictions vs True Performance', 
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.axhline(y=100, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Perfect overlap')
    ax.axhline(y=70, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='Good overlap threshold')
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, overlaps):
        ax.text(bar.get_x() + bar.get_width()/2., val + 2,
               f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    filepath = FIGURES_DIR / 'overlap_analysis.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_efficient_frontier(df):
    """
    Plot all players on a Risk-Return scatter (efficient frontier style).
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Separate forwards and backs
    forwards = df[df['group'] == 'forward']
    backs = df[df['group'] == 'back']
    
    ax.scatter(forwards['risk_total'], forwards['performance_pred'], 
               c='#3498db', s=80, alpha=0.7, label='Forwards', edgecolors='black', linewidth=0.5)
    ax.scatter(backs['risk_total'], backs['performance_pred'],
               c='#e74c3c', s=80, alpha=0.7, label='Backs', edgecolors='black', linewidth=0.5)
    
    # Add player names for top performers
    top_players = df.nlargest(10, 'performance_pred')
    for _, row in top_players.iterrows():
        ax.annotate(row['player_name'], 
                    xy=(row['risk_total'], row['performance_pred']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax.set_xlabel('Risk (Historical Variance)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted Performance', fontsize=12, fontweight='bold')
    ax.set_title('Player Risk-Return Profile (Efficient Frontier Style)', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = FIGURES_DIR / 'efficient_frontier.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_team_composition(selected_players, df, strategy_name):
    """
    Horizontal bar chart showing team composition by position.
    """
    selected_df = df[df['player_name'].isin(selected_players)].copy()
    
    position_order = ['Pilier', 'Talonneur', '2ème ligne', '3ème ligne',
                      'Demi de mêlée', 'Ouvreur', 'Centre', 'Ailier', 'Arrière']
    
    position_counts = selected_df['position'].value_counts()
    position_counts = position_counts.reindex(position_order).fillna(0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#3498db'] * 4 + ['#e74c3c'] * 5  # Blue for forwards, red for backs
    bars = ax.barh(position_counts.index, position_counts.values, color=colors, 
                   edgecolor='black', linewidth=1)
    
    ax.set_xlabel('Number of Players', fontsize=12, fontweight='bold')
    ax.set_ylabel('Position', fontsize=12, fontweight='bold')
    ax.set_title(f'Team Composition - {strategy_name} Strategy', 
                 fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, position_counts.values):
        ax.text(val + 0.1, bar.get_y() + bar.get_height()/2.,
               f'{int(val)}', ha='left', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    filepath = FIGURES_DIR / f'team_composition_{strategy_name.lower()}.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


def plot_summary_dashboard(results_pred, results_true, comparison_df, df):
    """
    Create a summary dashboard with key metrics.
    """
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Strategy comparison (Performance vs Risk)
    ax1 = fig.add_subplot(2, 2, 1)
    strategies = ['SAFE', 'BALANCED', 'AGGRESSIVE']
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    
    for i, strategy in enumerate(strategies):
        perf_pred = results_pred[strategy]['metrics']['total_performance']
        risk_pred = results_pred[strategy]['metrics']['total_risk']
        ax1.scatter(risk_pred, perf_pred, c=colors[i], marker='o', s=200, 
                   label=strategy, edgecolors='black', linewidth=2)
    
    ax1.set_xlabel('Total Risk', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Total Performance', fontsize=11, fontweight='bold')
    ax1.set_title('Strategy Comparison (ML Predictions)', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Overlap analysis
    ax2 = fig.add_subplot(2, 2, 2)
    overlaps = comparison_df['overlap_pct'].tolist()
    bars = ax2.bar(strategies, overlaps, color=colors, edgecolor='black', linewidth=2)
    ax2.set_ylabel('Overlap (%)', fontsize=11, fontweight='bold')
    ax2.set_title('ML vs True Portfolio Overlap', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 110)
    ax2.axhline(y=70, color='gray', linestyle='--', alpha=0.5)
    for bar, val in zip(bars, overlaps):
        ax2.text(bar.get_x() + bar.get_width()/2., val + 2,
               f'{val:.0f}%', ha='center', fontsize=10, fontweight='bold')
    
    # 3. Efficient frontier
    ax3 = fig.add_subplot(2, 2, 3)
    forwards = df[df['group'] == 'forward']
    backs = df[df['group'] == 'back']
    ax3.scatter(forwards['risk_total'], forwards['performance_pred'], 
               c='#3498db', s=50, alpha=0.6, label='Forwards')
    ax3.scatter(backs['risk_total'], backs['performance_pred'],
               c='#e74c3c', s=50, alpha=0.6, label='Backs')
    ax3.set_xlabel('Risk', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Performance', fontsize=11, fontweight='bold')
    ax3.set_title('Player Risk-Return Profile', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Summary table
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    
    table_data = [
        ['Strategy', 'Performance', 'Risk', 'Sharpe', 'Overlap'],
        ['SAFE', f"{results_pred['SAFE']['metrics']['total_performance']:.2f}",
         f"{results_pred['SAFE']['metrics']['total_risk']:.2f}",
         f"{results_pred['SAFE']['metrics']['sharpe_ratio']:.2f}",
         f"{comparison_df[comparison_df['strategy']=='SAFE']['overlap_pct'].values[0]:.0f}%"],
        ['BALANCED', f"{results_pred['BALANCED']['metrics']['total_performance']:.2f}",
         f"{results_pred['BALANCED']['metrics']['total_risk']:.2f}",
         f"{results_pred['BALANCED']['metrics']['sharpe_ratio']:.2f}",
         f"{comparison_df[comparison_df['strategy']=='BALANCED']['overlap_pct'].values[0]:.0f}%"],
        ['AGGRESSIVE', f"{results_pred['AGGRESSIVE']['metrics']['total_performance']:.2f}",
         f"{results_pred['AGGRESSIVE']['metrics']['total_risk']:.2f}",
         f"{results_pred['AGGRESSIVE']['metrics']['sharpe_ratio']:.2f}",
         f"{comparison_df[comparison_df['strategy']=='AGGRESSIVE']['overlap_pct'].values[0]:.0f}%"]
    ]
    
    table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                     bbox=[0.1, 0.3, 0.8, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Color header row
    for i in range(5):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Color strategy rows
    for i, color in enumerate(colors, 1):
        table[(i, 0)].set_facecolor(color)
        table[(i, 0)].set_text_props(fontweight='bold')
    
    ax4.set_title('Portfolio Summary', fontsize=12, fontweight='bold', pad=20)
    
    plt.suptitle('Phase 3 - Portfolio Optimization Dashboard', 
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    filepath = FIGURES_DIR / 'phase3_summary_dashboard.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close()


if __name__ == "__main__":
    print("Visualization module loaded. Use with run_optimization.py")