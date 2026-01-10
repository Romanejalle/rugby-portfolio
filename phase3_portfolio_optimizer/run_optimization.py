"""
Run Portfolio Optimization - Phase 3
=====================================

Main script to run all optimizations and generate results.

"""

import sys
from pathlib import Path

sys.path.insert(0, 'src')

from src.data_loader import prepare_portfolio_data
from src.optimizer import run_all_optimizations, compare_strategies, get_team_composition
from src.visualization import (
    plot_strategy_comparison,
    plot_overlap_analysis,
    plot_efficient_frontier,
    plot_team_composition,
    plot_summary_dashboard
)

import pandas as pd
import json

# Output directories
RESULTS_DIR = Path('results')
PORTFOLIOS_DIR = RESULTS_DIR / 'portfolios'
METRICS_DIR = RESULTS_DIR / 'metrics'
FIGURES_DIR = RESULTS_DIR / 'figures'

for dir_path in [PORTFOLIOS_DIR, METRICS_DIR, FIGURES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


def main():
    print("="*70)
    print("PHASE 3 - PORTFOLIO OPTIMIZATION")
    print("="*70)
    print("\nApplying Modern Portfolio Theory to Rugby Team Selection")
    print("Strategies: SAFE | BALANCED | AGGRESSIVE")
    print("="*70)
    
    # 1. Load and prepare data
    print("\n[STEP 1] Preparing data...")
    df = prepare_portfolio_data()
    
    # 2. Run optimizations with ML predictions
    print("\n[STEP 2] Running optimizations with ML predictions...")
    results_pred = run_all_optimizations(df, use_predictions=True)
    
    # 3. Run optimizations with true values (for comparison)
    print("\n[STEP 3] Running optimizations with true 2024-25 values...")
    results_true = run_all_optimizations(df, use_predictions=False)
    
    # 4. Compare strategies
    print("\n[STEP 4] Comparing ML vs True portfolios...")
    comparison_df = compare_strategies(results_pred, results_true, df)
    
    # 5. Save portfolios
    print("\n[STEP 5] Saving portfolios...")
    for strategy in ['SAFE', 'BALANCED', 'AGGRESSIVE']:
        # ML-based portfolio
        players_pred = results_pred[strategy]['players']
        team_pred = get_team_composition(players_pred, df)
        team_pred.to_csv(PORTFOLIOS_DIR / f'team_{strategy.lower()}_ml.csv', index=False)
        print(f"  ✓ Saved: team_{strategy.lower()}_ml.csv")
        
        # True-based portfolio
        players_true = results_true[strategy]['players']
        team_true = get_team_composition(players_true, df)
        team_true.to_csv(PORTFOLIOS_DIR / f'team_{strategy.lower()}_true.csv', index=False)
        print(f"  ✓ Saved: team_{strategy.lower()}_true.csv")
    
    # 6. Save metrics
    print("\n[STEP 6] Saving metrics...")
    comparison_df.to_csv(METRICS_DIR / 'strategy_comparison.csv', index=False)
    print(f"  ✓ Saved: strategy_comparison.csv")
    
    # Save detailed metrics as JSON
    metrics_report = {
        'ml_predictions': {
            strategy: results_pred[strategy]['metrics'] 
            for strategy in ['SAFE', 'BALANCED', 'AGGRESSIVE']
        },
        'true_values': {
            strategy: results_true[strategy]['metrics']
            for strategy in ['SAFE', 'BALANCED', 'AGGRESSIVE']
        },
        'overlap_analysis': comparison_df.to_dict(orient='records')
    }
    
    with open(METRICS_DIR / 'phase3_report.json', 'w') as f:
        json.dump(metrics_report, f, indent=2)
    print(f"  ✓ Saved: phase3_report.json")
    
    # 7. Generate visualizations
    print("\n[STEP 7] Generating visualizations...")
    plot_strategy_comparison(results_pred, results_true)
    plot_overlap_analysis(comparison_df)
    plot_efficient_frontier(df)
    
    for strategy in ['SAFE', 'BALANCED', 'AGGRESSIVE']:
        plot_team_composition(results_pred[strategy]['players'], df, strategy)
    
    plot_summary_dashboard(results_pred, results_true, comparison_df, df)
    
    # 8. Print final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print("\n STRATEGY METRICS (ML Predictions):")
    print("-"*50)
    for strategy in ['SAFE', 'BALANCED', 'AGGRESSIVE']:
        m = results_pred[strategy]['metrics']
        print(f"\n{strategy}:")
        print(f"  Performance: {m['total_performance']:.3f}")
        print(f"  Risk: {m['total_risk']:.3f}")
        print(f"  Sharpe Ratio: {m['sharpe_ratio']:.3f}")
    
    print("\n\n OVERLAP ANALYSIS (ML vs True):")
    print("-"*50)
    for _, row in comparison_df.iterrows():
        emoji = "ok" if row['overlap_pct'] >= 70 else "not ok"
        print(f"{emoji} {row['strategy']}: {row['overlap_pct']:.1f}% overlap ({row['overlap']}/23 players)")
    
    print("\n\n FILES GENERATED:")
    print("-"*50)
    print(f"\nPortfolios ({PORTFOLIOS_DIR}):")
    for f in sorted(PORTFOLIOS_DIR.glob('*.csv')):
        print(f"  - {f.name}")
    
    print(f"\nMetrics ({METRICS_DIR}):")
    for f in sorted(METRICS_DIR.glob('*')):
        print(f"  - {f.name}")
    
    print(f"\nFigures ({FIGURES_DIR}):")
    for f in sorted(FIGURES_DIR.glob('*.png')):
        print(f"  - {f.name}")
    
    print("\n" + "="*70)
    print(" PHASE 3 COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()