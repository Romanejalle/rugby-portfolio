"""
Portfolio Optimizer for Phase 3
================================

Implements 3 optimization strategies:
1. SAFE - Minimize total risk
2. BALANCED - Maximize Sharpe ratio (performance/risk)
3. AGGRESSIVE - Maximize total performance

"""

import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path


def get_position_constraints():
    """
    Return position constraints for team selection (23 players).
    """
    return {
        'Pilier': (4, 4),
        'Talonneur': (2, 2),
        '2ème ligne': (2, 3),
        '3ème ligne': (3, 4),
        'Demi de mêlée': (2, 2),
        'Ouvreur': (1, 2),
        'Centre': (2, 3),
        'Ailier': (2, 3),
        'Arrière': (1, 2)
    }


def check_constraints(selected_players, df, constraints):
    """
    Check if selected players satisfy position constraints.
    """
    selected_df = df[df['player_name'].isin(selected_players)]
    position_counts = selected_df['position'].value_counts().to_dict()
    
    for position, (min_count, max_count) in constraints.items():
        count = position_counts.get(position, 0)
        if count < min_count or count > max_count:
            return False
    return True


def greedy_selection(df, score_column, constraints, total_players=23, maximize=True):
    """
    Greedy algorithm to select players while respecting constraints.
    
    Parameters:
    -----------
    df : DataFrame with player data
    score_column : column to optimize (e.g., 'performance_pred', 'risk_total')
    constraints : dict of position constraints
    total_players : number of players to select
    maximize : if True, select highest scores; if False, select lowest
    
    Returns:
    --------
    list of selected player names
    """
    df = df.copy()
    
    # Sort by score
    df_sorted = df.sort_values(score_column, ascending=not maximize)
    
    selected = []
    position_counts = {pos: 0 for pos in constraints.keys()}
    
    for _, row in df_sorted.iterrows():
        position = row['position']
        min_count, max_count = constraints.get(position, (0, 99))
        
        # Check if we can add this player
        if position_counts[position] < max_count:
            # Check if we still need more of this position
            # (we might need to reserve spots for minimum requirements)
            
            # Calculate remaining spots
            remaining_spots = total_players - len(selected)
            
            # Calculate minimum players still needed for other positions
            min_still_needed = sum(
                max(0, min_c - position_counts[pos]) 
                for pos, (min_c, _) in constraints.items()
                if pos != position
            )
            
            # Can we afford to take this player?
            if remaining_spots > min_still_needed or position_counts[position] < min_count:
                selected.append(row['player_name'])
                position_counts[position] += 1
        
        if len(selected) >= total_players:
            break
    
    # Verify we have enough players
    if len(selected) < total_players:
        print(f"  ⚠ Warning: Only selected {len(selected)} players")
        # Fill remaining spots with available players
        remaining = df[~df['player_name'].isin(selected)]
        for _, row in remaining.iterrows():
            position = row['position']
            min_count, max_count = constraints.get(position, (0, 99))
            if position_counts[position] < max_count:
                selected.append(row['player_name'])
                position_counts[position] += 1
            if len(selected) >= total_players:
                break
    
    return selected


def optimize_safe(df, constraints, use_predictions=True):
    """
    SAFE Strategy: Minimize total team risk.
    
    Select players with lowest historical variance.
    """
    print("\n" + "="*50)
    print("STRATEGY: SAFE (Minimize Risk)")
    print("="*50)
    
    selected = greedy_selection(
        df=df,
        score_column='risk_total',
        constraints=constraints,
        total_players=23,
        maximize=False  # We want LOWEST risk
    )
    
    selected_df = df[df['player_name'].isin(selected)].copy()
    
    # Calculate team metrics
    perf_col = 'performance_pred' if use_predictions else 'performance_true'
    total_perf = selected_df[perf_col].sum()
    total_risk = selected_df['risk_total'].sum()
    sharpe = total_perf / (total_risk + 0.01)
    
    print(f"\n  Total Performance: {total_perf:.3f}")
    print(f"  Total Risk: {total_risk:.3f}")
    print(f"  Team Sharpe Ratio: {sharpe:.3f}")
    print(f"  Players selected: {len(selected)}")
    
    return selected, {
        'strategy': 'SAFE',
        'total_performance': total_perf,
        'total_risk': total_risk,
        'sharpe_ratio': sharpe,
        'n_players': len(selected)
    }


def optimize_aggressive(df, constraints, use_predictions=True):
    """
    AGGRESSIVE Strategy: Maximize total team performance.
    
    Select players with highest predicted performance.
    """
    print("\n" + "="*50)
    print("STRATEGY: AGGRESSIVE (Maximize Performance)")
    print("="*50)
    
    perf_col = 'performance_pred' if use_predictions else 'performance_true'
    
    selected = greedy_selection(
        df=df,
        score_column=perf_col,
        constraints=constraints,
        total_players=23,
        maximize=True  # We want HIGHEST performance
    )
    
    selected_df = df[df['player_name'].isin(selected)].copy()
    
    # Calculate team metrics
    total_perf = selected_df[perf_col].sum()
    total_risk = selected_df['risk_total'].sum()
    sharpe = total_perf / (total_risk + 0.01)
    
    print(f"\n  Total Performance: {total_perf:.3f}")
    print(f"  Total Risk: {total_risk:.3f}")
    print(f"  Team Sharpe Ratio: {sharpe:.3f}")
    print(f"  Players selected: {len(selected)}")
    
    return selected, {
        'strategy': 'AGGRESSIVE',
        'total_performance': total_perf,
        'total_risk': total_risk,
        'sharpe_ratio': sharpe,
        'n_players': len(selected)
    }


def optimize_balanced(df, constraints, use_predictions=True):
    """
    BALANCED Strategy: Maximize Sharpe ratio (performance/risk).
    
    Select players with best risk-adjusted performance.
    """
    print("\n" + "="*50)
    print("STRATEGY: BALANCED (Maximize Sharpe Ratio)")
    print("="*50)
    
    sharpe_col = 'sharpe_pred' if use_predictions else 'sharpe_true'
    
    selected = greedy_selection(
        df=df,
        score_column=sharpe_col,
        constraints=constraints,
        total_players=23,
        maximize=True  # We want HIGHEST Sharpe
    )
    
    selected_df = df[df['player_name'].isin(selected)].copy()
    
    # Calculate team metrics
    perf_col = 'performance_pred' if use_predictions else 'performance_true'
    total_perf = selected_df[perf_col].sum()
    total_risk = selected_df['risk_total'].sum()
    sharpe = total_perf / (total_risk + 0.01)
    
    print(f"\n  Total Performance: {total_perf:.3f}")
    print(f"  Total Risk: {total_risk:.3f}")
    print(f"  Team Sharpe Ratio: {sharpe:.3f}")
    print(f"  Players selected: {len(selected)}")
    
    return selected, {
        'strategy': 'BALANCED',
        'total_performance': total_perf,
        'total_risk': total_risk,
        'sharpe_ratio': sharpe,
        'n_players': len(selected)
    }


def run_all_optimizations(df, use_predictions=True):
    """
    Run all 3 optimization strategies.
    
    Returns:
    --------
    dict with selected players and metrics for each strategy
    """
    constraints = get_position_constraints()
    
    results = {}
    
    # SAFE
    selected_safe, metrics_safe = optimize_safe(df, constraints, use_predictions)
    results['SAFE'] = {
        'players': selected_safe,
        'metrics': metrics_safe
    }
    
    # BALANCED
    selected_balanced, metrics_balanced = optimize_balanced(df, constraints, use_predictions)
    results['BALANCED'] = {
        'players': selected_balanced,
        'metrics': metrics_balanced
    }
    
    # AGGRESSIVE
    selected_aggressive, metrics_aggressive = optimize_aggressive(df, constraints, use_predictions)
    results['AGGRESSIVE'] = {
        'players': selected_aggressive,
        'metrics': metrics_aggressive
    }
    
    return results


def compare_strategies(results_pred, results_true, df):
    """
    Compare ML-based portfolios with true-performance portfolios.
    """
    print("\n" + "="*70)
    print("COMPARISON: ML PREDICTIONS vs ACTUAL PERFORMANCE")
    print("="*70)
    
    comparison = []
    
    for strategy in ['SAFE', 'BALANCED', 'AGGRESSIVE']:
        players_pred = set(results_pred[strategy]['players'])
        players_true = set(results_true[strategy]['players'])
        
        overlap = players_pred & players_true
        only_pred = players_pred - players_true
        only_true = players_true - players_pred
        
        overlap_pct = len(overlap) / 23 * 100
        
        print(f"\n{strategy}:")
        print(f"  Overlap: {len(overlap)}/23 ({overlap_pct:.1f}%)")
        print(f"  Only in ML portfolio: {len(only_pred)}")
        print(f"  Only in True portfolio: {len(only_true)}")
        
        comparison.append({
            'strategy': strategy,
            'overlap': len(overlap),
            'overlap_pct': overlap_pct,
            'only_ml': len(only_pred),
            'only_true': len(only_true),
            'perf_ml': results_pred[strategy]['metrics']['total_performance'],
            'perf_true': results_true[strategy]['metrics']['total_performance'],
            'risk_ml': results_pred[strategy]['metrics']['total_risk'],
            'risk_true': results_true[strategy]['metrics']['total_risk']
        })
    
    return pd.DataFrame(comparison)


def get_team_composition(selected_players, df):
    """
    Get detailed team composition for selected players.
    """
    selected_df = df[df['player_name'].isin(selected_players)].copy()
    
    # Sort by position for display
    position_order = ['Pilier', 'Talonneur', '2ème ligne', '3ème ligne',
                      'Demi de mêlée', 'Ouvreur', 'Centre', 'Ailier', 'Arrière']
    selected_df['position_order'] = selected_df['position'].apply(
        lambda x: position_order.index(x) if x in position_order else 99
    )
    selected_df = selected_df.sort_values('position_order')
    
    return selected_df


if __name__ == "__main__":
    # Test the optimizer
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import prepare_portfolio_data
    
    # Load data
    df = prepare_portfolio_data()
    
    # Run optimizations with ML predictions
    print("\n" + "="*70)
    print("OPTIMIZATION USING ML PREDICTIONS")
    print("="*70)
    results_pred = run_all_optimizations(df, use_predictions=True)
    
    # Run optimizations with true values
    print("\n" + "="*70)
    print("OPTIMIZATION USING TRUE 2024-25 VALUES")
    print("="*70)
    results_true = run_all_optimizations(df, use_predictions=False)
    
    # Compare
    comparison_df = compare_strategies(results_pred, results_true, df)
    
    print("\n" + "="*70)
    print("SUMMARY COMPARISON")
    print("="*70)
    print(comparison_df.to_string(index=False))