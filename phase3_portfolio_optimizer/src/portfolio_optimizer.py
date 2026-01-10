"""
Portflio Optimizer for Phase 3 - Rugby Team Selection

Uses Markowitz-inspired approach to select optimal 23-player squad:
- 15 starters (with position constraints)
- 8 substitutes (6 forwards, 2 backs)

Three strategies:
1. Offensive: Maximize expected return (λ=0)
2. Defensive: Minimize risk while maintaining performance (λ=5)
3. Balanced: Optimal risk-return tradeoff (λ=1)

Author: Romane Jalle
Date: January 2026
"""

import pandas as pd
import numpy as np
from pulp import *


# Position requirements for starting XV
STARTING_XV = {
    'Pilier': 2,
    'Talonneur': 1,
    '2ème ligne': 2,
    '3ème ligne': 3,
    'Demi de mêlée': 1,
    'Ouvreur': 1,
    'Centre': 2,
    'Ailier': 2,
    'Arrière': 1
}

# Bench requirements (substitutes)
BENCH_FORWARDS = {
    'Pilier': 2,
    '2ème ligne': 2,
    '3ème ligne': 2
}

BENCH_BACKS = 2  # Any back positions

TOTAL_SQUAD = 23


def optimize_squad(df, strategy='balanced', lambda_risk=1.0, verbose=True):
    """
    Optimize 23-player squad selection using linear programming.
    
    Args:
        df: DataFrame with player_name, position, expected_return, risk_score
        strategy: 'offensive', 'defensive', or 'balanced'
        lambda_risk: Risk penalty weight (higher = more conservative)
        verbose: Print optimization details
    
    Returns:
        DataFrame with selected 23 players
    """
    if verbose:
        print("="*80)
        print(f"OPTIMIZING SQUAD - STRATEGY: {strategy.upper()}")
        print("="*80)
    
    # Set lambda based on strategy
    if strategy == 'offensive':
        lambda_risk = 0.0  # No risk penalty
    elif strategy == 'defensive':
        lambda_risk = 5.0  # High risk penalty
    elif strategy == 'balanced':
        lambda_risk = 1.0  # Moderate risk penalty
    
    # Create optimization problem
    prob = LpProblem(f"Rugby_Squad_Selection_{strategy}", LpMaximize)
    
    # Decision variables: x[i] = 1 if player i is selected, 0 otherwise
    n_players = len(df)
    x = [LpVariable(f"x_{i}", cat='Binary') for i in range(n_players)]
    
    # Objective function: Maximize (Expected Return - λ * Risk)
    expected_returns = df['expected_return'].values
    risk_scores = df['risk_score'].values
    
    prob += lpSum([
        x[i] * (expected_returns[i] - lambda_risk * risk_scores[i])
        for i in range(n_players)
    ]), "Total_Score"
    
    # Constraint 1: Total squad size = 23
    prob += lpSum(x) == TOTAL_SQUAD, "Total_Squad_Size"
    
    # Constraint 2: Starting XV position requirements (minimum)
    positions = df['position'].values
    for pos, count in STARTING_XV.items():
        player_indices = [i for i in range(n_players) if positions[i] == pos]
        prob += lpSum([x[i] for i in player_indices]) >= count, f"Min_Starters_{pos.replace(' ', '_')}"
    
    # Constraint 3: Bench forwards - specific positions
    # Total per position = starters + bench
    for pos, bench_count in BENCH_FORWARDS.items():
        player_indices = [i for i in range(n_players) if positions[i] == pos]
        total_required = STARTING_XV[pos] + bench_count
        prob += lpSum([x[i] for i in player_indices]) >= total_required, f"Total_{pos.replace(' ', '_')}"
    
    # Constraint 4: Talonneur (no bench requirement, just starters)
    talonneur_indices = [i for i in range(n_players) if positions[i] == 'Talonneur']
    prob += lpSum([x[i] for i in talonneur_indices]) >= 1, "Min_Talonneur"
    
    # Constraint 5: Total backs (starters + bench)
    position_groups = df['position_group'].values
    n_backs = lpSum([x[i] for i in range(n_players) if position_groups[i] == 'backs'])
    
    # Starting backs = 1+1+2+2+1 = 7
    # Bench backs = 2
    # Total = 9
    prob += n_backs >= 9, "Min_Backs_Total"
    
    # Solve
    if verbose:
        print(f"\nSolving optimization problem...")
        print(f"  Players available: {n_players}")
        print(f"  Risk penalty (λ): {lambda_risk}")
    
    prob.solve(PULP_CBC_CMD(msg=0))
    
    # Check solution status
    status = LpStatus[prob.status]
    if verbose:
        print(f"  Status: {status}")
    
    if status != 'Optimal':
        print(f"⚠️  Warning: Optimization status is {status}")
        return None
    
    # Extract selected players
    selected_indices = [i for i in range(n_players) if x[i].varValue == 1]
    selected_df = df.iloc[selected_indices].copy()
    
    # Calculate statistics
    total_return = selected_df['expected_return'].sum()
    total_risk = selected_df['risk_score'].sum()
    avg_return = selected_df['expected_return'].mean()
    avg_risk = selected_df['risk_score'].mean()
    
    if verbose:
        print(f"\n✓ Squad selected: {len(selected_df)} players")
        print(f"  Total Expected Return: {total_return:.2f}")
        print(f"  Total Risk: {total_risk:.2f}")
        print(f"  Avg Return per player: {avg_return:.2f}")
        print(f"  Avg Risk per player: {avg_risk:.2f}")
        
        # Position breakdown
        print(f"\n  Position breakdown (Starters + Bench):")
        for pos in ['Pilier', 'Talonneur', '2ème ligne', '3ème ligne']:
            count = len(selected_df[selected_df['position'] == pos])
            starter_req = STARTING_XV.get(pos, 0)
            bench_req = BENCH_FORWARDS.get(pos, 0)
            if pos == 'Talonneur':
                print(f"    {pos}: {count} ({starter_req} starters)")
            else:
                print(f"    {pos}: {count} ({starter_req} starters + {bench_req} bench)")
        
        for pos in ['Demi de mêlée', 'Ouvreur', 'Centre', 'Ailier', 'Arrière']:
            count = len(selected_df[selected_df['position'] == pos])
            starter_req = STARTING_XV[pos]
            print(f"    {pos}: {count} (≥{starter_req} starters)")
        
        print(f"\n  Total Forwards: {len(selected_df[selected_df['position_group']=='forwards'])}")
        print(f"  Total Backs: {len(selected_df[selected_df['position_group']=='backs'])}")
    
    return selected_df.sort_values('expected_return', ascending=False)


def compare_strategies(df):
    """
    Run all three optimization strategies and compare results.
    
    Args:
        df: DataFrame with player data
    
    Returns:
        Dict with results for each strategy
    """
    print("="*80)
    print("COMPARING ALL STRATEGIES")
    print("="*80)
    
    strategies = ['offensive', 'defensive', 'balanced']
    results = {}
    
    for strategy in strategies:
        squad = optimize_squad(df, strategy=strategy, verbose=True)
        results[strategy] = squad
        print()
    
    # Summary comparison
    print("="*80)
    print("STRATEGY COMPARISON")
    print("="*80)
    
    summary = []
    for strategy in strategies:
        squad = results[strategy]
        summary.append({
            'Strategy': strategy.upper(),
            'Total_Return': squad['expected_return'].sum(),
            'Total_Risk': squad['risk_score'].sum(),
            'Avg_Return': squad['expected_return'].mean(),
            'Avg_Risk': squad['risk_score'].mean(),
            'Top_Player': squad.iloc[0]['player_name'],
            'Top_Return': squad.iloc[0]['expected_return']
        })
    
    summary_df = pd.DataFrame(summary)
    print("\n" + summary_df.to_string(index=False))
    
    return results


def save_squads(results, output_dir='results'):
    """
    Save optimized squads to CSV files.
    
    Args:
        results: Dict with strategy -> DataFrame
        output_dir: Directory to save results
    """
    from pathlib import Path
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for strategy, squad_df in results.items():
        filename = output_path / f'squad_{strategy}.csv'
        squad_df.to_csv(filename, index=False)
        print(f"✓ Saved: {filename}")


if __name__ == "__main__":
    # Test optimization
    from data_loader import load_portfolio_data
    
    print("Loading data...")
    df = load_portfolio_data()
    
    if df is not None:
        # Run all strategies
        results = compare_strategies(df)
        
        # Save results
        save_squads(results)
        
        print("\n" + "="*80)
        print("OPTIMIZATION COMPLETE")
        print("="*80)