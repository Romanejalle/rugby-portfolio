"""
Data Preparation for Phase 3 - Portfolio Optimization
======================================================

Loads player data, predictions, and calculates:
- Performance score (composite of 3 KPIs)
- Risk score (historical variance)

"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json

# Paths
BASE_DIR = Path(__file__).parent.parent.parent
DATA_PATH = BASE_DIR / 'data' / 'raw' / 'top14_players.csv'
PHASE1_DIR = BASE_DIR / 'phase1_points_prediction'
PHASE2_DIR = BASE_DIR / 'phase2_multi_kpi'


def load_raw_data():
    """Load raw player data."""
    df = pd.read_csv(DATA_PATH, sep=';')
    
    # Fix typo in position
    df['position'] = df['position'].replace('Pillier', 'Pilier')
    
    print(f"✓ Loaded {len(df)} rows, {df['player_name'].nunique()} unique players")
    return df


def calculate_per_80min_stats(df):
    """Calculate per 80 minutes statistics."""
    df = df.copy()
    
    # Avoid division by zero
    df['minutes_played'] = df['minutes_played'].replace(0, np.nan)
    
    # Calculate per 80 min stats
    df['points_per_80min'] = df['points_scored'] / df['minutes_played'] * 80
    df['tackles_per_80min'] = df['tackles_made'] / df['minutes_played'] * 80
    df['meters_per_80min'] = df['meters_carried'] / df['minutes_played'] * 80
    
    return df


def get_position_group(position):
    """Map position to group (forward/back)."""
    forwards = ['Pilier', 'Talonneur', '2ème ligne', '3ème ligne']
    if position in forwards:
        return 'forward'
    else:
        return 'back'


def calculate_historical_risk(df):
    """
    Calculate risk as historical variance (std) over 4 seasons.
    
    Risk = standard deviation of performance across seasons
    """
    df = df.copy()
    
    # Calculate std for each KPI per player
    risk_points = df.groupby('player_name')['points_per_80min'].std().reset_index()
    risk_points.columns = ['player_name', 'risk_points']
    
    risk_tackles = df.groupby('player_name')['tackles_per_80min'].std().reset_index()
    risk_tackles.columns = ['player_name', 'risk_tackles']
    
    risk_meters = df.groupby('player_name')['meters_per_80min'].std().reset_index()
    risk_meters.columns = ['player_name', 'risk_meters']
    
    # Merge
    risk_df = risk_points.merge(risk_tackles, on='player_name')
    risk_df = risk_df.merge(risk_meters, on='player_name')
    
    # Fill NaN with median (for players with only 1 season)
    for col in ['risk_points', 'risk_tackles', 'risk_meters']:
        risk_df[col] = risk_df[col].fillna(risk_df[col].median())
    
    return risk_df


def normalize_values(series):
    """Normalize values to 0-1 range (Z-score like but bounded)."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


def calculate_performance_score(df, use_predictions=True):
    """
    Calculate composite performance score.
    
    Forwards: 0.45 × tackles + 0.40 × meters + 0.15 × points
    Backs: 0.45 × meters + 0.35 × points + 0.20 × tackles
    
    Parameters:
    -----------
    df : DataFrame with player stats
    use_predictions : bool, if True use ML predictions, else use actual 2024-25 values
    """
    df = df.copy()
    
    # Get position group
    df['group'] = df['position'].apply(get_position_group)
    
    # Normalize each KPI (within each group for fairness)
    for group in ['forward', 'back']:
        mask = df['group'] == group
        df.loc[mask, 'points_norm'] = normalize_values(df.loc[mask, 'points_per_80min'])
        df.loc[mask, 'tackles_norm'] = normalize_values(df.loc[mask, 'tackles_per_80min'])
        df.loc[mask, 'meters_norm'] = normalize_values(df.loc[mask, 'meters_per_80min'])
    
    # Calculate composite score based on position
    # Forwards: 0.45 × tackles + 0.40 × meters + 0.15 × points
    # Backs: 0.45 × meters + 0.35 × points + 0.20 × tackles
    
    forward_mask = df['group'] == 'forward'
    back_mask = df['group'] == 'back'
    
    df.loc[forward_mask, 'performance_score'] = (
        0.45 * df.loc[forward_mask, 'tackles_norm'] +
        0.40 * df.loc[forward_mask, 'meters_norm'] +
        0.15 * df.loc[forward_mask, 'points_norm']
    )
    
    df.loc[back_mask, 'performance_score'] = (
        0.45 * df.loc[back_mask, 'meters_norm'] +
        0.35 * df.loc[back_mask, 'points_norm'] +
        0.20 * df.loc[back_mask, 'tackles_norm']
    )
    
    return df


def load_predictions():
    """
    Load ML predictions from Phase 1 and Phase 2.
    Returns DataFrame with predicted values for 2024-25.
    """
    predictions = {}
    
    # Phase 1 - Points predictions
    for group in ['forwards', 'backs']:
        pred_path = PHASE1_DIR / 'results' / 'metrics' / f'predictions_{group}_fold2.csv'
        if pred_path.exists():
            pred_df = pd.read_csv(pred_path)
            for _, row in pred_df.iterrows():
                player = row['player_name']
                if player not in predictions:
                    predictions[player] = {}
                predictions[player]['points_pred'] = row['y_pred']
                predictions[player]['points_true'] = row['y_true']
    
    # Phase 2 - Tackles and Meters predictions
    for kpi in ['tackles', 'meters']:
        for group in ['forwards', 'backs']:
            pred_path = PHASE2_DIR / 'results' / 'metrics' / f'predictions_{kpi}_{group}_fold2.csv'
            if pred_path.exists():
                pred_df = pd.read_csv(pred_path)
                for _, row in pred_df.iterrows():
                    player = row['player_name']
                    if player not in predictions:
                        predictions[player] = {}
                    predictions[player][f'{kpi}_pred'] = row['y_pred']
                    predictions[player][f'{kpi}_true'] = row['y_true']
    
    # Convert to DataFrame
    pred_list = []
    for player, values in predictions.items():
        row = {'player_name': player}
        row.update(values)
        pred_list.append(row)
    
    pred_df = pd.DataFrame(pred_list)
    print(f"✓ Loaded predictions for {len(pred_df)} players")
    
    return pred_df


def prepare_portfolio_data():
    """
    Main function to prepare all data for portfolio optimization.
    
    Returns:
    --------
    DataFrame with columns:
    - player_name, position, group
    - points_per_80min, tackles_per_80min, meters_per_80min (actual 2024-25)
    - points_pred, tackles_pred, meters_pred (ML predictions)
    - performance_score_pred, performance_score_true
    - risk_points, risk_tackles, risk_meters, risk_total
    """
    print("="*70)
    print("PREPARING PORTFOLIO DATA")
    print("="*70)
    
    # 1. Load raw data
    print("\n[1/5] Loading raw data...")
    df = load_raw_data()
    df = calculate_per_80min_stats(df)
    
    # 2. Calculate historical risk (variance over 4 seasons)
    print("\n[2/5] Calculating historical risk...")
    risk_df = calculate_historical_risk(df)
    
    # 3. Get 2024-25 season data (actual values)
    print("\n[3/5] Extracting 2024-25 actual values...")
    df_2024 = df[df['season'] == '2024-2025'].copy()
    df_2024 = df_2024[['player_name', 'position', 'points_per_80min', 
                        'tackles_per_80min', 'meters_per_80min']].copy()
    df_2024['group'] = df_2024['position'].apply(get_position_group)
    print(f"  Found {len(df_2024)} players with 2024-25 data")
    
    # 4. Load ML predictions
    print("\n[4/5] Loading ML predictions...")
    pred_df = load_predictions()
    
    # 5. Merge everything
    print("\n[5/5] Merging data...")
    
    # Merge actual 2024-25 with predictions
    portfolio_df = df_2024.merge(pred_df, on='player_name', how='inner')
    
    # Merge with risk
    portfolio_df = portfolio_df.merge(risk_df, on='player_name', how='left')
    
    # Fill missing risk values with median
    for col in ['risk_points', 'risk_tackles', 'risk_meters']:
        portfolio_df[col] = portfolio_df[col].fillna(portfolio_df[col].median())
    
    # Calculate total risk (normalized and weighted)
    # Normalize risks
    portfolio_df['risk_points_norm'] = normalize_values(portfolio_df['risk_points'])
    portfolio_df['risk_tackles_norm'] = normalize_values(portfolio_df['risk_tackles'])
    portfolio_df['risk_meters_norm'] = normalize_values(portfolio_df['risk_meters'])
    
    # Total risk (weighted by position)
    forward_mask = portfolio_df['group'] == 'forward'
    back_mask = portfolio_df['group'] == 'back'
    
    # Forwards: risk weighted same as performance
    portfolio_df.loc[forward_mask, 'risk_total'] = (
        0.45 * portfolio_df.loc[forward_mask, 'risk_tackles_norm'] +
        0.40 * portfolio_df.loc[forward_mask, 'risk_meters_norm'] +
        0.15 * portfolio_df.loc[forward_mask, 'risk_points_norm']
    )
    
    # Backs: risk weighted same as performance
    portfolio_df.loc[back_mask, 'risk_total'] = (
        0.45 * portfolio_df.loc[back_mask, 'risk_meters_norm'] +
        0.35 * portfolio_df.loc[back_mask, 'risk_points_norm'] +
        0.20 * portfolio_df.loc[back_mask, 'risk_tackles_norm']
    )
    
    # Calculate performance scores
    # Based on PREDICTIONS
    portfolio_df['points_per_80min_pred'] = portfolio_df['points_pred']
    portfolio_df['tackles_per_80min_pred'] = portfolio_df['tackles_pred']
    portfolio_df['meters_per_80min_pred'] = portfolio_df['meters_pred']
    
    # Normalize predicted values (within group)
    for group in ['forward', 'back']:
        mask = portfolio_df['group'] == group
        portfolio_df.loc[mask, 'points_pred_norm'] = normalize_values(portfolio_df.loc[mask, 'points_pred'])
        portfolio_df.loc[mask, 'tackles_pred_norm'] = normalize_values(portfolio_df.loc[mask, 'tackles_pred'])
        portfolio_df.loc[mask, 'meters_pred_norm'] = normalize_values(portfolio_df.loc[mask, 'meters_pred'])
        
        # Also normalize true values
        portfolio_df.loc[mask, 'points_true_norm'] = normalize_values(portfolio_df.loc[mask, 'points_true'])
        portfolio_df.loc[mask, 'tackles_true_norm'] = normalize_values(portfolio_df.loc[mask, 'tackles_true'])
        portfolio_df.loc[mask, 'meters_true_norm'] = normalize_values(portfolio_df.loc[mask, 'meters_true'])
    
    # Performance score from PREDICTIONS
    portfolio_df.loc[forward_mask, 'performance_pred'] = (
        0.45 * portfolio_df.loc[forward_mask, 'tackles_pred_norm'] +
        0.40 * portfolio_df.loc[forward_mask, 'meters_pred_norm'] +
        0.15 * portfolio_df.loc[forward_mask, 'points_pred_norm']
    )
    
    portfolio_df.loc[back_mask, 'performance_pred'] = (
        0.45 * portfolio_df.loc[back_mask, 'meters_pred_norm'] +
        0.35 * portfolio_df.loc[back_mask, 'points_pred_norm'] +
        0.20 * portfolio_df.loc[back_mask, 'tackles_pred_norm']
    )
    
    # Performance score from TRUE values
    portfolio_df.loc[forward_mask, 'performance_true'] = (
        0.45 * portfolio_df.loc[forward_mask, 'tackles_true_norm'] +
        0.40 * portfolio_df.loc[forward_mask, 'meters_true_norm'] +
        0.15 * portfolio_df.loc[forward_mask, 'points_true_norm']
    )
    
    portfolio_df.loc[back_mask, 'performance_true'] = (
        0.45 * portfolio_df.loc[back_mask, 'meters_true_norm'] +
        0.35 * portfolio_df.loc[back_mask, 'points_true_norm'] +
        0.20 * portfolio_df.loc[back_mask, 'tackles_true_norm']
    )
    
    # Sharpe ratio (performance / risk)
    portfolio_df['sharpe_pred'] = portfolio_df['performance_pred'] / (portfolio_df['risk_total'] + 0.01)
    portfolio_df['sharpe_true'] = portfolio_df['performance_true'] / (portfolio_df['risk_total'] + 0.01)
    
    print(f"\n✓ Portfolio data prepared: {len(portfolio_df)} players")
    print(f"  Forwards: {len(portfolio_df[portfolio_df['group'] == 'forward'])}")
    print(f"  Backs: {len(portfolio_df[portfolio_df['group'] == 'back'])}")
    
    return portfolio_df


def get_position_constraints():
    """
    Return position constraints for team selection.
    
    Returns dict: {position: (min, max)}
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


if __name__ == "__main__":
    # Test the data preparation
    portfolio_df = prepare_portfolio_data()
    
    print("\n" + "="*70)
    print("SAMPLE DATA")
    print("="*70)
    
    cols_to_show = ['player_name', 'position', 'group', 
                    'performance_pred', 'performance_true', 
                    'risk_total', 'sharpe_pred']
    
    print("\nTop 10 by predicted performance:")
    print(portfolio_df.nlargest(10, 'performance_pred')[cols_to_show].to_string(index=False))
    
    print("\nTop 10 by Sharpe ratio (predicted):")
    print(portfolio_df.nlargest(10, 'sharpe_pred')[cols_to_show].to_string(index=False))
    
    print("\nTop 10 lowest risk:")
    print(portfolio_df.nsmallest(10, 'risk_total')[cols_to_show].to_string(index=False))