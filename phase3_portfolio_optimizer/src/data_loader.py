"""
Data Loader for Phase 3 - Portfolio Optimizer

Loads predictions from Phase 1 (points) and Phase 2 (tackles, meters)
Computes expected return and risk for each player.

Author: Romane Jalle
Date: January 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
PHASE1_RESULTS = PROJECT_ROOT / "phase1_points_prediction" / "results" / "metrics"
PHASE2_RESULTS = PROJECT_ROOT / "phase2_multi_kpi" / "results" / "metrics"
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "top14_players.csv"


def load_raw_data():
    """Load raw dataset with player information."""
    df = pd.read_csv(RAW_DATA, sep=';')  # CSV uses semicolon separator
    print(f"✓ Loaded {len(df)} rows from raw data")
    return df


def load_phase1_predictions():
    """Load Phase 1 points predictions (forwards & backs)."""
    pred_fwd = pd.read_csv(PHASE1_RESULTS / 'predictions_forwards_fold2.csv')
    pred_bck = pd.read_csv(PHASE1_RESULTS / 'predictions_backs_fold2.csv')
    
    pred_fwd['position_group'] = 'forwards'
    pred_bck['position_group'] = 'backs'
    
    predictions = pd.concat([pred_fwd, pred_bck], ignore_index=True)
    predictions.rename(columns={'y_true': 'points_true', 'y_pred': 'points_pred'}, inplace=True)
    
    print(f"✓ Loaded Phase 1 predictions: {len(predictions)} players")
    return predictions


def load_phase2_predictions():
    """Load Phase 2 tackles and meters predictions."""
    # Tackles
    tackles_fwd = pd.read_csv(PHASE2_RESULTS / 'predictions_tackles_forwards_fold2.csv')
    tackles_bck = pd.read_csv(PHASE2_RESULTS / 'predictions_tackles_backs_fold2.csv')
    tackles_fwd['position_group'] = 'forwards'
    tackles_bck['position_group'] = 'backs'
    tackles = pd.concat([tackles_fwd, tackles_bck], ignore_index=True)
    tackles.rename(columns={'y_true': 'tackles_true', 'y_pred': 'tackles_pred'}, inplace=True)
    
    # Meters
    meters_fwd = pd.read_csv(PHASE2_RESULTS / 'predictions_meters_forwards_fold2.csv')
    meters_bck = pd.read_csv(PHASE2_RESULTS / 'predictions_meters_backs_fold2.csv')
    meters_fwd['position_group'] = 'forwards'
    meters_bck['position_group'] = 'backs'
    meters = pd.concat([meters_fwd, meters_bck], ignore_index=True)
    meters.rename(columns={'y_true': 'meters_true', 'y_pred': 'meters_pred'}, inplace=True)
    
    print(f"✓ Loaded Phase 2 predictions: Tackles {len(tackles)}, Meters {len(meters)}")
    return tackles, meters


def load_test_features_with_names(phase, kpi='points'):
    """
    Load test features which contain player_name and season.
    This is the ONLY way to match predictions to players.
    """
    if phase == 1:
        # Phase 1 doesn't save test features separately - need to reconstruct
        # Load from data_loader directly
        return None
    elif phase == 2:
        # Phase 2 training scripts should have saved features
        # For now, we'll use raw data approach
        return None


def merge_predictions(points_df, tackles_df, meters_df, raw_df):
    """
    Merge all predictions with player metadata using player_name.
    
    Now that predictions CSVs contain player_name, we can do proper matching!
    """
    # All prediction dataframes should have same players in same order
    assert len(points_df) == len(tackles_df) == len(meters_df), "Prediction lengths must match"
    
    # Check if player_name column exists (should after Phase 1/2 fixes)
    if 'player_name' not in points_df.columns:
        print(" ERROR: player_name not found in predictions CSV")
        print("   Please re-run Phase 1 and Phase 2 training scripts")
        return None
    
    # Merge predictions (already aligned by player_name in each CSV)
    # Note: columns already renamed in load functions (points_pred, tackles_pred, meters_pred)
    merged = pd.DataFrame({
        'player_name': points_df['player_name'],
        'position_group': points_df['position_group'],
        'points_pred': points_df['points_pred'],
        'tackles_pred': tackles_df['tackles_pred'],
        'meters_pred': meters_df['meters_pred']
    })
    
    # Get position details from raw data (match by player_name)
    # Use most recent season data for position
    raw_recent = raw_df.sort_values('matches_played', ascending=False).drop_duplicates('player_name', keep='first')
    player_positions = raw_recent[['player_name', 'position']].copy()
    
    # Merge with position info
    merged = merged.merge(player_positions, on='player_name', how='left')
    
    print(f"✓ Merged predictions with player metadata: {len(merged)} players")
    print(f"   Sample players: {merged['player_name'].head(3).tolist()}")
    print(f"   Sample positions: {merged['position'].head(3).tolist()}")
    
    return merged


def compute_historical_variance(raw_df, player_name):
    """
    Compute historical variance for a player across all available seasons.
    
    Risk metric = standard deviation of past performance.
    """
    player_history = raw_df[
        (raw_df['player_name'] == player_name) &
        (raw_df['matches_played'] >= 5)
    ].copy()
    
    if len(player_history) < 2:
        # Need at least 2 seasons to compute variance
        # Assign median risk
        return {'risk_points': np.nan, 'risk_tackles': np.nan, 'risk_meters': np.nan}
    
    # Compute per-match metrics for history
    player_history['points_per_80min'] = (
        player_history['points_scored'] / player_history['minutes_played'] * 80
    ).fillna(0)
    player_history['tackles_per_match'] = (
        player_history['tackles_made'] / player_history['matches_played']
    ).fillna(0)
    player_history['meters_per_match'] = (
        player_history['meters_carried'] / player_history['matches_played']
    ).fillna(0)
    
    # Standard deviation = risk
    risk = {
        'risk_points': player_history['points_per_80min'].std(),
        'risk_tackles': player_history['tackles_per_match'].std(),
        'risk_meters': player_history['meters_per_match'].std()
    }
    
    return risk


def compute_risk_for_all_players(merged_df, raw_df):
    """Compute risk metrics for all players in merged dataframe."""
    risks = []
    
    for idx, row in merged_df.iterrows():
        player_name = row['player_name']
        risk = compute_historical_variance(raw_df, player_name)
        risks.append(risk)
    
    risk_df = pd.DataFrame(risks)
    merged_with_risk = pd.concat([merged_df, risk_df], axis=1)
    
    print(f"✓ Computed historical variance (risk) for {len(merged_with_risk)} players")
    return merged_with_risk


def compute_expected_return(df, weights={'points': 1.0, 'tackles': 1.0, 'meters': 0.1}):
    """
    Compute expected return = weighted sum of predicted KPIs.
    
    Default weights:
    - Points: 1.0 (primary offensive metric)
    - Tackles: 1.0 (primary defensive metric)  
    - Meters: 0.1 (scaled down due to higher magnitude)
    """
    df['expected_return'] = (
        weights['points'] * df['points_pred'] +
        weights['tackles'] * df['tackles_pred'] +
        weights['meters'] * df['meters_pred']
    )
    
    print(f"✓ Computed expected return with weights: {weights}")
    return df


def compute_risk_score(df, weights={'points': 1.0, 'tackles': 1.0, 'meters': 0.1}):
    """
    Compute risk score = weighted sum of historical variances.
    
    Uses same weights as expected return for consistency.
    """
    df['risk_score'] = (
        weights['points'] * df['risk_points'] +
        weights['tackles'] * df['risk_tackles'] +
        weights['meters'] * df['risk_meters']
    )
    
    # Fill NaN/Inf with median
    df['risk_score'].replace([np.inf, -np.inf], np.nan, inplace=True)
    median_risk = df['risk_score'].median()
    df['risk_score'].fillna(median_risk, inplace=True)
    
    print(f"✓ Computed risk scores")
    return df


def load_portfolio_data(weights={'points': 1.0, 'tackles': 1.0, 'meters': 0.1}):
    """
    Main function: Load all data and prepare for portfolio optimization.
    
    Returns:
        DataFrame with columns:
        - player_name, position, position_group
        - points_pred, tackles_pred, meters_pred
        - risk_points, risk_tackles, risk_meters
        - expected_return, risk_score
    """
    print("="*80)
    print("LOADING PORTFOLIO DATA")
    print("="*80)
    
    # Load all predictions
    raw_df = load_raw_data()
    points_df = load_phase1_predictions()
    tackles_df, meters_df = load_phase2_predictions()
    
    # Merge predictions
    print("\nMerging predictions with player metadata...")
    merged = merge_predictions(points_df, tackles_df, meters_df, raw_df)
    
    if merged is None:
        print(" Failed to merge predictions")
        return None
    
    # Compute risk
    print("\nComputing historical variance (risk)...")
    merged = compute_risk_for_all_players(merged, raw_df)
    
    # Compute metrics
    print("\nComputing expected return and risk scores...")
    merged = compute_expected_return(merged, weights)
    merged = compute_risk_score(merged, weights)
    
    print("\n" + "="*80)
    print("DATA LOADING COMPLETE")
    print("="*80)
    print(f"Total players: {len(merged)}")
    print(f"Forwards: {len(merged[merged['position_group']=='forwards'])}")
    print(f"Backs: {len(merged[merged['position_group']=='backs'])}")
    print(f"\nColumns: {list(merged.columns)}")
    
    return merged


if __name__ == "__main__":
    # Test loading
    df = load_portfolio_data()
    if df is not None:
        print("\n" + "="*80)
        print("SAMPLE DATA")
        print("="*80)
        print(df.head(10).to_string())
        print(f"\nExpected Return - Mean: {df['expected_return'].mean():.2f}, Std: {df['expected_return'].std():.2f}")
        print(f"Risk Score - Mean: {df['risk_score'].mean():.2f}, Std: {df['risk_score'].std():.2f}")