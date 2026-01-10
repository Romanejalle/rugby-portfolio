"""
Feature engineering module for Phase 1 - Points Prediction.
Creates features for predicting points_per_80min.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict

# Configuration
RANDOM_STATE = 42
PEAK_AGE_MIN = 25
PEAK_AGE_MAX = 29
VETERAN_AGE = 30

# Position groups
FORWARDS = ['Pilier', 'Talonneur', '2ème ligne', '3ème ligne']
BACKS = ['Demi de mêlée', 'Ouvreur', 'Centre', 'Ailier', 'Arrière']


def get_position_group(position: str) -> str:
    """Classify position as forwards or backs."""
    return 'forwards' if position in FORWARDS else 'backs'


def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create target variable: points_per_80min
    """
    df = df.copy()
    
    df['points_per_80min'] = np.where(
        df['minutes_played'] > 0,
        (df['points_scored'] / df['minutes_played']) * 80,
        0
    )
    
    return df


def create_lag_features(df: pd.DataFrame, player_name: str, season: str, 
                       full_df: pd.DataFrame) -> dict:
    """Create lagged features for a single player-season."""
    features = {}
    
    season_order = {'2021-2022': 0, '2022-2023': 1, '2023-2024': 2, '2024-2025': 3}
    current_season_idx = season_order[season]
    
    history = full_df[
        (full_df['player_name'] == player_name) & 
        (full_df['season'].map(season_order) < current_season_idx)
    ].sort_values('season')
    
    if len(history) == 0:
        return create_empty_lag_features()
    
    lag1 = history.iloc[-1]
    
    # Lag 1 features - POINTS (per 80min)
    features['points_per_80min_lag1'] = (lag1['points_scored'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['tries_per_80min_lag1'] = (lag1['tries'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['penalties_scored_lag1'] = lag1['penalties_scored']
    features['penalty_success_rate_lag1'] = lag1['penalty_success_rate']
    features['conversion_success_rate_lag1'] = lag1['conversion_success_rate']
    
    # Lag 1 features - OFFENSIVE
    features['meters_per_80min_lag1'] = (lag1['meters_carried'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['carries_per_80min_lag1'] = (lag1['carries'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['meters_per_carry_lag1'] = (lag1['meters_carried'] / lag1['carries']) if lag1['carries'] > 0 else 0
    features['line_breaks_per_80min_lag1'] = (lag1['line_breaks'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['tackles_broken_per_80min_lag1'] = (lag1['tackles_broken'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['offloads_per_80min_lag1'] = (lag1['offloads'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    
    # Lag 1 features - DEFENSIVE
    features['tackles_per_80min_lag1'] = (lag1['tackles_made'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['tackle_success_rate_lag1'] = lag1['tackle_success_rate']
    
    # Playing time
    features['minutes_per_match_lag1'] = (lag1['minutes_played'] / lag1['matches_played']) if lag1['matches_played'] > 0 else 0
    features['matches_played_lag1'] = lag1['matches_played']
    features['matches_started_ratio_lag1'] = (lag1['matches_started'] / lag1['matches_played']) if lag1['matches_played'] > 0 else 0
    features['total_minutes_lag1'] = lag1['minutes_played']
    
    # Discipline
    features['penalties_conceded_per_80min_lag1'] = (lag1['penalties_conceded'] / lag1['minutes_played'] * 80) if lag1['minutes_played'] > 0 else 0
    features['yellow_cards_lag1'] = lag1['yellow_cards']
    features['has_red_or_orange_card_lag1'] = 1 if (lag1['red_cards'] > 0 or lag1['orange_cards'] > 0) else 0
    
    # Lag 2 if available
    if len(history) >= 2:
        lag2 = history.iloc[-2]
        features['points_per_80min_lag2'] = (lag2['points_scored'] / lag2['minutes_played'] * 80) if lag2['minutes_played'] > 0 else 0
        features['tries_per_80min_lag2'] = (lag2['tries'] / lag2['minutes_played'] * 80) if lag2['minutes_played'] > 0 else 0
        features['meters_per_80min_lag2'] = (lag2['meters_carried'] / lag2['minutes_played'] * 80) if lag2['minutes_played'] > 0 else 0
        features['scoring_trend'] = features['points_per_80min_lag1'] - features['points_per_80min_lag2']
    else:
        features['points_per_80min_lag2'] = 0
        features['tries_per_80min_lag2'] = 0
        features['meters_per_80min_lag2'] = 0
        features['scoring_trend'] = 0
    
    return features


def create_empty_lag_features() -> dict:
    """Empty lag features for players without history."""
    return {
        'points_per_80min_lag1': 0, 'tries_per_80min_lag1': 0,
        'penalties_scored_lag1': 0, 'penalty_success_rate_lag1': 0,
        'conversion_success_rate_lag1': 0, 'meters_per_80min_lag1': 0,
        'carries_per_80min_lag1': 0, 'meters_per_carry_lag1': 0,
        'line_breaks_per_80min_lag1': 0, 'tackles_broken_per_80min_lag1': 0,
        'offloads_per_80min_lag1': 0, 'tackles_per_80min_lag1': 0,
        'tackle_success_rate_lag1': 0, 'minutes_per_match_lag1': 0,
        'matches_played_lag1': 0, 'matches_started_ratio_lag1': 0,
        'total_minutes_lag1': 0, 'penalties_conceded_per_80min_lag1': 0,
        'yellow_cards_lag1': 0, 'has_red_or_orange_card_lag1': 0,
        'points_per_80min_lag2': 0, 'tries_per_80min_lag2': 0,
        'meters_per_80min_lag2': 0, 'scoring_trend': 0
    }


def create_player_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create player profile features."""
    df = df.copy()
    
    # Age features
    df['age_squared'] = df['age'] ** 2
    df['years_experience'] = df['age'] - 18
    df['is_peak_age'] = ((df['age'] >= PEAK_AGE_MIN) & (df['age'] <= PEAK_AGE_MAX)).astype(int)
    df['is_veteran'] = (df['age'] >= VETERAN_AGE).astype(int)
    
    # Physical
    df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)
    
    # Position group
    df['position_group'] = df['position'].apply(get_position_group)
    
    # One-hot encode position
    position_dummies = pd.get_dummies(df['position'], prefix='position').astype(int)
    df = pd.concat([df, position_dummies], axis=1)
    
    return df


def engineer_features(train_df: pd.DataFrame, test_df: pd.DataFrame, 
                      full_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main feature engineering function for Points prediction.
    """
    print(f"\nEngineering features for target: points...")
    
    full_df = create_target_variable(full_df)
    
    target_col = 'points_per_80min'
    
    # Process training data
    print("  Processing training data...")
    train_features = []
    
    for idx, row in train_df.iterrows():
        player_name = row['player_name']
        season = row['season']
        
        lag_feats = create_lag_features(row, player_name, season, full_df)
        
        # Calculate target
        if row['minutes_played'] > 0:
            target_value = (row['points_scored'] / row['minutes_played']) * 80
        else:
            target_value = 0
        
        features = {
            'player_name': player_name,
            'season': season,
            'age': row['age'],
            'position': row['position'],
            'height_cm': row['height_cm'],
            'weight_kg': row['weight_kg'],
            target_col: target_value
        }
        features.update(lag_feats)
        train_features.append(features)
    
    train_features_df = pd.DataFrame(train_features)
    
    # Process test data
    print("  Processing test data...")
    test_features = []
    
    for idx, row in test_df.iterrows():
        player_name = row['player_name']
        season = row['season']
        
        lag_feats = create_lag_features(row, player_name, season, full_df)
        
        # Calculate target
        if row['minutes_played'] > 0:
            target_value = (row['points_scored'] / row['minutes_played']) * 80
        else:
            target_value = 0
        
        features = {
            'player_name': player_name,
            'season': season,
            'age': row['age'],
            'position': row['position'],
            'height_cm': row['height_cm'],
            'weight_kg': row['weight_kg'],
            target_col: target_value
        }
        features.update(lag_feats)
        test_features.append(features)
    
    test_features_df = pd.DataFrame(test_features)
    
    # Add profile features
    train_features_df = create_player_profile_features(train_features_df)
    test_features_df = create_player_profile_features(test_features_df)
    
    # Ensure same columns
    all_cols = set(train_features_df.columns) | set(test_features_df.columns)
    for col in all_cols:
        if col not in train_features_df.columns:
            train_features_df[col] = 0
        if col not in test_features_df.columns:
            test_features_df[col] = 0
    
    # Remove constant features
    numeric_cols = train_features_df.select_dtypes(include=[np.number]).columns
    non_constant = []
    
    for col in numeric_cols:
        if train_features_df[col].std() > 0:
            non_constant.append(col)
        else:
            print(f"  Removed constant feature: {col}")
    
    non_numeric = train_features_df.select_dtypes(exclude=[np.number]).columns.tolist()
    keep_cols = non_numeric + non_constant
    
    train_features_df = train_features_df[sorted(keep_cols)]
    test_features_df = test_features_df[sorted(keep_cols)]
    
    print(f"✓ Created {len(train_features_df.columns)} features")
    print(f"  Train: {len(train_features_df)} samples")
    print(f"  Test: {len(test_features_df)} samples")
    
    return train_features_df, test_features_df


def split_by_position_group(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split dataframe by position group (forwards/backs)."""
    return {
        'forwards': df[df['position_group'] == 'forwards'].copy(),
        'backs': df[df['position_group'] == 'backs'].copy()
    }


def get_group_features(df: pd.DataFrame, group: str) -> list:
    """Get feature columns for a position group."""
    exclude = ['player_name', 'season', 'points_per_80min', 
               'position', 'position_group']
    all_features = [col for col in df.columns if col not in exclude]
    return all_features


if __name__ == "__main__":
    from data_loader import load_and_split_data, load_raw_data, clean_data
    
    splits = load_and_split_data()
    full_df = clean_data(load_raw_data())
    
    train_raw, test_raw = splits['fold2']
    train_df, test_df = engineer_features(train_raw, test_raw, full_df)
    
    print(f"\nFeatures created: {list(train_df.columns)}")