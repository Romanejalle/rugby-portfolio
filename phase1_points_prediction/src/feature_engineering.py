"""
Feature engineering for rugby performance prediction.
Creates lag features, ratios, and position encodings.

CRITICAL: Features must be created on FULL dataset before train/test split
to ensure lag features can reference previous seasons.
"""

import pandas as pd
import numpy as np


def create_ratio_features(df):
    """
    Create performance ratio features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with base statistics
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with ratio features added
    """
    df = df.copy()
    
    # Minutes per match
    df['minutes_per_match'] = df['minutes_played'] / df['matches_played']
    
    # Matches started ratio
    df['matches_started_ratio'] = df['matches_started'] / df['matches_played']
    
    # Meters per carry
    df['meters_per_carry'] = np.where(
        df['carries'] > 0,
        df['meters_carried'] / df['carries'],
        0
    )
    
    # Per-match averages
    df['tries_per_match'] = df['tries'] / df['matches_played']
    df['carries_per_match'] = df['carries'] / df['matches_played']
    df['line_breaks_per_match'] = df['line_breaks'] / df['matches_played']
    df['tackles_broken_per_match'] = df['tackles_broken'] / df['matches_played']
    df['tackles_per_match'] = df['tackles_made'] / df['matches_played']
    df['meters_carried_per_match'] = df['meters_carried'] / df['matches_played']
    
    # Replace infinities and NaN
    df = df.replace([np.inf, -np.inf], 0)
    df = df.fillna(0)
    
    print(f"  Ratio features created")
    
    return df


def create_lag_features(df, lag_columns, lags=[1, 2]):
    """
    Create lagged features from previous seasons.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe sorted by player and season
    lag_columns : list
        Columns to create lags for
    lags : list
        Number of periods to lag
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with lag features added
    """
    df = df.sort_values(['player_name', 'season']).copy()
    
    lag_count = 0
    for col in lag_columns:
        if col in df.columns:
            for lag in lags:
                df[f'{col}_lag{lag}'] = df.groupby('player_name')[col].shift(lag)
                lag_count += 1
    
    print(f"  Lag features created: {lag_count} features")
    
    return df


def create_player_profile_features(df):
    """
    Create player profile features (age, physical attributes).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with player information
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with profile features added
    """
    df = df.copy()
    
    # BMI
    df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)
    
    # Age squared
    df['age_squared'] = df['age'] ** 2
    
    # Age categories
    df['is_peak_age'] = ((df['age'] >= 25) & (df['age'] <= 29)).astype(int)
    df['is_veteran'] = (df['age'] >= 30).astype(int)
    
    print(f"  Player profile features created")
    
    return df


def create_position_encoding(df):
    """
    One-hot encode position.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with position column
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with position dummies
    """
    position_dummies = pd.get_dummies(df['position'], prefix='position')
    df = pd.concat([df, position_dummies], axis=1)
    
    print(f"  Position encoding created: {len(position_dummies.columns)} dummies")
    
    return df


def select_features_forwards():
    """
    Select relevant features for forwards (exclude kicking stats).
    
    Returns:
    --------
    list
        List of base feature column names (without position dummies)
    """
    base_features = [
        'points_per_80min_lag1',
        'points_per_80min_lag2',
        'tries_per_match_lag1',
        'tackles_per_match_lag1',
        'meters_carried_per_match_lag1',
        'minutes_per_match_lag1',
        'matches_started_ratio_lag1',
        'meters_per_carry_lag1',
        'carries_per_match_lag1',
        'line_breaks_per_match_lag1',
        'tackles_broken_per_match_lag1',
        'age',
        'age_squared',
        'bmi',
        'is_peak_age',
        'is_veteran'
    ]
    
    return base_features


def select_features_backs():
    """
    Select relevant features for backs (include kicking stats).
    
    Returns:
    --------
    list
        List of base feature column names (without position dummies)
    """
    base_features = [
        'points_per_80min_lag1',
        'points_per_80min_lag2',
        'tries_per_match_lag1',
        'tackles_per_match_lag1',
        'meters_carried_per_match_lag1',
        'penalties_scored_lag1',
        'penalty_success_rate_lag1',
        'minutes_per_match_lag1',
        'matches_started_ratio_lag1',
        'meters_per_carry_lag1',
        'carries_per_match_lag1',
        'line_breaks_per_match_lag1',
        'tackles_broken_per_match_lag1',
        'age',
        'age_squared',
        'bmi',
        'is_peak_age',
        'is_veteran'
    ]
    
    return base_features


def build_features(df, position_group='forwards'):
    """
    Complete feature engineering pipeline.
    MUST be applied to FULL dataset (all seasons) before train/test split.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Full dataframe (all seasons) with target variable
    position_group : str
        'forwards' or 'backs'
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with all features created
    """
    print(f"\n{'='*60}")
    print(f"FEATURE ENGINEERING: {position_group.upper()}")
    print(f"{'='*60}")
    print(f"Input samples: {df.shape[0]} (all seasons)")
    
    # Step 1: Ratio features
    df = create_ratio_features(df)
    
    # Step 2: Lag features (requires all seasons present)
    lag_columns = [
        'points_per_80min',
        'tries_per_match',
        'tackles_per_match',
        'meters_carried_per_match',
        'penalties_scored',
        'penalty_success_rate',
        'minutes_per_match',
        'matches_started_ratio',
        'meters_per_carry',
        'carries_per_match',
        'line_breaks_per_match',
        'tackles_broken_per_match'
    ]
    
    df = create_lag_features(df, lag_columns, lags=[1, 2])
    
    # Step 3: Player profile
    df = create_player_profile_features(df)
    
    # Step 4: Position encoding
    df = create_position_encoding(df)
    
    # Step 5: Select features based on position group
    if position_group == 'forwards':
        base_features = select_features_forwards()
    else:
        base_features = select_features_backs()
    
    # Get position columns
    position_columns = [col for col in df.columns if col.startswith('position_')]
    
    # Combine base features with position encoding
    all_features = base_features + position_columns
    
    # Keep only existing columns
    all_features = [f for f in all_features if f in df.columns]
    
    print(f"\nFeature selection:")
    print(f"  Base features: {len(base_features)}")
    print(f"  Position dummies: {len(position_columns)}")
    print(f"  Total features: {len(all_features)}")
    
    # Store feature list as dataframe attribute
    df.attrs['feature_columns'] = all_features
    df.attrs['position_group'] = position_group
    
    return df


def split_and_prepare(df, train_seasons, test_seasons):
    """
    Split data by seasons and prepare train/test sets.
    Fill missing lag features intelligently instead of dropping.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with features already created
    train_seasons : list
        Training seasons
    test_seasons : list
        Test seasons
    
    Returns:
    --------
    tuple
        (df_train, df_test, feature_columns)
    """
    feature_columns = df.attrs.get('feature_columns', [])
    position_group = df.attrs.get('position_group', 'unknown')
    
    print(f"\n{'='*60}")
    print(f"TRAIN/TEST SPLIT: {position_group.upper()}")
    print(f"{'='*60}")
    
    # Split by season
    df_train = df[df['season'].isin(train_seasons)].copy()
    df_test = df[df['season'].isin(test_seasons)].copy()
    
    print(f"Before cleaning:")
    print(f"  Train: {df_train.shape[0]} samples")
    print(f"  Test: {df_test.shape[0]} samples")
    
    # Fill missing lag1 with lag2 (if available), then 0
    lag1_features = [f for f in feature_columns if f.endswith('_lag1')]
    lag2_features = [f for f in feature_columns if f.endswith('_lag2')]
    
    for lag1_feat in lag1_features:
        lag2_feat = lag1_feat.replace('_lag1', '_lag2')
        if lag2_feat in df_train.columns:
            # Fill lag1 NaN with lag2 value (best available historical data)
            df_train[lag1_feat] = df_train[lag1_feat].fillna(df_train[lag2_feat])
            df_test[lag1_feat] = df_test[lag1_feat].fillna(df_test[lag2_feat])
    
    # Fill remaining NaN with 0 (conservative: no historical performance)
    df_train[feature_columns] = df_train[feature_columns].fillna(0)
    df_test[feature_columns] = df_test[feature_columns].fillna(0)
    
    print(f"\nAfter intelligent filling (lag1 ← lag2 ← 0):")
    print(f"  Train: {df_train.shape[0]} samples (lost 0)")
    print(f"  Test: {df_test.shape[0]} samples (lost 0)")
    print(f"\nSample/feature ratio: {df_train.shape[0] / len(feature_columns):.2f}")
    
    return df_train, df_test, feature_columns

def prepare_X_y(df, feature_columns, target='points_per_80min'):
    """
    Extract feature matrix X and target vector y.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with features
    feature_columns : list
        List of feature column names
    target : str
        Target variable name
    
    Returns:
    --------
    tuple
        (X, y)
    """
    X = df[feature_columns].values
    y = df[target].values
    
    return X, y