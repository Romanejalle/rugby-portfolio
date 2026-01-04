"""
Data loading and preprocessing for TOP14 rugby dataset.
"""

import pandas as pd
import numpy as np


def load_raw_data(filepath='../data/raw/top14_players.csv'):
    """
    Load raw TOP14 player statistics from CSV.
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
    
    Returns:
    --------
    pd.DataFrame
        Raw dataframe with all seasons
    """
    df = pd.read_csv(filepath, sep=';')
    
    print(f"Raw data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Seasons: {sorted(df['season'].unique())}")
    print(f"Unique players: {df['player_name'].nunique()}")
    
    return df


def filter_active_players(df, min_matches=5):
    """
    Filter players with minimum match participation.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataframe
    min_matches : int
        Minimum matches played
    
    Returns:
    --------
    pd.DataFrame
        Filtered dataframe
    """
    df_filtered = df[df['matches_played'] >= min_matches].copy()
    
    print(f"Filtered (matches >= {min_matches}): {df_filtered.shape[0]} rows")
    
    return df_filtered


def create_target_variable(df):
    """
    Create points_per_80min target variable.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Filtered dataframe
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with target variable added
    """
    df['points_per_80min'] = (df['points_scored'] / df['minutes_played']) * 80
    df['points_per_80min'] = df['points_per_80min'].replace([np.inf, -np.inf], 0).fillna(0)
    
    print("Target variable created: points_per_80min")
    
    return df


def split_by_position_group(df):
    """
    Split dataset into forwards and backs.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Full dataframe
    
    Returns:
    --------
    tuple
        (df_forwards, df_backs)
    """
    forwards_positions = [
        'Talonneur',
        'Pilier',
        '2ème ligne',
        '3ème ligne'
    ]
    
    backs_positions = [
        'Demi de mêlée',
        'Ouvreur',
        'Centre',
        'Ailier',
        'Arrière'
    ]
    
    df_forwards = df[df['position'].isin(forwards_positions)].copy()
    df_backs = df[df['position'].isin(backs_positions)].copy()
    
    print(f"\nPosition split:")
    print(f"  Forwards: {df_forwards.shape[0]} players")
    print(f"  Backs: {df_backs.shape[0]} players")
    
    return df_forwards, df_backs


def temporal_train_test_split(df, train_seasons, test_seasons):
    """
    Split data by seasons for temporal validation.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Full dataframe
    train_seasons : list
        Seasons for training
    test_seasons : list
        Seasons for testing
    
    Returns:
    --------
    tuple
        (df_train, df_test)
    """
    df_train = df[df['season'].isin(train_seasons)].copy()
    df_test = df[df['season'].isin(test_seasons)].copy()
    
    print(f"\nTemporal split:")
    print(f"  Train: {df_train.shape[0]} samples")
    print(f"  Test: {df_test.shape[0]} samples")
    
    return df_train, df_test