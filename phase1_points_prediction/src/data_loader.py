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
    
    print(f"  Train: {df_train.shape[0]} samples")
    print(f"  Test: {df_test.shape[0]} samples")
    
    return df_train, df_test


def prepare_fold_data(df_forwards, df_backs, fold='fold2'):
    """
    Prepare train/test splits for specified fold.
    
    Parameters:
    -----------
    df_forwards : pd.DataFrame
        Forwards dataframe
    df_backs : pd.DataFrame
        Backs dataframe
    fold : str
        'fold1' or 'fold2'
    
    Returns:
    --------
    dict
        Dictionary with train/test splits for both position groups
    """
    if fold == 'fold1':
        train_seasons = ['2021-2022']
        test_seasons = ['2022-2023']
    elif fold == 'fold2':
        train_seasons = ['2022-2023', '2023-2024']
        test_seasons = ['2024-2025']
    else:
        raise ValueError("fold must be 'fold1' or 'fold2'")
    
    print(f"\n{'='*60}")
    print(f"FOLD CONFIGURATION: {fold.upper()}")
    print(f"{'='*60}")
    print(f"Train seasons: {train_seasons}")
    print(f"Test seasons: {test_seasons}")
    
    print("\nForwards split:")
    fwd_train, fwd_test = temporal_train_test_split(df_forwards, train_seasons, test_seasons)
    
    print("\nBacks split:")
    bck_train, bck_test = temporal_train_test_split(df_backs, train_seasons, test_seasons)
    
    return {
        'forwards_train': fwd_train,
        'forwards_test': fwd_test,
        'backs_train': bck_train,
        'backs_test': bck_test
    }