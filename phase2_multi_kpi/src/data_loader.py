"""
Data loading and splitting module.
Handles reading raw data and creating train/test splits.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import sys

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent))
# Configuration
RAW_DATA_FILE = Path(__file__).parent.parent.parent / "data" / "raw" / "top14_players.csv"
RANDOM_STATE = 42
SEASONS = ["2021-2022","2022-2023", "2023-2024", "2024-2025"]
MIN_MATCHES_THRESHOLD = 5


def load_raw_data() -> pd.DataFrame:
    """
    Load raw TOP14 player data from CSV.
    
    Returns:
        pd.DataFrame: Raw data with all columns
    """
    print(f"Loading data from: {RAW_DATA_FILE}")
    
    # Read CSV with semicolon separator
    df = pd.read_csv(RAW_DATA_FILE, sep=';', encoding='utf-8-sig')
    
    print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"  Unique players: {df['player_name'].nunique()}")
    print(f"  Seasons: {sorted(df['season'].unique())}")
    
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset: fix dtypes, handle missing values, fix typos.
    
    Args:
        df: Raw dataframe
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    df = df.copy()
    
    print("\nCleaning data...")
    
    # Fix position typo: 'Pillier' -> 'Pilier'
    df['position'] = df['position'].replace('Pillier', 'Pilier')
    
    # Convert meters_kicked to numeric (might be stored as string with 'km' or commas)
    if df['meters_kicked'].dtype == 'object':
        df['meters_kicked'] = pd.to_numeric(df['meters_kicked'], errors='coerce')
    
    # Check for missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"  Warning: Found {missing.sum()} missing values")
        print(missing[missing > 0])
    
    # Filter out players with too few matches
    df = df[df['matches_played'] >= MIN_MATCHES_THRESHOLD].copy()
    print(f"✓ Filtered to players with >={MIN_MATCHES_THRESHOLD} matches: {len(df)} rows remaining")
    
    return df

def split_by_position_group(df: pd.DataFrame) -> tuple:
    """
    Split dataframe by position group (forwards/backs).
    Works on raw data before feature engineering.
    """
    FORWARDS = ['Pilier', 'Talonneur', '2ème ligne', '3ème ligne']
    BACKS = ['Demi de mêlée', 'Ouvreur', 'Centre', 'Ailier', 'Arrière']
    
    forwards = df[df['position'].isin(FORWARDS)].copy()
    backs = df[df['position'].isin(BACKS)].copy()
    
    return forwards, backs


def create_temporal_splits(df: pd.DataFrame) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create walk-forward temporal validation splits using 2021-22 as base.
    IMPORTANT: Test sets only include players with historical data in train set.
    
    Fold 1: Train on 2022-23 (with lag from 2021-22) → Test on 2023-24
    Fold 2: Train on 2022-23 + 2023-24 → Test on 2024-25
    
    Args:
        df: Cleaned dataframe
        
    Returns:
        Dict with 'fold1' and 'fold2', each containing (train_df, test_df)
    """
    print("\nCreating temporal splits...")
    
    splits = {}
    
    # Get players who have 2021-22 data (needed for lag features in 2022-23)
    players_2021 = set(df[df['season'] == '2021-2022']['player_name'].unique())
    
    # Fold 1: Train 2022-23 (only players with 2021-22 history), Test 2023-24
    train_fold1_all = df[df['season'] == '2022-2023'].copy()
    train_fold1 = train_fold1_all[train_fold1_all['player_name'].isin(players_2021)].copy()
    
    # Test: 2023-24 (only players in train)
    test_fold1_all = df[df['season'] == '2023-2024'].copy()
    train_players = set(train_fold1['player_name'].unique())
    test_fold1 = test_fold1_all[test_fold1_all['player_name'].isin(train_players)].copy()
    
    excluded_train1 = len(train_fold1_all) - len(train_fold1)
    excluded_test1 = len(test_fold1_all) - len(test_fold1)
    splits['fold1'] = (train_fold1, test_fold1)
    print(f"  Fold 1: Train {len(train_fold1)} (excluded {excluded_train1} without 2021-22 history) → Test {len(test_fold1)} (excluded {excluded_test1} without history)")
    
    # Fold 2: Train 2022-23 + 2023-24, Test 2024-25
    # For 2022-23: need 2021-22 history
    train_2022 = df[(df['season'] == '2022-2023') & (df['player_name'].isin(players_2021))].copy()
    
    # For 2023-24: need 2022-23 history
    players_2022 = set(df[df['season'] == '2022-2023']['player_name'].unique())
    train_2023 = df[(df['season'] == '2023-2024') & (df['player_name'].isin(players_2022))].copy()
    
    train_fold2 = pd.concat([train_2022, train_2023], ignore_index=True)
    
    # Test: 2024-25 (only players in the training set)
    test_fold2_all = df[df['season'] == '2024-2025'].copy()
    train_players2 = set(train_fold2['player_name'].unique())
    test_fold2 = test_fold2_all[test_fold2_all['player_name'].isin(train_players2)].copy()  # ← CORRIGÉ ICI
    
    excluded_fold2 = len(test_fold2_all) - len(test_fold2)
    splits['fold2'] = (train_fold2, test_fold2)
    print(f"  Fold 2: Train {len(train_fold2)} (2022-23 + 2023-24) → Test {len(test_fold2)} (excluded {excluded_fold2} without history)")
    
    return splits

def get_player_history(df: pd.DataFrame, player_name: str, season: str) -> pd.DataFrame:
    """
    Get historical data for a player up to (but not including) a given season.
    
    Args:
        df: Full dataframe
        player_name: Player name
        season: Target season (we want history BEFORE this)
        
    Returns:
        pd.DataFrame: Historical rows for this player
    """
    # Season ordering
    season_order = {'2021-2022': 0, '2022-2023': 1, '2023-2024': 2, '2024-2025': 3}
    target_idx = season_order[season]
    
    # Get all rows for this player in earlier seasons
    history = df[
        (df['player_name'] == player_name) & 
        (df['season'].map(season_order) < target_idx)
    ].copy()
    
    return history.sort_values('season')


def load_and_split_data() -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Main function: Load, clean, and split data.
    
    Returns:
        Dict with temporal splits ready for feature engineering
    """
    print("=" * 60)
    print("DATA LOADING AND SPLITTING")
    print("=" * 60)
    
    # Load raw data
    df = load_raw_data()
    
    # Clean data
    df = clean_data(df)
    
    # Create temporal splits
    splits = create_temporal_splits(df)
    
    print("\n✓ Data loading completed successfully")
    print("=" * 60)
    
    return splits


if __name__ == "__main__":
    # Test the data loader
    splits = load_and_split_data()
    
    # Show sample from fold 1
    train, test = splits['fold1']
    print("\nSample from Fold 1 training data:")
    print(train.head())
    print(f"\nColumns: {list(train.columns)}")