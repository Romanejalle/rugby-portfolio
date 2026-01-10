"""
Model training for rugby performance prediction.
Implements 4 algorithms: Linear Regression, Ridge, Random Forest, XGBoost.

Following Workshop 11 best practices:
- Feature scaling 
- Overfitting prevention 
- Reproducibility 
"""

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
import numpy as np


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler.
    
    CRITICAL: Fit scaler on training data only, then transform both train and test.
    This prevents data leakage (Workshop 11, slide 26).
    
    Parameters:
    -----------
    X_train : array
        Training features (not scaled)
    X_test : array
        Test features (not scaled)
    
    Returns:
    --------
    tuple
        (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    
    # Fit on training data only
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform test data using training statistics
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def train_linear_regression(X_train, y_train):
    """
    Train Linear Regression (baseline).
    
    Linear Regression is deterministic, no random_state needed.
    
    Parameters:
    -----------
    X_train : array
        Training features (scaled)
    y_train : array
        Training target
    
    Returns:
    --------
    model
        Trained model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    return model


def train_ridge_regression(X_train, y_train, alpha=10.0, random_state=42):
    """
    Train Ridge Regression (L2 regularization).
    
    Alpha increased to 10.0 for stronger regularization.
    Prevents overfitting with many features (Workshop 11, slide 33).
    
    Parameters:
    -----------
    X_train : array
        Training features (scaled)
    y_train : array
        Training target
    alpha : float
        Regularization strength (higher = more regularization)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    model
        Trained model
    """
    model = Ridge(alpha=alpha, random_state=random_state)
    model.fit(X_train, y_train)
    
    return model


def train_random_forest(X_train, y_train, n_estimators=100, max_depth=5, random_state=42):
    """
    Train Random Forest (ensemble, handles non-linearity).
    
    Limited max_depth to prevent overfitting (Workshop 11, slide 33).
    
    Parameters:
    -----------
    X_train : array
        Training features (scaled)
    y_train : array
        Training target
    n_estimators : int
        Number of trees
    max_depth : int
        Maximum tree depth (limited to prevent overfitting)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    model
        Trained model
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,  # LIMITED DEPTH to prevent overfitting
        min_samples_split=5,  # At least 5 samples to split a node
        min_samples_leaf=2,   # At least 2 samples per leaf
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    return model


def train_xgboost(X_train, y_train, n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42):
    """
    Train XGBoost (gradient boosting).
    
    Conservative hyperparameters to prevent overfitting:
    - max_depth=3 (reduced from 5)
    - learning_rate=0.05 (reduced from 0.1)
    
    Parameters:
    -----------
    X_train : array
        Training features (scaled)
    y_train : array
        Training target
    n_estimators : int
        Number of boosting rounds
    max_depth : int
        Maximum tree depth
    learning_rate : float
        Step size shrinkage (lower = more conservative)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    model
        Trained model
    """
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0
    )
    model.fit(X_train, y_train)
    
    return model


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name, cv_folds=5):
    """
    Evaluate model performance with train/test/CV metrics.
    
    Checks for overfitting by comparing train vs test R² (Workshop 11, slide 32).
    Gap > 0.15 indicates overfitting.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_train : array
        Training features (scaled)
    y_train : array
        Training target
    X_test : array
        Test features (scaled)
    y_test : array
        Test target
    model_name : str
        Model name for display
    cv_folds : int
        Number of cross-validation folds
    
    Returns:
    --------
    dict
        Dictionary with all metrics
    """
    # Train metrics
    train_score = model.score(X_train, y_train)
    
    # Test metrics
    test_score = model.score(X_test, y_test)
    
    # Cross-validation on training set (Workshop 11, slide 33)
    cv_scores = cross_val_score(
        model, 
        X_train, 
        y_train, 
        cv=cv_folds, 
        scoring='r2',
        n_jobs=-1
    )
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    # Predictions for MAE/RMSE
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_mae = np.mean(np.abs(y_train - y_train_pred))
    test_mae = np.mean(np.abs(y_test - y_test_pred))
    
    train_rmse = np.sqrt(np.mean((y_train - y_train_pred) ** 2))
    test_rmse = np.sqrt(np.mean((y_test - y_test_pred) ** 2))
    
    # Print results
    print(f"\n{model_name}:")
    print(f"  Train R²: {train_score:.3f}")
    print(f"  CV R²: {cv_mean:.3f} (±{cv_std:.3f})")
    print(f"  Test R²: {test_score:.3f}")
    print(f"  Train MAE: {train_mae:.3f}")
    print(f"  Test MAE: {test_mae:.3f}")
    print(f"  Train RMSE: {train_rmse:.3f}")
    print(f"  Test RMSE: {test_rmse:.3f}")
    
    # Check for overfitting (Workshop 11, slide 32)
    overfitting_gap = train_score - test_score
    if overfitting_gap > 0.15:
        print(f"    ⚠ WARNING: Overfitting detected (gap={overfitting_gap:.3f})")
    
    return {
        'model_name': model_name,
        'train_r2': train_score,
        'cv_r2_mean': cv_mean,
        'cv_r2_std': cv_std,
        'test_r2': test_score,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'overfitting_gap': overfitting_gap
    }


def train_all_models(X_train, y_train, X_test, y_test, position_group='forwards', random_state=42):
    """
    Train all 4 models and compare results.
    
    Follows Workshop 11 methodology:
    - Scale features before training (slide 25)
    - Use random_state for reproducibility (slide 31)
    - Check for overfitting (slide 32)
    - Apply regularization to prevent overfitting (slide 33)
    
    Parameters:
    -----------
    X_train : array
        Training features (NOT scaled yet)
    y_train : array
        Training target
    X_test : array
        Test features (NOT scaled yet)
    y_test : array
        Test target
    position_group : str
        'forwards' or 'backs'
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        (models_dict, metrics_list, scaler)
    """
    print(f"\n{'='*60}")
    print(f"TRAINING MODELS: {position_group.upper()}")
    print(f"{'='*60}")
    print(f"Train samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    # CRITICAL: Scale features (Workshop 11, slide 25)
    print("\n[0/4] Scaling features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    print("  ✓ Features scaled using StandardScaler")
    
    models = {}
    metrics = []
    
    # 1. Linear Regression (baseline)
    print("\n[1/4] Training Linear Regression...")
    models['linear'] = train_linear_regression(X_train_scaled, y_train)
    metrics.append(evaluate_model(
        models['linear'], X_train_scaled, y_train, X_test_scaled, y_test, 
        'Linear Regression'
    ))
    
    # 2. Ridge Regression (L2 regularization)
    print("\n[2/4] Training Ridge Regression (alpha=10.0)...")
    models['ridge'] = train_ridge_regression(
        X_train_scaled, y_train, 
        alpha=10.0,  # Increased for stronger regularization
        random_state=random_state
    )
    metrics.append(evaluate_model(
        models['ridge'], X_train_scaled, y_train, X_test_scaled, y_test, 
        'Ridge Regression'
    ))
    
    # 3. Random Forest (limited depth)
    print("\n[3/4] Training Random Forest (max_depth=5)...")
    models['rf'] = train_random_forest(
        X_train_scaled, y_train, 
        n_estimators=100,
        max_depth=5,  # Limited to prevent overfitting
        random_state=random_state
    )
    metrics.append(evaluate_model(
        models['rf'], X_train_scaled, y_train, X_test_scaled, y_test, 
        'Random Forest'
    ))
    
    # 4. XGBoost (conservative parameters)
    print("\n[4/4] Training XGBoost (max_depth=3, lr=0.05)...")
    models['xgb'] = train_xgboost(
        X_train_scaled, y_train, 
        n_estimators=100,
        max_depth=3,  # Conservative depth
        learning_rate=0.05,  # Slow learning
        random_state=random_state
    )
    metrics.append(evaluate_model(
        models['xgb'], X_train_scaled, y_train, X_test_scaled, y_test, 
        'XGBoost'
    ))
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY: {position_group.upper()}")
    print(f"{'='*60}")
    for m in metrics:
        print(f"{m['model_name']:20s} Test R²: {m['test_r2']:.3f}  CV R²: {m['cv_r2_mean']:.3f}  Gap: {m['overfitting_gap']:.3f}")
    
    # Best model by test R²
    best_model = max(metrics, key=lambda x: x['test_r2'])
    print(f"\n✓ Best model: {best_model['model_name']} (Test R²={best_model['test_r2']:.3f})")
    
    return models, metrics, scaler


if __name__ == "__main__":
    """Test with real TOP 14 data - FOLD 2 for both TACKLES and METERS."""
    from data_loader import load_and_split_data, load_raw_data, clean_data
    from feature_engineering import engineer_features, split_by_position_group, get_group_features
    
    print("="*80)
    print("PHASE 2 - TACKLES & METERS PREDICTION TEST")
    print("="*80)
    
    # Load data
    splits = load_and_split_data()
    full_df = clean_data(load_raw_data())
    
    # Use Fold 2 (more data)
    train_raw, test_raw = splits['fold2']
    
    # Store results
    all_results = {}
    
    # ========================================================================
    # TEST BOTH TARGETS: TACKLES and METERS
    # ========================================================================
    
    for target in ['tackles', 'meters']:
        print("\n" + "="*80)
        print(f"TARGET: {target.upper()}")
        print("="*80)
        
        # Engineer features for this target
        train_df, test_df = engineer_features(train_raw, test_raw, full_df, target=target)
        train_groups = split_by_position_group(train_df)
        test_groups = split_by_position_group(test_df)
        
        # Determine target column
        target_col = f'{target}_per_80min'
        
        all_results[target] = {}
        
        # Test both position groups
        for group in ['forwards', 'backs']:
            print("\n" + "-"*80)
            print(f"{target.upper()} - {group.upper()}")
            print("-"*80)
            
            features = get_group_features(train_groups[group], group)
            X_train = train_groups[group][features].values
            X_test = test_groups[group][features].values
            y_train = train_groups[group][target_col].values
            y_test = test_groups[group][target_col].values
            
            print(f"\nDataset: {X_train.shape[0]} train, {X_test.shape[0]} test, {X_train.shape[1]} features")
            print(f"Target range - Train: [{y_train.min():.1f}, {y_train.max():.1f}], Test: [{y_test.min():.1f}, {y_test.max():.1f}]")
            
            # Train all models
            models, metrics, scaler = train_all_models(
                X_train, y_train, X_test, y_test, 
                position_group=group
            )
            
            # Store results
            all_results[target][group] = {
                'metrics': metrics,
                'best_model': max(metrics, key=lambda x: x['test_r2'])
            }
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    
    print("\n" + "="*80)
    print("FINAL SUMMARY - TACKLES vs METERS")
    print("="*80)
    
    summary_data = []
    
    for target in ['tackles', 'meters']:
        for group in ['forwards', 'backs']:
            best = all_results[target][group]['best_model']
            summary_data.append({
                'Target': target.capitalize(),
                'Group': group.capitalize(),
                'Best Model': best['model_name'],
                'Test R²': best['test_r2'],
                'CV R²': best['cv_r2_mean'],
                'Test MAE': best['test_mae'],
                'Overfitting Gap': best['overfitting_gap']
            })
    
    # Print summary table
    print(f"\n{'Target':<10} {'Group':<10} {'Best Model':<20} {'Test R²':<10} {'CV R²':<10} {'MAE':<8} {'Gap':<8}")
    print("-"*86)
    for row in summary_data:
        print(f"{row['Target']:<10} {row['Group']:<10} {row['Best Model']:<20} "
              f"{row['Test R²']:<10.3f} {row['CV R²']:<10.3f} {row['Test MAE']:<8.2f} {row['Overfitting Gap']:<8.3f}")
    
    # ========================================================================
    # KEY FINDINGS
    # ========================================================================
    
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    print("\nTACKLES:")
    tackles_fwd = all_results['tackles']['forwards']['best_model']
    tackles_bck = all_results['tackles']['backs']['best_model']
    print(f"  Forwards: {tackles_fwd['model_name']} (R²={tackles_fwd['test_r2']:.3f}, MAE={tackles_fwd['test_mae']:.2f})")
    print(f"  Backs:    {tackles_bck['model_name']} (R²={tackles_bck['test_r2']:.3f}, MAE={tackles_bck['test_mae']:.2f})")
    
    print("\nMETERS:")
    meters_fwd = all_results['meters']['forwards']['best_model']
    meters_bck = all_results['meters']['backs']['best_model']
    print(f"  Forwards: {meters_fwd['model_name']} (R²={meters_fwd['test_r2']:.3f}, MAE={meters_fwd['test_mae']:.2f})")
    print(f"  Backs:    {meters_bck['model_name']} (R²={meters_bck['test_r2']:.3f}, MAE={meters_bck['test_mae']:.2f})")
    
    # Comparison
    print("\nCOMPARISON:")
    avg_tackles_r2 = (tackles_fwd['test_r2'] + tackles_bck['test_r2']) / 2
    avg_meters_r2 = (meters_fwd['test_r2'] + meters_bck['test_r2']) / 2
    print(f"  Average Test R² - Tackles: {avg_tackles_r2:.3f}")
    print(f"  Average Test R² - Meters:  {avg_meters_r2:.3f}")
    
    if avg_tackles_r2 > avg_meters_r2:
        print(f"  → Tackles are MORE predictable (+{(avg_tackles_r2 - avg_meters_r2):.3f})")
    else:
        print(f"  → Meters are MORE predictable (+{(avg_meters_r2 - avg_tackles_r2):.3f})")
    
    print("\n" + "="*80)
    print("TEST COMPLETE - Ready for train_phase2.py")
    print("="*80)