"""
Model training for rugby performance prediction.
Implements 4 algorithms: Linear Regression, Ridge, Random Forest, XGBoost.
"""

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
import numpy as np


def train_linear_regression(X_train, y_train, random_state=42):
    """
    Train Linear Regression (baseline).
    
    Parameters:
    -----------
    X_train : array
        Training features
    y_train : array
        Training target
    random_state : int
        Random seed
    
    Returns:
    --------
    model
        Trained model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    return model


def train_ridge_regression(X_train, y_train, alpha=1.0, random_state=42):
    """
    Train Ridge Regression (L2 regularization).
    
    Parameters:
    -----------
    X_train : array
        Training features
    y_train : array
        Training target
    alpha : float
        Regularization strength
    random_state : int
        Random seed
    
    Returns:
    --------
    model
        Trained model
    """
    model = Ridge(alpha=alpha, random_state=random_state)
    model.fit(X_train, y_train)
    
    return model


def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """
    Train Random Forest (ensemble, handles non-linearity).
    NO MAX_DEPTH LIMIT - following original methodology.
    
    Parameters:
    -----------
    X_train : array
        Training features
    y_train : array
        Training target
    n_estimators : int
        Number of trees
    random_state : int
        Random seed
    
    Returns:
    --------
    model
        Trained model
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=None,  # NO LIMIT (original methodology)
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    return model


def train_xgboost(X_train, y_train, n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42):
    """
    Train XGBoost (gradient boosting).
    
    Parameters:
    -----------
    X_train : array
        Training features
    y_train : array
        Training target
    n_estimators : int
        Number of boosting rounds
    max_depth : int
        Maximum tree depth
    learning_rate : float
        Step size shrinkage
    random_state : int
        Random seed
    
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
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_train : array
        Training features
    y_train : array
        Training target
    X_test : array
        Test features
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
    
    # Cross-validation on training set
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
    
    # Check for overfitting
    overfitting_gap = train_score - test_score
    if overfitting_gap > 0.2:
        print(f"    WARNING: Overfitting detected (gap={overfitting_gap:.3f})")
    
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
    
    Parameters:
    -----------
    X_train : array
        Training features
    y_train : array
        Training target
    X_test : array
        Test features
    y_test : array
        Test target
    position_group : str
        'forwards' or 'backs'
    random_state : int
        Random seed
    
    Returns:
    --------
    tuple
        (models_dict, metrics_list)
    """
    print(f"\n{'='*60}")
    print(f"TRAINING MODELS: {position_group.upper()}")
    print(f"{'='*60}")
    print(f"Train samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    models = {}
    metrics = []
    
    # 1. Linear Regression
    print("\n[1/4] Training Linear Regression...")
    models['linear'] = train_linear_regression(X_train, y_train, random_state)
    metrics.append(evaluate_model(
        models['linear'], X_train, y_train, X_test, y_test, 
        'Linear Regression'
    ))
    
    # 2. Ridge Regression
    print("\n[2/4] Training Ridge Regression...")
    models['ridge'] = train_ridge_regression(X_train, y_train, alpha=1.0, random_state=random_state)
    metrics.append(evaluate_model(
        models['ridge'], X_train, y_train, X_test, y_test, 
        'Ridge Regression'
    ))
    
    # 3. Random Forest
    print("\n[3/4] Training Random Forest...")
    models['rf'] = train_random_forest(
        X_train, y_train, 
        n_estimators=100, 
        random_state=random_state
    )
    metrics.append(evaluate_model(
        models['rf'], X_train, y_train, X_test, y_test, 
        'Random Forest'
    ))
    
    # 4. XGBoost
    print("\n[4/4] Training XGBoost...")
    models['xgb'] = train_xgboost(
        X_train, y_train, 
        n_estimators=100, 
        max_depth=5, 
        learning_rate=0.1, 
        random_state=random_state
    )
    metrics.append(evaluate_model(
        models['xgb'], X_train, y_train, X_test, y_test, 
        'XGBoost'
    ))
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY: {position_group.upper()}")
    print(f"{'='*60}")
    for m in metrics:
        print(f"{m['model_name']:20s} Test R²: {m['test_r2']:.3f}  CV R²: {m['cv_r2_mean']:.3f}")
    
    # Best model
    best_model = max(metrics, key=lambda x: x['test_r2'])
    print(f"\n Best model: {best_model['model_name']} (Test R²={best_model['test_r2']:.3f})")
    
    return models, metrics