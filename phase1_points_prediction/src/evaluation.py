"""
Model evaluation and metrics calculation for rugby predictions.

Functions for computing performance metrics (R², MAE, RMSE) 
and cross-validation for regression models.
"""

import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name, cv_folds=5):
    """
    Evaluate regression model and print results.
    
    Args:
        model: Trained scikit-learn model
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        model_name: Name of the model (for display)
        cv_folds: Number of cross-validation folds
        
    Returns:
        dict: Dictionary with all metrics
    """
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, 
                                scoring='r2', n_jobs=-1)
    cv_r2_mean = cv_scores.mean()
    cv_r2_std = cv_scores.std()
    
    # Print results
    print(f"\n{'='*60}")
    print(f"{model_name.upper()} - EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"\nTraining Set:")
    print(f"  R²: {train_r2:.3f}")
    print(f"  MAE: {train_mae:.3f}")
    print(f"  RMSE: {train_rmse:.3f}")
    print(f"\nTest Set:")
    print(f"  R²: {test_r2:.3f}")
    print(f"  MAE: {test_mae:.3f}")
    print(f"  RMSE: {test_rmse:.3f}")
    print(f"\nCross-Validation ({cv_folds}-fold):")
    print(f"  Mean R²: {cv_r2_mean:.3f} ± {cv_r2_std:.3f}")
    
    # Overfitting warning
    if train_r2 - test_r2 > 0.2:
        print(f"\n⚠️  WARNING: Potential overfitting detected (gap = {train_r2 - test_r2:.3f})")
    
    # Return metrics dictionary
    return {
        'model_name': model_name,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'cv_r2_mean': cv_r2_mean,
        'cv_r2_std': cv_r2_std,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'overfitting_gap': train_r2 - test_r2
    }


def compare_models(metrics_list):
    """
    Compare multiple models and identify the best one.
    
    Args:
        metrics_list: List of metrics dictionaries from evaluate_model()
        
    Returns:
        dict: Best model metrics
    """
    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}")
    print(f"\n{'Model':<20} {'Test R²':<10} {'CV R²':<12} {'Test MAE':<10}")
    print("-" * 60)
    
    best_model = None
    best_r2 = -np.inf
    
    for metrics in metrics_list:
        print(f"{metrics['model_name']:<20} {metrics['test_r2']:<10.3f} "
              f"{metrics['cv_r2_mean']:<12.3f} {metrics['test_mae']:<10.3f}")
        
        if metrics['test_r2'] > best_r2:
            best_r2 = metrics['test_r2']
            best_model = metrics
    
    print("-" * 60)
    print(f"\n🏆 Best Model: {best_model['model_name']} (Test R² = {best_model['test_r2']:.3f})")
    
    return best_model


def calculate_residuals(y_true, y_pred):
    """
    Calculate residuals for diagnostic analysis.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        
    Returns:
        dict: Residuals statistics
    """
    residuals = y_true - y_pred
    
    return {
        'residuals': residuals,
        'mean': np.mean(residuals),
        'std': np.std(residuals),
        'min': np.min(residuals),
        'max': np.max(residuals)
    }


if __name__ == "__main__":
    print("Evaluation module loaded successfully.")
    print("Available functions:")
    print("  - evaluate_model()")
    print("  - compare_models()")
    print("  - calculate_residuals()")