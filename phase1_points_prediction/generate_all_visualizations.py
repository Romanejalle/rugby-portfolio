"""
Generate ALL visualizations for Phase 1 - Points Prediction
Runs the complete pipeline and creates all figures.
"""

import sys
sys.path.insert(0, '.')

from src.data_loader import load_and_split_data, load_raw_data, clean_data
from src.feature_engineering import engineer_features, split_by_position_group, get_group_features
from src.models import train_all_models
from src.visualization import *
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import numpy as np

print("="*80)
print("GENERATING ALL VISUALIZATIONS - PHASE 1")
print("="*80)

# ============================================================================
# STEP 1: Load data and train models
# ============================================================================

print("\n[1/7] Loading data and training models...")

splits = load_and_split_data()
train_raw, test_raw = splits['fold2']
full_df = clean_data(load_raw_data())

train_df, test_df = engineer_features(train_raw, test_raw, full_df)
train_groups = split_by_position_group(train_df)
test_groups = split_by_position_group(test_df)

# Train models for both groups
models_results = {}

for group in ['forwards', 'backs']:
    train_group = train_groups[group]
    test_group = test_groups[group]
    
    # Feature selection (12 features)
    all_features = get_group_features(train_group, group)
    X_temp = train_group[all_features].values
    y_temp = train_group['points_per_80min'].values
    
    rf_selector = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_selector.fit(X_temp, y_temp)
    
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': rf_selector.feature_importances_
    }).sort_values('importance', ascending=False)
    
    selected_features = importance_df.head(12)['feature'].tolist()
    
    X_train = train_group[selected_features].values
    X_test = test_group[selected_features].values
    y_train = train_group['points_per_80min'].values
    y_test = test_group['points_per_80min'].values
    
    # Train Random Forest (optimized params from earlier)
    if group == 'forwards':
        rf = RandomForestRegressor(n_estimators=200, max_depth=5, 
                                   min_samples_split=2, min_samples_leaf=1,
                                   random_state=42, n_jobs=-1)
    else:
        rf = RandomForestRegressor(n_estimators=50, max_depth=None, 
                                   min_samples_split=5, min_samples_leaf=1,
                                   random_state=42, n_jobs=-1)
    
    rf.fit(X_train, y_train)
    
    # Get predictions
    y_pred_test = rf.predict(X_test)
    
    # Calculate metrics
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import r2_score, mean_absolute_error
    
    test_r2 = r2_score(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
    cv_r2 = cv_scores.mean()
    
    # Store results
    models_results[group] = {
        'model': rf,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred_test': y_pred_test,
        'test_r2': test_r2,
        'test_mae': test_mae,
        'cv_r2': cv_r2,
        'features': selected_features,
        'importance': dict(zip(selected_features, rf.feature_importances_))
    }

print("✓ Models trained")

# ============================================================================
# STEP 2: Model comparison data (all 4 models)
# ============================================================================

print("\n[2/7] Creating model comparison chart...")

comparison_data = []

for group in ['forwards', 'backs']:
    train_group = train_groups[group]
    test_group = test_groups[group]
    
    all_features = get_group_features(train_group, group)
    X_temp = train_group[all_features].values
    y_temp = train_group['points_per_80min'].values
    
    rf_selector = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_selector.fit(X_temp, y_temp)
    
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': rf_selector.feature_importances_
    }).sort_values('importance', ascending=False)
    
    selected_features = importance_df.head(12)['feature'].tolist()
    
    X_train = train_group[selected_features].values
    X_test = test_group[selected_features].values
    y_train = train_group['points_per_80min'].values
    y_test = test_group['points_per_80min'].values
    
    models_dict, metrics = train_all_models(X_train, y_train, X_test, y_test, group)
    
    for m in metrics:
        comparison_data.append({
            'Group': group,
            'Model': m['model_name'],
            'Test_R2': m['test_r2'],
            'CV_R2': m.get('cv_r2_mean', 0)
        })

comparison_df = pd.DataFrame(comparison_data)
plot_model_comparison(comparison_df)

# ============================================================================
# STEP 3: Predictions vs Actual
# ============================================================================

print("\n[3/7] Creating predictions vs actual plots...")

for group in ['forwards', 'backs']:
    results = models_results[group]
    plot_predictions_vs_actual(
        results['y_test'], 
        results['y_pred_test'],
        group,
        results['test_r2'],
        results['test_mae']
    )

# ============================================================================
# STEP 4: Residuals Analysis
# ============================================================================

print("\n[4/7] Creating residuals analysis plots...")

for group in ['forwards', 'backs']:
    results = models_results[group]
    plot_residuals_analysis(
        results['y_test'],
        results['y_pred_test'],
        group
    )

# ============================================================================
# STEP 5: Feature Importance
# ============================================================================

print("\n[5/7] Creating feature importance plots...")

for group in ['forwards', 'backs']:
    results = models_results[group]
    plot_feature_importance(results['importance'], group, top_n=12)

# ============================================================================
# STEP 6: Fold Comparison
# ============================================================================

print("\n[6/7] Creating fold comparison plot...")

# Load fold comparison results
fold_comparison_df = pd.read_csv('fold_comparison_results.csv')
plot_fold_comparison(fold_comparison_df)

# ============================================================================
# STEP 7: Error Distribution
# ============================================================================

print("\n[7/7] Creating error distribution plot...")

forwards_errors = models_results['forwards']['y_test'] - models_results['forwards']['y_pred_test']
backs_errors = models_results['backs']['y_test'] - models_results['backs']['y_pred_test']

plot_error_distribution(forwards_errors, backs_errors)

# ============================================================================
# STEP 8: Summary Dashboard
# ============================================================================

print("\n[8/8] Creating summary dashboard...")

forwards_summary = {
    'test_r2': models_results['forwards']['test_r2'],
    'cv_r2': models_results['forwards']['cv_r2'],
    'mae': models_results['forwards']['test_mae'],
    'n': len(models_results['forwards']['y_test'])
}

backs_summary = {
    'test_r2': models_results['backs']['test_r2'],
    'cv_r2': models_results['backs']['cv_r2'],
    'mae': models_results['backs']['test_mae'],
    'n': len(models_results['backs']['y_test'])
}

plot_summary_dashboard(forwards_summary, backs_summary)

# ============================================================================
# DONE
# ============================================================================

print("\n" + "="*80)
print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
print("="*80)
print(f"\nGenerated {8} high-quality figures:")
print("  1. model_comparison.png")
print("  2. predictions_vs_actual_forwards.png")
print("  3. predictions_vs_actual_backs.png")
print("  4. residuals_analysis_forwards.png")
print("  5. residuals_analysis_backs.png")
print("  6. feature_importance_forwards.png")
print("  7. feature_importance_backs.png")
print("  8. fold_comparison.png")
print("  9. error_distribution.png")
print(" 10. phase1_summary_dashboard.png")
print(f"\nLocation: results/figures/")
print("\n✓ Ready for master thesis report!")