import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
import time

from src.data_loader import load_and_split_data, load_raw_data, clean_data
from src.feature_engineering import engineer_features, split_by_position_group, get_group_features

print("="*80)
print("RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
print("="*80)
print("\nObjective: Optimize RF hyperparameters on Fold 2 for both position groups")
print("Method: GridSearchCV with 5-fold cross-validation")

# Load Fold 2
splits = load_and_split_data()
train_raw, test_raw = splits['fold2']
full_df = clean_data(load_raw_data())

train_df, test_df = engineer_features(train_raw, test_raw, full_df)
train_groups = split_by_position_group(train_df)
test_groups = split_by_position_group(test_df)

# Hyperparameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

print(f"\nParameter grid:")
for param, values in param_grid.items():
    print(f"  {param}: {values}")
print(f"\nTotal combinations: {np.prod([len(v) for v in param_grid.values()])}")

results = []

for group in ['forwards', 'backs']:
    print(f"\n{'='*80}")
    print(f"OPTIMIZING {group.upper()}")
    print(f"{'='*80}")
    
    train_group = train_groups[group]
    test_group = test_groups[group]
    
    # Get features
    all_features = get_group_features(train_group, group)
    
    # Feature selection to 12 (comme dans ton rapport)
    X_temp = train_group[all_features].values
    y_temp = train_group['points_per_80min'].values
    
    rf_selector = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_selector.fit(X_temp, y_temp)
    
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': rf_selector.feature_importances_
    }).sort_values('importance', ascending=False)
    
    selected_features = importance_df.head(12)['feature'].tolist()
    
    print(f"\nData prepared:")
    print(f"  Train samples: {len(train_group)}")
    print(f"  Test samples: {len(test_group)}")
    print(f"  Features: {len(selected_features)}")
    print(f"  Ratio: {len(train_group) / len(selected_features):.2f}")
    
    X_train = train_group[selected_features].values
    X_test = test_group[selected_features].values
    y_train = train_group['points_per_80min'].values
    y_test = test_group['points_per_80min'].values
    
    # BASELINE (default params)
    print(f"\n[BASELINE] Training with default parameters...")
    rf_baseline = RandomForestRegressor(
        n_estimators=100, 
        max_depth=None,
        random_state=42, 
        n_jobs=-1
    )
    rf_baseline.fit(X_train, y_train)
    
    baseline_cv = cross_val_score(rf_baseline, X_train, y_train, cv=5, scoring='r2', n_jobs=-1).mean()
    baseline_test = rf_baseline.score(X_test, y_test)
    
    print(f"  CV R²: {baseline_cv:.3f}")
    print(f"  Test R²: {baseline_test:.3f}")
    
    # GRID SEARCH
    print(f"\n[GRID SEARCH] Searching best hyperparameters...")
    print(f"  This may take 2-5 minutes...")
    
    start_time = time.time()
    
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    elapsed = time.time() - start_time
    
    print(f"  ✓ Search completed in {elapsed:.1f}s")
    print(f"\nBest parameters found:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    
    # OPTIMIZED MODEL
    rf_optimized = grid_search.best_estimator_
    
    optimized_cv = grid_search.best_score_
    optimized_test = rf_optimized.score(X_test, y_test)
    
    y_pred_test = rf_optimized.predict(X_test)
    optimized_mae = mean_absolute_error(y_test, y_pred_test)
    
    print(f"\n[OPTIMIZED] Performance:")
    print(f"  CV R²: {optimized_cv:.3f}")
    print(f"  Test R²: {optimized_test:.3f}")
    print(f"  Test MAE: {optimized_mae:.3f}")
    
    # IMPROVEMENT
    cv_improvement = optimized_cv - baseline_cv
    test_improvement = optimized_test - baseline_test
    
    print(f"\n[IMPROVEMENT]")
    print(f"  CV R²: {cv_improvement:+.3f} ({cv_improvement/abs(baseline_cv)*100:+.1f}%)")
    print(f"  Test R²: {test_improvement:+.3f} ({test_improvement/baseline_test*100:+.1f}%)")
    
    results.append({
        'Group': group,
        'Train_samples': len(train_group),
        'Features': len(selected_features),
        'Baseline_CV_R2': baseline_cv,
        'Baseline_Test_R2': baseline_test,
        'Optimized_CV_R2': optimized_cv,
        'Optimized_Test_R2': optimized_test,
        'Optimized_MAE': optimized_mae,
        'CV_Improvement': cv_improvement,
        'Test_Improvement': test_improvement,
        'Best_params': str(grid_search.best_params_)
    })

# Summary table
print(f"\n{'='*80}")
print("OPTIMIZATION SUMMARY")
print(f"{'='*80}")

results_df = pd.DataFrame(results)
print("\n" + results_df[['Group', 'Baseline_CV_R2', 'Optimized_CV_R2', 'CV_Improvement', 
                          'Baseline_Test_R2', 'Optimized_Test_R2', 'Test_Improvement']].to_string(index=False))

print("\n\nBest hyperparameters:")
for _, row in results_df.iterrows():
    print(f"\n{row['Group'].upper()}:")
    print(f"  {row['Best_params']}")

# Save
results_df.to_csv('rf_optimization_results.csv', index=False)
print(f"\n✓ Results saved to: rf_optimization_results.csv")

print("\n" + "="*80)
print("OPTIMIZATION COMPLETE")
print("="*80)