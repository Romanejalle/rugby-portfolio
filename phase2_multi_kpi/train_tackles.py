"""
Phase 2 - Tackles Prediction Training Pipeline
===============================================

Train Random Forest models to predict tackles_per_match for forwards and backs.

Outputs:
- Trained models saved to results/models/
- Performance metrics saved to results/metrics/
- Feature importance saved to results/metrics/

Author: Romane Jalle
Date: January 2026
"""

import sys
sys.path.insert(0, '.')

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

from src.data_loader import load_and_split_data, load_raw_data, clean_data
from src.feature_engineering import engineer_features, split_by_position_group, get_group_features
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Directories
MODELS_DIR = Path('results/models')
METRICS_DIR = Path('results/metrics')
MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("PHASE 2 - TACKLES PREDICTION TRAINING PIPELINE")
print("="*80)
print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Models will be saved to: {MODELS_DIR}")
print(f"Metrics will be saved to: {METRICS_DIR}")

# ============================================================================
# STEP 1: Load and prepare data
# ============================================================================

print("\n" + "="*80)
print("STEP 1: DATA LOADING AND FEATURE ENGINEERING")
print("="*80)

splits = load_and_split_data()
train_raw, test_raw = splits['fold2']
full_df = clean_data(load_raw_data())

print("\nEngineering features for tackles...")
train_df, test_df = engineer_features(train_raw, test_raw, full_df, target='tackles')

train_groups = split_by_position_group(train_df)
test_groups = split_by_position_group(test_df)

print(f"\n✓ Data prepared:")
print(f"  Forwards: {len(train_groups['forwards'])} train, {len(test_groups['forwards'])} test")
print(f"  Backs: {len(train_groups['backs'])} train, {len(test_groups['backs'])} test")

# ============================================================================
# STEP 2: Train models for both position groups
# ============================================================================

print("\n" + "="*80)
print("STEP 2: MODEL TRAINING")
print("="*80)

# Hyperparameters (can be tuned later)
HYPERPARAMS = {
    'forwards': {
        'n_estimators': 200,
        'max_depth': 5,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': 42,
        'n_jobs': -1
    },
    'backs': {
        'n_estimators': 100,
        'max_depth': 5,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': 42,
        'n_jobs': -1
    }
}

results = {}

for group in ['forwards', 'backs']:
    print(f"\n{'='*80}")
    print(f"TRAINING {group.upper()}")
    print(f"{'='*80}")
    
    train_group = train_groups[group]
    test_group = test_groups[group]
    
    # Feature selection (top 12 by importance)
    all_features = get_group_features(train_group, group)
    
    print(f"\n[1/5] Feature selection...")
    X_temp = train_group[all_features].values
    y_temp = train_group['tackles_per_match'].values
    
    rf_selector = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_selector.fit(X_temp, y_temp)
    
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': rf_selector.feature_importances_
    }).sort_values('importance', ascending=False)
    
    selected_features = importance_df.head(12)['feature'].tolist()
    
    print(f"  Selected {len(selected_features)} features")
    print(f"  Ratio: {len(train_group) / len(selected_features):.2f} samples/feature")
    
    # Prepare data
    X_train = train_group[selected_features].values
    X_test = test_group[selected_features].values
    y_train = train_group['tackles_per_match'].values
    y_test = test_group['tackles_per_match'].values
    
    print(f"  Target mean: {y_train.mean():.2f} tackles/match")
    print(f"  Target std: {y_train.std():.2f}")
    
    # Train Random Forest
    print(f"\n[2/5] Training Random Forest...")
    rf = RandomForestRegressor(**HYPERPARAMS[group])
    rf.fit(X_train, y_train)
    print(f"  ✓ Model trained")
    
    # Cross-validation
    print(f"\n[3/5] Cross-validation (5-fold)...")
    cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
    cv_r2_mean = cv_scores.mean()
    cv_r2_std = cv_scores.std()
    print(f"  CV R²: {cv_r2_mean:.3f} ± {cv_r2_std:.3f}")
    
    # Predictions
    print(f"\n[4/5] Evaluating on test set...")
    y_pred_train = rf.predict(X_train)
    y_pred_test = rf.predict(X_test)
    
    # Metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    print(f"  Train R²: {train_r2:.3f}")
    print(f"  Test R²: {test_r2:.3f}")
    print(f"  Test MAE: {test_mae:.3f} tackles/match")
    
    # Interpretation
    if group == 'backs' and test_r2 < 0.3:
        print(f"\n    Note: Low R² for backs is expected (defensive role is secondary)")
    
    # Save model
    print(f"\n[5/5] Saving model and metadata...")
    model_path = MODELS_DIR / f'rf_tackles_{group}_fold2.joblib'
    joblib.dump(rf, model_path)
    print(f"  ✓ Model saved: {model_path}")
    
    # Save feature list
    features_path = METRICS_DIR / f'selected_features_tackles_{group}.json'
    with open(features_path, 'w') as f:
        json.dump(selected_features, f, indent=2)
    print(f"  ✓ Features saved: {features_path}")
    
    # Save feature importance
    importance_path = METRICS_DIR / f'feature_importance_tackles_{group}.csv'
    importance_df.head(12).to_csv(importance_path, index=False)
    print(f"  ✓ Importance saved: {importance_path}")
    
    # Store results
    results[group] = {
        'model': rf,
        'features': selected_features,
        'hyperparameters': HYPERPARAMS[group],
        'metrics': {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'cv_r2_mean': cv_r2_mean,
            'cv_r2_std': cv_r2_std,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'n_features': len(selected_features),
            'target_mean': y_train.mean(),
            'target_std': y_train.std()
        },
        'predictions': {
            'y_test': y_test.tolist(),
            'y_pred_test': y_pred_test.tolist()
        }
    }

# ============================================================================
# STEP 3: Save comprehensive metrics
# ============================================================================

print("\n" + "="*80)
print("STEP 3: SAVING COMPREHENSIVE METRICS")
print("="*80)

# Summary metrics table
summary_data = []
for group in ['forwards', 'backs']:
    m = results[group]['metrics']
    summary_data.append({
        'Group': group,
        'Train_R2': m['train_r2'],
        'Test_R2': m['test_r2'],
        'CV_R2_mean': m['cv_r2_mean'],
        'CV_R2_std': m['cv_r2_std'],
        'Test_MAE': m['test_mae'],
        'Test_RMSE': m['test_rmse'],
        'Train_samples': m['train_samples'],
        'Test_samples': m['test_samples'],
        'N_features': m['n_features'],
        'Target_mean': m['target_mean'],
        'Target_std': m['target_std']
    })

summary_df = pd.DataFrame(summary_data)
summary_path = METRICS_DIR / 'tackles_final_metrics.csv'
summary_df.to_csv(summary_path, index=False)
print(f"\n✓ Summary metrics saved: {summary_path}")

# Detailed report
report = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'phase': 'Phase 2 - Tackles Prediction',
    'kpi': 'tackles_per_match',
    'fold': 'Fold 2',
    'train_seasons': ['2022-2023', '2023-2024'],
    'test_season': '2024-2025',
    'forwards': {
        'metrics': results['forwards']['metrics'],
        'hyperparameters': results['forwards']['hyperparameters'],
        'features': results['forwards']['features']
    },
    'backs': {
        'metrics': results['backs']['metrics'],
        'hyperparameters': results['backs']['hyperparameters'],
        'features': results['backs']['features'],
        'note': 'Low R² expected - backs defensive role is secondary to attack'
    }
}

report_path = METRICS_DIR / 'tackles_training_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"✓ Detailed report saved: {report_path}")

# Save predictions
for group in ['forwards', 'backs']:
    pred_df = pd.DataFrame({
        'y_true': results[group]['predictions']['y_test'],
        'y_pred': results[group]['predictions']['y_pred_test']
    })
    pred_path = METRICS_DIR / f'predictions_tackles_{group}_fold2.csv'
    pred_df.to_csv(pred_path, index=False)
    print(f"✓ Predictions saved: {pred_path}")

# ============================================================================
# STEP 4: Final summary
# ============================================================================

print("\n" + "="*80)
print("FINAL SUMMARY - TACKLES PREDICTION")
print("="*80)

print("\n" + summary_df.to_string(index=False))

print("\n" + "="*80)
print("TACKLES TRAINING COMPLETE")
print("="*80)

print("\nFiles generated:")
print(f"  Models: {MODELS_DIR}/")
print(f"    - rf_tackles_forwards_fold2.joblib")
print(f"    - rf_tackles_backs_fold2.joblib")
print(f"\n  Metrics: {METRICS_DIR}/")
print(f"    - tackles_final_metrics.csv")
print(f"    - tackles_training_report.json")
print(f"    - selected_features_tackles_forwards.json")
print(f"    - selected_features_tackles_backs.json")
print(f"    - feature_importance_tackles_forwards.csv")
print(f"    - feature_importance_tackles_backs.csv")
print(f"    - predictions_tackles_forwards_fold2.csv")
print(f"    - predictions_tackles_backs_fold2.csv")

print("\n Tackles models trained and saved successfully!")
print("Next: python train_meters.py")