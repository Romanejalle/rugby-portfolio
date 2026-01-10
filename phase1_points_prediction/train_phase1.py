"""
Phase 1 - Points Prediction Training Pipeline
=============================================

Complete pipeline.
Compares 4 algorithms, applies feature selection, saves best models.

"""

import sys
sys.path.insert(0, 'src')

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

from src.data_loader import load_and_split_data, load_raw_data, clean_data
from src.feature_engineering import engineer_features, split_by_position_group, get_group_features
from src.models import train_all_models
from sklearn.ensemble import RandomForestRegressor

# Directories
MODELS_DIR = Path('results/models')
METRICS_DIR = Path('results/metrics')
FIGURES_DIR = Path('results/figures')
MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("PHASE 1 - POINTS PREDICTION TRAINING PIPELINE")
print("="*80)
print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Models will be saved to: {MODELS_DIR}")
print(f"Metrics will be saved to: {METRICS_DIR}")

print("\nFollowing Workshop 11 best practices:")
print("  - Feature scaling (slide 25)")
print("  - Overfitting prevention (slides 32-33)")
print("  - Model comparison (4 algorithms)")
print("  - Reproducibility (random_state=42)")

# ============================================================================
# STEP 1: Load and prepare data
# ============================================================================

print("\n" + "="*80)
print("STEP 1: DATA LOADING AND FEATURE ENGINEERING")
print("="*80)

splits = load_and_split_data()
train_raw, test_raw = splits['fold2']
full_df = clean_data(load_raw_data())

print("\nEngineering features...")
train_df, test_df = engineer_features(train_raw, test_raw, full_df)
train_groups = split_by_position_group(train_df)
test_groups = split_by_position_group(test_df)

target_col = 'points_per_80min'

print(f"\n✓ Data prepared:")
print(f"  Forwards: {len(train_groups['forwards'])} train, {len(test_groups['forwards'])} test")
print(f"  Backs: {len(train_groups['backs'])} train, {len(test_groups['backs'])} test")

# Store all results
all_results = {}

# ============================================================================
# STEP 2: Train and optimize models for each position group
# ============================================================================

print("\n" + "="*80)
print("STEP 2: MODEL TRAINING, COMPARISON, AND OPTIMIZATION")
print("="*80)

for group in ['forwards', 'backs']:
    print(f"\n{'='*80}")
    print(f"TRAINING {group.upper()}")
    print(f"{'='*80}")
    
    train_group = train_groups[group]
    test_group = test_groups[group]
    
    # Get all features
    all_features = get_group_features(train_group, group)
    
    # Prepare data with ALL features
    X_train_full = train_group[all_features].values
    X_test_full = test_group[all_features].values
    y_train = train_group[target_col].values
    y_test = test_group[target_col].values
    
    # Store player info
    test_player_names = test_group['player_name'].values
    test_seasons = test_group['season'].values
    
    print(f"\n[PHASE 2.1] Initial dataset (all features):")
    print(f"  Train: {X_train_full.shape[0]} samples, {X_train_full.shape[1]} features")
    print(f"  Test: {X_test_full.shape[0]} samples")
    print(f"  Ratio samples/features: {X_train_full.shape[0] / X_train_full.shape[1]:.2f}")
    
    # ====================================================================
    # PHASE 2.1: Compare all 4 models with ALL features
    # ====================================================================
    
    print(f"\n[PHASE 2.1] Comparing 4 models with all {X_train_full.shape[1]} features...")
    
    models_full, metrics_full, scaler_full = train_all_models(
        X_train_full, y_train, X_test_full, y_test,
        position_group=group,
        random_state=42
    )
    
    # Identify best model based on Test R²
    best_metric_full = max(metrics_full, key=lambda x: x['test_r2'])
    best_model_name = best_metric_full['model_name']
    best_model_key = {
        'Linear Regression': 'linear',
        'Ridge Regression': 'ridge',
        'Random Forest': 'rf',
        'XGBoost': 'xgb'
    }[best_model_name]
    best_model_full = models_full[best_model_key]
    
    print(f"\n{'='*60}")
    print(f"INITIAL BEST MODEL: {best_model_name}")
    print(f"{'='*60}")
    print(f"  Test R²: {best_metric_full['test_r2']:.3f}")
    print(f"  CV R²: {best_metric_full['cv_r2_mean']:.3f} (±{best_metric_full['cv_r2_std']:.3f})")
    print(f"  Overfitting gap: {best_metric_full['overfitting_gap']:.3f}")
    
    # ====================================================================
    # PHASE 2.2: Feature Selection using Random Forest importance
    # ====================================================================
    
    print(f"\n[PHASE 2.2] Feature selection to improve model stability...")
    
    # Target ratio ~5.5
    target_ratio = 5.5
    n_features_optimal = max(10, min(20, int(X_train_full.shape[0] / target_ratio)))
    
    print(f"  Target samples/features ratio: {target_ratio}")
    print(f"  Optimal number of features: {n_features_optimal}")
    
    # Use Random Forest for feature importance (more reliable)
    print(f"\n  Using Random Forest for feature importance calculation...")
    rf_for_importance = RandomForestRegressor(
        n_estimators=100, 
        max_depth=5, 
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42, 
        n_jobs=-1
    )
    X_train_scaled_full = scaler_full.transform(X_train_full)
    rf_for_importance.fit(X_train_scaled_full, y_train)
    importances = rf_for_importance.feature_importances_
    
    importance_df = pd.DataFrame({
        'feature': all_features,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    selected_features = importance_df.head(n_features_optimal)['feature'].tolist()
    
    print(f"\n  Selected {len(selected_features)} most important features:")
    print(f"  New ratio: {X_train_full.shape[0]} / {len(selected_features)} = {X_train_full.shape[0] / len(selected_features):.2f}")
    
    print(f"\n  Top 10 features:")
    for idx, row in importance_df.head(10).iterrows():
        print(f"    {row['feature']:<40} {row['importance']:.4f}")
    
    # ====================================================================
    # PHASE 2.3: Retrain ALL models with selected features
    # ====================================================================
    
    print(f"\n[PHASE 2.3] Retraining all models with {len(selected_features)} selected features...")
    
    X_train_selected = train_group[selected_features].values
    X_test_selected = test_group[selected_features].values
    
    models_optimized, metrics_optimized, scaler_optimized = train_all_models(
        X_train_selected, y_train, X_test_selected, y_test,
        position_group=group,
        random_state=42
    )
    
    # Find best model after optimization
    best_metric_optimized = max(metrics_optimized, key=lambda x: x['test_r2'])
    best_model_name_opt = best_metric_optimized['model_name']
    best_model_key_opt = {
        'Linear Regression': 'linear',
        'Ridge Regression': 'ridge',
        'Random Forest': 'rf',
        'XGBoost': 'xgb'
    }[best_model_name_opt]
    best_model_optimized = models_optimized[best_model_key_opt]
    
    # ====================================================================
    # PHASE 2.4: Compare and decide - KEEP BEST TEST R²
    # ====================================================================
    
    print(f"\n{'='*60}")
    print(f"OPTIMIZATION RESULTS FOR {group.upper()}")
    print(f"{'='*60}")
    print(f"\nBEFORE feature selection ({X_train_full.shape[1]} features):")
    print(f"  Best Model: {best_model_name}")
    print(f"  Test R²: {best_metric_full['test_r2']:.3f}")
    print(f"  CV R²: {best_metric_full['cv_r2_mean']:.3f} (±{best_metric_full['cv_r2_std']:.3f})")
    print(f"  Overfitting gap: {best_metric_full['overfitting_gap']:.3f}")
    
    print(f"\nAFTER feature selection ({len(selected_features)} features):")
    print(f"  Best Model: {best_model_name_opt}")
    print(f"  Test R²: {best_metric_optimized['test_r2']:.3f}")
    print(f"  CV R²: {best_metric_optimized['cv_r2_mean']:.3f} (±{best_metric_optimized['cv_r2_std']:.3f})")
    print(f"  Overfitting gap: {best_metric_optimized['overfitting_gap']:.3f}")
    
    # DECISION LOGIC: Keep optimized only if Test R² doesn't drop more than 15%
    test_r2_drop = best_metric_full['test_r2'] - best_metric_optimized['test_r2']
    cv_r2_improvement = best_metric_optimized['cv_r2_mean'] - best_metric_full['cv_r2_mean']
    test_r2_drop_percent = test_r2_drop / max(0.01, abs(best_metric_full['test_r2']))
    
    print(f"\n  Analysis:")
    print(f"    Test R² change: {-test_r2_drop:+.3f} ({-test_r2_drop_percent*100:+.1f}%)")
    print(f"    CV R² change: {cv_r2_improvement:+.3f}")
    
    # Keep optimized only if Test R² drop is acceptable (<15%)
    keep_optimized = (test_r2_drop_percent < 0.15)
    
    if keep_optimized:
        print(f"\n✓ KEEPING OPTIMIZED MODEL (Test R² drop acceptable: {test_r2_drop_percent*100:.1f}%)")
        final_model = best_model_optimized
        final_scaler = scaler_optimized
        final_features = selected_features
        final_metrics = best_metric_optimized
        final_all_metrics = metrics_optimized
        final_model_name = best_model_name_opt
        model_version = "optimized"
    else:
        print(f"\n✓ KEEPING FULL MODEL (Test R² drop too large: {test_r2_drop_percent*100:.1f}%)")
        final_model = best_model_full
        final_scaler = scaler_full
        final_features = all_features
        final_metrics = best_metric_full
        final_all_metrics = metrics_full
        final_model_name = best_model_name
        model_version = "full"
    
    # Get predictions with final model
    X_train_final = train_group[final_features].values
    X_test_final = test_group[final_features].values
    X_train_scaled = final_scaler.transform(X_train_final)
    X_test_scaled = final_scaler.transform(X_test_final)
    y_pred_train = np.clip(final_model.predict(X_train_scaled), 0, None)
    y_pred_test = np.clip(final_model.predict(X_test_scaled), 0, None)
    
    # Feature importance for final model
    if model_version == "optimized":
        final_importance_df = importance_df[importance_df['feature'].isin(final_features)].copy()
    else:
        final_importance_df = importance_df.copy()
    
    # Store results
    all_results[group] = {
        'best_model_name': final_model_name,
        'model_version': model_version,
        'final_model': final_model,
        'scaler': final_scaler,
        'features': final_features,
        'n_features_initial': X_train_full.shape[1],
        'n_features_final': len(final_features),
        'feature_importance': final_importance_df,
        'metrics_initial': best_metric_full,
        'metrics_optimized': best_metric_optimized,
        'metrics_final': final_metrics,
        'all_metrics_comparison': final_all_metrics,
        'predictions': {
            'player_names': test_player_names.tolist(),
            'seasons': test_seasons.tolist(),
            'y_train': y_train.tolist(),
            'y_pred_train': y_pred_train.tolist(),
            'y_test': y_test.tolist(),
            'y_pred_test': y_pred_test.tolist()
        }
    }
    
    print(f"\n✓ {group.upper()} training complete")
    print(f"  Final model: {final_model_name} ({model_version} version)")
    print(f"  Features: {len(final_features)}")
    print(f"  Final Test R²: {final_metrics['test_r2']:.3f}")
    print(f"  Final CV R²: {final_metrics['cv_r2_mean']:.3f}")

# ============================================================================
# STEP 3: Save models and metadata
# ============================================================================

print("\n" + "="*80)
print("STEP 3: SAVING MODELS AND METADATA")
print("="*80)

for group in ['forwards', 'backs']:
    print(f"\nSaving {group}...")
    
    # Save model
    model_path = MODELS_DIR / f'best_model_{group}_fold2.joblib'
    joblib.dump(all_results[group]['final_model'], model_path)
    print(f"  ✓ Model saved: {model_path}")
    
    # Save scaler
    scaler_path = MODELS_DIR / f'scaler_{group}_fold2.joblib'
    joblib.dump(all_results[group]['scaler'], scaler_path)
    print(f"  ✓ Scaler saved: {scaler_path}")
    
    # Save features
    features_path = METRICS_DIR / f'features_{group}.json'
    with open(features_path, 'w') as f:
        json.dump(all_results[group]['features'], f, indent=2)
    print(f"  ✓ Features saved: {features_path}")
    
    # Save feature importance
    importance_path = METRICS_DIR / f'feature_importance_{group}.csv'
    all_results[group]['feature_importance'].to_csv(importance_path, index=False)
    print(f"  ✓ Feature importance saved: {importance_path}")
    
    # Save model comparison
    comparison_path = METRICS_DIR / f'model_comparison_{group}.csv'
    comparison_df = pd.DataFrame(all_results[group]['all_metrics_comparison'])
    comparison_df.to_csv(comparison_path, index=False)
    print(f"  ✓ Model comparison (4 models) saved: {comparison_path}")
    
    # Save optimization report
    optimization_report = {
        'group': group,
        'initial_features': all_results[group]['n_features_initial'],
        'final_features': all_results[group]['n_features_final'],
        'model_version': all_results[group]['model_version'],
        'best_model_initial': all_results[group]['metrics_initial']['model_name'],
        'best_model_final': all_results[group]['best_model_name'],
        'metrics_before_optimization': {
            'model': all_results[group]['metrics_initial']['model_name'],
            'test_r2': all_results[group]['metrics_initial']['test_r2'],
            'cv_r2_mean': all_results[group]['metrics_initial']['cv_r2_mean'],
            'cv_r2_std': all_results[group]['metrics_initial']['cv_r2_std'],
            'overfitting_gap': all_results[group]['metrics_initial']['overfitting_gap']
        },
        'metrics_after_optimization': {
            'model': all_results[group]['metrics_optimized']['model_name'],
            'test_r2': all_results[group]['metrics_optimized']['test_r2'],
            'cv_r2_mean': all_results[group]['metrics_optimized']['cv_r2_mean'],
            'cv_r2_std': all_results[group]['metrics_optimized']['cv_r2_std'],
            'overfitting_gap': all_results[group]['metrics_optimized']['overfitting_gap']
        }
    }
    
    opt_path = METRICS_DIR / f'optimization_report_{group}.json'
    with open(opt_path, 'w') as f:
        json.dump(optimization_report, f, indent=2)
    print(f"  ✓ Optimization report saved: {opt_path}")

# ============================================================================
# STEP 4: Save comprehensive metrics
# ============================================================================

print("\n" + "="*80)
print("STEP 4: SAVING COMPREHENSIVE METRICS")
print("="*80)

# Summary table
summary_data = []
for group in ['forwards', 'backs']:
    m = all_results[group]['metrics_final']
    summary_data.append({
        'Group': group,
        'Best_Model': all_results[group]['best_model_name'],
        'Model_Version': all_results[group]['model_version'],
        'N_Features_Initial': all_results[group]['n_features_initial'],
        'N_Features_Final': all_results[group]['n_features_final'],
        'Train_R2': m['train_r2'],
        'Test_R2': m['test_r2'],
        'CV_R2_mean': m['cv_r2_mean'],
        'CV_R2_std': m['cv_r2_std'],
        'Test_MAE': m['test_mae'],
        'Test_RMSE': m['test_rmse'],
        'Overfitting_Gap': m['overfitting_gap']
    })

summary_df = pd.DataFrame(summary_data)
summary_path = METRICS_DIR / 'phase1_final_metrics.csv'
summary_df.to_csv(summary_path, index=False)
print(f"\n✓ Summary metrics saved: {summary_path}")

# Detailed report
report = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'phase': 'Phase 1 - Points Prediction',
    'fold': 'Fold 2',
    'train_seasons': ['2022-2023', '2023-2024'],
    'test_season': '2024-2025',
    'target': 'points_per_80min',
    'methodology': 'Walk-forward validation with feature selection',
    'forwards': {
        'best_model': all_results['forwards']['best_model_name'],
        'model_version': all_results['forwards']['model_version'],
        'n_features': all_results['forwards']['n_features_final'],
        'selected_features': all_results['forwards']['features'],
        'metrics_final': all_results['forwards']['metrics_final']
    },
    'backs': {
        'best_model': all_results['backs']['best_model_name'],
        'model_version': all_results['backs']['model_version'],
        'n_features': all_results['backs']['n_features_final'],
        'selected_features': all_results['backs']['features'],
        'metrics_final': all_results['backs']['metrics_final']
    }
}

report_path = METRICS_DIR / 'phase1_training_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"✓ Detailed report saved: {report_path}")

# Predictions
for group in ['forwards', 'backs']:
    pred_df = pd.DataFrame({
        'player_name': all_results[group]['predictions']['player_names'],
        'season': all_results[group]['predictions']['seasons'],
        'y_true': all_results[group]['predictions']['y_test'],
        'y_pred': all_results[group]['predictions']['y_pred_test'],
        'error': np.array(all_results[group]['predictions']['y_test']) - np.array(all_results[group]['predictions']['y_pred_test']),
        'abs_error': np.abs(np.array(all_results[group]['predictions']['y_test']) - np.array(all_results[group]['predictions']['y_pred_test']))
    })
    pred_path = METRICS_DIR / f'predictions_{group}_fold2.csv'
    pred_df.to_csv(pred_path, index=False)
    print(f"✓ Predictions saved: {pred_path}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("FINAL SUMMARY")
print("="*80)

print("\n" + summary_df.to_string(index=False))

print("\n" + "="*80)
print("PHASE 1 TRAINING COMPLETE")
print("="*80)

print("\nFiles generated:")
print(f"\nModels ({MODELS_DIR}):")
for group in ['forwards', 'backs']:
    print(f"  - best_model_{group}_fold2.joblib ({all_results[group]['best_model_name']}, {all_results[group]['model_version']})")
    print(f"  - scaler_{group}_fold2.joblib")

print(f"\nMetrics ({METRICS_DIR}):")
print(f"  - phase1_final_metrics.csv")
print(f"  - phase1_training_report.json")
for group in ['forwards', 'backs']:
    print(f"  - model_comparison_{group}.csv (4 models compared)")
    print(f"  - optimization_report_{group}.json (before/after feature selection)")
    print(f"  - features_{group}.json ({all_results[group]['n_features_final']} selected features)")
    print(f"  - feature_importance_{group}.csv")
    print(f"  - predictions_{group}_fold2.csv (with player names)")

print("\n✓ All models trained following Workshop 11 best practices")
print("✓ Feature selection based on Random Forest importance")
print("✓ All metrics and models saved")
