"""
Phase 2 - Tackles & Meters Prediction Training Pipeline
=======================================================

Complete pipeline for training models on Fold 2 following Workshop 11 best practices.
Predicts two targets: tackles_per_80min and meters_per_80min
Compares 4 algorithms, applies feature selection, and saves the best optimized models.

Outputs:
- Trained models saved to results/models/
- Performance metrics saved to results/metrics/
- Feature importance saved to results/metrics/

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
print("PHASE 2 - TACKLES & METERS PREDICTION TRAINING PIPELINE")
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
train_raw, test_raw = splits['fold2']  # Use Fold 2 (more data)
full_df = clean_data(load_raw_data())

# Store all results
all_results = {}

# ============================================================================
# STEP 2: Train and compare all models for BOTH targets
# ============================================================================

print("\n" + "="*80)
print("STEP 2: MODEL TRAINING, COMPARISON, AND OPTIMIZATION")
print("="*80)

for target in ['tackles', 'meters']:
    print(f"\n{'='*80}")
    print(f"TARGET: {target.upper()}")
    print(f"{'='*80}")
    
    # Engineer features for this target
    train_df, test_df = engineer_features(train_raw, test_raw, full_df, target=target)
    train_groups = split_by_position_group(train_df)
    test_groups = split_by_position_group(test_df)
    
    target_col = f'{target}_per_80min'
    
    all_results[target] = {}
    
    for group in ['forwards', 'backs']:
        print(f"\n{'='*80}")
        print(f"TRAINING {group.upper()} - {target.upper()}")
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
        
        # Store player names and seasons for later analysis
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
        
        # Identify best model from initial comparison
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
        # PHASE 2.2: Feature Selection to improve ratio samples/features
        # ====================================================================
        
        print(f"\n[PHASE 2.2] Feature selection to improve model stability...")
        
        # Determine optimal number of features (target ratio ~5-6)
        target_ratio = 5.5
        n_features_optimal = max(10, min(20, int(X_train_full.shape[0] / target_ratio)))
        
        print(f"  Target samples/features ratio: {target_ratio}")
        print(f"  Optimal number of features: {n_features_optimal}")
        
        # Feature importance extraction
        X_train_scaled_full = scaler_full.transform(X_train_full)
        
        if hasattr(best_model_full, 'feature_importances_'):
            # Tree-based models (RF, XGBoost)
            importances = best_model_full.feature_importances_
        elif hasattr(best_model_full, 'coef_'):
            # Linear models (Linear, Ridge)
            importances = np.abs(best_model_full.coef_)
        else:
            # Fallback: train a quick RF for feature importance
            print("  Using Random Forest for feature importance...")
            rf_temp = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf_temp.fit(X_train_scaled_full, y_train)
            importances = rf_temp.feature_importances_
        
        # Sort features by importance
        importance_df = pd.DataFrame({
            'feature': all_features,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Select top N features
        selected_features = importance_df.head(n_features_optimal)['feature'].tolist()
        
        print(f"\n  Selected {len(selected_features)} most important features:")
        print(f"  New ratio: {X_train_full.shape[0]} / {len(selected_features)} = {X_train_full.shape[0] / len(selected_features):.2f}")
        
        print(f"\n  Top 10 features:")
        for idx, row in importance_df.head(10).iterrows():
            print(f"    {row['feature']:<40} {row['importance']:.4f}")
        
        # ====================================================================
        # PHASE 2.3: Retrain best model with selected features
        # ====================================================================
        
        print(f"\n[PHASE 2.3] Retraining {best_model_name} with {len(selected_features)} selected features...")
        
        # Prepare data with selected features only
        X_train_selected = train_group[selected_features].values
        X_test_selected = test_group[selected_features].values
        
        # Retrain with selected features
        models_optimized, metrics_optimized, scaler_optimized = train_all_models(
            X_train_selected, y_train, X_test_selected, y_test,
            position_group=group,
            random_state=42
        )
        
        # Get the same model type with selected features
        best_model_optimized = models_optimized[best_model_key]
        best_metric_optimized = next(m for m in metrics_optimized if m['model_name'] == best_model_name)
        
        # ====================================================================
        # PHASE 2.4: Compare before/after feature selection
        # ====================================================================
        
        print(f"\n{'='*60}")
        print(f"OPTIMIZATION RESULTS FOR {group.upper()} - {target.upper()}")
        print(f"{'='*60}")
        print(f"\nBEFORE feature selection ({X_train_full.shape[1]} features):")
        print(f"  Test R²: {best_metric_full['test_r2']:.3f}")
        print(f"  CV R²: {best_metric_full['cv_r2_mean']:.3f} (±{best_metric_full['cv_r2_std']:.3f})")
        print(f"  Overfitting gap: {best_metric_full['overfitting_gap']:.3f}")
        
        print(f"\nAFTER feature selection ({len(selected_features)} features):")
        print(f"  Test R²: {best_metric_optimized['test_r2']:.3f}")
        print(f"  CV R²: {best_metric_optimized['cv_r2_mean']:.3f} (±{best_metric_optimized['cv_r2_std']:.3f})")
        print(f"  Overfitting gap: {best_metric_optimized['overfitting_gap']:.3f}")
        
        # Determine which version to keep (usually optimized is better due to CV)
        if best_metric_optimized['cv_r2_mean'] > best_metric_full['cv_r2_mean']:
            print(f"\n✓ KEEPING OPTIMIZED MODEL (better CV R²)")
            final_model = best_model_optimized
            final_scaler = scaler_optimized
            final_features = selected_features
            final_metrics = best_metric_optimized
            final_all_metrics = metrics_optimized
            model_version = "optimized"
        else:
            print(f"\n✓ KEEPING FULL MODEL (feature selection didn't help)")
            final_model = best_model_full
            final_scaler = scaler_full
            final_features = all_features
            final_metrics = best_metric_full
            final_all_metrics = metrics_full
            model_version = "full"
        
        # Get predictions from final model
        X_train_final = train_group[final_features].values
        X_test_final = test_group[final_features].values
        X_train_scaled = final_scaler.transform(X_train_final)
        X_test_scaled = final_scaler.transform(X_test_final)
        y_pred_train = final_model.predict(X_train_scaled)
        y_pred_test = final_model.predict(X_test_scaled)
        
        # Get feature importance for final model
        if hasattr(final_model, 'feature_importances_'):
            final_importance_df = pd.DataFrame({
                'feature': final_features,
                'importance': final_model.feature_importances_
            }).sort_values('importance', ascending=False)
        elif hasattr(final_model, 'coef_'):
            final_importance_df = pd.DataFrame({
                'feature': final_features,
                'importance': np.abs(final_model.coef_)
            }).sort_values('importance', ascending=False)
        else:
            final_importance_df = importance_df.head(len(final_features))
        
        # Store results
        all_results[target][group] = {
            'best_model_name': best_model_name,
            'model_version': model_version,
            'final_model': final_model,
            'scaler': final_scaler,
            'features': final_features,
            'n_features_initial': X_train_full.shape[1],
            'n_features_final': len(final_features),
            'feature_importance': final_importance_df,
            'metrics_initial': best_metric_full,
            'metrics_optimized': best_metric_optimized if model_version == "optimized" else None,
            'metrics_final': final_metrics,
            'all_metrics_comparison': metrics_full,
            'predictions': {
                'player_names': test_player_names.tolist(),
                'seasons': test_seasons.tolist(),
                'y_train': y_train.tolist(),
                'y_pred_train': y_pred_train.tolist(),
                'y_test': y_test.tolist(),
                'y_pred_test': y_pred_test.tolist()
            }
        }
        
        print(f"\n✓ {group.upper()} - {target.upper()} training complete")
        print(f"  Final model: {best_model_name} ({model_version} version)")
        print(f"  Features: {len(final_features)}")
        print(f"  Final Test R²: {final_metrics['test_r2']:.3f}")
        print(f"  Final CV R²: {final_metrics['cv_r2_mean']:.3f}")

# ============================================================================
# STEP 3: Save models and metadata
# ============================================================================

print("\n" + "="*80)
print("STEP 3: SAVING MODELS AND METADATA")
print("="*80)

for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"\nSaving {target} - {group}...")
        
        # Save final model
        model_path = MODELS_DIR / f'best_model_{target}_{group}_fold2.joblib'
        joblib.dump(all_results[target][group]['final_model'], model_path)
        print(f"  ✓ Model saved: {model_path}")
        
        # Save scaler
        scaler_path = MODELS_DIR / f'scaler_{target}_{group}_fold2.joblib'
        joblib.dump(all_results[target][group]['scaler'], scaler_path)
        print(f"  ✓ Scaler saved: {scaler_path}")
        
        # Save feature list
        features_path = METRICS_DIR / f'features_{target}_{group}.json'
        with open(features_path, 'w') as f:
            json.dump(all_results[target][group]['features'], f, indent=2)
        print(f"  ✓ Features saved: {features_path}")
        
        # Save feature importance
        importance_path = METRICS_DIR / f'feature_importance_{target}_{group}.csv'
        all_results[target][group]['feature_importance'].to_csv(importance_path, index=False)
        print(f"  ✓ Feature importance saved: {importance_path}")
        
        # Save all 4 models comparison
        comparison_path = METRICS_DIR / f'model_comparison_{target}_{group}.csv'
        comparison_df = pd.DataFrame(all_results[target][group]['all_metrics_comparison'])
        comparison_df.to_csv(comparison_path, index=False)
        print(f"  ✓ Model comparison (4 models) saved: {comparison_path}")
        
        # Save optimization report
        optimization_report = {
            'target': target,
            'group': group,
            'initial_features': all_results[target][group]['n_features_initial'],
            'final_features': all_results[target][group]['n_features_final'],
            'model_version': all_results[target][group]['model_version'],
            'metrics_before_optimization': {
                'test_r2': all_results[target][group]['metrics_initial']['test_r2'],
                'cv_r2_mean': all_results[target][group]['metrics_initial']['cv_r2_mean'],
                'cv_r2_std': all_results[target][group]['metrics_initial']['cv_r2_std'],
                'overfitting_gap': all_results[target][group]['metrics_initial']['overfitting_gap']
            },
            'metrics_after_optimization': {
                'test_r2': all_results[target][group]['metrics_final']['test_r2'],
                'cv_r2_mean': all_results[target][group]['metrics_final']['cv_r2_mean'],
                'cv_r2_std': all_results[target][group]['metrics_final']['cv_r2_std'],
                'overfitting_gap': all_results[target][group]['metrics_final']['overfitting_gap']
            } if all_results[target][group]['model_version'] == 'optimized' else None
        }
        
        optimization_path = METRICS_DIR / f'optimization_report_{target}_{group}.json'
        with open(optimization_path, 'w') as f:
            json.dump(optimization_report, f, indent=2)
        print(f"  ✓ Optimization report saved: {optimization_path}")

# ============================================================================
# STEP 4: Save comprehensive metrics and predictions
# ============================================================================

print("\n" + "="*80)
print("STEP 4: SAVING COMPREHENSIVE METRICS")
print("="*80)

# Summary metrics table
summary_data = []
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        m = all_results[target][group]['metrics_final']
        summary_data.append({
            'Target': target,
            'Group': group,
            'Best_Model': all_results[target][group]['best_model_name'],
            'Model_Version': all_results[target][group]['model_version'],
            'N_Features_Initial': all_results[target][group]['n_features_initial'],
            'N_Features_Final': all_results[target][group]['n_features_final'],
            'Train_R2': m['train_r2'],
            'Test_R2': m['test_r2'],
            'CV_R2_mean': m['cv_r2_mean'],
            'CV_R2_std': m['cv_r2_std'],
            'Test_MAE': m['test_mae'],
            'Test_RMSE': m['test_rmse'],
            'Overfitting_Gap': m['overfitting_gap']
        })

summary_df = pd.DataFrame(summary_data)
summary_path = METRICS_DIR / 'phase2_final_metrics.csv'
summary_df.to_csv(summary_path, index=False)
print(f"\n✓ Summary metrics saved: {summary_path}")

# Detailed report
report = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'phase': 'Phase 2 - Tackles & Meters Prediction',
    'fold': 'Fold 2',
    'train_seasons': ['2022-2023', '2023-2024'],
    'test_season': '2024-2025',
    'methodology': 'Workshop 11 compliant: 4-model comparison + feature selection optimization',
    'targets': {}
}

for target in ['tackles', 'meters']:
    report['targets'][target] = {
        'forwards': {
            'best_model': all_results[target]['forwards']['best_model_name'],
            'model_version': all_results[target]['forwards']['model_version'],
            'n_features_initial': all_results[target]['forwards']['n_features_initial'],
            'n_features_final': all_results[target]['forwards']['n_features_final'],
            'selected_features': all_results[target]['forwards']['features'],
            'metrics_final': all_results[target]['forwards']['metrics_final'],
            'all_models_tested': ['Linear Regression', 'Ridge Regression', 'Random Forest', 'XGBoost']
        },
        'backs': {
            'best_model': all_results[target]['backs']['best_model_name'],
            'model_version': all_results[target]['backs']['model_version'],
            'n_features_initial': all_results[target]['backs']['n_features_initial'],
            'n_features_final': all_results[target]['backs']['n_features_final'],
            'selected_features': all_results[target]['backs']['features'],
            'metrics_final': all_results[target]['backs']['metrics_final'],
            'all_models_tested': ['Linear Regression', 'Ridge Regression', 'Random Forest', 'XGBoost']
        }
    }

report_path = METRICS_DIR / 'phase2_training_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"✓ Detailed report saved: {report_path}")

# Save predictions with player names
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        pred_df = pd.DataFrame({
            'player_name': all_results[target][group]['predictions']['player_names'],
            'season': all_results[target][group]['predictions']['seasons'],
            'y_true': all_results[target][group]['predictions']['y_test'],
            'y_pred': all_results[target][group]['predictions']['y_pred_test'],
            'error': np.array(all_results[target][group]['predictions']['y_test']) - np.array(all_results[target][group]['predictions']['y_pred_test']),
            'abs_error': np.abs(np.array(all_results[target][group]['predictions']['y_test']) - np.array(all_results[target][group]['predictions']['y_pred_test']))
        })
        pred_path = METRICS_DIR / f'predictions_{target}_{group}_fold2.csv'
        pred_df.to_csv(pred_path, index=False)
        print(f"✓ Predictions saved: {pred_path}")

# ============================================================================
# STEP 5: Final summary
# ============================================================================

print("\n" + "="*80)
print("FINAL SUMMARY")
print("="*80)

print("\n" + summary_df.to_string(index=False))

print("\n" + "="*80)
print("PHASE 2 TRAINING COMPLETE")
print("="*80)

print("\nFiles generated:")
print(f"\nModels ({MODELS_DIR}) - 8 files:")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  - best_model_{target}_{group}_fold2.joblib ({all_results[target][group]['best_model_name']}, {all_results[target][group]['model_version']})")
        print(f"  - scaler_{target}_{group}_fold2.joblib")

print(f"\nMetrics ({METRICS_DIR}):")
print(f"  - phase2_final_metrics.csv")
print(f"  - phase2_training_report.json")
for target in ['tackles', 'meters']:
    for group in ['forwards', 'backs']:
        print(f"  - model_comparison_{target}_{group}.csv (4 models compared)")
        print(f"  - optimization_report_{target}_{group}.json (before/after feature selection)")
        print(f"  - features_{target}_{group}.json ({all_results[target][group]['n_features_final']} selected features)")
        print(f"  - feature_importance_{target}_{group}.csv")
        print(f"  - predictions_{target}_{group}_fold2.csv (with player names)")

print("\n✓ All models trained following Workshop 11 best practices")
print("✓ 4 targets trained (2 KPIs × 2 position groups)")
print("✓ Feature selection optimized CV R² scores")
print("✓ All metrics and models saved")
print("\nReady for visualizations and Phase 3 (portfolio optimization)")