# Phase 1 - Points Prediction

Predicting offensive performance (points scored) for TOP14 rugby players using position-specific Machine Learning models.

---

## Objective

Develop predictive models capable of forecasting `points_per_80min` for the 2024-25 season based on historical data (2021-2025), enabling data-driven player valuation for portfolio optimization (Phase 3).

---

## Final Results

| Group | Test R² | CV R² | MAE | Samples |
|--------|---------|-------|-----|---------|
| **Forwards** | 0.485 | 0.187 ± 0.30 | 0.51 | 68 |
| **Backs** | 0.655 | 0.468 ± 0.18 | 1.67 | 76 |

**Interpretation:**
- **Backs**: Excellent performance (66% variance explained)
- **Forwards**: Acceptable performance for rare events (49% variance)
- **Literature comparison**: Backs surpass rugby benchmarks (R² = 0.58)

---

##  Project Structure
```
phase1_points_prediction/
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb    # Complete analysis + results
├── src/
│   ├── data_loader.py                        # Data loading + temporal splits
│   ├── feature_engineering.py                # Feature creation (lag, profile, position)
│   ├── models.py                             # Model training (Linear, Ridge, RF, XGBoost)
│   └── visualization.py                      # Publication-quality figure generation
├── results/
│   ├── figures/                              # 10 PNG visualizations
│   ├── metrics/                              # CSV/JSON metrics + feature importance
│   └── models/                               # Trained models (.joblib)
├── train_phase1.py                           # Complete training pipeline
├── generate_all_visualizations.py            # Generate all figures
├── optimize_random_forest.py                 # Hyperparameter tuning
└── README.md                                 # This file
```

---

## Installation

### Prerequisites
- Python 3.11+
- Conda or virtualenv

### Environment Setup
```bash
# Create environment
conda create -n rugby-portfolio python=3.11
conda activate rugby-portfolio

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn xgboost scipy joblib
```

---

## Usage

### 1. Train Models (Complete Pipeline)
```bash
cd phase1_points_prediction
python train_phase1.py
```

**Outputs:**
- Saved models: `results/models/rf_optimized_{group}_fold2.joblib`
- Metrics: `results/metrics/phase1_final_metrics.csv`
- Detailed report: `results/metrics/phase1_training_report.json`

---

### 2. Generate Visualizations
```bash
python generate_all_visualizations.py
```

**Outputs:** 10 PNG figures in `results/figures/`
- `predictions_vs_actual_{group}.png`
- `residuals_analysis_{group}.png`
- `feature_importance_{group}.png`
- `model_comparison.png`
- `fold_comparison.png`
- `error_distribution.png`
- `phase1_summary_dashboard.png`

---

### 3. Explore Results (Jupyter)
```bash
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
```

**Content:**
- Final results displayed
- Integrated visualizations
- Detailed interpretations
- Feature importance analysis

---

## Methodology

### Temporal Validation (Fold 2)
- **Train**: Seasons 2022-23 + 2023-24 (144 samples)
- **Test**: Season 2024-25 (93 samples)
- **Filtering**: Only players with historical data (prevents data leakage)

### Feature Engineering (22 features)
- **Lag features** (N-1, N-2): `points_per_80min_lag1`, `tries_per_match_lag1`...
- **Playing time**: `minutes_per_match`, `matches_started_ratio`...
- **Performance**: `meters_per_carry`, `tackles_broken_per_match`...
- **Profile**: `age`, `bmi`, `position_encoding`...

### Models Tested
1. **Linear Regression** (baseline)
2. **Ridge Regression** (L2 regularization)
3. **Random Forest**  (best for both groups)
4. **XGBoost** (gradient boosting alternative)

### Hyperparameter Tuning (GridSearchCV)
- **Forwards**: `n_estimators=200, max_depth=5` → CV R² +28%
- **Backs**: `n_estimators=50, max_depth=None` → CV R² +4%

---

##  Key Insights

### 1. Forwards vs Backs Difference
**Backs are more predictable because:**
- Kicking = reproducible skill (like free throws in basketball)
- High-frequency events (penalties every match)
- Strong historical correlation → future performance

**Forwards are less predictable because:**
- Tries = opportunistic, rare events (1 every 8-10 matches)
- Depends on team tactics, match context
- High random variance

### 2. Feature Importance
**Forwards:**
1. `points_per_80min_lag2` (26%) - Long-term trend
2. `matches_started_ratio_lag1` (12%) - Playing time
3. `points_per_80min_lag1` (11%)

**Backs:**
1. `points_per_80min_lag1` (37%) - Recent performance
2. `penalties_scored_lag1` (28%) - Kicking ability
3. `carries_per_match_lag1` (5%)

### 3. Dataset Size Impact (Fold 1 vs Fold 2)
- **Fold 1** (32 samples): CV R² = -0.633 (forwards) → FAILURE
- **Fold 2** (68 samples): CV R² = 0.187 (forwards) → ACCEPTABLE
- **Conclusion**: Minimum 60+ samples required for robust models

---

##  Limitations

1. **Small dataset**: 99 players limits model complexity
2. **Low forwards CV R²**: 0.187 (but consistent with rare events literature)
3. **No external validation**: Results specific to TOP14
4. **Feature selection**: 12 features (compromise for samples/features ratio)

---

##  Generated Files

### Models (`results/models/`)
- `rf_optimized_forwards_fold2.joblib` (68.3 KB)
- `rf_optimized_backs_fold2.joblib` (71.2 KB)

### Metrics (`results/metrics/`)
- `phase1_final_metrics.csv` - Performance summary table
- `phase1_training_report.json` - Detailed report (hyperparams, features)
- `selected_features_{group}.json` - List of 12 selected features
- `feature_importance_{group}.csv` - Importance per feature
- `predictions_{group}_fold2.csv` - Predictions for analysis

### Figures (`results/figures/`)
- 10 high-resolution PNG figures (300 DPI)

---

## Next Steps

**Phase 2**: Predict tackles & meters (2 new models)

**Phase 3**: Portfolio optimizer (Markowitz) using multi-KPI predictions

---

##  Author

**Romane Jalle**  
Data Science  
November 2025

---

##  License

Academic project - Master 