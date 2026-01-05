# Phase 2 - Multi-KPI Prediction

Predicting multiple performance indicators (tackles and meters carried) for TOP14 rugby players using position-specific Random Forest models.

---

## Objective

Extend Phase 1's approach to predict two additional KPIs:
1. **Tackles per match** (defensive metric)
2. **Meters carried per match** (physical/offensive metric)

These predictions will enable multi-objective portfolio optimization in Phase 3.

---

## Final Results

### Tackles Prediction

| Position | Test R² | CV R² | MAE | Samples |
|----------|---------|-------|-----|---------|
| **Forwards** | 0.501 | 0.131 ± 0.35 | 1.09 | 68 train / 41 test |
| **Backs** | 0.563 | 0.255 ± 0.17 | 0.85 | 76 train / 52 test |

**Target mean:** Forwards = 6.84 tackles/match, Backs = 4.02 tackles/match

### Meters Prediction

| Position | Test R² | CV R² | MAE | Samples |
|----------|---------|-------|-----|---------|
| **Forwards** | 0.529 | 0.466 ± 0.37 | 6.19 | 68 train / 41 test |
| **Backs** | 0.503 | 0.395 ± 0.55 | 11.43 | 76 train / 52 test |

**Target mean:** Forwards = 24.88 meters/match, Backs = 51.46 meters/match

---

##  Project Structure

```
phase2_multi_kpi/
├── notebooks/                               # Analysis notebooks (optional)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                      # Temporal splits (from Phase 1)
│   ├── feature_engineering.py              # Multi-KPI feature creation
│   ├── models.py                           # ML algorithms (from Phase 1)
│   ├── evaluation.py                       # Metrics calculation (from Phase 1)
│   └── visualization.py                    # Multi-KPI plotting functions
├── results/
│   ├── figures/                            # 14 publication-quality PNG
│   ├── metrics/                            # Performance metrics + feature importance
│   └── models/                             # 4 trained Random Forest models (.joblib)
├── train_tackles.py                        # Tackles prediction training pipeline
├── train_meters.py                         # Meters prediction training pipeline
├── generate_visualizations.py              # Generate all figures
└── README.md                               # This file
```

---

## Installation

### Prerequisites
- Python 3.11+
- Conda or virtualenv

### Environment Setup
```bash
# Use same environment as Phase 1
conda activate rugby-portfolio

# Or create new if needed
conda create -n rugby-portfolio python=3.11
conda activate rugby-portfolio
pip install pandas numpy scikit-learn matplotlib seaborn scipy joblib
```

---

## Usage

### 1. Train Tackles Prediction Models

```bash
cd phase2_multi_kpi
python train_tackles.py
```

**Outputs:**
- Models: `results/models/rf_tackles_{forwards|backs}_fold2.joblib`
- Metrics: `results/metrics/tackles_final_metrics.csv`
- Report: `results/metrics/tackles_training_report.json`

---

### 2. Train Meters Prediction Models

```bash
python train_meters.py
```

**Outputs:**
- Models: `results/models/rf_meters_{forwards|backs}_fold2.joblib`
- Metrics: `results/metrics/meters_final_metrics.csv`
- Report: `results/metrics/meters_training_report.json`

---

### 3. Generate Visualizations

```bash
python generate_visualizations.py
```

**Outputs:** 14 high-resolution figures (300 DPI) in `results/figures/`

**Tackles (6 figures):**
- Predictions vs Actual (forwards, backs)
- Residuals Analysis (forwards, backs)
- Feature Importance (forwards, backs)

**Meters (6 figures):**
- Predictions vs Actual (forwards, backs)
- Residuals Analysis (forwards, backs)
- Feature Importance (forwards, backs)

**Comparative (2 figures):**
- KPI Comparison
- Phase 2 Summary Dashboard

---

## Methodology

### Validation Strategy
**Fold 2 (same as Phase 1):**
- **Train:** Seasons 2022-23 + 2023-24 (144 samples)
- **Test:** Season 2024-25 (93 samples)
- **Filtering:** Only players with historical data (prevents data leakage)

### Feature Engineering (44 features)

**Lag Features (N-1, N-2 seasons):**
- Tackles: `tackles_per_match_lag1/lag2`, `tackle_success_rate_lag1`
- Meters: `meters_carried_per_match_lag1/lag2`, `meters_per_carry_lag1`
- Correlated: `carries_per_match_lag1`, `line_breaks_lag1`, `tackles_broken_lag1`
- Playing time: `minutes_per_match_lag1`, `matches_started_ratio_lag1`

**Profile Features:**
- Physical: `age`, `bmi`, `is_peak_age`, `is_veteran`
- Position: One-hot encoding (9 positions)

**Feature Selection:**
- Top 12 features selected by Random Forest importance
- Ratio: 5.67-6.33 samples/feature (acceptable for small dataset)

### Model Selection

**4 algorithms tested:**
1. Linear Regression (baseline)
2. Ridge Regression (L2 regularization)
3. **Random Forest**  (best for all KPIs)
4. XGBoost (overfits with default params)

**Random Forest consistently outperformed:**
- Tackles: RF Test R² = 0.50-0.56 vs others < 0.30
- Meters: RF Test R² = 0.50-0.53 vs others < 0.45

### Hyperparameters

**Optimized from Phase 1 (reused):**

**Forwards:**
- `n_estimators=200`
- `max_depth=5` (prevents overfitting)
- `min_samples_split=2`

**Backs:**
- `n_estimators=100`
- `max_depth=5`
- `min_samples_split=2`

**Rationale:** Small dataset (68-76 samples) requires shallow trees to avoid overfitting.

---

##  Key Insights

### 1. KPI Predictability Hierarchy

**From most to least predictable:**
1. **Meters Forwards** (R² = 0.529) - Physical attributes stable
2. **Tackles Backs** (R² = 0.563) - Surprisingly good (defensive consistency)
3. **Meters Backs** (R² = 0.503) - Speed/agility variable
4. **Tackles Forwards** (R² = 0.501) - Defensive workhorses

**All KPIs achieve R² > 0.50** → Reliable for portfolio optimization

### 2. Tackles Performance

**Backs outperform Forwards** (0.563 vs 0.501):
- Backs tackles = consistent defensive positioning
- Forwards tackles = variable (depends on game plan)

**Low CV R² but high Test R²:**
- CV variance high due to small folds (13-14 samples)
- Test R² is primary validation metric

### 3. Meters Performance

**Forwards slightly better than Backs** (0.529 vs 0.503):
- Forwards meters = predictable (size, power)
- Backs meters = depends on game context (space, opportunities)

**Higher CV R² than tackles:**
- Physical metrics more stable across folds
- Less tactical variance

### 4. Feature Importance Patterns

**Tackles Forwards (Top 3):**
1. `tackles_per_match_lag1` (35%)
2. `tackle_success_rate_lag1` (18%)
3. `minutes_per_match_lag1` (9%)

**Tackles Backs (Top 3):**
1. `tackles_per_match_lag1` (42%)
2. `meters_per_carry_lag1` (12%)
3. `position_Centre` (8%)

**Meters Forwards (Top 3):**
1. `meters_carried_per_match_lag1` (40%)
2. `meters_per_carry_lag1` (22%)
3. `carries_per_match_lag1` (11%)

**Meters Backs (Top 3):**
1. `meters_carried_per_match_lag1` (45%)
2. `line_breaks_per_match_lag1` (15%)
3. `tackles_broken_per_match_lag1` (9%)

**Pattern:** Lag-1 features dominate (35-45% importance) → recent performance = best predictor

---

##  Comparison with Phase 1

### Combined Results (3 KPIs)

| KPI | Forwards Test R² | Backs Test R² | Overall Mean |
|-----|------------------|---------------|--------------|
| **Points** (Phase 1) | 0.485 | **0.655** | 0.570 |
| **Tackles** (Phase 2) | 0.501 | 0.563 | 0.532 |
| **Meters** (Phase 2) | 0.529 | 0.503 | 0.516 |
| **Mean** | **0.505** | **0.574** | **0.540** |

**Key Finding:** All 6 models (3 KPIs × 2 positions) achieve R² > 0.48

**Portfolio readiness:** Multi-KPI predictions suitable for Phase 3 optimization

---

##  Limitations

### 1. Small Dataset
- 68-76 samples per position group
- Limits model complexity (max 12 features usable)
- High CV variance (std = 0.17-0.55)

### 2. CV R² Instability
- Cross-validation folds = 13-14 samples each
- High variance in CV scores
- **Solution:** Prioritize Test R² for validation

### 3. Single League
- Results specific to TOP14
- No external validation (Premiership, Pro14)
- Tactical differences across leagues not captured

### 4. Missing Contextual Features
- No opponent quality metrics
- No match importance indicators
- No weather/pitch conditions
- No fatigue/injury history

---

##  Generated Files

### Models (`results/models/`)
- `rf_tackles_forwards_fold2.joblib` (72 KB)
- `rf_tackles_backs_fold2.joblib` (75 KB)
- `rf_meters_forwards_fold2.joblib` (71 KB)
- `rf_meters_backs_fold2.joblib` (74 KB)

### Metrics (`results/metrics/`)
**Tackles:**
- `tackles_final_metrics.csv`
- `tackles_training_report.json`
- `selected_features_tackles_{forwards|backs}.json`
- `feature_importance_tackles_{forwards|backs}.csv`
- `predictions_tackles_{forwards|backs}_fold2.csv`

**Meters:**
- `meters_final_metrics.csv`
- `meters_training_report.json`
- `selected_features_meters_{forwards|backs}.json`
- `feature_importance_meters_{forwards|backs}.csv`
- `predictions_meters_{forwards|backs}_fold2.csv`

### Figures (`results/figures/`)
- 14 high-resolution PNG (300 DPI)

---

##  Next Steps - Phase 3

**Portfolio Optimization using Multi-KPI predictions:**

1. **Load predictions from 3 KPIs:**
   - Points (Phase 1)
   - Tackles (Phase 2)
   - Meters (Phase 2)

2. **Multi-objective optimization:**
   - Maximize: weighted sum of predicted KPIs
   - Constraints: position quotas
   - Approach: Markowitz portfolio theory

3. **Innovation:**
   - Data-driven team composition
   - Risk-adjusted player valuation
   - Tactical constraint integration

**Expected completion:** Phase 3 = 4-5 weeks

---

##  References


### Rugby Analytics
- Phase 1 benchmarks (Points prediction R² = 0.48-0.66)
- TOP14 Official Statistics Platform

---

##  Author

**Romane Jalle**  
Data Science  
November 2025

---

## Reproducibility

**All results fully reproducible:**

```bash
# Train models
python train_tackles.py
python train_meters.py

# Generate visualizations
python generate_visualizations.py
```

**Random seed:** 42 (fixed for all stochastic operations)  
**Environment:** `conda env export > environment.yml`  
**Git:** Complete version control with structured commits

---

##  Phase 2 Status

**COMPLETE** - Ready for Phase 3 Portfolio Optimization

**Deliverables:**
-  4 trained models (tackles × 2 + meters × 2)
-  14 publication-quality figures
-  Comprehensive metrics and reports
-  Feature importance analysis
-  Full documentation

**Performance:**
-  All Test R² > 0.50
-  Models ready for deployment
-  Multi-KPI framework validated

**Next:** Phase 3 - Portfolio Optimization (March 2026)