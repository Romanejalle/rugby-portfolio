# Rugby Portfolio Optimization

**Machine Learning for Player Performance Prediction and Team Selection**

---

##  Research Question

> **"Can Modern Portfolio Theory be applied to rugby team selection using machine learning–based performance predictions, and to what extent does prediction accuracy influence the reliability of the resulting portfolios?**

---

##  Project Overview

This project applies **Modern Portfolio Theory (Markowitz, 1952)** to rugby team selection using machine learning predictions.

| Phase | Description |
|-------|-------------|
| **Phase 1** | Points per 80min prediction |
| **Phase 2** | Tackles & Meters Carried per 80min prediction |
| **Phase 3** | Portfolio Optimization (3 strategies) |

---

##  Project Structure
```
rugby-portfolio/
├── PROPOSAL.md
├── README.md
├── main.py                      # Entry point - runs all phases
├── requirements.txt             # Pip dependencies
├── environment.yml              # Conda dependencies
├── data/raw/                    # Raw player data (TOP14, 4 seasons)
├── phase1_points_prediction/    # Phase 1
├── phase2_multi_kpi/            # Phase 2
└── phase3_portfolio_optimizer/  # Phase 3
```

---

##  Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the pipeline
```bash
# Run all phases
python main.py

# Run specific phase
python main.py --phase 1
python main.py --phase 2
python main.py --phase 3

# Show summary only
python main.py --summary
```

---

##  Notebooks

| Phase | Notebook |
|-------|----------|
| 1 | `phase1_points_prediction/notebooks/01_phase1_points_analysis.ipynb` |
| 2 | `phase2_multi_kpi/notebooks/01_phase2_tackles_meters_analysis.ipynb` |
| 3 | `phase3_portfolio_optimizer/notebooks/01_portfolio_optimization.ipynb` |

---

## Author

**Romane Jalle**  
HEC Lausanne   
Data Science and Advanced Programming 2025