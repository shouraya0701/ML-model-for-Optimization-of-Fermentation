# ML-Based Fermentation Yield Optimization

## Overview
This project applies **machine learning regression techniques** to predict and optimize
**citric acid yield** in a fermentation process. Experimental data generated using
**Central Composite Design (CCD)** is used to model the nonlinear relationship between
process parameters and fermentation yield.

The study demonstrates how ML can support **data-driven optimization** in biochemical
and chemical engineering processes.

## Objectives
- Analyze experimental fermentation data
- Develop ML models to predict citric acid yield
- Compare model performance using error metrics
- Identify key process parameters influencing yield
- Demonstrate the effectiveness of ML in fermentation optimization

## Dataset Description
- **Number of experiments:** 27 (CCD-based)
- **Input variables:**
  - Temperature (°C)
  - Fermentation time (h)
  - pH
  - Glucose concentration (g/L)
  - Methanol concentration (g/L)
- **Output variable:**
  - Citric acid yield (g/L)

## Machine Learning Models Used
- Decision Tree Regressor
- Random Forest Regressor
- Ridge Regression (Linear model)

## Model Performance
| Model | RMSE |
|------|------|
| Decision Tree Regressor | ~0.57 |
| **Random Forest Regressor** | **~0.43 (Best)** |
| Ridge Regression | ~0.63 |

✔ Random Forest performed best due to its ability to handle nonlinear interactions
between fermentation variables.

## Key Insights
- Fermentation yield shows **nonlinear behavior**
- **pH and methanol concentration** strongly influence citric acid production
- Ensemble ML models outperform linear regression
- Accurate prediction is possible even with limited experimental data

## Tools & Libraries
- Python
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn