# Online Shopper Purchase Prediction

Final assignment, Machine Learning and Deep Learning.

**Research question:** Can session behaviour predict whether an online
shopping session ends in a purchase, and does a neural network beat
logistic regression and other classical classifiers?

## Data
Online Shoppers Purchasing Intention Dataset, UCI Machine Learning
Repository: [paste UCI link]. Downloaded [date]. 12,330 sessions, 17
predictors, target = Revenue. File: data/online_shoppers_intention.csv

## How to run
1. Install R and RStudio.
2. Run install_packages.R once (and keras3::install_keras()).
3. Run 02_models.R (it runs 01_eda.R automatically).
Random seed is fixed at 42.

## Files and what they produce
- 01_eda.R: data checks and EDA figures (figures/)
- 02_models.R: logistic regression, LDA, random forest, MLP
  - results_table.csv: main model comparison
  - confusion_matrices.txt
  - glm_odds_ratios.csv, rf_importance.csv
  - figures/roc_curves.png, pr_curves.png, mlp_training.png
