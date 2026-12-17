# Fertilizer Recommendation System

A machine learning pipeline that recommends the most suitable fertilizer (10 classes) from soil, weather and crop features. It is Module 2 of the **AI Smart Farming Assistant** project.

## Overview
- Compares 6 classifiers before and after Optuna hyperparameter tuning
- Handles class imbalance (34:1) with SMOTE inside the tuning pipeline
- Evaluates with accuracy, weighted metrics, macro-F1 and per-class reports

## Dataset
- **File:** `fertilizer_recommendation_dataset.csv`
- **Size:** 3,100 rows, 31 crops, 10 fertilizer classes
- **Features:** Temperature, Moisture, Rainfall, pH, Nitrogen, Phosphorus, Potassium, Carbon, Soil type, Crop
- **Target:** `Fertilizer` (DAP, Water Retaining, Compost, Muriate of Potash, Lime, Balanced NPK, Urea, Organic, Gypsum, General Purpose)
- **Imbalance:** DAP has 1,054 samples; General Purpose has only 31

## Pipeline
1. Exploratory data analysis (distributions, correlation heatmap, class counts)
2. Cleaning: negative values in Rainfall, Phosphorus, Potassium and Carbon clipped to 0
3. Dropped the `Remark` column to avoid label leakage (it restates the target)
4. One-hot encoding for `Soil` and `Crop`; label encoding for the target
5. Stratified 80/20 train-test split (620 test samples)
6. Standard scaling for LR, KNN and SVM
7. SMOTE applied inside the Optuna validation pipeline (training data only)
8. Baseline training, Optuna tuning, final evaluation on the untouched test set

## Results (test set, 620 samples)

| Model | Baseline Accuracy | Tuned Accuracy | Baseline Macro-F1 | Tuned Macro-F1 |
|---|---|---|---|---|
| Random Forest | 98.06% | **99.03%** | 0.93 | 0.97 |
| Decision Tree | 99.19% | 99.03% | 0.97 | 0.97 |
| XGBoost | 97.74% | 98.39% | 0.97 | 0.97 |
| SVM | 65.16% | 88.39% | 0.44 | 0.80 |
| Logistic Regression | 80.81% | 81.13% | 0.68 | 0.69 |
| KNN | 55.32% | not tuned | 0.35 | not tuned |

## Key Findings
- Tree-based models perform best because the labels follow threshold-style rules on nutrients and soil properties.
- Tuning helped SVM the most (+23.2 points); Random Forest Gypsum recall rose from 0.36 to 0.91.
- The top three tree models differ by only a few test samples, so they are treated as comparable.
- Top Random Forest features: Phosphorus, Carbon, pH, Potassium, Nitrogen.

## Tech Stack
Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, Optuna, Matplotlib, Seaborn

## Project Structure
```
├── fertilizer_recommendation_dataset.csv
├── Model_Training.ipynb
├── requirements.txt
└── README.md
```

## How to Run
```bash
git clone https://github.com/[your-username]/[repo-name].git
cd [repo-name]
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost optuna
jupyter notebook Model_Training.ipynb
```

## Limitations
- The dataset appears synthetic and rule-generated, so near-perfect scores may not transfer to real farm data.
- Hyperparameters were tuned with SMOTE in the validation pipeline, while final models were trained on the original training data.
- Gypsum has only 11 test samples, and results come from a single train-test split.

## Future Work
- Cross-validation and an ANN model
- Explainable AI (SHAP and LIME) and rule-recovery analysis
- Validation on a real-world soil dataset
- Deployment as a web application

## Author
**Angel Malaiya**, B.Tech CSE (AI & ML), Sharda University
