# India Forest Fire Prediction (2015–2024)

Machine learning pipeline to predict monthly forest fire risk across India using **ERA5-Land monthly climate data** and **NASA FIRMS MODIS active fire detections** (2015–2024).

## Features & Models
- **Input features:** `temperature_c`, `relative_humidity`, `wind_speed`, `rainfall_mm`, `month` (plus cyclical `month_sin` / `month_cos` for Logistic Regression)
- **Models (`models/*.joblib`):**
  - Logistic Regression (`src/train_logistic_regression.py`)
  - Decision Tree (`src/train_decision_tree.py`)
  - Random Forest (`src/train_random_forest.py`)
  - XGBoost (`src/train_xgboost.py`)

## Test Set Results (2023–2024 Temporal Split)
Trained on 2015–2021, threshold-tuned on 2022, and evaluated on unseen 2023–2024 (`694,272` Indian land grid cell-months, `6.75%` fire rate):

| Model | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.5000 | 0.763 | 0.149 | 0.228 | 0.134 | 0.740 |
| Decision Tree (val-tuned) | 0.6909 | 0.779 | 0.156 | 0.257 | 0.172 | 0.510 |
| Random Forest (val-tuned) | 0.6950 | 0.795 | 0.189 | 0.271 | 0.195 | 0.439 |
| XGBoost (val-tuned) | 0.7261 | 0.796 | 0.181 | 0.262 | 0.197 | 0.393 |

## Quickstart

### 1. Run Interactive Predictions (using included `models/*.joblib`)
```powershell
pip install -r requirements.txt
python src/predict.py
```

### 2. Reproduce Full Data & Training Pipeline
1. Place `reanalysis-era5-land-monthly-means.nc` in `dateset/`.
2. Run the pipeline:
```powershell
python src/01_clip_era5_india.py
python src/02_download_firms_and_boundary.py --sensor modis
python src/03_build_dataset.py
python src/train_logistic_regression.py
python src/train_decision_tree.py
python src/train_random_forest.py
python src/train_xgboost.py
python src/evaluate_models.py
```
