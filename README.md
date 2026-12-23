# AutoPrice MA

## Moroccan Used Car Price Prediction with MLflow

EST Tétouan — IDBI S5  
Academic Year 2026–2027  
Module: Statistiques et Machine Learning pour la Data

## 1. Project Overview

AutoPrice MA is a machine learning project that estimates
advertised used car prices in Morocco.

The project demonstrates experiment tracking, model comparison,
hyperparameter optimization, reproducibility and model lifecycle
management using MLflow.

# AutoPrice MA

### Moroccan Used Car Price Prediction | Machine Learning & MLOps

![Python](https://img.shields.io/badge/Python-3.14.8-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-189FDD)
![MLflow](https://img.shields.io/badge/MLflow-MLOps-0194E2?logo=mlflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

An end-to-end Machine Learning and MLOps project for predicting
Moroccan used car prices, from raw data processing to model
optimization, experiment tracking and model registration.

## Key Results

| Metric | Result |
|---|---:|
| Original Dataset | 101,896 listings |
| Best Model | Optimized XGBoost |
| Test MAE | 20,535 MAD |
| R² Score | 0.7007 |
| Predictions Within 20% Error | 80.41% |
| Optimization Improvement | 13.40% |

---

**Institution:** EST Tétouan — IDBI S5  
**Academic Year:** 2026–2027  
**Module:** Statistiques et Machine Learning pour la Data

---

## 3. Technologies

- Python 3.14.8
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- XGBoost
- MLflow
- SQLite
- Jupyter Notebook

Dependency versions are available in requirements.txt.

## 4. Project Structure

```text
AutoPriceMA/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── config.py
│   └── auto_features.py
├── reports/
│   ├── figures/
│   └── metrics/
├── mlflow_tracking/
│   ├── mlflow.db
│   ├── artifacts/
│   ├── optimization_artifacts/
│   └── final_artifacts/
├── requirements.txt
└── README.md
```

## 5. Installation

Open the project directory using VS Code.

Create a virtual environment.

```powershell
py -3.14 -m venv .venv
```

Activate the virtual environment.

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies.

```powershell
python -m pip install -r requirements.txt
```

Place the original dataset in the following location.

```text
data/raw/cars_dataframe.csv
```

## 6. Execution Order

Open the notebooks in VS Code and select the project virtual
environment as the Python kernel.

Execute all notebooks sequentially.

| Notebook | Objective |
|---|---|
| 01 | Data understanding |
| 02 | Data cleaning |
| 03 | Exploratory data analysis and dataset splitting |
| 04 | Feature engineering and preprocessing |
| 05 | Model training and MLflow tracking |
| 06 | Hyperparameter optimization |
| 07 | Final evaluation and model registration |

## 7. Machine Learning Methodology

The project includes:

- Data cleaning and duplicate handling.
- Missing value treatment.
- Exploratory data analysis.
- Group-aware training and testing separation.
- Vehicle age engineering.
- Estimated annual mileage calculation.
- Equipment extraction.
- Categorical encoding.
- Five-fold group-aware cross-validation.
- Hyperparameter optimization.
- Final testing.

The random seed is set to 42.

## 8. Model Comparison

Five regression approaches were evaluated using cross-validation.

| Model | MAE (MAD) | RMSE (MAD) | R² |
|---|---:|---:|---:|
| Dummy Median | 78,219.13 | 137,633.98 | -0.0524 |
| Ridge | 37,741.25 | 86,451.77 | 0.5843 |
| Random Forest | 25,485.10 | 74,179.24 | 0.6936 |
| Extra Trees | 27,765.86 | 75,575.35 | 0.6819 |
| XGBoost | 24,781.23 | 72,477.07 | 0.7074 |

XGBoost achieved the lowest initial MAE and was selected
for hyperparameter optimization.

## 9. Hyperparameter Optimization

Eight XGBoost configurations were evaluated using five-fold
cross-validation and MLflow nested runs.

The selected configuration uses the absolute error objective.

| Parameter | Value |
|---|---:|
| n_estimators | 500 |
| learning_rate | 0.05 |
| max_depth | 8 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| objective | reg:absoluteerror |
| random_state | 42 |

Optimization reduced cross-validation MAE by 13.40%.

## 10. Final Model Performance

The selected model was trained using the complete training
dataset and evaluated on 14,764 test observations.

| Metric | Result |
|---|---:|
| MAE | 20,535.28 MAD |
| RMSE | 71,371.43 MAD |
| R² | 0.7007 |
| Median Absolute Error | 8,646.43 MAD |
| MAPE | 17.28% |
| Predictions within 10% | 55.16% |
| Predictions within 20% | 80.41% |
| Predictions within 30% | 89.90% |

MAE was selected as the primary evaluation metric because
it expresses the average absolute prediction error in MAD.

RMSE measures sensitivity to large prediction errors.
R² measures the proportion of explained target variance.

## 11. MLflow Experiment Tracking

Three MLflow experiments were created.

| Experiment | Purpose |
|---|---|
| AutoPriceMA_Model_Comparison | Model comparison |
| AutoPriceMA_XGBoost_Optimization | Hyperparameter optimization |
| AutoPriceMA_Final_Evaluation | Final training and evaluation |

Tracked information includes:

- Model parameters.
- Evaluation metrics.
- Dataset information.
- Cross-validation results.
- Prediction files.
- Evaluation figures.
- Model signature.
- Model dependencies.
- Trained preprocessing and regression pipeline.

## 12. Launch MLflow UI

Execute the following command from the project root.

```powershell
python -m mlflow ui --backend-store-uri "sqlite:///mlflow_tracking/mlflow.db" --port 5000
```

Open the following URL in a browser.

http://localhost:5000

The original tracking database contains local artifact paths.
When reproducing the project on another computer, execute the
notebooks to generate a new local tracking database and artifacts
in a fresh project copy.

## 13. MLflow Model Registry

| Property | Value |
|---|---|
| Registered Model | AutoPriceMA_PricePredictor |
| Initial Version | 1 |
| Alias | champion |
| Algorithm | XGBoost |
| Reference Year | 2024 |

## 14. Load the Registered Model

Run the following Python code from the project root after
executing Notebook 07.

```python
from pathlib import Path

import mlflow
import mlflow.sklearn

database = Path("mlflow_tracking/mlflow.db").resolve()

uri = f"sqlite:///{database.as_posix()}"

mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)

model = mlflow.sklearn.load_model(
    "models:/AutoPriceMA_PricePredictor@champion"
)

print("Model loaded successfully!")
```

## 15. Prediction Example

```python
import pandas as pd

vehicle = pd.DataFrame([{
    "Brand": "Renault",
    "Model": "Clio",
    "Year": 2019,
    "Condition": "Excellent",
    "Mileage": 95000.0,
    "Gearbox": "Manual",
    "Fiscal Power": 6.0,
    "Fuel": "Diesel",
    "Equipment": str([
        "ABS",
        "Airbags",
        "Air Conditioning",
        "Electric Windows",
        "Central Locking",
        "Alloy Wheels",
        "CD/MP3/Bluetooth"
    ]),
    "Number of Doors": 5.0,
    "Origin": "WW in Morocco",
    "First Owner": "Yes",
    "Location": "Tétouan",
    "Year_Is_Grouped": 0,
    "Mileage_Is_Open": 0,
    "Fiscal_Power_Is_Open": 0
}])

prediction = model.predict(vehicle)[0]

print(f"Estimated price: {prediction:,.2f} MAD")
```

Recorded prediction using model version 1:

117,847.84 MAD

## 16. Limitations

- Prices represent advertised vehicle prices.
- The dataset reflects the Moroccan market in 2024.
- Some listings contain potentially inconsistent prices.
- Prediction errors increase for expensive vehicles.
- Mileage values are estimated from intervals.
- Sixteen predictor groups overlap between training and
  testing after excluding the Sector feature.

## 17. Conclusion

The project demonstrates a reproducible machine learning
workflow using MLflow for experiment tracking, model
comparison, optimization, registration and inference.

The final XGBoost pipeline achieved a test MAE of
20,535.28 MAD and an R² score of 0.7007.