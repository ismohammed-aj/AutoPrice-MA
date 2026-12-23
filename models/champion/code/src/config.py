"""
AutoPriceMA - Project Configuration
Centralized configuration for paths and global parameters.
"""

from pathlib import Path

# ==========================================
# Project root directory
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

# ==========================================
# Data directories
# ==========================================

DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset files
RAW_DATA_PATH = RAW_DATA_DIR / "cars_dataframe.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "cars_cleaned.csv"

# ==========================================
# Output directories
# ==========================================

MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

# ==========================================
# Machine Learning configuration
# ==========================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "Price"
REFERENCE_YEAR = 2024

# ==========================================
# MLflow configuration
# ==========================================

EXPERIMENT_NAME = "AutoPriceMA"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

# Data Cleaning Configuration
MIN_PRICE = 10_000
MAX_PRICE = 2_000_000