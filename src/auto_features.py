
import ast
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)

from .config import REFERENCE_YEAR


# ============================================================
# Feature definitions
# ============================================================

CATS = [
    "Brand",
    "Condition",
    "Fuel",
    "Origin",
    "First Owner",
    "Number of Doors",
    "Location"
]

FLAGS = [
    "Year_Is_Grouped",
    "Mileage_Is_Open",
    "Fiscal_Power_Is_Open"
]

NUM = [
    "Vehicle_Age",
    "Mileage",
    "Estimated_Annual_Mileage",
    "Fiscal Power"
]


# ============================================================
# Equipment parsing
# ============================================================

def items(value):

    if isinstance(value, str):
        value = ast.literal_eval(value)

    return sorted({
        s.strip()
        for s in value
        if s.strip()
    })


# ============================================================
# Deterministic feature engineering
# ============================================================

def engineer(X):

    z = X.copy()

    z["Vehicle_Age"] = REFERENCE_YEAR - z["Year"]

    if (z["Vehicle_Age"] < 0).any():
        raise ValueError("Year exceeds reference year")

    z["Estimated_Annual_Mileage"] = (
        z["Mileage"]
        / z["Vehicle_Age"].clip(lower=1)
    )

    z["Number of Doors"] = (
        pd.to_numeric(z["Number of Doors"])
        .astype("Int64")
    )

    for c in CATS + ["Model", "Gearbox"]:

        z[c] = (
            z[c]
            .astype("string")
            .str.strip()
            .fillna("__MISSING__")
            .astype(object)
        )

    z["Brand_Model"] = (
        z["Brand"]
        + " | "
        + z["Model"]
    )

    return z


# ============================================================
# Preprocessing pipeline
# ============================================================

def build_preprocessor(min_frequency=10):

    numeric = Pipeline([

        (
            "impute",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "scale",
            StandardScaler()
        )

    ])

    columns = ColumnTransformer(

        transformers=[

            (
                "num",
                numeric,
                NUM
            ),

            (
                "flags",
                "passthrough",
                FLAGS
            ),

            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATS
            ),

            (
                "gear",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore"
                ),
                ["Gearbox"]
            ),

            (
                "model",
                OneHotEncoder(
                    min_frequency=min_frequency,
                    handle_unknown="infrequent_if_exist"
                ),
                ["Brand_Model"]
            ),

            (
                "equipment",
                CountVectorizer(
                    analyzer=items,
                    binary=True
                ),
                "Equipment"
            )

        ],

        remainder="drop",
        sparse_threshold=1.0

    )

    return Pipeline([

        (
            "features",
            FunctionTransformer(
                engineer,
                validate=False
            )
        ),

        (
            "columns",
            columns
        )

    ])
