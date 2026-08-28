"""
Model definitions and preprocessing.
"""

from sklearn.compose import ColumnTransformer

from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .config import RANDOM_SEED


def create_preprocessor(X):
    numeric_columns = (
        X.select_dtypes(
            include=["number", "bool"]
        )
        .columns
        .tolist()
    )

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_registry():
    return {
        "random_forest": (
            RandomForestRegressor(
                n_estimators=350,
                max_features="sqrt",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
        ),

        "extra_trees": (
            ExtraTreesRegressor(
                n_estimators=350,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
        ),

        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=350,
                random_state=RANDOM_SEED,
            )
        ),
    }


def build_pipeline(
    X,
    estimator,
):
    preprocessor = create_preprocessor(
        X
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                estimator,
            ),
        ]
    )
