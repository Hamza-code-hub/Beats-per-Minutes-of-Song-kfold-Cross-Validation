"""
K-Fold cross-validation utilities.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import KFold

from .config import (
    N_SPLITS,
    RANDOM_SEED,
)


def run_kfold(
    pipeline,
    X,
    y,
    n_splits=N_SPLITS,
):
    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    oof_predictions = np.zeros(
        len(X),
        dtype=float,
    )

    fold_rows = []

    for fold_number, (
        train_index,
        validation_index,
    ) in enumerate(
        kfold.split(X),
        start=1,
    ):
        X_train = X.iloc[
            train_index
        ]

        X_validation = X.iloc[
            validation_index
        ]

        y_train = y.iloc[
            train_index
        ]

        y_validation = y.iloc[
            validation_index
        ]

        fold_pipeline = clone(
            pipeline
        )

        fold_pipeline.fit(
            X_train,
            y_train,
        )

        predictions = (
            fold_pipeline.predict(
                X_validation
            )
        )

        oof_predictions[
            validation_index
        ] = predictions

        rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_validation,
                    predictions,
                )
            )
        )

        mae = float(
            mean_absolute_error(
                y_validation,
                predictions,
            )
        )

        r2 = float(
            r2_score(
                y_validation,
                predictions,
            )
        )

        fold_rows.append(
            {
                "fold": fold_number,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
            }
        )

    results = pd.DataFrame(
        fold_rows
    )

    summary = {
        "rmse_mean": float(
            results[
                "rmse"
            ].mean()
        ),
        "rmse_std": float(
            results[
                "rmse"
            ].std()
        ),
        "mae_mean": float(
            results[
                "mae"
            ].mean()
        ),
        "r2_mean": float(
            results[
                "r2"
            ].mean()
        ),
    }

    return (
        results,
        summary,
        oof_predictions,
    )
