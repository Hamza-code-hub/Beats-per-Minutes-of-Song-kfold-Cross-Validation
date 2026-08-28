import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
)

from song_bpm.cross_validation import (
    run_kfold,
)

from song_bpm.models import (
    build_pipeline,
)


def test_kfold_returns_every_prediction():
    X = pd.DataFrame(
        {
            "feature_1": np.arange(
                30
            ),
            "feature_2": np.linspace(
                0,
                1,
                30,
            ),
        }
    )

    y = pd.Series(
        np.linspace(
            80,
            160,
            30,
        )
    )

    model = RandomForestRegressor(
        n_estimators=10,
        random_state=42,
    )

    pipeline = build_pipeline(
        X,
        model,
    )

    folds, summary, predictions = (
        run_kfold(
            pipeline,
            X,
            y,
            n_splits=3,
        )
    )

    assert len(folds) == 3

    assert (
        len(predictions)
        == len(X)
    )

    assert (
        "rmse_mean"
        in summary
    )
