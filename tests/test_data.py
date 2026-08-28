import pandas as pd

from song_bpm.data import (
    split_features_target,
)


def test_split_features_target():
    dataframe = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "feature_a": [
                0.1,
                0.2,
                0.3,
            ],
            "feature_b": [
                1.0,
                2.0,
                3.0,
            ],
            "BeatsPerMinute": [
                100.0,
                120.0,
                140.0,
            ],
        }
    )

    X, y, id_column = (
        split_features_target(
            dataframe
        )
    )

    assert (
        "BeatsPerMinute"
        not in X.columns
    )

    assert "id" not in X.columns

    assert id_column == "id"

    assert len(y) == 3
