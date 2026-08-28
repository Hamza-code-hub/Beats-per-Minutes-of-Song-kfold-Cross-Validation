"""
Dataset loading and validation utilities.
"""

from pathlib import Path

import pandas as pd


COMMON_ID_COLUMNS = (
    "id",
    "Id",
    "ID",
    "row_id",
    "RowId",
    "rowid",
)


def load_csv(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(
            f"Dataset is empty: {path}"
        )

    return dataframe


def detect_id_column(dataframe):
    for column in COMMON_ID_COLUMNS:
        if column in dataframe.columns:
            return column

    return None


def split_features_target(
    dataframe,
    target_column="BeatsPerMinute",
    id_column=None,
):
    if target_column not in dataframe.columns:
        raise ValueError(
            f"Target column '{target_column}' "
            "was not found."
        )

    if id_column is None:
        id_column = detect_id_column(
            dataframe
        )

    drop_columns = [
        target_column
    ]

    if (
        id_column
        and id_column in dataframe.columns
    ):
        drop_columns.append(
            id_column
        )

    X = dataframe.drop(
        columns=drop_columns
    ).copy()

    y = dataframe[
        target_column
    ].copy()

    if X.empty:
        raise ValueError(
            "No training features remain."
        )

    return X, y, id_column


def prepare_test_features(
    dataframe,
    id_column=None,
):
    if id_column is None:
        id_column = detect_id_column(
            dataframe
        )

    ids = None

    if (
        id_column
        and id_column in dataframe.columns
    ):
        ids = dataframe[
            id_column
        ].copy()

        features = dataframe.drop(
            columns=[id_column]
        ).copy()

    else:
        features = dataframe.copy()

    return features, ids, id_column
