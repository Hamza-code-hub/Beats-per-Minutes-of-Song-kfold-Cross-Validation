"""
Generate BPM predictions and Kaggle-style submission.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    MODEL_DIR,
    MODEL_FILENAME,
)

from .data import (
    load_csv,
    prepare_test_features,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=str(
            MODEL_DIR
            / MODEL_FILENAME
        ),
    )

    parser.add_argument(
        "--test",
        required=True,
    )

    parser.add_argument(
        "--output",
        default=(
            "outputs/submission.csv"
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    artifact = joblib.load(
        args.model
    )

    pipeline = artifact[
        "pipeline"
    ]

    target_column = artifact[
        "target_column"
    ]

    id_column = artifact.get(
        "id_column"
    )

    test_frame = load_csv(
        args.test
    )

    X_test, ids, detected_id = (
        prepare_test_features(
            test_frame,
            id_column=id_column,
        )
    )

    predictions = pipeline.predict(
        X_test
    )

    submission = pd.DataFrame()

    final_id_column = (
        id_column
        or detected_id
    )

    if (
        ids is not None
        and final_id_column
    ):
        submission[
            final_id_column
        ] = ids.values

    submission[
        target_column
    ] = predictions

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    submission.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Submission saved to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
