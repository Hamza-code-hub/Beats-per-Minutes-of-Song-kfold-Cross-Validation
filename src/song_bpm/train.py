"""
Train and compare BPM regression models
using K-Fold cross-validation.
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    DEFAULT_TARGET,
    MODEL_DIR,
    MODEL_FILENAME,
    N_SPLITS,
    OUTPUT_DIR,
)

from .cross_validation import (
    run_kfold,
)

from .data import (
    load_csv,
    split_features_target,
)

from .models import (
    build_pipeline,
    model_registry,
)

from .visualize import (
    plot_actual_vs_predicted,
    plot_model_comparison,
    plot_residuals,
    plot_target_distribution,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Song BPM prediction "
            "with K-Fold validation"
        )
    )

    parser.add_argument(
        "--data",
        required=True,
    )

    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET,
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=N_SPLITS,
    )

    parser.add_argument(
        "--id-column",
        default=None,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    dataframe = load_csv(
        args.data
    )

    X, y, id_column = (
        split_features_target(
            dataframe,
            target_column=args.target,
            id_column=args.id_column,
        )
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    registry = model_registry()

    summaries = {}
    detailed_results = []
    best_name = None
    best_rmse = float("inf")
    best_oof = None
    best_pipeline = None

    for name, estimator in (
        registry.items()
    ):
        print(
            f"\nEvaluating: {name}"
        )

        pipeline = build_pipeline(
            X,
            estimator,
        )

        fold_results, summary, oof = (
            run_kfold(
                pipeline,
                X,
                y,
                n_splits=args.folds,
            )
        )

        summaries[
            name
        ] = summary

        fold_results[
            "model"
        ] = name

        detailed_results.append(
            fold_results
        )

        print(
            "Mean RMSE: "
            f"{summary['rmse_mean']:.6f}"
        )

        if (
            summary["rmse_mean"]
            < best_rmse
        ):
            best_rmse = (
                summary[
                    "rmse_mean"
                ]
            )

            best_name = name
            best_oof = oof
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError(
            "No model was successfully evaluated."
        )

    print(
        f"\nBest model: {best_name}"
    )

    print(
        f"CV RMSE: {best_rmse:.6f}"
    )

    # Train selected model on all training data.
    best_pipeline.fit(
        X,
        y,
    )

    model_path = (
        MODEL_DIR
        / MODEL_FILENAME
    )

    joblib.dump(
        {
            "pipeline": best_pipeline,
            "target_column": args.target,
            "id_column": id_column,
            "best_model": best_name,
            "cv_summary": summaries[
                best_name
            ],
        },
        model_path,
    )

    pd.concat(
        detailed_results,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR
        / "cv_results.csv",
        index=False,
    )

    oof_frame = pd.DataFrame(
        {
            "actual_bpm": y,
            "predicted_bpm": best_oof,
            "residual": (
                y.to_numpy()
                - best_oof
            ),
        }
    )

    oof_frame.to_csv(
        OUTPUT_DIR
        / "oof_predictions.csv",
        index=False,
    )

    with (
        OUTPUT_DIR
        / "model_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "best_model": best_name,
                "models": summaries,
            },
            file,
            indent=2,
        )

    plot_target_distribution(
        y,
        OUTPUT_DIR
        / "target_distribution.png",
    )

    plot_actual_vs_predicted(
        y,
        best_oof,
        OUTPUT_DIR
        / "actual_vs_predicted.png",
    )

    plot_residuals(
        y,
        best_oof,
        OUTPUT_DIR
        / "residuals.png",
    )

    plot_model_comparison(
        summaries,
        OUTPUT_DIR
        / "model_comparison.png",
    )

    print(
        f"\nSaved model to: {model_path}"
    )


if __name__ == "__main__":
    main()
