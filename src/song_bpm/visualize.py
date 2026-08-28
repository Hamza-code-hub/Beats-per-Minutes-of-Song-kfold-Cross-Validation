"""
Visualization helpers.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _path(path):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def plot_target_distribution(
    y,
    output_path,
):
    output_path = _path(
        output_path
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        y,
        bins=35,
        edgecolor="black",
    )

    plt.xlabel(
        "Beats Per Minute"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "BPM Target Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_actual_vs_predicted(
    y_true,
    y_pred,
    output_path,
):
    output_path = _path(
        output_path
    )

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )

    lower = min(
        y_true.min(),
        y_pred.min(),
    )

    upper = max(
        y_true.max(),
        y_pred.max(),
    )

    plt.figure(
        figsize=(7, 6)
    )

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.45,
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
    )

    plt.xlabel(
        "Actual BPM"
    )

    plt.ylabel(
        "Predicted BPM"
    )

    plt.title(
        "OOF Actual vs Predicted BPM"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_residuals(
    y_true,
    y_pred,
    output_path,
):
    output_path = _path(
        output_path
    )

    residuals = (
        np.asarray(y_true)
        - np.asarray(y_pred)
    )

    plt.figure(
        figsize=(7, 5)
    )

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.45,
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.xlabel(
        "Predicted BPM"
    )

    plt.ylabel(
        "Residual"
    )

    plt.title(
        "OOF Residual Analysis"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_model_comparison(
    model_results,
    output_path,
):
    output_path = _path(
        output_path
    )

    names = list(
        model_results.keys()
    )

    scores = [
        model_results[
            name
        ]["rmse_mean"]
        for name in names
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        names,
        scores,
    )

    plt.ylabel(
        "Mean K-Fold RMSE"
    )

    plt.title(
        "Model Cross-Validation Comparison"
    )

    plt.xticks(
        rotation=15
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
