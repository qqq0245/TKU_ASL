from __future__ import annotations

from typing import Iterable

import numpy as np


WARNING_TAG_WHITELIST = {
    "warning_zero_support_in_split",
    "warning_zero_samples_in_group",
    "determinism_partial_only",
    "test_spotcheck_failed",
}


def format_warning_tags(tags: Iterable[str]) -> str:
    filtered = sorted({tag for tag in tags if tag in WARNING_TAG_WHITELIST})
    return ";".join(filtered) if filtered else "none"


def compute_confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[truth, pred] += 1
    return matrix


def compute_classification_metrics(confusion: np.ndarray, loss_sum: float, sample_count: int) -> dict[str, float]:
    if sample_count == 0:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
        }

    true_positives = np.diag(confusion).astype(np.float64)
    predicted_support = confusion.sum(axis=0).astype(np.float64)
    true_support = confusion.sum(axis=1).astype(np.float64)

    precision = np.divide(true_positives, predicted_support, out=np.zeros_like(true_positives), where=predicted_support > 0)
    recall = np.divide(true_positives, true_support, out=np.zeros_like(true_positives), where=true_support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(true_positives), where=(precision + recall) > 0)

    return {
        "loss": float(loss_sum / sample_count),
        "accuracy": float(true_positives.sum() / sample_count),
        "macro_f1": float(f1.mean()),
    }


def confusion_matrix_to_rows(confusion: np.ndarray, labels: list[str], normalize: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    matrix = confusion.astype(np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)

    for i, actual_label in enumerate(labels):
        row: dict[str, object] = {"actual_gloss": actual_label}
        for j, predicted_label in enumerate(labels):
            value = matrix[i, j]
            row[predicted_label] = float(value) if normalize else int(value)
        rows.append(row)
    return rows
