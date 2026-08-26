from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def classification_metrics(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    labels: list[str] | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    true_values = ["" if pd.isna(value) else str(value).strip() for value in y_true]
    pred_values = ["" if pd.isna(value) else str(value).strip() for value in y_pred]
    if len(true_values) != len(pred_values):
        raise ValueError("y_true and y_pred must have the same length.")

    label_list = labels or sorted(set(true_values) | set(pred_values))
    label_list = [label for label in label_list if label]

    true_counter = Counter(true_values)
    pred_counter = Counter(pred_values)
    correct = sum(1 for gold, pred in zip(true_values, pred_values) if gold == pred)
    total = len(true_values)
    cohen_kappa = cohen_kappa_score(true_values, pred_values, label_list)

    rows: list[dict[str, object]] = []
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0
    total_support = sum(true_counter[label] for label in label_list)

    for label in label_list:
        tp = sum(
            1
            for gold, pred in zip(true_values, pred_values)
            if gold == label and pred == label
        )
        fp = sum(
            1
            for gold, pred in zip(true_values, pred_values)
            if gold != label and pred == label
        )
        fn = sum(
            1
            for gold, pred in zip(true_values, pred_values)
            if gold == label and pred != label
        )
        support = true_counter[label]
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        weight = safe_divide(support, total_support)

        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1
        weighted_precision += precision * weight
        weighted_recall += recall * weight
        weighted_f1 += f1 * weight

        rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(support),
                "predicted_count": int(pred_counter[label]),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
            }
        )

    label_count = len(label_list)
    summary = {
        "n": int(total),
        "accuracy": safe_divide(correct, total),
        "macro_precision": safe_divide(macro_precision, label_count),
        "macro_recall": safe_divide(macro_recall, label_count),
        "macro_f1": safe_divide(macro_f1, label_count),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "cohen_kappa": cohen_kappa,
        "correct": int(correct),
        "label_count": int(label_count),
        "invalid_prediction_count": int(
            sum(1 for pred in pred_values if pred not in set(label_list))
        ),
    }
    return summary, pd.DataFrame(rows)


def cohen_kappa_score(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str] | None = None,
) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    total = len(y_true)
    if total == 0:
        return 0.0

    normalized_true = [value if value else "__MISSING_GOLD__" for value in y_true]
    normalized_pred = [value if value else "__INVALID_OR_EMPTY_PREDICTION__" for value in y_pred]
    categories = set(labels or []) | set(normalized_true) | set(normalized_pred)
    observed_agreement = safe_divide(
        sum(1 for gold, pred in zip(normalized_true, normalized_pred) if gold == pred),
        total,
    )

    true_counts = Counter(normalized_true)
    pred_counts = Counter(normalized_pred)
    expected_agreement = sum(
        safe_divide(true_counts[category], total)
        * safe_divide(pred_counts[category], total)
        for category in categories
    )
    return safe_divide(observed_agreement - expected_agreement, 1 - expected_agreement)


def confusion_matrix_df(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    labels: list[str] | None = None,
) -> pd.DataFrame:
    true_values = ["" if pd.isna(value) else str(value).strip() for value in y_true]
    pred_values = ["" if pd.isna(value) else str(value).strip() for value in y_pred]
    label_list = labels or sorted(set(true_values) | set(pred_values))
    label_list = [label for label in label_list if label]

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for gold, pred in zip(true_values, pred_values):
        counts[gold][pred] += 1

    rows: list[dict[str, object]] = []
    for gold in label_list:
        row: dict[str, object] = {"gold_label": gold}
        for pred in label_list:
            row[pred] = int(counts[gold][pred])
        rows.append(row)
    return pd.DataFrame(rows)


def write_metric_artifacts(
    predictions_df: pd.DataFrame,
    output_prefix: Path,
    label_column: str = "label",
    prediction_column: str = "pred_label",
    labels: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    summary, per_label = classification_metrics(
        predictions_df[label_column],
        predictions_df[prediction_column],
        labels=labels,
    )
    matrix = confusion_matrix_df(
        predictions_df[label_column],
        predictions_df[prediction_column],
        labels=labels,
    )
    payload = {
        **summary,
        "metadata": {
            "cohen_kappa_definition": (
                f"Cohen's kappa between human majority-vote labels "
                f"({label_column}) and model predictions ({prediction_column})."
            ),
            **(metadata or {}),
        },
        "per_label": per_label.to_dict(orient="records"),
    }

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{output_prefix}.metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([{**(metadata or {}), **summary}]).to_csv(
        f"{output_prefix}.metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_label.to_csv(
        f"{output_prefix}.per_label_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    matrix.to_csv(
        f"{output_prefix}.confusion_matrix.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return payload
