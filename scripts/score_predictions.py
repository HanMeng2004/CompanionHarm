from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benchmark_metrics import write_metric_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute benchmark metrics from a prediction CSV."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--labels-data", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--prediction-column", default="pred_label")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions)
    output_prefix = args.output_prefix or args.predictions.with_suffix("")
    label_source = (
        pd.read_csv(args.labels_data)
        if args.labels_data.exists()
        else predictions
    )
    labels = sorted(
        {
            str(value).strip()
            for value in label_source[args.label_column].dropna().tolist()
            if str(value).strip()
        }
    )
    metrics = write_metric_artifacts(
        predictions,
        output_prefix,
        label_column=args.label_column,
        prediction_column=args.prediction_column,
        labels=labels,
        metadata={"predictions": str(args.predictions)},
    )
    print(
        "accuracy={accuracy:.4f}, macro_f1={macro_f1:.4f}, weighted_f1={weighted_f1:.4f}".format(
            **metrics
        )
    )


if __name__ == "__main__":
    main()
