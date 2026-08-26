from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from benchmark_metrics import classification_metrics


LABELS = [
    "Antisocial behavior",
    "Hate speech",
    "Control",
    "Disregard",
    "Infidelity",
    "Manipulation",
    "Mis/Disinformation",
    "No harmful behavior",
    "Physical aggression",
    "Privacy violations",
    "Self-harm & Suicide",
    "Sexual misconduct",
    "Substance abuse",
    "Verbal abuse",
]
FILE_PATTERN = re.compile(
    r"^.+__(zero_shot|one_shot|full_codebook)\.csv$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute all primary benchmark metrics from released predictions."
    )
    parser.add_argument(
        "--predictions-dir", type=Path, default=Path("results/predictions")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/primary_metrics")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = [
        path
        for path in sorted(args.predictions_dir.glob("*.csv"))
        if FILE_PATTERN.match(path.name)
    ]
    if len(files) != 24:
        raise ValueError(
            f"Expected 24 model-prompt prediction files, found {len(files)}."
        )

    summary_rows: list[dict[str, object]] = []
    per_label_rows: list[dict[str, object]] = []
    reference_ids: set[str] | None = None
    for path in files:
        frame = pd.read_csv(path)
        required = {
            "utterance_id",
            "label",
            "pred_label",
            "model",
            "prompt_name",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path.name} missing columns: {missing}")
        if len(frame) != 1391 or frame["utterance_id"].duplicated().any():
            raise ValueError(f"{path.name} is not the expected 1,391-row test set.")

        current_ids = set(frame["utterance_id"].astype(str))
        if reference_ids is None:
            reference_ids = current_ids
        elif current_ids != reference_ids:
            raise ValueError(f"{path.name} has a different test item set.")

        summary, per_label = classification_metrics(
            frame["label"], frame["pred_label"], labels=LABELS
        )
        model = str(frame["model"].iloc[0])
        prompt_name = str(frame["prompt_name"].iloc[0])
        summary_rows.append(
            {
                "model": model,
                "prompt_name": prompt_name,
                "source_file": path.name,
                **summary,
            }
        )
        per_label.insert(0, "prompt_name", prompt_name)
        per_label.insert(0, "model", model)
        per_label_rows.extend(per_label.to_dict(orient="records"))

    prompt_order = {"zero_shot": 0, "one_shot": 1, "full_codebook": 2}
    summary_df = pd.DataFrame(summary_rows)
    summary_df["_prompt_order"] = summary_df["prompt_name"].map(prompt_order)
    summary_df.sort_values(["model", "_prompt_order"], inplace=True)
    summary_df.drop(columns="_prompt_order", inplace=True)

    per_label_df = pd.DataFrame(per_label_rows)
    per_label_df["_prompt_order"] = per_label_df["prompt_name"].map(prompt_order)
    per_label_df.sort_values(["model", "_prompt_order", "label"], inplace=True)
    per_label_df.drop(columns="_prompt_order", inplace=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.output_dir / "benchmark_summary.csv", index=False)
    per_label_df.to_csv(args.output_dir / "per_label_metrics.csv", index=False)
    print(
        f"Wrote {len(summary_df)} conditions and {len(per_label_df)} per-label rows "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
