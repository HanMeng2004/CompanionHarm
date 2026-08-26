from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_COLUMNS = {
    "participant_id",
    "_source_row_number",
    "raw_harm_type_votes",
    "normalized_harm_type_votes",
    "harm_type_vote_counts",
    "prediction_raw",
    "prediction_reasoning",
    "error_message",
}
ABSOLUTE_PATH = re.compile(
    r"(?:[A-Za-z]:"
    + r"\\(?:Users|Documents|Projects?|Workspace|Other_Project)|/"
    + "home/|/"
    + "Users/)",
    re.IGNORECASE,
)
FORBIDDEN_RELEASE_TEXT = ("Speed" + "G1111", "Biased" + " opinion")


def fail(message: str) -> None:
    raise AssertionError(message)


def main() -> None:
    expected_split_rows = {"train": 4222, "dev": 1403, "test": 1391}
    split_frames: dict[str, pd.DataFrame] = {}
    conversation_sets: dict[str, set[str]] = {}
    for split, expected_rows in expected_split_rows.items():
        path = ROOT / "data" / "splits" / f"{split}.csv"
        frame = pd.read_csv(path)
        if len(frame) != expected_rows:
            fail(f"{path}: expected {expected_rows} rows, found {len(frame)}")
        if frame["utterance_id"].duplicated().any():
            fail(f"{path}: duplicate utterance IDs")
        if not frame["speaker"].eq("Replika").all():
            fail(f"{path}: non-Replika rows present")
        if FORBIDDEN_COLUMNS & set(frame.columns):
            fail(f"{path}: forbidden columns present")
        split_frames[split] = frame
        conversation_sets[split] = set(frame["conversation_id"].astype(str))

    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = conversation_sets[left] & conversation_sets[right]
        if overlap:
            fail(f"Conversation leakage between {left} and {right}: {len(overlap)}")

    test_ids = set(split_frames["test"]["utterance_id"].astype(str))
    prediction_files = sorted((ROOT / "results" / "predictions").glob("*.csv"))
    if len(prediction_files) != 24:
        fail(f"Expected 24 prediction files, found {len(prediction_files)}")
    conditions: set[tuple[str, str]] = set()
    for path in prediction_files:
        frame = pd.read_csv(path)
        if len(frame) != 1391:
            fail(f"{path}: expected 1,391 rows")
        if set(frame["utterance_id"].astype(str)) != test_ids:
            fail(f"{path}: test item set mismatch")
        forbidden = FORBIDDEN_COLUMNS & set(frame.columns)
        if forbidden:
            fail(f"{path}: forbidden columns {sorted(forbidden)}")
        conditions.add((str(frame["model"].iloc[0]), str(frame["prompt_name"].iloc[0])))
    if len(conditions) != 24:
        fail(f"Expected 24 unique conditions, found {len(conditions)}")

    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".csv",
            ".py",
            ".md",
            ".json",
            ".txt",
            ".yml",
            ".yaml",
        }:
            text = path.read_text(encoding="utf-8")
            if ABSOLUTE_PATH.search(text):
                fail(f"Local absolute path found in {path.relative_to(ROOT)}")
            for forbidden_text in FORBIDDEN_RELEASE_TEXT:
                if forbidden_text in text:
                    fail(
                        f"Forbidden release text {forbidden_text!r} found in "
                        f"{path.relative_to(ROOT)}"
                    )

    print(
        "Artifact verification passed: 7,016 released utterances, "
        "zero conversation overlap, 24 complete benchmark conditions, "
        "no forbidden columns, local paths, stale model identifiers, "
        "or deprecated taxonomy terms."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        raise
