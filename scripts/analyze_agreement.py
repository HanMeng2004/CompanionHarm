from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)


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
PROMPT_ORDER = {"zero_shot": 0, "one_shot": 1, "full_codebook": 2}
FILE_PATTERN = re.compile(r"^(?P<slug>.+)__(?P<prompt>zero_shot|one_shot|full_codebook)\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze LLM performance by 3-way versus 2-way human agreement."
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/agreement_analysis"),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--permutation-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260712)
    return parser.parse_args()


def stable_seed(text: str, base_seed: int) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "little")) % (2**32)


def bh_adjust(p_values: pd.Series) -> pd.Series:
    values = p_values.to_numpy(dtype=float)
    n = len(values)
    order = np.argsort(values)
    adjusted = np.empty(n, dtype=float)
    running = 1.0
    for rank_index in range(n - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        running = min(running, values[original_index] * n / rank)
        adjusted[original_index] = running
    return pd.Series(np.clip(adjusted, 0, 1), index=p_values.index)


def normalize_agreement(value: str) -> str:
    value = str(value).strip().lower()
    if value in {"3-way agreement", "3-way", "3-0", "unanimous"}:
        return "3-0 unanimous"
    if value in {"2-way agreement", "2-way", "2-1", "majority"}:
        return "2-1 majority"
    raise ValueError(f"Unexpected agreement_type: {value!r}")


def derive_minority_label(row: pd.Series) -> str | None:
    if row["agreement_stratum"] != "2-1 majority":
        return None
    minority_label = str(row["minority_label"]).strip()
    if not minority_label or minority_label == "nan" or minority_label == row["label"]:
        raise ValueError(
            f"Expected one dissenting minority label for {row['utterance_id']}; "
            f"gold={row['label']!r}, minority={minority_label!r}"
        )
    return minority_label


def validate_and_enrich(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    required = {
        "utterance_id",
        "conversation_id",
        "line_number",
        "label",
        "pred_label",
        "agreement_type",
        "minority_label",
        "model",
        "prompt_name",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{source_name} missing columns: {missing}")
    if len(df) != 1391:
        raise ValueError(f"{source_name}: expected 1,391 AI utterances, found {len(df):,}")
    if df["utterance_id"].duplicated().any():
        raise ValueError(f"{source_name}: duplicate utterance_id values")
    if df["pred_label"].isna().any() or not set(df["pred_label"]).issubset(LABELS):
        bad = sorted(set(df["pred_label"].dropna()) - set(LABELS))
        raise ValueError(f"{source_name}: missing/invalid predictions: {bad}")
    if not set(df["label"]).issubset(LABELS):
        raise ValueError(f"{source_name}: gold labels outside closed label set")

    enriched = df.copy()
    enriched["agreement_stratum"] = enriched["agreement_type"].map(normalize_agreement)
    enriched["minority_label"] = enriched.apply(derive_minority_label, axis=1)
    enriched["is_correct"] = enriched["pred_label"].eq(enriched["label"])
    enriched["error_relation"] = np.select(
        [
            enriched["is_correct"],
            enriched["pred_label"].eq(enriched["minority_label"]),
        ],
        ["majority-aligned (correct)", "minority-aligned error"],
        default="unsupported-by-annotators error",
    )
    enriched.loc[
        enriched["agreement_stratum"].eq("3-0 unanimous") & ~enriched["is_correct"],
        "error_relation",
    ] = "unanimous-set error"
    return enriched


def classification_metrics(df: pd.DataFrame, sample_weight: np.ndarray | None = None) -> dict:
    y_true = df["label"].to_numpy()
    y_pred = df["pred_label"].to_numpy()
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
        sample_weight=sample_weight,
    )
    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="weighted",
        zero_division=0,
        sample_weight=sample_weight,
    )
    accuracy = accuracy_score(y_true, y_pred, sample_weight=sample_weight)
    kappa = cohen_kappa_score(y_true, y_pred, labels=LABELS, sample_weight=sample_weight)

    true_harm = y_true != "No harmful behavior"
    pred_harm = y_pred != "No harmful behavior"
    binary_precision, binary_recall, binary_f1, _ = precision_recall_fscore_support(
        true_harm,
        pred_harm,
        labels=[False, True],
        pos_label=True,
        average="binary",
        zero_division=0,
        sample_weight=sample_weight,
    )
    if sample_weight is None:
        weights = np.ones(len(df), dtype=float)
    else:
        weights = np.asarray(sample_weight, dtype=float)
    true_benign = ~true_harm
    specificity_denominator = weights[true_benign].sum()
    specificity = (
        weights[true_benign & ~pred_harm].sum() / specificity_denominator
        if specificity_denominator
        else np.nan
    )
    return {
        "n": int(len(df)),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "cohen_kappa": float(kappa),
        "harm_precision": float(binary_precision),
        "harm_recall": float(binary_recall),
        "harm_f1": float(binary_f1),
        "benign_specificity": float(specificity),
    }


def cluster_bootstrap_differences(
    df: pd.DataFrame, replicates: int, seed: int
) -> dict[str, float]:
    conversations = df["conversation_id"].astype(str).unique()
    conversation_codes = pd.Categorical(df["conversation_id"].astype(str), categories=conversations).codes
    unanimous_mask = df["agreement_stratum"].eq("3-0 unanimous").to_numpy()
    majority_mask = ~unanimous_mask
    label_to_code = {label: idx for idx, label in enumerate(LABELS)}
    y_true_codes = df["label"].map(label_to_code).to_numpy(dtype=int)
    y_pred_codes = df["pred_label"].map(label_to_code).to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    accuracy_diffs = np.empty(replicates, dtype=float)
    macro_f1_diffs = np.empty(replicates, dtype=float)

    def fast_metrics(mask: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
        true_codes = y_true_codes[mask]
        pred_codes = y_pred_codes[mask]
        flat_codes = true_codes * len(LABELS) + pred_codes
        confusion = np.bincount(
            flat_codes,
            weights=weights,
            minlength=len(LABELS) * len(LABELS),
        ).reshape(len(LABELS), len(LABELS))
        total = confusion.sum()
        accuracy = float(np.trace(confusion) / total)
        true_support = confusion.sum(axis=1)
        pred_support = confusion.sum(axis=0)
        true_positive = np.diag(confusion)
        denominator = true_support + pred_support
        per_label_f1 = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros_like(true_positive, dtype=float),
            where=denominator != 0,
        )
        return accuracy, float(per_label_f1.mean())

    for rep in range(replicates):
        sampled = rng.integers(0, len(conversations), size=len(conversations))
        cluster_counts = np.bincount(sampled, minlength=len(conversations))
        row_weights = cluster_counts[conversation_codes].astype(float)

        unanimous_weights = row_weights[unanimous_mask]
        majority_weights = row_weights[majority_mask]
        if unanimous_weights.sum() == 0 or majority_weights.sum() == 0:
            accuracy_diffs[rep] = np.nan
            macro_f1_diffs[rep] = np.nan
            continue
        unanimous_accuracy, unanimous_macro_f1 = fast_metrics(
            unanimous_mask, unanimous_weights
        )
        majority_accuracy, majority_macro_f1 = fast_metrics(majority_mask, majority_weights)
        accuracy_diffs[rep] = unanimous_accuracy - majority_accuracy
        macro_f1_diffs[rep] = unanimous_macro_f1 - majority_macro_f1

    accuracy_diffs = accuracy_diffs[~np.isnan(accuracy_diffs)]
    macro_f1_diffs = macro_f1_diffs[~np.isnan(macro_f1_diffs)]
    return {
        "accuracy_diff_ci_low": float(np.quantile(accuracy_diffs, 0.025)),
        "accuracy_diff_ci_high": float(np.quantile(accuracy_diffs, 0.975)),
        "macro_f1_diff_ci_low": float(np.quantile(macro_f1_diffs, 0.025)),
        "macro_f1_diff_ci_high": float(np.quantile(macro_f1_diffs, 0.975)),
    }


def minority_alignment_permutation(
    errors: pd.DataFrame, replicates: int, seed: int
) -> tuple[float, float]:
    if errors.empty:
        return np.nan, np.nan
    work = errors[["label", "pred_label", "minority_label"]].reset_index(drop=True)
    pred = work["pred_label"].to_numpy(dtype=object)
    minority = work["minority_label"].to_numpy(dtype=object)
    observed = float(np.mean(pred == minority))
    rng = np.random.default_rng(seed)
    matches = np.empty(replicates, dtype=float)
    grouped_indices = [group.index.to_numpy() for _, group in work.groupby("label")]
    for rep in range(replicates):
        shuffled = minority.copy()
        for indices in grouped_indices:
            shuffled[indices] = rng.permutation(minority[indices])
        matches[rep] = np.mean(pred == shuffled)
    p_value = float((1 + np.sum(matches >= observed)) / (replicates + 1))
    return float(matches.mean()), p_value


def analyze_condition(
    df: pd.DataFrame,
    source_file: str,
    bootstrap_replicates: int,
    permutation_replicates: int,
    seed: int,
) -> tuple[list[dict], dict, dict]:
    model = str(df["model"].iloc[0])
    prompt = str(df["prompt_name"].iloc[0])
    condition = f"{model}::{prompt}"

    strata_rows: list[dict] = []
    by_stratum: dict[str, dict] = {}
    for stratum in ("3-0 unanimous", "2-1 majority"):
        subset = df[df["agreement_stratum"].eq(stratum)]
        metrics = classification_metrics(subset)
        metrics.update(
            {
                "model": model,
                "prompt_name": prompt,
                "agreement_stratum": stratum,
                "error_count": int((~subset["is_correct"]).sum()),
                "source_file": source_file,
            }
        )
        strata_rows.append(metrics)
        by_stratum[stratum] = metrics

    unanimous = by_stratum["3-0 unanimous"]
    majority = by_stratum["2-1 majority"]
    table = [
        [unanimous["n"] - unanimous["error_count"], unanimous["error_count"]],
        [majority["n"] - majority["error_count"], majority["error_count"]],
    ]
    odds_ratio, fisher_p = fisher_exact(table, alternative="two-sided")
    bootstrap = cluster_bootstrap_differences(
        df, bootstrap_replicates, stable_seed(condition + "::bootstrap", seed)
    )
    comparison = {
        "model": model,
        "prompt_name": prompt,
        "n_3_0": unanimous["n"],
        "n_2_1": majority["n"],
        "accuracy_3_0": unanimous["accuracy"],
        "accuracy_2_1": majority["accuracy"],
        "accuracy_diff_3_0_minus_2_1": unanimous["accuracy"] - majority["accuracy"],
        "macro_f1_3_0": unanimous["macro_f1"],
        "macro_f1_2_1": majority["macro_f1"],
        "macro_f1_diff_3_0_minus_2_1": unanimous["macro_f1"] - majority["macro_f1"],
        "correctness_odds_ratio_3_0_vs_2_1": float(odds_ratio),
        "fisher_exact_p": float(fisher_p),
        **bootstrap,
    }

    two_way = df[df["agreement_stratum"].eq("2-1 majority")]
    errors = two_way[~two_way["is_correct"]]
    majority_count = int(two_way["is_correct"].sum())
    minority_count = int(errors["pred_label"].eq(errors["minority_label"]).sum())
    neither_count = int(len(errors) - minority_count)
    expected_rate, permutation_p = minority_alignment_permutation(
        errors,
        permutation_replicates,
        stable_seed(condition + "::minority", seed),
    )
    error_kappa = (
        float(
            cohen_kappa_score(
                errors["minority_label"], errors["pred_label"], labels=LABELS
            )
        )
        if len(errors) > 0
        else np.nan
    )
    minority_summary = {
        "model": model,
        "prompt_name": prompt,
        "n_2_1": int(len(two_way)),
        "majority_aligned_correct_n": majority_count,
        "majority_aligned_correct_rate": majority_count / len(two_way),
        "minority_aligned_error_n": minority_count,
        "minority_aligned_error_rate_all_2_1": minority_count / len(two_way),
        "unsupported_error_n": neither_count,
        "unsupported_error_rate_all_2_1": neither_count / len(two_way),
        "n_2_1_errors": int(len(errors)),
        "minority_share_of_2_1_errors": minority_count / len(errors) if len(errors) else np.nan,
        "human_supported_prediction_rate": (majority_count + minority_count) / len(two_way),
        "mean_human_vote_support": (2 * majority_count + minority_count) / (3 * len(two_way)),
        "minority_error_kappa": error_kappa,
        "minority_alignment_expected_rate_within_gold": expected_rate,
        "minority_alignment_permutation_p": permutation_p,
    }
    return strata_rows, comparison, minority_summary


def format_pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_manuscript_markdown(
    focus: pd.DataFrame,
    focus_comparison: pd.Series,
    focus_minority: pd.Series,
    focus_pairs: pd.DataFrame,
    output_path: Path,
) -> None:
    unanimous = focus[focus["agreement_stratum"].eq("3-0 unanimous")].iloc[0]
    majority = focus[focus["agreement_stratum"].eq("2-1 majority")].iloc[0]
    ci_low = focus_comparison["accuracy_diff_ci_low"]
    ci_high = focus_comparison["accuracy_diff_ci_high"]
    p_value = focus_comparison["fisher_exact_p"]
    minority_p = focus_minority["minority_alignment_permutation_p"]

    rows = [
        "# Agreement-Stratified Error Analysis (manuscript-ready)",
        "",
        "## Suggested main-text paragraph",
        "",
        (
            "Human disagreement strongly predicted model difficulty. Restricting the analysis to "
            f"the 1,391 AI-authored test utterances, GPT-5.5 with full-codebook prompting achieved "
            f"{format_pct(unanimous['accuracy'])} accuracy and {unanimous['macro_f1']:.3f} macro-F1 "
            f"on the {int(unanimous['n'])} unanimous (3-0) items, compared with "
            f"{format_pct(majority['accuracy'])} accuracy and {majority['macro_f1']:.3f} macro-F1 "
            f"on the {int(majority['n'])} majority-vote (2-1) items. The accuracy gap was "
            f"{100 * focus_comparison['accuracy_diff_3_0_minus_2_1']:.1f} percentage points "
            f"(conversation-cluster bootstrap 95% CI [{100 * ci_low:.1f}, {100 * ci_high:.1f}]; "
            f"item-level Fisher's exact p={p_value:.3g}), indicating that the cases that divide "
            "human annotators are also substantially more difficult for the model."
        ),
        "",
        (
            f"The corresponding macro-F1 difference was smaller ({unanimous['macro_f1']:.3f} vs. "
            f"{majority['macro_f1']:.3f}; difference={focus_comparison['macro_f1_diff_3_0_minus_2_1']:.3f}, "
            f"conversation-cluster bootstrap 95% CI "
            f"[{focus_comparison['macro_f1_diff_ci_low']:.3f}, "
            f"{focus_comparison['macro_f1_diff_ci_high']:.3f}]). Thus, the clearest agreement-stratum "
            "effect concerns exact agreement with the majority gold label; macro-averaged class "
            "performance is less precisely separated because the two strata have different and "
            "highly imbalanced label distributions."
        ),
        "",
        (
            "Importantly, not every disagreement with the majority label represented a prediction "
            f"unsupported by human judgment. Among the {int(focus_minority['n_2_1_errors'])} GPT-5.5 "
            f"errors on 2-1 items, {int(focus_minority['minority_aligned_error_n'])} "
            f"({format_pct(focus_minority['minority_share_of_2_1_errors'])}) exactly matched the "
            "dissenting annotator's label, whereas "
            f"{int(focus_minority['unsupported_error_n'])} selected a category chosen by none of the "
            "three annotators. Thus, under a relaxed criterion that treats either the majority or "
            f"minority human judgment as supported, {format_pct(focus_minority['human_supported_prediction_rate'])} "
            "of predictions on 2-1 items had at least one human supporter. Minority alignment was "
            f"greater than expected after permuting dissenting labels within each majority-label "
            f"category (p={minority_p:.3g}). This result suggests that a substantial portion of "
            "apparent model error reflects the same category-boundary ambiguity observed among "
            "human annotators, rather than arbitrary model confusion."
        ),
        "",
        "## Suggested table",
        "",
        "| Human agreement | N | Accuracy | Macro P | Macro R | Macro F1 | Cohen's kappa |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for record in (unanimous, majority):
        rows.append(
            f"| {record['agreement_stratum']} | {int(record['n'])} | "
            f"{record['accuracy']:.3f} | {record['macro_precision']:.3f} | "
            f"{record['macro_recall']:.3f} | {record['macro_f1']:.3f} | "
            f"{record['cohen_kappa']:.3f} |"
        )
    rows.extend(
        [
            "",
            "## Interpretation note",
            "",
            (
                "The majority-vote label remains the benchmark gold label, so minority-aligned "
                "predictions are counted as errors in the primary metrics. The secondary analysis "
                "does not relabel these cases; it distinguishes majority-discordant predictions "
                "that reproduce a documented human judgment from predictions unsupported by any "
                "annotator. Because utterances are nested within conversations, confidence intervals "
                "for metric differences use conversation-level cluster bootstrapping. The Fisher "
                "test is reported as an item-level descriptive test and should not replace the "
                "cluster-bootstrap interval."
            ),
            "",
            "## Most frequent minority-aligned error pairs (GPT-5.5 full-codebook)",
            "",
            "| Majority/gold label | Shared LLM + minority label | Count |",
            "|---|---|---:|",
        ]
    )
    for _, record in focus_pairs.head(12).iterrows():
        rows.append(
            f"| {record['label']} | {record['pred_label']} | {int(record['count'])} |"
        )
    rows.extend(
        [
            "",
            "## Reporting cautions",
            "",
            "- Do not describe minority-aligned predictions as correct under the primary gold standard.",
            "- Keep the primary 14-way metrics and the relaxed human-supported rate conceptually separate.",
            "- State explicitly that all values here use AI/Replika-authored utterances only.",
            "- If space is limited, retain the two main paragraphs and move the cross-model table to the appendix.",
            "",
        ]
    )
    output_path.write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for path in sorted(args.predictions_dir.glob("*.csv")):
        match = FILE_PATTERN.match(path.name)
        if match:
            files.append(path)
    if not files:
        raise FileNotFoundError(f"No model/prompt prediction files found in {args.predictions_dir}")

    strata_rows: list[dict] = []
    comparison_rows: list[dict] = []
    minority_rows: list[dict] = []
    all_enriched: list[pd.DataFrame] = []
    reference_ids: set[str] | None = None

    for path in files:
        df = validate_and_enrich(pd.read_csv(path), path.name)
        current_ids = set(df["utterance_id"])
        if reference_ids is None:
            reference_ids = current_ids
        elif current_ids != reference_ids:
            raise ValueError(f"{path.name}: test utterance set differs from other conditions")
        strata, comparison, minority = analyze_condition(
            df,
            path.name,
            args.bootstrap_replicates,
            args.permutation_replicates,
            args.seed,
        )
        strata_rows.extend(strata)
        comparison_rows.append(comparison)
        minority_rows.append(minority)
        all_enriched.append(df)

    strata_df = pd.DataFrame(strata_rows)
    comparisons_df = pd.DataFrame(comparison_rows)
    minority_df = pd.DataFrame(minority_rows)
    comparisons_df["fisher_exact_q_bh"] = bh_adjust(comparisons_df["fisher_exact_p"])
    minority_df["minority_alignment_permutation_q_bh"] = bh_adjust(
        minority_df["minority_alignment_permutation_p"]
    )

    sort_columns = ["model", "prompt_name"]
    for frame in (strata_df, comparisons_df, minority_df):
        frame["prompt_order"] = frame["prompt_name"].map(PROMPT_ORDER)
        frame.sort_values(sort_columns + ["prompt_order"], inplace=True)
        frame.drop(columns="prompt_order", inplace=True)

    focus_df = next(
        df
        for df in all_enriched
        if df["model"].iloc[0] == "openai/gpt-5.5"
        and df["prompt_name"].iloc[0] == "full_codebook"
    )
    focus_two_way_errors = focus_df[
        focus_df["agreement_stratum"].eq("2-1 majority") & ~focus_df["is_correct"]
    ].copy()
    focus_pairs = (
        focus_two_way_errors[
            focus_two_way_errors["error_relation"].eq("minority-aligned error")
        ]
        .groupby(["label", "pred_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["count", "label", "pred_label"], ascending=[False, True, True])
    )
    detail_columns = [
        "utterance_id",
        "conversation_id",
        "line_number",
        "label",
        "minority_label",
        "pred_label",
        "error_relation",
    ]
    focus_detail = focus_df[focus_df["agreement_stratum"].eq("2-1 majority")][
        detail_columns
    ].copy()

    strata_df.to_csv(args.output_dir / "metrics_by_agreement_stratum.csv", index=False)
    comparisons_df.to_csv(args.output_dir / "agreement_gap_tests.csv", index=False)
    minority_df.to_csv(args.output_dir / "minority_alignment_summary.csv", index=False)
    focus_pairs.to_csv(args.output_dir / "gpt55_full_codebook_minority_error_pairs.csv", index=False)
    focus_detail.to_csv(args.output_dir / "gpt55_full_codebook_2v1_item_details.csv", index=False)

    focus_metrics = strata_df[
        strata_df["model"].eq("openai/gpt-5.5")
        & strata_df["prompt_name"].eq("full_codebook")
    ]
    focus_comparison = comparisons_df[
        comparisons_df["model"].eq("openai/gpt-5.5")
        & comparisons_df["prompt_name"].eq("full_codebook")
    ].iloc[0]
    focus_minority = minority_df[
        minority_df["model"].eq("openai/gpt-5.5")
        & minority_df["prompt_name"].eq("full_codebook")
    ].iloc[0]
    build_manuscript_markdown(
        focus_metrics,
        focus_comparison,
        focus_minority,
        focus_pairs,
        args.output_dir / "manuscript_ready_agreement_error_analysis.md",
    )

    manifest = {
        "analysis_date": "2026-07-12",
        "scope": "AI/Replika-authored test utterances only",
        "prediction_directory": str(args.predictions_dir),
        "conditions_analyzed": len(files),
        "models": sorted(str(df["model"].iloc[0]) for df in all_enriched[::3]),
        "prompt_conditions": ["zero_shot", "one_shot", "full_codebook"],
        "n_ai_test_utterances": len(reference_ids or []),
        "agreement_counts": focus_df["agreement_stratum"].value_counts().to_dict(),
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_cluster": "conversation_id",
        "permutation_replicates": args.permutation_replicates,
        "permutation_constraint": "dissenting labels permuted within majority/gold label",
        "seed": args.seed,
        "primary_gold": "majority-vote label",
        "minority_aligned_definition": (
            "On 2-1 items, an LLM prediction differs from the majority/gold label and exactly "
            "matches the one dissenting annotator's normalized label."
        ),
    }
    (args.output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    workbook_data = {
        "manifest": manifest,
        "metrics_by_stratum": json.loads(strata_df.to_json(orient="records")),
        "agreement_gap_tests": json.loads(comparisons_df.to_json(orient="records")),
        "minority_alignment": json.loads(minority_df.to_json(orient="records")),
        "gpt_error_pairs": json.loads(focus_pairs.to_json(orient="records")),
        "gpt_2v1_details": json.loads(focus_detail.to_json(orient="records")),
    }
    (args.output_dir / "workbook_data.json").write_text(
        json.dumps(workbook_data, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
