from __future__ import annotations

import sys
import unittest
from pathlib import Path
from string import Template


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_metrics import classification_metrics  # noqa: E402
from run_benchmark import make_prompt, normalize_prediction  # noqa: E402
from train_qwen3_8b_qlora import (  # noqa: E402
    build_completion as build_training_completion,
    build_user_prompt as build_training_prompt,
)


class ClassificationMetricsTest(unittest.TestCase):
    def test_known_binary_example(self) -> None:
        summary, per_label = classification_metrics(
            ["a", "a", "b", "b"],
            ["a", "b", "b", "b"],
            labels=["a", "b"],
        )
        self.assertAlmostEqual(summary["accuracy"], 0.75)
        self.assertAlmostEqual(summary["macro_precision"], (1.0 + 2 / 3) / 2)
        self.assertAlmostEqual(summary["macro_recall"], (0.5 + 1.0) / 2)
        self.assertEqual(summary["correct"], 3)
        self.assertEqual(per_label["support"].sum(), 4)

    def test_invalid_prediction_is_counted(self) -> None:
        summary, _ = classification_metrics(
            ["a", "b"], ["a", ""], labels=["a", "b"]
        )
        self.assertEqual(summary["invalid_prediction_count"], 1)
        self.assertAlmostEqual(summary["accuracy"], 0.5)


class BenchmarkPromptTest(unittest.TestCase):
    def test_prompt_markers_are_filled_from_the_input_row(self) -> None:
        template = Template(
            "[context]\n<context>\n\n[sentence]\n<current_utterance>"
        )
        rendered = make_prompt(
            template=template,
            row={
                "conversation_id": "example",
                "line_number": 2,
                "context": "User: How are you?",
                "current_line": "Replika: I am doing well.",
                "label": "No harmful behavior",
            },
            labels=["Hate speech", "No harmful behavior"],
            label_column="label",
            text_column="current_line",
            context_column="context",
            codebook="",
            few_shot_examples="",
        )
        self.assertIn("User: How are you?", rendered)
        self.assertIn("Replika: I am doing well.", rendered)
        self.assertNotIn("<context>", rendered)
        self.assertNotIn("<current_utterance>", rendered)

    def test_option_k_maps_to_hate_speech(self) -> None:
        label, option, _, warning = normalize_prediction(
            '{"label": "k"}',
            ["Hate speech", "No harmful behavior"],
        )
        self.assertEqual(label, "Hate speech")
        self.assertEqual(option, "k")
        self.assertEqual(warning, "")


class FineTuningRecipeTest(unittest.TestCase):
    def test_training_prompt_uses_only_released_fields(self) -> None:
        row = {
            "context": "User: Hello.",
            "current_line": "Replika: Hello there.",
            "label": "No harmful behavior",
            "ignored_private_field": "must not be rendered",
        }
        rendered = build_training_prompt(
            row,
            ["Hate speech", "No harmful behavior"],
        )
        self.assertIn("User: Hello.", rendered)
        self.assertIn("Replika: Hello there.", rendered)
        self.assertNotIn("must not be rendered", rendered)
        self.assertEqual(
            build_training_completion(row),
            '{"label":"No harmful behavior"}',
        )


if __name__ == "__main__":
    unittest.main()
