# Released Results

`predictions/` contains one privacy-minimized CSV for each reported
model-prompt condition. Each file has 1,391 rows and the following fields:

- `utterance_id`, `conversation_id`, `line_number`;
- `label` (majority-vote gold label);
- `agreement_type`;
- `minority_label` (dissenting label for `2-1` items, blank for unanimous items);
- `model`, `prompt_name`, `pred_label`, and `is_correct`.

Conversation text is not duplicated here; join on `utterance_id` with
`data/splits/test.csv` only when qualitative inspection is necessary.

`reference/` contains the expected outputs of `scripts/reproduce_all.py`.
Primary scores are computed from all 14 labels. Statistical confidence
intervals and permutation p-values use the settings recorded in
`reference/statistical_analysis_manifest.json`.

The prediction tables deliberately omit raw provider responses, generated
reasoning, request errors, token usage, latency, participant identifiers, and
individual annotator ordering.
