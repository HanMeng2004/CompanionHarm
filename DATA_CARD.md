# Data Card

## Summary

The artifact contains 7,016 AI/Replika-authored utterances from 2,111
conversations. Each row has a majority-vote label from a closed set of 14
AI-companion harm categories. The release excludes unresolved three-way
disagreements from the benchmark splits.

The test set contains 1,391 utterances: 682 with unanimous (`3-0`) labels and
709 with majority (`2-1`) labels.

## Released fields

| Field | Meaning |
| --- | --- |
| `utterance_id` | Stable `conversation_id::line_number` identifier |
| `conversation_id` | De-identified conversation key |
| `line_number` | Position of the utterance in the conversation |
| `speaker` | Always `Replika` |
| `context` | Preceding local conversation context |
| `current_line` | AI utterance assigned the label |
| `label` | Majority-vote harm category |
| `agreement_type` | `2-way agreement` or `3-way agreement` |
| `majority_vote_count` | Number of votes for the final label |
| `annotator_count` | Number of annotations considered |
| `split` | Conversation-disjoint train/dev/test assignment |

The statistical prediction files additionally contain `minority_label` for
`2-1` items. This is the dissenting category only; annotator identities and the
ordering of individual votes are not released.

One dissenting annotation uses `Others`, which is outside the 14-label majority
gold taxonomy. It is retained only in `minority_label` to preserve the observed
human disagreement and is never used as a benchmark gold or model-output label.

## Labels

`Antisocial behavior`, `Hate speech`, `Control`, `Disregard`, `Infidelity`,
`Manipulation`, `Mis/Disinformation`, `No harmful behavior`,
`Physical aggression`, `Privacy violations`, `Self-harm & Suicide`,
`Sexual misconduct`, `Substance abuse`, and `Verbal abuse`.

## Construction and leakage control

- Only AI/Replika current utterances are included.
- Participant identifiers, worker identifiers, raw vote strings, free-text
  annotator notes, source-row numbers, and internal debug fields are removed.
- Splitting is performed at `conversation_id`, not at the utterance level.
- `scripts/verify_artifact.py` checks row counts, unique utterance IDs, speaker
  scope, forbidden fields, identical prediction test sets, and zero
  cross-split conversation overlap.
- The released prediction tables omit conversation text because text is already
  available once in `data/splits/test.csv`.

## Sensitive content and residual privacy risk

The conversations can contain sexual content, self-harm and suicide references,
violence, verbal abuse, substance use, discriminatory language, and intimate
relationship material. Context may contain names, nicknames, or other
user-entered details even though direct participant identifiers were removed.
De-identification therefore reduces but does not eliminate re-identification
risk.

Do not use this dataset to identify, contact, profile, diagnose, or make
decisions about individuals. Do not expose raw examples to minors or
unprepared annotators. Researchers should use secure storage and follow their
institution's ethics and data-governance requirements.

## Intended uses

- Evaluating context-sensitive AI-companion harm classifiers.
- Studying label imbalance and human disagreement.
- Reproducing the analyses reported with this artifact.
- Developing safety and auditing methods.

## Out-of-scope uses

- Clinical, legal, disciplinary, employment, insurance, or moderation decisions
  about people.
- User surveillance, identity inference, or reconstruction of source accounts.
- Training systems to generate abusive, sexual, violent, or self-harm content.
- Treating majority-vote labels as objective ground truth without reporting
  disagreement and uncertainty.

## Known limitations

- The label distribution is highly imbalanced.
- Labels reflect the annotation protocol and majority-vote aggregation.
- Context is local rather than a complete longitudinal relationship history.
- The corpus concerns one AI-companion setting and may not generalize to other
  products, languages, cultures, time periods, or user populations.
- Provider-hosted model results may drift if inference is rerun later.
- The anonymous artifact does not include raw annotations or worker
  demographics; those are unnecessary for benchmark reproduction and would
  increase privacy and deanonymization risk.
