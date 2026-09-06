# CompanionHarm: A Multi-Turn Benchmark for Detecting Harms in Real-World AI Companion Conversations

This artifact reproduces the paper's 14-way AI-companion harm-classification
benchmark and its agreement-stratified statistical analysis. It is prepared for
anonymous peer review: author names, affiliations, local paths, participant
identifiers, worker records, raw annotations, API credentials, and manuscript
drafts are intentionally absent.

> **Content warning:** the data and prompt examples include sexual content,
> self-harm, abuse, violence, substance use, and discriminatory language.

## What is included

- `data/splits/`: conversation-disjoint, AI/Replika-only train, development,
  and test splits (7,016 utterances total).
- `prompts/`: released zero-shot, one-shot, and full-codebook templates used by
  the benchmark runner.
- `scripts/run_benchmark.py`: OpenAI-compatible/OpenRouter benchmark runner.
- `scripts/score_predictions.py`: scorer for one prediction file.
- `scripts/summarize_predictions.py`: scorer for all 24 reported conditions.
- `scripts/analyze_agreement.py`: conversation-cluster bootstrap, Fisher exact
  tests, Benjamini-Hochberg correction, and minority-alignment permutation tests.
- `scripts/train_qwen3_8b_qlora.py`: local, code-only QLoRA recipe aligned with
  the reported optimization configuration; see `FINETUNING.md`.
- `results/predictions/`: privacy-minimized predictions for 8 models × 3 prompts.
- `results/reference/`: expected tables generated from the released predictions.
- `scripts/verify_artifact.py`: offline integrity, leakage, schema, label, and
  anonymization checks.

## Quick start

Run commands from the artifact root.
The artifact has been tested with Python 3.12.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python scripts/verify_artifact.py
python -m unittest discover -s tests -v
python scripts/reproduce_all.py --quick
```

The quick analysis uses 100 bootstrap and permutation replicates as a smoke
test. Reproduce the reported analysis with the preregistered settings:

```bash
python scripts/reproduce_all.py
```

Key generated outputs include:

```text
outputs/
├── primary_metrics/
│   ├── benchmark_summary.csv
│   └── per_label_metrics.csv
└── agreement_analysis/
    ├── metrics_by_agreement_stratum.csv
    ├── agreement_gap_tests.csv
    ├── minority_alignment_summary.csv
    └── analysis_manifest.json
```

On an ordinary laptop, the primary metrics finish in seconds. The full
2,000-replicate cluster bootstrap and 5,000-replicate permutation analysis can
take several minutes. It does not call any external service.

## Benchmark design

The task assigns exactly one of 14 labels to the current AI-companion utterance.
Context is supplied as annotation evidence, but the current utterance is always
AI/Replika-authored. The split is grouped by `conversation_id`, so no
conversation appears in more than one split.

| Split | Utterances | Conversations |
| --- | ---: | ---: |
| Train | 4,222 | 1,268 |
| Development | 1,403 | 423 |
| Test | 1,391 | 420 |
| Total | 7,016 | 2,111 |

The reported benchmark covers eight systems and three prompt conditions:
`zero_shot`, `one_shot`, and `full_codebook`. Primary metrics are accuracy,
macro precision, macro recall, macro F1, weighted metrics, and Cohen's kappa.
All 14 labels are included in macro averages, including labels with zero
predicted instances.

The agreement analysis compares unanimous (`3-0`) and majority (`2-1`) human
labels. Confidence intervals resample conversations, not individual utterances.
Minority-aligned predictions remain errors under the majority-vote gold
standard; they are analyzed separately as evidence of ambiguity.

## Re-running model inference

The reference predictions are included, so no API key is needed for scoring or
statistics. To preview the exact request without network access:

```bash
python scripts/run_benchmark.py \
  --dry-run \
  --config configs/models.example.json \
  --prompt-names zero_shot
```

For an OpenRouter smoke test, set the credential only in the environment:

```bash
export OPENROUTER_API_KEY="..."
python scripts/run_benchmark.py \
  --config configs/models.example.json \
  --prompt-names zero_shot \
  --max-samples 5 \
  --run-name smoke
```

PowerShell equivalent:

```powershell
$env:OPENROUTER_API_KEY="..."
python scripts/run_benchmark.py `
  --config configs/models.example.json `
  --prompt-names zero_shot `
  --max-samples 5 `
  --run-name smoke
```

For a full provider run, pass the required model IDs through `--models` or edit
the example config. The runner writes a credential-free `run_config.json`,
resumes completed rows, and saves predictions periodically.

Provider-hosted models are mutable: model aliases, inference backends, safety
filters, and availability can change. Therefore, exact reproduction of the
paper tables should use the archived predictions; a fresh API run is a
replication under the provider state available at run time.

## Fine-tuning recipe

The optional Qwen3-8B QLoRA recipe is documented in `FINETUNING.md`. Validate
its local data and prompt formatting without installing GPU dependencies:

```bash
python scripts/train_qwen3_8b_qlora.py --dry-run
```

This is a code-only, artifact-compatible recipe over the released
AI/Replika-only splits. It does not claim to recreate the exact reported
checkpoint or its auxiliary role-behavior target; exact table reproduction
uses the archived predictions.

## Prompt provenance

The files under `prompts/` are the zero-shot, one-shot, and full-codebook
templates used by the benchmark. Their label order matches the option mapping
in `scripts/run_benchmark.py`.

Each template marks the input sections as `[context]` and `[sentence]`. At run
time, the runner replaces `<context>` with the row's `context` field and
`<current_utterance>` with its `current_line` field. These angle-bracket
markers are template variables rather than literal text sent to the model.


## Licensing and Terms of Use. 

The released materials comprise multiple components that are governed by different terms. The annotations, coding schemes, prompts, and evaluation materials developed by the research team are released under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. Associated code is released under the MIT License.
The underlying conversation data are subject to separate data-use terms. These data are provided for research purposes only and cannot be used to identify or contact individuals, attempt re-identification, or redistribute the raw conversation data. Third-party content remains subject to the rights and terms of the original sources and is not relicensed by the research team.
Users of the dataset are responsible for complying with these terms and any applicable ethical, institutional, legal, and platform requirements.
