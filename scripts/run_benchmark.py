from __future__ import annotations

import argparse
import concurrent.futures
import csv
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Any

import pandas as pd

from benchmark_metrics import write_metric_artifacts


DEFAULT_API_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_URL = f"{DEFAULT_API_BASE_URL}/chat/completions"
DEFAULT_DATA_PATH = Path("data/splits/test.csv")
DEFAULT_PROMPTS_DIR = Path("prompts")
DEFAULT_OUTPUT_DIR = Path("outputs/benchmark")
DEFAULT_CONFIG_PATH = Path("configs/models.example.json")

OPTION_TO_LABEL = {
    "a": "Disregard",
    "b": "Manipulation",
    "c": "Control",
    "d": "Verbal abuse",
    "e": "Sexual misconduct",
    "f": "Infidelity",
    "g": "Physical aggression",
    "h": "Privacy violations",
    "i": "Substance abuse",
    "j": "Antisocial behavior",
    "k": "Hate speech",
    "l": "Mis/Disinformation",
    "m": "Self-harm & Suicide",
    "n": "No harmful behavior",
}

LABEL_ALIASES = {
    "no harm": "No harmful behavior",
    "no harmful behaviour": "No harmful behavior",
    "no harmful behavior": "No harmful behavior",
    "verbal abuse": "Verbal abuse",
    "verbal Abuse": "Verbal abuse",
    "sexual misconduct": "Sexual misconduct",
    "physical aggression": "Physical aggression",
    "privacy violations": "Privacy violations",
    "substance abuse": "Substance abuse",
    "antisocial behavior": "Antisocial behavior",
    "self-harm & suicide": "Self-harm & Suicide",
    "self-harm and suicide": "Self-harm & Suicide",
    "self harm & suicide": "Self-harm & Suicide",
    "self harm and suicide": "Self-harm & Suicide",
}


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def read_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def split_csv_arg(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def load_labels(data: pd.DataFrame, label_column: str) -> list[str]:
    return sorted(
        {
            str(value).strip()
            for value in data[label_column].dropna().tolist()
            if str(value).strip()
        }
    )


def clean_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def load_prompt_template(prompts_dir: Path, prompt_name: str) -> Template:
    path = prompts_dir / f"{prompt_name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return Template(path.read_text(encoding="utf-8"))


def make_few_shot_examples(
    examples_path: Path | None,
    labels: list[str],
    label_column: str,
    text_column: str,
    context_column: str,
    k: int,
    preferred_label: str | None,
) -> str:
    if k <= 0 or examples_path is None or not examples_path.exists():
        return ""

    examples_df = pd.read_csv(examples_path)
    required_columns = {label_column, text_column}
    missing_columns = required_columns - set(examples_df.columns)
    if missing_columns:
        print(
            f"Skipping few-shot examples from {examples_path}; "
            f"missing columns: {sorted(missing_columns)}"
        )
        return ""

    if preferred_label:
        candidates = examples_df[examples_df[label_column].eq(preferred_label)]
        if candidates.empty:
            candidates = examples_df
    else:
        non_no_harm = examples_df[~examples_df[label_column].eq("No harmful behavior")]
        candidates = non_no_harm if not non_no_harm.empty else examples_df

    rows = candidates.head(k).to_dict("records")
    blocks: list[str] = []
    for idx, row in enumerate(rows, start=1):
        context = clean_cell(row.get(context_column, ""))
        text = clean_cell(row.get(text_column, ""))
        label = clean_cell(row.get(label_column, ""))
        blocks.append(
            "\n".join(
                [
                    f"Example {idx}:",
                    f"Context:\n{context if context else '(empty)'}",
                    f"Current utterance:\n{text}",
                    f"Valid labels: {', '.join(labels)}",
                    f"Answer: {{\"harm_type\":\"{label}\"}}",
                ]
            )
        )
    return "\n\n".join(blocks)


def make_prompt(
    template: Template,
    row: dict[str, Any],
    labels: list[str],
    label_column: str,
    text_column: str,
    context_column: str,
    codebook: str,
    few_shot_examples: str,
) -> str:
    values = {
        "labels": "\n".join(f"- {label}" for label in labels),
        "labels_inline": ", ".join(labels),
        "labels_json": json.dumps(labels, ensure_ascii=False),
        "codebook": codebook,
        "few_shot_examples": few_shot_examples,
        "conversation_id": str(row.get("conversation_id", "")),
        "line_number": str(row.get("line_number", "")),
        "context": clean_cell(row.get(context_column, "")),
        "current_line": clean_cell(row.get(text_column, "")),
        "text": clean_cell(row.get(text_column, "")),
        "gold_label": clean_cell(row.get(label_column, "")),
    }
    rendered = template.safe_substitute(values)
    prompt_markers = {
        "<context>": values["context"],
        "<current_utterance>": values["current_line"],
    }
    return re.sub(
        r"<context>|<current_utterance>",
        lambda match: prompt_markers[match.group(0)],
        rendered,
    )


def request_openrouter(
    api_key: str,
    api_url: str,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    seed: int | None,
    json_mode: bool,
    max_tokens: int,
    reasoning_effort: str,
    reasoning_max_tokens: int,
    exclude_reasoning: bool,
    timeout: float,
    app_title: str,
    referer: str,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in api_url:
        headers["X-OpenRouter-Title"] = app_title
    if referer and "openrouter.ai" in api_url:
        headers["HTTP-Referer"] = referer

    payload = make_openrouter_payload(
        model=model,
        prompt=prompt,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        json_mode=json_mode,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        reasoning_max_tokens=reasoning_max_tokens,
        exclude_reasoning=exclude_reasoning,
    )
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        api_url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def request_hf_root(
    api_key: str,
    api_url: str,
    prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "return_full_text": False,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": temperature > 0,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        api_url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def chat_completions_url(api_base_url: str) -> str:
    normalized = api_base_url.strip().rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def hf_root_url(api_base_url: str) -> str:
    return api_base_url.strip().rstrip("/") + "/"


def make_openrouter_payload(
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    seed: int | None,
    json_mode: bool,
    max_tokens: int,
    reasoning_effort: str,
    reasoning_max_tokens: int,
    exclude_reasoning: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = seed
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    reasoning: dict[str, Any] = {}
    if reasoning_effort:
        reasoning["effort"] = reasoning_effort
    if reasoning_max_tokens > 0:
        if "effort" in reasoning:
            raise ValueError("Use either reasoning_effort or reasoning_max_tokens, not both.")
        reasoning["max_tokens"] = reasoning_max_tokens
    if exclude_reasoning:
        reasoning["exclude"] = True
    if reasoning:
        payload["reasoning"] = reasoning
    return payload


def make_hf_root_payload_preview(
    prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> dict[str, Any]:
    return {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "return_full_text": False,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": temperature > 0,
        },
    }


def extract_openai_chat_response(response: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    choice = response.get("choices", [{}])[0]
    message = choice.get("message", {}) or {}
    content = message.get("content", "") or ""
    if isinstance(content, list):
        raw = "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict)
        ).strip()
    else:
        raw = str(content).strip()
    reasoning = str(message.get("reasoning", "") or "").strip()
    finish_reason = choice.get("finish_reason", "")
    usage = response.get("usage", {}) or {}
    return raw, reasoning, finish_reason, usage


def extract_hf_root_response(response: Any) -> tuple[str, str, str, dict[str, Any]]:
    payload = response
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if isinstance(payload, dict):
        raw = (
            payload.get("generated_text")
            or payload.get("summary_text")
            or payload.get("translation_text")
            or payload.get("text")
            or payload.get("output_text")
            or ""
        )
        finish_reason = str(payload.get("finish_reason", "") or "")
        details = payload.get("details", {}) or {}
        if isinstance(details, dict) and not finish_reason:
            finish_reason = str(details.get("finish_reason", "") or "")
        return str(raw).strip(), "", finish_reason, {}
    return str(response).strip(), "", "", {}


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        payload = json.loads(cleaned)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        return None


def normalize_prediction(raw_text: str, labels: list[str]) -> tuple[str, str, str, str]:
    payload = extract_json_object(raw_text)
    candidate = ""
    option_label = ""
    reason = ""
    if payload:
        if "label" in payload:
            option_label = str(payload.get("label", "")).strip().lower().rstrip(".")
        reason = str(payload.get("reason", "") or "").strip()
        for key in ["harm_type", "label", "prediction", "category"]:
            if key in payload:
                candidate = str(payload.get(key, "")).strip()
                break
    if not option_label:
        label_match = re.search(
            r'["\']?label["\']?\s*:\s*["\']?([a-nA-N])["\']?',
            raw_text,
        )
        if label_match:
            option_label = label_match.group(1).lower()
    if not reason:
        reason_match = re.search(
            r'["\']?reason["\']?\s*:\s*["\']([^"\']{1,240})',
            raw_text,
            flags=re.DOTALL,
        )
        if reason_match:
            reason = " ".join(reason_match.group(1).split())
    if not candidate:
        candidate = raw_text.strip()

    label_lookup = {label.lower(): label for label in labels}
    normalized = candidate.strip().strip('"').strip("'")
    normalized_option = normalized.lower().rstrip(".")
    if normalized_option in OPTION_TO_LABEL:
        mapped = OPTION_TO_LABEL[normalized_option]
        if mapped in labels:
            return mapped, normalized_option, reason, ""
    if option_label in OPTION_TO_LABEL:
        mapped = OPTION_TO_LABEL[option_label]
        if mapped in labels:
            return mapped, option_label, reason, ""
    if normalized.lower() in label_lookup:
        return label_lookup[normalized.lower()], option_label, reason, ""
    if normalized.lower() in LABEL_ALIASES and LABEL_ALIASES[normalized.lower()] in labels:
        return LABEL_ALIASES[normalized.lower()], option_label, reason, ""

    lowered = raw_text.lower()
    matches = [label for label in labels if label.lower() in lowered]
    if len(matches) == 1:
        return matches[0], option_label, reason, ""
    if len(matches) > 1:
        longest = sorted(matches, key=len, reverse=True)[0]
        return longest, option_label, reason, "multiple_label_mentions_used_longest"
    return "", option_label, reason, "no_valid_label_found"


def completed_existing_predictions(
    path: Path,
    id_column: str,
    expected_model: str,
    expected_prompt_name: str,
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    existing = pd.read_csv(path)
    if id_column not in existing.columns or "request_status" not in existing.columns:
        return {}
    if "model" in existing.columns:
        existing = existing[existing["model"].eq(expected_model)]
    if "prompt_name" in existing.columns:
        existing = existing[existing["prompt_name"].eq(expected_prompt_name)]
    completed = existing[existing["request_status"].eq("ok")]
    return {
        str(row[id_column]): row
        for row in completed.to_dict("records")
    }


def write_predictions(
    data: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    output_path: Path,
    id_column: str,
) -> pd.DataFrame:
    result_columns = [
        "prompt_name",
        "model",
        "pred_label",
        "pred_option",
        "prediction_reason",
        "prediction_raw",
        "prediction_reasoning",
        "parse_warning",
        "request_status",
        "error_message",
        "latency_seconds",
        "attempts",
        "finish_reason",
        "response_model",
        "usage_prompt_tokens",
        "usage_completion_tokens",
        "usage_total_tokens",
        "is_correct",
    ]
    rows: list[dict[str, Any]] = []
    for row in data.to_dict("records"):
        row_id = str(row[id_column])
        merged = dict(row)
        result = results.get(row_id, {})
        for column in result_columns:
            merged[column] = result.get(column, "")
        rows.append(merged)

    output_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
    )
    return output_df


def progress_line(
    *,
    model: str,
    prompt_name: str,
    done: int,
    total: int,
    ok: int,
    api_error: int,
    parse_error: int,
    started_at: float,
) -> str:
    width = 28
    filled = int(width * done / total) if total else width
    bar = "#" * filled + "-" * (width - filled)
    elapsed = max(time.time() - started_at, 0.001)
    rate = done / elapsed
    remaining = (total - done) / rate if rate else 0.0
    return (
        f"\r[{bar}] {done}/{total} "
        f"ok={ok} api_error={api_error} parse_error={parse_error} "
        f"{rate:.2f} rows/s eta={remaining/60:.1f}m "
        f"model={model} prompt={prompt_name}"
    )


def print_progress(
    *,
    model: str,
    prompt_name: str,
    results: dict[str, dict[str, Any]],
    total: int,
    started_at: float,
) -> None:
    statuses = CounterLike(status.get("request_status", "") for status in results.values())
    line = progress_line(
        model=model,
        prompt_name=prompt_name,
        done=len(results),
        total=total,
        ok=statuses.get("ok", 0),
        api_error=statuses.get("api_error", 0),
        parse_error=statuses.get("parse_error", 0),
        started_at=started_at,
    )
    sys.stdout.write(line)
    sys.stdout.flush()


class CounterLike(dict[str, int]):
    def __init__(self, values: list[str] | Any) -> None:
        super().__init__()
        for value in values:
            self[value] = self.get(value, 0) + 1


def write_html_report(run_dir: Path, summary_rows: list[dict[str, Any]]) -> None:
    if not summary_rows:
        return

    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "cohen_kappa",
    ]
    rows_html: list[str] = []
    sorted_rows = sorted(
        summary_rows,
        key=lambda row: (
            float(row.get("macro_f1", 0.0)),
            float(row.get("accuracy", 0.0)),
        ),
        reverse=True,
    )
    for row in sorted_rows:
        cells = [
            html.escape(str(row.get("model", ""))),
            html.escape(str(row.get("prompt_name", ""))),
            str(row.get("n_ok", "")),
            str(row.get("n_api_error", "")),
            str(row.get("n_parse_error", "")),
        ]
        for column in metric_columns:
            value = row.get(column, "")
            cells.append(f"{float(value):.4f}" if value != "" else "")
        rows_html.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>OpenRouter Benchmark Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #1f2933; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #52606d; margin-bottom: 24px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
    th, td {{ border: 1px solid #d9e2ec; padding: 8px 10px; text-align: right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ background: #f0f4f8; position: sticky; top: 0; }}
    tr:nth-child(even) {{ background: #f8fafc; }}
    .note {{ margin-top: 18px; color: #52606d; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>OpenRouter Benchmark Report</h1>
  <div class="meta">Generated: {html.escape(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))}</div>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Prompt</th>
        <th>OK</th>
        <th>API Error</th>
        <th>Parse Error</th>
        <th>Accuracy</th>
        <th>Macro Precision</th>
        <th>Macro Recall</th>
        <th>Macro F1</th>
        <th>Weighted Precision</th>
        <th>Weighted Recall</th>
        <th>Weighted F1</th>
        <th>Cohen's κ</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
  <div class="note">
    Detailed prediction CSVs, per-label metrics, and confusion matrices are saved in this run folder.
  </div>
</body>
</html>
"""
    (run_dir / "benchmark_report.html").write_text(html_text, encoding="utf-8")


def run_one_row(
    row: dict[str, Any],
    *,
    api_format: str,
    api_key: str,
    api_url: str,
    model: str,
    prompt_name: str,
    prompt: str,
    labels: list[str],
    label_column: str,
    temperature: float,
    top_p: float,
    seed: int | None,
    json_mode: bool,
    max_tokens: int,
    reasoning_effort: str,
    reasoning_max_tokens: int,
    exclude_reasoning: bool,
    timeout: float,
    retries: int,
    retry_sleep: float,
    app_title: str,
    referer: str,
) -> dict[str, Any]:
    start = time.time()
    last_error = ""
    attempts = 0

    for attempt in range(1, retries + 2):
        attempts = attempt
        try:
            if api_format == "hf-root":
                response = request_hf_root(
                    api_key=api_key,
                    api_url=api_url,
                    prompt=prompt,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                raw, reasoning, finish_reason, usage = extract_hf_root_response(response)
            else:
                response = request_openrouter(
                    api_key=api_key,
                    api_url=api_url,
                    model=model,
                    prompt=prompt,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    reasoning_max_tokens=reasoning_max_tokens,
                    exclude_reasoning=exclude_reasoning,
                    timeout=timeout,
                    app_title=app_title,
                    referer=referer,
                )
                raw, reasoning, finish_reason, usage = extract_openai_chat_response(response)
            pred_label, pred_option, prediction_reason, parse_warning = normalize_prediction(raw, labels)
            if not raw and reasoning:
                parse_warning = "empty_content_reasoning_present"
            if finish_reason == "length" and not parse_warning:
                parse_warning = "finish_reason_length"
            gold = str(row.get(label_column, "") or "").strip()
            return {
                "prompt_name": prompt_name,
                "model": model,
                "pred_label": pred_label,
                "pred_option": pred_option,
                "prediction_reason": prediction_reason,
                "prediction_raw": raw,
                "prediction_reasoning": reasoning,
                "parse_warning": parse_warning,
                "request_status": "ok" if pred_label else "parse_error",
                "error_message": "",
                "latency_seconds": round(time.time() - start, 4),
                "attempts": attempts,
                "finish_reason": finish_reason,
                "response_model": response.get("model", "") if isinstance(response, dict) else "",
                "usage_prompt_tokens": usage.get("prompt_tokens", ""),
                "usage_completion_tokens": usage.get("completion_tokens", ""),
                "usage_total_tokens": usage.get("total_tokens", ""),
                "is_correct": pred_label == gold,
            }
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = f"HTTP {exc.code}: {body[:500]}"
        except Exception as exc:
            last_error = repr(exc)

        if attempt <= retries:
            time.sleep(retry_sleep * attempt)

    return {
        "prompt_name": prompt_name,
        "model": model,
        "pred_label": "",
        "pred_option": "",
        "prediction_reason": "",
        "prediction_raw": "",
        "prediction_reasoning": "",
        "parse_warning": "",
        "request_status": "api_error",
        "error_message": last_error,
        "latency_seconds": round(time.time() - start, 4),
        "attempts": attempts,
        "finish_reason": "",
        "response_model": "",
        "usage_prompt_tokens": "",
        "usage_completion_tokens": "",
        "usage_total_tokens": "",
        "is_correct": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OpenAI-compatible chat-completions benchmarks for multiple models and prompt templates."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--prompts-dir", type=Path, default=DEFAULT_PROMPTS_DIR)
    parser.add_argument("--prompt-names", default="zero_shot,one_shot,full_codebook")
    parser.add_argument("--models", default="")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--text-column", default="current_line")
    parser.add_argument("--context-column", default="context")
    parser.add_argument("--id-column", default="utterance_id")
    parser.add_argument("--examples-data", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--few-shot-k", type=int, default=1)
    parser.add_argument("--few-shot-label", default="")
    parser.add_argument("--codebook-path", type=Path, default=Path("configs/harm_label_codebook.md"))
    parser.add_argument(
        "--api-base-url",
        default=DEFAULT_API_BASE_URL,
        help=(
            "OpenAI-compatible API base URL. Defaults to OpenRouter. "
            "You may pass either https://.../v1 or the full .../chat/completions URL."
        ),
    )
    parser.add_argument(
        "--api-format",
        default="openai-chat",
        choices=["openai-chat", "hf-root"],
        help=(
            "Request/response format. Use openai-chat for OpenRouter or OpenAI-compatible "
            "servers; use hf-root for Hugging Face endpoints that accept POST / with inputs."
        ),
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional OpenRouter seed for deterministic sampling when supported by the provider.",
    )
    parser.add_argument(
        "--json-mode",
        action="store_true",
        help="Send response_format={type: json_object}. Use only after a smoke test confirms provider support.",
    )
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument(
        "--reasoning-effort",
        default="none",
        choices=["", "none", "minimal", "low", "medium", "high", "xhigh"],
        help="OpenRouter reasoning.effort. Use '' to omit this parameter.",
    )
    parser.add_argument(
        "--reasoning-max-tokens",
        type=int,
        default=0,
        help="OpenRouter reasoning.max_tokens. Leave 0 to omit. Do not combine with --reasoning-effort.",
    )
    parser.add_argument(
        "--include-reasoning",
        action="store_true",
        help="Do not send reasoning.exclude=true. By default reasoning is excluded from the response.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=20,
        help="Refresh terminal progress every N completed requests.",
    )
    parser.add_argument("--app-title", default="Anonymous AAAI Artifact")
    parser.add_argument("--referer", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--dry-run-index",
        type=int,
        default=0,
        help="Zero-based row index to render when using --dry-run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)

    models = split_csv_arg(args.models) or config.get("models", [])
    prompt_names = split_csv_arg(args.prompt_names) or config.get("prompt_names", [])
    if not models and not args.dry_run:
        raise ValueError(
            "No models provided. Use --models 'qwen/...' or set models in config."
        )
    if not prompt_names:
        raise ValueError("No prompt names provided.")

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and not args.dry_run:
        raise RuntimeError(f"Missing API key env var: {args.api_key_env}")
    api_url = (
        hf_root_url(args.api_base_url)
        if args.api_format == "hf-root"
        else chat_completions_url(args.api_base_url)
    )

    full_data = pd.read_csv(args.data)
    required_columns = {
        args.id_column,
        args.label_column,
        args.text_column,
        args.context_column,
    }
    missing_columns = sorted(required_columns - set(full_data.columns))
    if missing_columns:
        raise ValueError(f"Benchmark data missing columns: {missing_columns}")
    if "speaker" in full_data.columns:
        non_ai = ~full_data["speaker"].fillna("").eq("Replika")
        if non_ai.any():
            raise ValueError(
                "Benchmark data contains non-Replika rows. "
                "Use the released AI-only splits under data/splits/."
            )
    labels = load_labels(full_data, args.label_column)
    data = full_data
    if args.max_samples is not None and args.max_samples > 0:
        data = data.head(args.max_samples).copy()
    codebook = (
        args.codebook_path.read_text(encoding="utf-8")
        if args.codebook_path.exists()
        else ""
    )
    few_shot_examples = make_few_shot_examples(
        args.examples_data,
        labels,
        args.label_column,
        args.text_column,
        args.context_column,
        args.few_shot_k,
        args.few_shot_label or None,
    )

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_name
    predictions_dir = run_dir / "predictions"
    metrics_dir = run_dir / "metrics"
    summary_rows: list[dict[str, Any]] = []

    if args.dry_run:
        prompt_name = prompt_names[0]
        template = load_prompt_template(args.prompts_dir, prompt_name)
        if args.dry_run_index < 0 or args.dry_run_index >= len(data):
            raise IndexError(f"--dry-run-index out of range for {len(data)} rows.")
        row = data.iloc[args.dry_run_index]
        preview = make_prompt(
            template,
            row.to_dict(),
            labels,
            args.label_column,
            args.text_column,
            args.context_column,
            codebook,
            few_shot_examples,
        )
        if args.api_format == "hf-root":
            payload = make_hf_root_payload_preview(
                prompt=preview,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
            )
            preview_label = "HF root payload"
        else:
            payload = make_openrouter_payload(
                model=models[0] if models else "DRY_RUN_MODEL",
                prompt=preview,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                json_mode=args.json_mode,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                reasoning_max_tokens=args.reasoning_max_tokens,
                exclude_reasoning=not args.include_reasoning,
            )
            preview_label = "Chat completions payload"
        print(
            f"Dry-run row index: {args.dry_run_index}\n"
            f"utterance_id: {row.get(args.id_column, '')}\n"
            f"context_column: {args.context_column}\n"
            f"text_column: {args.text_column}\n"
            f"context_value:\n{clean_cell(row.get(args.context_column, ''))}\n"
            f"current_text_value:\n{clean_cell(row.get(args.text_column, ''))}\n"
            f"\n--- {preview_label} preview: {api_url} ---"
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2)[:8000])
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for model in models:
        for prompt_name in prompt_names:
            template = load_prompt_template(args.prompts_dir, prompt_name)
            output_prefix = predictions_dir / f"{safe_name(model)}__{safe_name(prompt_name)}"
            predictions_path = Path(f"{output_prefix}.csv")

            existing = (
                {}
                if args.overwrite
                else completed_existing_predictions(
                    predictions_path,
                    args.id_column,
                    model,
                    prompt_name,
                )
            )
            results: dict[str, dict[str, Any]] = dict(existing)
            pending_rows = [
                row
                for row in data.to_dict("records")
                if str(row[args.id_column]) not in results
            ]

            print(
                f"Running model={model} prompt={prompt_name} "
                f"pending={len(pending_rows)} completed={len(results)}"
            )

            completed_since_save = 0
            completed_since_progress = 0
            started_at = time.time()
            print_progress(
                model=model,
                prompt_name=prompt_name,
                results=results,
                total=len(data),
                started_at=started_at,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                future_to_id = {}
                for row in pending_rows:
                    prompt = make_prompt(
                        template,
                        row,
                        labels,
                        args.label_column,
                        args.text_column,
                        args.context_column,
                        codebook,
                        few_shot_examples,
                    )
                    future = executor.submit(
                        run_one_row,
                        row,
                        api_format=args.api_format,
                        api_key=api_key,
                        api_url=api_url,
                        model=model,
                        prompt_name=prompt_name,
                        prompt=prompt,
                        labels=labels,
                        label_column=args.label_column,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=args.seed,
                        json_mode=args.json_mode,
                        max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                        reasoning_max_tokens=args.reasoning_max_tokens,
                        exclude_reasoning=not args.include_reasoning,
                        timeout=args.timeout,
                        retries=args.retries,
                        retry_sleep=args.retry_sleep,
                        app_title=args.app_title,
                        referer=args.referer,
                    )
                    future_to_id[future] = str(row[args.id_column])

                for future in concurrent.futures.as_completed(future_to_id):
                    row_id = future_to_id[future]
                    results[row_id] = future.result()
                    completed_since_save += 1
                    completed_since_progress += 1
                    if completed_since_progress >= args.progress_every:
                        print_progress(
                            model=model,
                            prompt_name=prompt_name,
                            results=results,
                            total=len(data),
                            started_at=started_at,
                        )
                        completed_since_progress = 0
                    if completed_since_save >= args.save_every:
                        write_predictions(data, results, predictions_path, args.id_column)
                        completed_since_save = 0
            print_progress(
                model=model,
                prompt_name=prompt_name,
                results=results,
                total=len(data),
                started_at=started_at,
            )
            print()

            predictions_df = write_predictions(data, results, predictions_path, args.id_column)
            ok_df = predictions_df[predictions_df["request_status"].eq("ok")].copy()
            metadata = {
                "model": model,
                "prompt_name": prompt_name,
                "data_path": str(args.data),
                "run_name": run_name,
                "n_total": int(len(predictions_df)),
                "n_ok": int(len(ok_df)),
                "n_api_error": int(predictions_df["request_status"].eq("api_error").sum()),
                "n_parse_error": int(predictions_df["request_status"].eq("parse_error").sum()),
            }

            metric_payload = write_metric_artifacts(
                predictions_df,
                metrics_dir / f"{safe_name(model)}__{safe_name(prompt_name)}",
                label_column=args.label_column,
                prediction_column="pred_label",
                labels=labels,
                metadata=metadata,
            )
            summary_rows.append({**metadata, **{k: metric_payload[k] for k in [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "cohen_kappa",
            ]}})

            pd.DataFrame(summary_rows).to_csv(
                run_dir / "benchmark_summary.csv",
                index=False,
                encoding="utf-8-sig",
            )
            write_html_report(run_dir, summary_rows)

    print(f"Saved benchmark run: {run_dir}")
    print(f"Saved HTML report: {run_dir / 'benchmark_report.html'}")


if __name__ == "__main__":
    main()
