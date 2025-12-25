#!/usr/bin/env python3
"""
Shared evaluation utilities for food benchmark JSONL files.

Each model-specific runner imports ``run_bench_cli`` from this module and
provides default paths for its own input/output files.  The runner adds three
evaluation types to every JSON object (LLM score, numeric MAE metrics, and
rule-based disease checks) and appends the enriched records to
``output/eval/<file>.jsonl`` with checkpointing every N samples.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - dependency guaranteed in runtime env
    OpenAI = None  # type: ignore


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"([-+]?\d*\.?\d+)")


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
    return stripped


def extract_first_json_dict(text: str | None) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object embedded in free-form text."""
    if not text:
        return None
    candidate = _strip_code_fences(text)
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(candidate):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(candidate[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def extract_scores_from_text(text: str) -> Optional[Dict[str, int]]:
    """
    Fallback parser to extract scores from verbose text responses.
    Looks for patterns like 'dish_name: 7' or 'dish_name similarity: 7/10'
    """
    if not text:
        return None
    
    result = {}
    text_lower = text.lower()
    
    # Patterns to search for each field
    patterns = {
        "dish_name": [
            r'dish[_\s-]*name["\']?\s*[:=]\s*(\d+)',
            r'dish[_\s-]*name["\']?\s+similarity["\']?\s*[:=]\s*(\d+)',
            r'"dish_name"\s*[:=]\s*(\d+)',
        ],
        "ingredients": [
            r'ingredients?["\']?\s*[:=]\s*(\d+)',
            r'ingredients?["\']?\s+similarity["\']?\s*[:=]\s*(\d+)',
            r'"ingredients"\s*[:=]\s*(\d+)',
        ],
        "cooking_method": [
            r'cooking[_\s-]*method["\']?\s*[:=]\s*(\d+)',
            r'cooking[_\s-]*method["\']?\s+similarity["\']?\s*[:=]\s*(\d+)',
            r'method["\']?\s*[:=]\s*(\d+)',
            r'"cooking_method"\s*[:=]\s*(\d+)',
        ],
    }
    
    for key, pattern_list in patterns.items():
        for pattern in pattern_list:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    score = int(match.group(1))
                    if 1 <= score <= 10:
                        result[key] = score
                        break
                except (ValueError, IndexError):
                    continue
    
    # Only return if we found all three scores
    if len(result) == 3:
        return result
    
    return None


def coerce_score(value: Any) -> Optional[float]:
    """Convert a raw value to a float score between 0 and 1.
    
    LLM returns similarity scores in 0-1 range.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        score = float(value)
    elif isinstance(value, str):
        match = _NUMBER_RE.search(value)
        if not match:
            return None
        score = float(match.group(1))
    else:
        return None

    if not (score == score):  # NaN check
        return None
    
    # Clamp to 0-1 range
    score = max(0.0, min(1.0, score))
    return score


def safe_json(value: Any) -> Any:
    """Attempt to parse JSON stored as a string; otherwise return the input."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return value
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def as_list(value: Any) -> List[str]:
    """Normalize a value into a list of strings for prompt display."""
    parsed = safe_json(value)
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if parsed is None:
        return []
    if isinstance(parsed, str):
        parts = [seg.strip() for seg in parsed.strip("[]").split(",")]
        return [seg for seg in parts if seg]
    return [str(parsed)]


def parse_portion_string(raw_value: Any) -> Dict[str, float]:
    """Convert portion-size strings/lists into {component: grams} dicts."""
    parsed = safe_json(raw_value)
    entries: List[Any]
    if isinstance(parsed, list):
        entries = parsed
    elif isinstance(parsed, dict):
        return {
            str(k).strip(): float(v)
            for k, v in parsed.items()
            if isinstance(v, (int, float))
        }
    elif isinstance(parsed, str):
        stripped = parsed.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                entries = json.loads(stripped)
            except json.JSONDecodeError:
                entries = [item.strip() for item in stripped.strip("[]").split(",")]
        else:
            entries = [item.strip() for item in stripped.split(",")]
    else:
        entries = []

    result: Dict[str, float] = {}
    for entry in entries:
        if isinstance(entry, dict):
            for key, val in entry.items():
                if isinstance(val, (int, float)):
                    result[str(key).strip()] = float(val)
        elif isinstance(entry, str):
            text = entry.strip().strip('"').strip("'")
            if ":" not in text:
                continue
            component, value_part = text.split(":", 1)
            number_match = _NUMBER_RE.search(value_part)
            if not number_match:
                continue
            try:
                grams = float(number_match.group(1))
            except ValueError:
                continue
            result[component.strip()] = grams
    return result


def parse_nutrition_string(raw_value: Any) -> Dict[str, float]:
    parsed = safe_json(raw_value)
    if isinstance(parsed, dict):
        out: Dict[str, float] = {}
        for key, val in parsed.items():
            if isinstance(val, (int, float)):
                out[str(key)] = float(val)
            elif isinstance(val, str):
                match = _NUMBER_RE.search(val)
                if match:
                    out[str(key)] = float(match.group(1))
        return out
    return {}


def mean_absolute_error(ground_truth: Dict[str, float], prediction: Dict[str, float]) -> Optional[float]:
    if not ground_truth:
        return None
    errors: List[float] = []
    for key, gt_val in ground_truth.items():
        pred_val = prediction.get(key, 0.0)
        errors.append(abs(pred_val - gt_val))
    return sum(errors) / len(errors)


def evaluate_disease(gt: Any, pred: Any) -> Dict[str, int]:
    gt_dict = gt if isinstance(gt, dict) else {}
    pred_dict = pred if isinstance(pred, dict) else {}
    normalized_pred = {str(k).lower(): v for k, v in pred_dict.items()}
    result: Dict[str, int] = {}
    for key, gt_val in gt_dict.items():
        prediction = normalized_pred.get(str(key).lower())
        match = (
            str(prediction).strip().lower() == str(gt_val).strip().lower()
            if prediction is not None
            else False
        )
        result[str(key)] = 1 if match else 0
    return result


# ---------------------------------------------------------------------------
# LLM scoring
# ---------------------------------------------------------------------------

LLM_INSTRUCTIONS = """You are an evaluator. Score similarity between prediction and ground truth using values between 0 and 1.

Scoring guidelines:
- 1.0: Perfect match or synonymous
- 0.9: Nearly perfect, very minor differences
- 0.8: Very good match, small variations
- 0.7: Good match, mostly correct
- 0.6: Decent match, some differences
- 0.5: Partial match, half correct
- 0.3: Poor match, significant differences
- 0.1: Very poor, only small hints
- 0.0: Completely wrong or missing

Return ONLY a JSON object with decimal values 0-1:
{"dish_name": 0.9, "ingredients": 0.7, "cooking_method": 1.0}
"""


def build_llm_payload(sample: Dict[str, Any]) -> str:
    ground_truth = {
        "dish_name": sample.get("dish_name", ""),
        "ingredients": as_list(sample.get("ingredients")),
        "cooking_method": sample.get("cooking_method", ""),
    }
    prediction = {
        "dish_name": sample.get("output_dish_name", ""),
        "ingredients": as_list(sample.get("output_ingredients", [])),
        "cooking_method": sample.get("output_cooking_method", ""),
    }
    payload = {
        "ground_truth": ground_truth,
        "prediction": prediction,
        "notes": "All weights use grams (g). Evaluate similarity only.",
    }
    return json.dumps(payload, ensure_ascii=False)


def score_with_llm(
    client: OpenAI,
    model_name: str,
    sample: Dict[str, Any],
    log: callable,
) -> Tuple[Dict[str, float], bool]:
    """
    Returns (scores, critical_error_flag).
    scores always contains eval_dish_name/ingredients/cooking_method values.
    critical_error_flag is True when the response could not be parsed at all.
    """
    payload = build_llm_payload(sample)
    try:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.0,
            max_tokens=200,
            messages=[
                {"role": "system", "content": LLM_INSTRUCTIONS},
                {"role": "user", "content": f"Evaluate the following data.\n\n{payload}\n\nRespond with similarity scores 0-1 in JSON format: {{\"dish_name\": 0.9, \"ingredients\": 0.7, \"cooking_method\": 1.0}}"},
            ],
        )
    except Exception as exc:  # API/network failure
        log(f"ERROR: LLM request failed: {exc}")
        return {"dish_name": None, "ingredients": None, "cooking_method": None}, True

    content = response.choices[0].message.content if response.choices else ""
    if isinstance(content, list):
        combined = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                combined.append(str(part["text"]))
            else:
                combined.append(str(part))
        content = "\n".join(combined)

    # Try to extract JSON first
    parsed = extract_first_json_dict(str(content))
    
    # If JSON extraction fails, try fallback text extraction
    if not parsed:
        parsed = extract_scores_from_text(str(content))
    
    if not parsed:
        log(f"ERROR: Unable to parse LLM response: {content[:500]}")  # Log first 500 chars
        return {"dish_name": None, "ingredients": None, "cooking_method": None}, True

    result: Dict[str, float] = {}
    critical_error = False
    for key in ("dish_name", "ingredients", "cooking_method"):
        score = coerce_score(parsed.get(key))
        if score is None:
            log(f"Warning: Missing/invalid score for {key} in response {parsed}")
            result[key] = None
            critical_error = False  # partial failure should not count as critical
        else:
            result[key] = score

    return result, False


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class RunnerArgs:
    input: str
    output: str
    log_file: str
    start_id: int
    end_id: int
    max_samples: int
    save_interval: int
    max_consecutive_errors: int
    api_key: str
    api_base: str
    model: str
    request_timeout: float


class FoodEvalRunner:
    def __init__(self, args: RunnerArgs):
        self.args = args
        self.input_path = Path(args.input)
        self.output_path = Path(args.output)
        self.log_path = Path(args.log_file)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fp = self.log_path.open("w", encoding="utf-8")
        if OpenAI is None:
            raise RuntimeError("openai package is required but not installed.")
        self.client = OpenAI(api_key=args.api_key, base_url=args.api_base)
        self.processed_ids = self._load_processed_ids()
        self.consecutive_llm_errors = 0

    def log(self, message: str) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line)
        self.log_fp.write(line + "\n")
        self.log_fp.flush()

    def _load_processed_ids(self) -> set[int]:
        ids: set[int] = set()
        if not self.output_path.exists():
            return ids
        with self.output_path.open("r", encoding="utf-8") as infile:
            for line in infile:
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = data.get("id")
                if isinstance(sid, int):
                    ids.add(sid)
        if ids:
            self.log(f"Resume detected: {len(ids)} ids already processed.")
        return ids

    def _iter_samples(self) -> Iterable[Dict[str, Any]]:
        with self.input_path.open("r", encoding="utf-8") as infile:
            for raw_line in infile:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    sample = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    self.log(f"ERROR: Invalid JSON line skipped: {exc}")
                    continue
                yield sample

    def _within_range(self, sample_id: int) -> bool:
        start = self.args.start_id
        end = self.args.end_id
        if start and sample_id < start:
            return False
        if end > 0 and sample_id > end:
            return False
        return True

    def _evaluate_numeric(self, sample: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        gt_portion = parse_portion_string(sample.get("portion_size"))
        pred_portion = parse_portion_string(sample.get("output_portion_size"))
        portion_mae = mean_absolute_error(gt_portion, pred_portion)

        gt_nutrition = parse_nutrition_string(sample.get("nutritional_profile"))
        pred_nutrition = parse_nutrition_string(sample.get("output_nutritional_profile"))
        
        # Separate calories (kcal) from other nutrients (grams)
        # Calculate MAE for non-calorie nutrients (fat_g, protein_g, carbohydrate_g)
        gt_nutrition_no_cal = {k: v for k, v in gt_nutrition.items() if 'calorie' not in k.lower()}
        pred_nutrition_no_cal = {k: v for k, v in pred_nutrition.items() if 'calorie' not in k.lower()}
        nutrition_mae = mean_absolute_error(gt_nutrition_no_cal, pred_nutrition_no_cal)
        
        # Calculate MAE for calories separately
        calories_mae = None
        gt_calories = {k: v for k, v in gt_nutrition.items() if 'calorie' in k.lower()}
        pred_calories = {k: v for k, v in pred_nutrition.items() if 'calorie' in k.lower()}
        if gt_calories:
            calories_mae = mean_absolute_error(gt_calories, pred_calories)
        
        return portion_mae, nutrition_mae, calories_mae

    def _process_sample(self, sample: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], bool]:
        sample_id = sample.get("id")
        if not isinstance(sample_id, int):
            self.log("Warning: Sample without integer 'id' skipped.")
            return None, False
        if sample_id in self.processed_ids:
            return None, False
        if not self._within_range(sample_id):
            return None, False

        record = dict(sample)
        llm_scores, critical_error = score_with_llm(self.client, self.args.model, sample, self.log)
        record["eval_dish_name"] = llm_scores.get("dish_name")
        record["eval_ingredients"] = llm_scores.get("ingredients")
        record["eval_cooking_method"] = llm_scores.get("cooking_method")

        stop_after_record = False
        if critical_error:
            self.consecutive_llm_errors += 1
            if self.consecutive_llm_errors >= self.args.max_consecutive_errors:
                self.log(
                    f"Reached {self.consecutive_llm_errors} consecutive LLM failures. Stopping early."
                )
                stop_after_record = True
        else:
            self.consecutive_llm_errors = 0

        portion_mae, nutrition_mae, calories_mae = self._evaluate_numeric(sample)
        record["eval_portion_size"] = portion_mae if portion_mae is not None else None
        record["eval_nutritional_profile"] = (
            nutrition_mae if nutrition_mae is not None else None
        )
        record["eval_calories"] = calories_mae if calories_mae is not None else None

        disease_eval = evaluate_disease(
            sample.get("Disease"),
            sample.get("Output_Disease")
            or sample.get("output_Disease")
            or sample.get("output_disease"),
        )
        record["eval_Disease"] = disease_eval

        return record, stop_after_record

    def _flush_records(self, buffer: List[Dict[str, Any]]) -> None:
        if not buffer:
            return
        with self.output_path.open("a", encoding="utf-8") as outfile:
            for item in buffer:
                outfile.write(json.dumps(item, ensure_ascii=False) + "\n")
        self.log(f"Saved {len(buffer)} samples to {self.output_path}.")
        buffer.clear()

    def run(self) -> None:
        processed = 0
        buffer: List[Dict[str, Any]] = []
        max_samples = self.args.max_samples if self.args.max_samples > 0 else None
        stop_requested = False
        try:
            for sample in self._iter_samples():
                if max_samples is not None and processed >= max_samples:
                    break
                if stop_requested:
                    break
                record, stop_after_record = self._process_sample(sample)
                if record is None:
                    continue
                buffer.append(record)
                processed += 1
                self.processed_ids.add(record["id"])
                if len(buffer) >= self.args.save_interval:
                    self._flush_records(buffer)
                if stop_after_record:
                    stop_requested = True
        finally:
            self._flush_records(buffer)
            self.log(f"Total newly processed samples: {processed}")
            self.log_fp.close()


def build_arg_parser(
    default_input: Path,
    default_output: Path,
    default_log: Path,
    description: str,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Add evaluation metrics to {description} predictions and append results to JSONL."
        )
    )
    parser.add_argument("--input", type=str, default=str(default_input), help="Input JSONL path.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(default_output),
        help="Destination JSONL path under output/eval/.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=str(default_log),
        help="Path for detailed processing logs.",
    )
    parser.add_argument("--start-id", type=int, default=1, help="First sample id to evaluate.")
    parser.add_argument(
        "--end-id",
        type=int,
        default=0,
        help="Last sample id to evaluate (0 = no upper bound).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Process at most this many new samples (0 = all).",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=20,
        help="How many processed samples to buffer before appending to output.",
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=5,
        help="Abort after this many consecutive LLM failures.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("FOOD_EVAL_API_KEY", "***"),
        help="API key for ***",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default="***",
        help="Base URL for the evaluation API.",
    )
    parser.add_argument("--model", type=str, default="gpt-5.1", help="LLM model id.")
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
        help="Unused placeholder for compatibility (seconds).",
    )
    return parser


def run_bench_cli(model_slug: str, input_filename: str) -> None:
    project_root = Path(__file__).resolve().parents[2]
    default_input = project_root / "output" / input_filename
    default_output = project_root / "output" / "eval" / input_filename
    default_log = project_root / "logs" / f"{model_slug}_bench_internal.log"
    parser = build_arg_parser(
        default_input=default_input,
        default_output=default_output,
        default_log=default_log,
        description=model_slug,
    )
    parsed = parser.parse_args()
    runner = FoodEvalRunner(
        RunnerArgs(
            input=parsed.input,
            output=parsed.output,
            log_file=parsed.log_file,
            start_id=parsed.start_id,
            end_id=parsed.end_id,
            max_samples=parsed.max_samples,
            save_interval=parsed.save_interval,
            max_consecutive_errors=parsed.max_consecutive_errors,
            api_key=parsed.api_key,
            api_base=parsed.api_base,
            model=parsed.model,
            request_timeout=parsed.request_timeout,
        )
    )
    runner.run()


