#!/usr/bin/env python3
"""
Evaluation script for gemini-3-pro model on food dataset
"""
import json
import argparse
import base64
import re
import os
from openai import OpenAI
import time
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT", "60"))

# Gemini-3 fallback policy:
# - When using a gemini-3* model, some providers may return HTTP 200 with empty content for certain model IDs.
# - When that happens, we ONLY fall back within gemini-3* (per user requirement).
DEFAULT_GEMINI3_FALLBACKS = [
    "gemini-3-flash-preview",
    "gemini-3-pro-image-preview",
]


def _get_gemini3_fallbacks(primary_model: str):
    env = os.getenv("GEMINI3_FALLBACKS", "").strip()
    if env:
        models = [m.strip() for m in env.split(",") if m.strip()]
    else:
        models = DEFAULT_GEMINI3_FALLBACKS[:]
    # Ensure primary is first, then unique fallbacks, and enforce gemini-3 prefix only.
    out = []
    for m in [primary_model] + models:
        if not m or not str(m).lower().startswith("gemini-3"):
            continue
        if m not in out:
            out.append(m)
    return out or [primary_model]


def append_error_record(error_jsonl_path: str, record: dict):
    """
    Append a single error record to a JSONL file.
    This is best-effort; failures here must not break the main evaluation loop.
    """
    if not error_jsonl_path:
        return
    try:
        os.makedirs(os.path.dirname(error_jsonl_path), exist_ok=True)
        with open(error_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # Do not let logging failures crash the evaluation
        pass

def encode_image_to_base64(image_path):
    """Encode image to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def extract_json_from_response(response_text):
    """Extract JSON object or array from response with robust parsing and repair."""
    if response_text is None:
        return None

    # Some providers (including Gemini-compatible endpoints) may return a list of segments.
    if isinstance(response_text, list):
        # Try to join known text fields; otherwise fall back to str(part).
        parts = []
        for part in response_text:
            if isinstance(part, dict):
                # Common keys: "text", "content", "value"
                for key in ("text", "content", "value"):
                    if key in part and isinstance(part[key], str):
                        parts.append(part[key])
                        break
                else:
                    parts.append(str(part))
            else:
                parts.append(str(part))
        response_text = "\n".join(parts)
    elif not isinstance(response_text, str):
        response_text = str(response_text)

    if not response_text.strip():
        return None

    # 1) First, strip a leading ``` / ```json line even if there is no closing fence.
    text = response_text.lstrip()
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        # Drop the first line (e.g. ```json or ```), keep the rest as candidate JSON.
        lines = lines[1:]
    text = "\n".join(lines)

    # 2) Then, clean any remaining well-formed markdown code blocks, if present.
    try:
        text = re.sub(r"```json\s*(.*?)\s*```", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"```\s*(.*?)\s*```", r"\1", text, flags=re.DOTALL)
    except re.error:
        # Fall back to the raw text if regex fails for any reason.
        text = "\n".join(lines) if lines else str(response_text)

    text = text.strip()

    def try_parse(s: str):
        try:
            return json.loads(s)
        except Exception:
            # Try to fix missing closing braces
            tmp = s
            for _ in range(5):
                tmp += "}"
                try:
                    return json.loads(tmp)
                except Exception:
                    continue
            return None

    # 2. Try to find JSON object
    obj_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if obj_match:
        res = try_parse(obj_match.group(1))
        if res is not None:
            return res

    # 3. Try to find JSON array
    arr_match = re.search(r"(\[.*\])", text, flags=re.DOTALL)
    if arr_match:
        res = try_parse(arr_match.group(1))
        if res is not None:
            return res

    # 4. Last ditch: try raw text if it starts with { or [
    if text.startswith("{") or text.startswith("["):
        return try_parse(text)

    return None


def extract_list_from_response(response_text):
    """Extract list from response"""
    result = extract_json_from_response(response_text)
    if isinstance(result, list) and len(result) > 0:
        return result
    return None


def extract_dict_from_response(response_text):
    """Extract dictionary from response"""
    result = extract_json_from_response(response_text)
    if isinstance(result, dict) and len(result) > 0:
        return result
    return None


def call_api(client, model_name, image_path, prompt, parser_func=None, max_retries=3):
    """
    Call API with image and prompt.

    Important behaviour change:
    - Parsing failures are no longer treated as fatal errors here. We always return
      the raw content to the caller, which can then decide how to handle / log it.
    - We still retry on network-level errors or completely empty responses.
    """
    for attempt in range(max_retries):
        try:
            # Encode image to base64
            base64_image = encode_image_to_base64(image_path)
            image_ext = Path(image_path).suffix.lower()
            mime_type = "image/jpeg" if image_ext in [".jpg", ".jpeg"] else "image/png"

            m = str(model_name)
            try:
                response = client.chat.completions.create(
                    model=m,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{mime_type};base64,{base64_image}"
                                    },
                                },
                            ],
                        }
                    ],
                    max_tokens=2048,
                    temperature=0.0,
                )
                content = response.choices[0].message.content or ""

                # Normalise content to string for the emptiness check
                if isinstance(content, list):
                    flat = []
                    for part in content:
                        if isinstance(part, dict) and "text" in part and isinstance(part["text"], str):
                            flat.append(part["text"])
                        else:
                            flat.append(str(part))
                    content_str = "\n".join(flat)
                else:
                    content_str = str(content)

                if not content_str.strip():
                    # Empty content → retry (or fail after last attempt)
                    raise ValueError(f"Empty response from model {m}")

                # IMPORTANT: do not raise on parsing failure any more.
                # We still optionally invoke the parser here so that call sites
                # can know that "something" is parseable, but we never treat
                # a None/empty result as an exception.
                if parser_func:
                    _ = parser_func(content)

                return content, m
            except Exception as api_err:
                if attempt == max_retries - 1:
                    raise api_err
                time.sleep(2**attempt)
                continue

        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(2**attempt)
    return "", str(model_name)


def evaluate_basic_ability(client, model_name, image_path, log_file, error_jsonl_path, sample_id):
    """Evaluate basic ability: dish_name, cooking_method, ingredients"""
    prompt = """Analyze this food image and provide the following information in JSON format:

1. dish_name: The name of the dish (return a single word or short phrase)
2. cooking_method: The cooking method used (return a single word or short phrase)
3. ingredients: List of ingredients (return as a JSON array)

Return your response in this exact JSON format:
{
  "dish_name": "your answer",
  "cooking_method": "your answer",
  "ingredients": ["ingredient1", "ingredient2", "ingredient3"]
}

Only return the JSON object, no additional text."""

    try:
        response, used_model = call_api(
            client, model_name, image_path, prompt, parser_func=extract_dict_from_response
        )
        result = extract_dict_from_response(response)

        if not result:
            log_file.write(
                f"Warning: Failed to parse basic ability response (model={used_model}): {response}\n"
            )
            append_error_record(
                error_jsonl_path,
                {
                    "sample_id": sample_id,
                    "task": "basic_ability",
                    "type": "parse_warning",
                    "model": used_model,
                    "raw_response": response,
                },
            )
            return {
                "output_dish_name": "",
                "output_cooking_method": "",
                "output_ingredients": "[]",
            }, used_model

        return {
            "output_dish_name": result.get("dish_name", ""),
            "output_cooking_method": result.get("cooking_method", ""),
            "output_ingredients": json.dumps(
                result.get("ingredients", []), ensure_ascii=False
            ),
        }, used_model
    except Exception as e:
        msg = f"Error in basic ability evaluation: {str(e)}\n"
        log_file.write(msg)
        append_error_record(
            error_jsonl_path,
            {
                "sample_id": sample_id,
                "task": "basic_ability",
                "type": "exception",
                "model": str(model_name),
                "error_message": str(e),
            },
        )
        return {
            "output_dish_name": "",
            "output_cooking_method": "",
            "output_ingredients": "[]",
        }, str(model_name)


def evaluate_portion_estimation(
    client, model_name, image_path, portion_components, log_file, error_jsonl_path, sample_id
):
    """Evaluate portion size estimation"""
    components_str = ", ".join(portion_components)
    
    prompt = f"""Analyze this food image and estimate the weight of the following components: {components_str}

For each component, estimate its weight in grams.

Return your response in this exact JSON format as an array of strings:
["component1:XXXg", "component2:YYYg", ...]

For example: ["rice:200g", "chicken:150g", "vegetables:100g"]

Only return the JSON array, no additional text."""

    try:
        response, used_model = call_api(
            client, model_name, image_path, prompt, parser_func=extract_list_from_response
        )
        result = extract_list_from_response(response)

        if not result:
            log_file.write(
                f"Warning: Failed to parse portion size response (model={used_model}): {response}\n"
            )
            append_error_record(
                error_jsonl_path,
                {
                    "sample_id": sample_id,
                    "task": "portion_estimation",
                    "type": "parse_warning",
                    "model": used_model,
                    "raw_response": response,
                },
            )
            return "[]", used_model

        return json.dumps(result, ensure_ascii=False), used_model
    except Exception as e:
        msg = f"Error in portion estimation: {str(e)}\n"
        log_file.write(msg)
        append_error_record(
            error_jsonl_path,
            {
                "sample_id": sample_id,
                "task": "portion_estimation",
                "type": "exception",
                "model": str(model_name),
                "error_message": str(e),
            },
        )
        return "[]", str(model_name)


def evaluate_nutrition_profile(client, model_name, image_path, log_file, error_jsonl_path, sample_id):
    """Evaluate nutritional profile estimation"""
    prompt = """Analyze this food image and estimate the nutritional content.

Provide estimates for the following nutrients:
- fat_g: Fat content in grams
- protein_g: Protein content in grams
- calories_kcal: Calories in kcal
- carbohydrate_g: Carbohydrate content in grams

Return your response in this exact JSON format:
{
  "fat_g": 20.0,
  "protein_g": 25.0,
  "calories_kcal": 350,
  "carbohydrate_g": 10.0
}

Only return the JSON object with numeric values, no additional text."""

    try:
        response, used_model = call_api(
            client, model_name, image_path, prompt, parser_func=extract_dict_from_response
        )
        result = extract_dict_from_response(response)

        if not result:
            log_file.write(
                f"Warning: Failed to parse nutrition response (model={used_model}): {response}\n"
            )
            append_error_record(
                error_jsonl_path,
                {
                    "sample_id": sample_id,
                    "task": "nutrition_profile",
                    "type": "parse_warning",
                    "model": used_model,
                    "raw_response": response,
                },
            )
            return "{}", used_model

        # Ensure numeric values
        nutrition = {
            "fat_g": float(result.get("fat_g", 0)),
            "protein_g": float(result.get("protein_g", 0)),
            "calories_kcal": int(result.get("calories_kcal", 0)),
            "carbohydrate_g": float(result.get("carbohydrate_g", 0)),
        }

        return json.dumps(nutrition, ensure_ascii=False), used_model
    except Exception as e:
        msg = f"Error in nutrition evaluation: {str(e)}\n"
        log_file.write(msg)
        append_error_record(
            error_jsonl_path,
            {
                "sample_id": sample_id,
                "task": "nutrition_profile",
                "type": "exception",
                "model": str(model_name),
                "error_message": str(e),
            },
        )
        return "{}", str(model_name)


def evaluate_disease_recommendation(
    client, model_name, image_path, log_file, error_jsonl_path, sample_id
):
    """Evaluate disease-based dietary recommendations"""
    diseases = ["High Blood Lipids", "Chronic Kidney Disease", "Diabetes Mellitus", "Obesity"]
    
    prompt = f"""Analyze this food image and provide dietary intake recommendations for people with the following health conditions:

1. High Blood Lipids
2. Chronic Kidney Disease
3. Diabetes Mellitus
4. Obesity

For each condition, choose ONE of the following options:
A - Normal intake (safe to consume normally)
B - Controlled intake (should limit portion size)
C - Avoid intake (should not consume)

Return your response in this exact JSON format:
{{
  "High Blood Lipids": "A or B or C",
  "Chronic Kidney Disease": "A or B or C",
  "Diabetes Mellitus": "A or B or C",
  "Obesity": "A or B or C"
}}

Only return the JSON object with single letter answers (A, B, or C), no additional text."""

    try:
        response, used_model = call_api(
            client, model_name, image_path, prompt, parser_func=extract_dict_from_response
        )
        result = extract_dict_from_response(response)

        if not result:
            log_file.write(
                f"Warning: Failed to parse disease recommendation response (model={used_model}): {response}\n"
            )
            append_error_record(
                error_jsonl_path,
                {
                    "sample_id": sample_id,
                    "task": "disease_recommendation",
                    "type": "parse_warning",
                    "model": used_model,
                    "raw_response": response,
                },
            )
            return {disease: "" for disease in diseases}, used_model

        # Ensure all diseases are covered and extract only A/B/C
        output = {}
        for disease in diseases:
            answer = result.get(disease, "")
            # Extract A, B, or C from the answer
            match = re.search(r"[ABC]", str(answer).upper())
            output[disease] = match.group() if match else ""

        return output, used_model
    except Exception as e:
        msg = f"Error in disease recommendation: {str(e)}\n"
        log_file.write(msg)
        append_error_record(
            error_jsonl_path,
            {
                "sample_id": sample_id,
                "task": "disease_recommendation",
                "type": "exception",
                "model": str(model_name),
                "error_message": str(e),
            },
        )
        return {disease: "" for disease in diseases}, str(model_name)


def parse_portion_size(portion_size_str):
    """Parse portion_size string to extract components"""
    try:
        portions = json.loads(portion_size_str)
        components = []
        for item in portions:
            # Extract component name before ':'
            if ':' in item:
                component = item.split(':')[0]
                components.append(component)
        return components
    except:
        return []


def process_sample(client, model_name, sample, log_file, error_jsonl_path):
    """Process a single sample through all three tasks"""
    image_path = sample['local_image_path']
    
    if not os.path.exists(image_path):
        log_file.write(f"Warning: Image not found: {image_path}\n")
        return sample
    
    log_file.write(f"\nProcessing sample {sample['id']}...\n")
    used_models = {}
    
    # Task 1: Basic Ability
    basic_results, used_models["basic_ability"] = evaluate_basic_ability(
        client, model_name, image_path, log_file, error_jsonl_path, sample["id"]
    )
    sample.update(basic_results)
    
    # Task 2: Portion Size Estimation
    portion_components = parse_portion_size(sample.get('portion_size', '[]'))
    if portion_components:
        portion_result, used_models["portion_estimation"] = evaluate_portion_estimation(
            client,
            model_name,
            image_path,
            portion_components,
            log_file,
            error_jsonl_path,
            sample["id"],
        )
        sample['output_portion_size'] = portion_result
    else:
        sample['output_portion_size'] = "[]"
        used_models["portion_estimation"] = str(model_name)
    
    # Task 2: Nutritional Profile
    nutrition_result, used_models["nutrition_profile"] = evaluate_nutrition_profile(
        client, model_name, image_path, log_file, error_jsonl_path, sample["id"]
    )
    sample['output_nutritional_profile'] = nutrition_result
    
    # Task 3: Disease Recommendation
    disease_result, used_models["disease_recommendation"] = evaluate_disease_recommendation(
        client, model_name, image_path, log_file, error_jsonl_path, sample["id"]
    )
    sample['Output_Disease'] = disease_result

    # Record which model was actually used (per sub-task).
    sample["used_models"] = used_models
    
    log_file.write(f"Sample {sample['id']} completed successfully\n")
    
    return sample


def save_results(output_path, results):
    """Save results to JSONL file"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def load_existing_results(output_path):
    """Load existing results if they exist"""
    if not os.path.exists(output_path):
        return {}
    
    results = {}
    try:
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    results[item['id']] = item
    except:
        pass
    
    return results


def is_completed_result(item: dict) -> bool:
    """Decide whether an existing result is usable; empty fields should be re-run."""
    if not isinstance(item, dict):
        return False
    
    # Check core fields
    required_fields = ["output_dish_name", "output_cooking_method"]
    for f in required_fields:
        if not item.get(f):
            return False
            
    # Check used_models
    if not item.get("used_models") or not isinstance(item["used_models"], dict):
        return False
        
    # Check if nutritional profile is empty
    if item.get("output_nutritional_profile") == "{}" or not item.get("output_nutritional_profile"):
        return False
        
    return True


def main():
    parser = argparse.ArgumentParser(description='Evaluate gemini-3-pro model on food dataset')
    parser.add_argument('--input', type=str, 
                        default='/root/autodl-tmp/food/food_datasets_1200/data/food_data_1200_samples.jsonl',
                        help='Input JSONL file path')
    parser.add_argument(
        "--output",
        type=str,
        default="/root/autodl-tmp/food/output/gemini-3-pro_results.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--log",
        type=str,
        default="/root/autodl-tmp/food/logs/gemini-3-pro.log",
        help="Log file path",
    )
    parser.add_argument(
        "--error_jsonl",
        type=str,
        default="/root/autodl-tmp/food/output/gemini-3-pro_errors.jsonl",
        help="JSONL file path to record parsing errors and raw responses",
    )
    parser.add_argument('--model', type=str, default='gemini-3-pro',
                        help='Model name')
    parser.add_argument('--api_key', type=str,
                        default='***',
                        help='API key')
    parser.add_argument('--base_url', type=str,
                        default='https://api.xiaocaseai.com/v1',
                        help='API base URL')
    parser.add_argument('--start_id', type=int, default=1,
                        help='Start from this ID')
    parser.add_argument('--end_id', type=int, default=-1,
                        help='End at this ID (-1 for all)')
    parser.add_argument('--save_interval', type=int, default=20,
                        help='Save results every N samples')
    
    args = parser.parse_args()

    # Initialize OpenAI client
    client = OpenAI(
        api_key=args.api_key, base_url=args.base_url, timeout=DEFAULT_TIMEOUT_SECONDS
    )
    
    # Load input data
    with open(args.input, 'r', encoding='utf-8') as f:
        samples = [json.loads(line) for line in f if line.strip()]
    
    # Load existing results
    existing_results = load_existing_results(args.output)
    
    # Filter samples by ID range
    if args.end_id > 0:
        samples = [s for s in samples if args.start_id <= s['id'] <= args.end_id]
    else:
        samples = [s for s in samples if s['id'] >= args.start_id]
    
    # Prepare error JSONL (truncate previous run if exists)
    error_jsonl_path = args.error_jsonl
    if error_jsonl_path:
        try:
            os.makedirs(os.path.dirname(error_jsonl_path), exist_ok=True)
            # Truncate file at the beginning of a run
            with open(error_jsonl_path, "w", encoding="utf-8"):
                pass
        except Exception:
            # Best-effort only; main eval should still continue
            error_jsonl_path = None

    # Open log file
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    # Line-buffered so logs show up immediately even if the process hangs on network calls.
    with open(args.log, 'w', encoding='utf-8', buffering=1) as log_file:
        log_file.write(f"\n{'='*50}\n")
        log_file.write(f"Starting evaluation at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Model: {args.model}\n")
        log_file.write(f"Total samples: {len(samples)}\n")
        log_file.write(f"{'='*50}\n")
        log_file.flush()
        
        results = []
        for idx, sample in enumerate(samples):
            # Skip if already processed
            if sample["id"] in existing_results and is_completed_result(
                existing_results[sample["id"]]
            ):
                log_file.write(f"Skipping sample {sample['id']} (already processed)\n")
                results.append(existing_results[sample["id"]])
                continue
            
            try:
                processed_sample = process_sample(
                    client, args.model, sample, log_file, error_jsonl_path
                )
                results.append(processed_sample)
                existing_results[sample['id']] = processed_sample
                
                # Save periodically
                if (idx + 1) % args.save_interval == 0:
                    save_results(args.output, list(existing_results.values()))
                    log_file.write(f"Saved checkpoint at {idx + 1} samples\n")
                    log_file.flush()
                    
            except Exception as e:
                log_file.write(f"Error processing sample {sample['id']}: {str(e)}\n")
                log_file.flush()
                continue
        
        # Final save
        save_results(args.output, list(existing_results.values()))
        log_file.write(f"\nEvaluation completed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Total processed: {len(results)}\n")


if __name__ == '__main__':
    main()

