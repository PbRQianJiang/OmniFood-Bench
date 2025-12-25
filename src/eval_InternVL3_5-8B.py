#!/usr/bin/env python3
"""
Evaluation script for OpenGVLab/InternVL3_5-8B model on food dataset (Local deployment)
"""
import json
import argparse
import re
import os
import torch
from PIL import Image
import time

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        processed_images.append(resized_img.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)

    return processed_images


def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(img) for img in images]
    return torch.stack(pixel_values)


def extract_json_from_response(response_text):
    """Extract JSON object or array from response using regex"""
    # Try to find JSON object
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except:
            pass
    
    # Try to find JSON array
    array_match = re.search(r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]', response_text, re.DOTALL)
    if array_match:
        try:
            return json.loads(array_match.group())
        except:
            pass
    
    return None


def extract_list_from_response(response_text):
    """Extract list from response"""
    result = extract_json_from_response(response_text)
    if isinstance(result, list):
        return result
    return []


def extract_dict_from_response(response_text):
    """Extract dictionary from response"""
    result = extract_json_from_response(response_text)
    if isinstance(result, dict):
        return result
    return {}


def call_model(model, tokenizer, image_path, prompt, device, max_num=12):
    """Call local InternVL model with image and prompt using model.chat API."""
    try:
        pixel_values = load_image(image_path, max_num=max_num).to(torch.bfloat16).to(device)
        question = "<image>\n" + prompt
        generation_config = dict(max_new_tokens=1000, do_sample=False)
        resp = model.chat(tokenizer, pixel_values, question, generation_config)
        # Some implementations may return (response, history)
        if isinstance(resp, tuple):
            resp = resp[0]
        return str(resp)
    except Exception as e:
        raise e


def evaluate_basic_ability(model, tokenizer, image_path, device, log_file):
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
        response = call_model(model, tokenizer, image_path, prompt, device)
        result = extract_dict_from_response(response)
        
        if not result:
            log_file.write(f"Warning: Failed to parse basic ability response: {response}\n")
            return {
                "output_dish_name": "",
                "output_cooking_method": "",
                "output_ingredients": "[]"
            }
        
        return {
            "output_dish_name": result.get("dish_name", ""),
            "output_cooking_method": result.get("cooking_method", ""),
            "output_ingredients": json.dumps(result.get("ingredients", []), ensure_ascii=False)
        }
    except Exception as e:
        log_file.write(f"Error in basic ability evaluation: {str(e)}\n")
        return {
            "output_dish_name": "",
            "output_cooking_method": "",
            "output_ingredients": "[]"
        }


def evaluate_portion_estimation(model, tokenizer, image_path, portion_components, device, log_file):
    """Evaluate portion size estimation"""
    components_str = ", ".join(portion_components)
    
    prompt = f"""Analyze this food image and estimate the weight of the following components: {components_str}

For each component, estimate its weight in grams.

Return your response in this exact JSON format as an array of strings:
["component1:XXXg", "component2:YYYg", ...]

For example: ["rice:200g", "chicken:150g", "vegetables:100g"]

Only return the JSON array, no additional text."""

    try:
        response = call_model(model, tokenizer, image_path, prompt, device)
        result = extract_list_from_response(response)
        
        if not result:
            log_file.write(f"Warning: Failed to parse portion size response: {response}\n")
            return "[]"
        
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        log_file.write(f"Error in portion estimation: {str(e)}\n")
        return "[]"


def evaluate_nutrition_profile(model, tokenizer, image_path, device, log_file):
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
        response = call_model(model, tokenizer, image_path, prompt, device)
        result = extract_dict_from_response(response)
        
        if not result:
            log_file.write(f"Warning: Failed to parse nutrition response: {response}\n")
            return "{}"
        
        # Ensure numeric values
        nutrition = {
            "fat_g": float(result.get("fat_g", 0)),
            "protein_g": float(result.get("protein_g", 0)),
            "calories_kcal": int(result.get("calories_kcal", 0)),
            "carbohydrate_g": float(result.get("carbohydrate_g", 0))
        }
        
        return json.dumps(nutrition, ensure_ascii=False)
    except Exception as e:
        log_file.write(f"Error in nutrition evaluation: {str(e)}\n")
        return "{}"


def evaluate_disease_recommendation(model, tokenizer, image_path, device, log_file):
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
        response = call_model(model, tokenizer, image_path, prompt, device)
        result = extract_dict_from_response(response)
        
        if not result:
            log_file.write(f"Warning: Failed to parse disease recommendation response: {response}\n")
            return {disease: "" for disease in diseases}
        
        # Ensure all diseases are covered and extract only A/B/C
        output = {}
        for disease in diseases:
            answer = result.get(disease, "")
            # Extract A, B, or C from the answer
            match = re.search(r'[ABC]', str(answer).upper())
            output[disease] = match.group() if match else ""
        
        return output
    except Exception as e:
        log_file.write(f"Error in disease recommendation: {str(e)}\n")
        return {disease: "" for disease in diseases}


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


def process_sample(model, tokenizer, sample, device, log_file):
    """Process a single sample through all three tasks"""
    image_path = sample['local_image_path']
    
    if not os.path.exists(image_path):
        log_file.write(f"Warning: Image not found: {image_path}\n")
        return sample
    
    log_file.write(f"\nProcessing sample {sample['id']}...\n")
    
    # Task 1: Basic Ability
    basic_results = evaluate_basic_ability(model, tokenizer, image_path, device, log_file)
    sample.update(basic_results)
    
    # Task 2: Portion Size Estimation
    portion_components = parse_portion_size(sample.get('portion_size', '[]'))
    if portion_components:
        portion_result = evaluate_portion_estimation(model, tokenizer, image_path, portion_components, device, log_file)
        sample['output_portion_size'] = portion_result
    else:
        sample['output_portion_size'] = "[]"
    
    # Task 2: Nutritional Profile
    nutrition_result = evaluate_nutrition_profile(model, tokenizer, image_path, device, log_file)
    sample['output_nutritional_profile'] = nutrition_result
    
    # Task 3: Disease Recommendation
    disease_result = evaluate_disease_recommendation(model, tokenizer, image_path, device, log_file)
    sample['Output_Disease'] = disease_result
    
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


def main():
    parser = argparse.ArgumentParser(description='Evaluate OpenGVLab/InternVL3_5-8B model on food dataset')
    parser.add_argument('--input', type=str, 
                        default='/root/autodl-tmp/food/food_datasets_1200/data/food_data_1200_samples.jsonl',
                        help='Input JSONL file path')
    parser.add_argument('--output', type=str,
                        default='/root/autodl-tmp/food/output/InternVL3_5-8B_results.jsonl',
                        help='Output JSONL file path')
    parser.add_argument('--log', type=str,
                        default='/root/autodl-tmp/food/logs/InternVL3_5-8B.log',
                        help='Log file path')
    parser.add_argument('--model_path', type=str,
                        default='/root/autodl-tmp/food/models/OpenGVLab/InternVL3_5-8B',
                        help='Local model path')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to run the model on')
    parser.add_argument('--start_id', type=int, default=1,
                        help='Start from this ID')
    parser.add_argument('--end_id', type=int, default=-1,
                        help='End at this ID (-1 for all)')
    parser.add_argument('--save_interval', type=int, default=20,
                        help='Save results every N samples')
    parser.add_argument('--dry_run', action='store_true',
                        help='Only validate environment/model files and exit (no model weights loaded)')
    
    args = parser.parse_args()

    # Open log file early so we can record any non-GPU errors before model load.
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    with open(args.log, 'w', encoding='utf-8', buffering=1) as log_file:
        log_file.write(f"\n{'='*50}\n")
        log_file.write(f"Starting evaluation at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Model: OpenGVLab/InternVL3_5-8B\n")
        log_file.write(f"Device arg: {args.device}\n")
        log_file.write(f"{'='*50}\n")

        try:
            # If user requested CUDA but CUDA is unavailable, fail fast (GPU-related; can be ignored).
            if str(args.device).startswith("cuda") and not torch.cuda.is_available():
                log_file.write("CUDA is not available (no GPU detected). Exiting before loading tokenizer/model.\n")
                return

            if args.dry_run:
                log_file.write("Dry run enabled. Validating tokenizer files...\n")
                from modelscope import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
                log_file.write("Tokenizer loaded successfully (dry run). Exiting.\n")
                return

            # Load tokenizer (validates local files / config)
            print(f"Loading tokenizer from {args.model_path}...")
            from modelscope import AutoModel, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)

            # Load model
            print(f"Loading model from {args.model_path}...")
            use_flash_attn = os.getenv("USE_FLASH_ATTN", "0") == "1"
            model = AutoModel.from_pretrained(
                args.model_path,
                torch_dtype=torch.bfloat16,
                load_in_8bit=False,
                low_cpu_mem_usage=True,
                use_flash_attn=use_flash_attn,
                trust_remote_code=True,
            ).to(args.device).eval()
            print("Model loaded successfully!")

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

            log_file.write(f"Total samples: {len(samples)}\n")

            results = []
            for idx, sample in enumerate(samples):
                # Skip if already processed
                if sample['id'] in existing_results:
                    log_file.write(f"Skipping sample {sample['id']} (already processed)\n")
                    results.append(existing_results[sample['id']])
                    continue

                try:
                    processed_sample = process_sample(model, tokenizer, sample, args.device, log_file)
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
        except Exception as e:
            log_file.write(f"Fatal error before/during model load: {str(e)}\n")
            return


if __name__ == '__main__':
    main()

