#!/usr/bin/env python3
"""
Evaluation script for LLM-Research/Llama-3.2-11B-Vision-Instruct model on food dataset (Local deployment)
"""
import json
import argparse
import re
import os
import torch
from PIL import Image
import time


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


def extract_disease_letters_from_text(response_text, diseases):
    """Fallback parser for disease recommendations embedded in plain text"""
    fallback = {d: "" for d in diseases}
    lines = response_text.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        for disease in diseases:
            if disease.lower() in stripped.lower() and not fallback[disease]:
                match = re.search(r'\b([ABC])\b', stripped, re.IGNORECASE)
                if match:
                    fallback[disease] = match.group(1).upper()
    # If still empty, scan full text once more (covers multi-line paragraphs)
    for disease in diseases:
        if fallback[disease]:
            continue
        pattern = re.compile(rf"{re.escape(disease)}.*?([ABC])\b", re.IGNORECASE | re.DOTALL)
        match = pattern.search(response_text)
        if match:
            fallback[disease] = match.group(1).upper()
    return fallback


def call_model(model, processor, image_path, prompt):
    """Call local model with image and prompt"""
    try:
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Prepare prompt in Llama format
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Apply chat template
        prompt_text = processor.apply_chat_template(conversation, add_generation_prompt=True)

        # Process inputs (ModelScope Mllama-style)
        inputs = processor(
            image,
            prompt_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        input_ids = inputs["input_ids"]
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1000,
                temperature=0.0,
                do_sample=False
            )
        
        # Decode response
        generated_ids = outputs[:, input_ids.shape[-1]:]
        response = processor.decode(generated_ids[0], skip_special_tokens=True).strip()
        
        return response
    except Exception as e:
        raise e


def evaluate_basic_ability(model, processor, image_path, log_file):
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
        response = call_model(model, processor, image_path, prompt)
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


def evaluate_portion_estimation(model, processor, image_path, portion_components, log_file):
    """Evaluate portion size estimation"""
    components_str = ", ".join(portion_components)
    
    prompt = f"""Analyze this food image and estimate the weight of the following components: {components_str}

For each component, estimate its weight in grams.

Return your response in this exact JSON format as an array of strings:
["component1:XXXg", "component2:YYYg", ...]

For example: ["rice:200g", "chicken:150g", "vegetables:100g"]

Only return the JSON array, no additional text."""

    try:
        response = call_model(model, processor, image_path, prompt)
        result = extract_list_from_response(response)
        
        if not result:
            log_file.write(f"Warning: Failed to parse portion size response: {response}\n")
            return "[]"
        
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        log_file.write(f"Error in portion estimation: {str(e)}\n")
        return "[]"


def evaluate_nutrition_profile(model, processor, image_path, log_file):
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
        response = call_model(model, processor, image_path, prompt)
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


def evaluate_disease_recommendation(model, processor, image_path, log_file):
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
        response = call_model(model, processor, image_path, prompt)
        result = extract_dict_from_response(response)
        
        output = {disease: "" for disease in diseases}
        fallback_needed = False
        
        if result:
            for disease in diseases:
                answer = result.get(disease, "")
                match = re.search(r'[ABC]', str(answer).upper())
                if match:
                    output[disease] = match.group()
                else:
                    fallback_needed = True
        else:
            fallback_needed = True
        
        fallback_values = extract_disease_letters_from_text(response, diseases) if fallback_needed else {}
        for disease in diseases:
            if not output[disease]:
                output[disease] = fallback_values.get(disease, "")
        
        if any(output.values()):
            missing = [d for d, v in output.items() if not v]
            if missing:
                log_file.write(f"Warning: Partial disease parse fallback applied (missing: {', '.join(missing)}). Raw response: {response}\n")
            return output
        
        log_file.write(f"Warning: Failed to parse disease recommendation response: {response}\n")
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


def process_sample(model, processor, sample, log_file):
    """Process a single sample through all three tasks"""
    image_path = sample['local_image_path']
    
    if not os.path.exists(image_path):
        log_file.write(f"Warning: Image not found: {image_path}\n")
        return sample
    
    log_file.write(f"\nProcessing sample {sample['id']}...\n")
    
    # Task 1: Basic Ability
    basic_results = evaluate_basic_ability(model, processor, image_path, log_file)
    sample.update(basic_results)
    
    # Task 2: Portion Size Estimation
    portion_components = parse_portion_size(sample.get('portion_size', '[]'))
    if portion_components:
        portion_result = evaluate_portion_estimation(model, processor, image_path, portion_components, log_file)
        sample['output_portion_size'] = portion_result
    else:
        sample['output_portion_size'] = "[]"
    
    # Task 2: Nutritional Profile
    nutrition_result = evaluate_nutrition_profile(model, processor, image_path, log_file)
    sample['output_nutritional_profile'] = nutrition_result
    
    # Task 3: Disease Recommendation
    disease_result = evaluate_disease_recommendation(model, processor, image_path, log_file)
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
    parser = argparse.ArgumentParser(description='Evaluate LLM-Research/Llama-3.2-11B-Vision-Instruct model on food dataset')
    parser.add_argument('--input', type=str, 
                        default='/root/autodl-tmp/food/food_datasets_1200/data/food_data_1200_samples.jsonl',
                        help='Input JSONL file path')
    parser.add_argument('--output', type=str,
                        default='/root/autodl-tmp/food/output/Llama-3.2-11B-Vision-Instruct_results.jsonl',
                        help='Output JSONL file path')
    parser.add_argument('--log', type=str,
                        default='/root/autodl-tmp/food/logs/Llama-3.2-11B-Vision-Instruct.log',
                        help='Log file path')
    parser.add_argument('--model_path', type=str,
                        default='/root/autodl-tmp/food/models/LLM-Research/Llama-3.2-11B-Vision-Instruct',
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
        log_file.write(f"Model: LLM-Research/Llama-3.2-11B-Vision-Instruct\n")
        log_file.write(f"Device arg: {args.device}\n")
        log_file.write(f"{'='*50}\n")

        try:
            # If user requested CUDA but CUDA is unavailable, fail fast (GPU-related; can be ignored).
            if str(args.device).startswith("cuda") and not torch.cuda.is_available():
                log_file.write("CUDA is not available (no GPU detected). Exiting before loading processor/model.\n")
                return

            if args.dry_run:
                log_file.write("Dry run enabled. Validating processor files...\n")
                from modelscope import AutoProcessor
                processor = AutoProcessor.from_pretrained(args.model_path)
                log_file.write("Processor loaded successfully (dry run). Exiting.\n")
                return

            # Load processor (validates local files / config)
            print(f"Loading processor from {args.model_path}...")
            from modelscope import MllamaForConditionalGeneration, AutoProcessor
            processor = AutoProcessor.from_pretrained(args.model_path)

            # Load model (ModelScope Mllama)
            print(f"Loading model from {args.model_path}...")
            device_map = "auto"
            if args.device:
                device_map = {"": str(args.device)}
            model = MllamaForConditionalGeneration.from_pretrained(
                args.model_path,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
            )
            model.eval()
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
                    processed_sample = process_sample(model, processor, sample, log_file)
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

