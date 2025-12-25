#!/usr/bin/env python3
"""
Convert JSONL files to JSON format
将 output/eval 文件夹下的所有 JSONL 文件转换为 JSON 格式并保存到 output/eval_json 目录
"""
import json
import os
from pathlib import Path
import argparse


def jsonl_to_json(jsonl_path, json_path):
    """
    Convert a JSONL file to JSON format
    
    Args:
        jsonl_path: Path to input JSONL file
        json_path: Path to output JSON file
    """
    data = []
    
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:  # Skip empty lines
                    try:
                        obj = json.loads(line)
                        data.append(obj)
                    except json.JSONDecodeError as e:
                        print(f"Warning: Failed to parse line {line_num} in {jsonl_path}: {e}")
                        continue
        
        # Write to JSON file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return len(data)
    
    except Exception as e:
        print(f"Error processing {jsonl_path}: {e}")
        return 0


def convert_all_jsonl_to_json(input_dir, output_dir):
    """
    Convert all JSONL files in input_dir to JSON files in output_dir
    
    Args:
        input_dir: Directory containing JSONL files
        output_dir: Directory to save JSON files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all JSONL files
    input_path = Path(input_dir)
    jsonl_files = list(input_path.glob('*.jsonl'))
    
    if not jsonl_files:
        print(f"No JSONL files found in {input_dir}")
        return
    
    print(f"Found {len(jsonl_files)} JSONL file(s) to convert")
    print("=" * 60)
    
    total_converted = 0
    
    for jsonl_file in jsonl_files:
        # Generate output filename
        json_filename = jsonl_file.stem + '.json'
        json_path = Path(output_dir) / json_filename
        
        print(f"\nConverting: {jsonl_file.name}")
        print(f"  -> {json_path}")
        
        # Convert
        num_objects = jsonl_to_json(str(jsonl_file), str(json_path))
        
        if num_objects > 0:
            print(f"  ✓ Successfully converted {num_objects} objects")
            total_converted += 1
        else:
            print(f"  ✗ Failed to convert (no valid objects)")
    
    print("\n" + "=" * 60)
    print(f"Conversion complete: {total_converted}/{len(jsonl_files)} files converted")
    print(f"Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert JSONL files to JSON format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert all JSONL files in output/eval/ to output/eval_json/
  python utils/convert_jsonl_to_json.py
  
  # Specify custom input and output directories
  python utils/convert_jsonl_to_json.py --input output/eval --output output/eval_json
  
  # Convert a single file
  python utils/convert_jsonl_to_json.py --input output/eval/gpt-5.1_results.jsonl --output output/eval_json/gpt-5.1_results.json
        """
    )
    
    parser.add_argument('--input', type=str, 
                        default='output/eval',
                        help='Input directory containing JSONL files or path to a single JSONL file (default: output/eval)')
    parser.add_argument('--output', type=str,
                        default='output/eval_json',
                        help='Output directory for JSON files or path to output JSON file (default: output/eval_json)')
    
    args = parser.parse_args()
    
    # Check if input is a file or directory
    if os.path.isfile(args.input):
        # Single file conversion
        if not args.input.endswith('.jsonl'):
            print(f"Error: Input file must have .jsonl extension")
            return
        
        # Determine output path
        if args.output.endswith('.json'):
            output_path = args.output
        else:
            # Output is a directory
            os.makedirs(args.output, exist_ok=True)
            input_filename = Path(args.input).stem + '.json'
            output_path = os.path.join(args.output, input_filename)
        
        print(f"Converting single file:")
        print(f"  Input:  {args.input}")
        print(f"  Output: {output_path}")
        print("=" * 60)
        
        num_objects = jsonl_to_json(args.input, output_path)
        
        if num_objects > 0:
            print(f"\n✓ Successfully converted {num_objects} objects")
        else:
            print(f"\n✗ Failed to convert")
    
    elif os.path.isdir(args.input):
        # Directory conversion
        convert_all_jsonl_to_json(args.input, args.output)
    
    else:
        print(f"Error: Input path '{args.input}' does not exist")


if __name__ == '__main__':
    main()


