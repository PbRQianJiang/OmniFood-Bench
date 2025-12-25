#!/usr/bin/env python3
"""Bench runner for qwen3-vl-8b-instruct JSONL evaluations."""

from .common_eval import run_bench_cli


def main() -> None:
    run_bench_cli(
        model_slug="qwen3-vl-8b-instruct",
        input_filename="qwen3-vl-8b-instruct_results.jsonl",
    )


if __name__ == "__main__":
    main()


