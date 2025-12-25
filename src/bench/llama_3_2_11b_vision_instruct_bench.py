#!/usr/bin/env python3
"""Bench runner for Llama-3.2-11B-Vision-Instruct JSONL evaluations."""

from .common_eval import run_bench_cli


def main() -> None:
    run_bench_cli(
        model_slug="Llama-3.2-11B-Vision-Instruct",
        input_filename="Llama-3.2-11B-Vision-Instruct_results.jsonl",
    )


if __name__ == "__main__":
    main()


