#!/usr/bin/env python3
"""Bench runner for gemini-3-pro JSONL evaluations."""

from .common_eval import run_bench_cli


def main() -> None:
    run_bench_cli(
        model_slug="gemini-3-pro",
        input_filename="gemini-3-pro_results.jsonl",
    )


if __name__ == "__main__":
    main()


