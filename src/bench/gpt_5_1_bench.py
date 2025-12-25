#!/usr/bin/env python3
"""Bench runner for gpt-5.1 JSONL evaluations."""

from .common_eval import run_bench_cli


def main() -> None:
    run_bench_cli(
        model_slug="gpt-5.1",
        input_filename="gpt-5.1_results.jsonl",
    )


if __name__ == "__main__":
    main()


