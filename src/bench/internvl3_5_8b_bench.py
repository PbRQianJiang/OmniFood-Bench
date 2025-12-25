#!/usr/bin/env python3
"""Bench runner for InternVL3_5-8B JSONL evaluations."""

from .common_eval import run_bench_cli


def main() -> None:
    run_bench_cli(
        model_slug="InternVL3_5-8B",
        input_filename="InternVL3_5-8B_results.jsonl",
    )


if __name__ == "__main__":
    main()


