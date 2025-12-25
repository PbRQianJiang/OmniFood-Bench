#!/usr/bin/env python3
"""Bench runner for claude-3-5-sonnet JSONL evaluations."""

from .common_eval import run_bench_cli


def main() -> None:
    run_bench_cli(
        model_slug="claude-3-5-sonnet",
        input_filename="claude-3-5-sonnet_results.jsonl",
    )


if __name__ == "__main__":
    main()


