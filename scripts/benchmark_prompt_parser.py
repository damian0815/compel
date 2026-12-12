#!/usr/bin/env python
"""Benchmark PromptParser on a set of representative prompts.

Usage:
    uv run python scripts/benchmark_prompt_parser.py [--number N] [--repeat N] [--json]
    uv run python scripts/benchmark_prompt_parser.py --scaling [--timeout SECONDS]

Reports per-prompt parse timings (best of --repeat runs) and the average
PromptParser construction time. Use the same script before and after parser
changes to compare. --scaling measures parse time as parenthesis nesting depth
increases, which is where the parser's exponential backtracking shows up.
"""

import argparse
import json
import signal
import time
import timeit

from compel.prompt_parser import PromptParser

PROMPTS = {
    "short": "a cat",
    "medium": (
        "a photograph of a cat sitting on a wooden chair in a sunlit room, "
        "highly detailed, 35mm"
    ),
    "long": (
        "a highly detailed cinematic photograph of an elderly fisherman "
        "repairing a tangled net on a weathered wooden dock at sunrise, "
        "soft golden light, rolling fog, seagulls circling overhead, "
        "distant lighthouse, fishing boats bobbing in the harbour, "
        "wet planks, rusted metal, intricate rope texture, shallow depth "
        "of field, atmospheric perspective, muted teal and amber palette, "
        "fine grain, shot on 35mm film"
    ),
    # depth 4 keeps the pre-optimization baseline under a second; use --scaling
    # to see how cost grows with depth.
    "nested_parens": "((((a cat))))+",
    "nested_weights": "a (cat (sitting (on a (chair)1.1)0.9)1.2)++",
    "blend": '("mountain", "tall man").blend(0.7, 0.3)',
    "blend_nested": '("mountain (man)++", "tall man").blend(0.7, 0.3)',
    "conjunction": '("fire", "flames", "mountain man").and(1, 1, 0.5)',
    "swap": "a cat.swap(dog) eating a hotdog",
    "swap_options": "a cat.swap(dog, s_start=0.1, shape_freedom=0.5) eating a hotdog",
    "escaping": 'mountain \\(man\\) "quoted \\"text\\"" (\\"mountain\\")+',
    "malformed": "a badly (formed +test prompt",
    "malformed_nested": "(((a badly (formed +test )prompt",
    "wayward_periods": "(a text.)0.7. (a second text.)0.8",
    "lora": "mountain man withLora(hairy, 0.5) useLora(ugly)",
}


def bench(number: int, repeat: int):
    build_time = min(
        timeit.repeat("PromptParser()", globals=globals(), number=number, repeat=repeat)
    ) / number

    parser = PromptParser()
    results = {}
    for name, prompt in PROMPTS.items():
        try:
            parser.parse_conjunction(prompt)
        except Exception as exc:  # noqa: BLE001 - report, do not crash the benchmark
            results[name] = {"prompt": prompt, "error": repr(exc)}
            continue

        seconds = min(
            timeit.repeat(
                "parser.parse_conjunction(prompt)",
                globals={"parser": parser, "prompt": prompt},
                number=number,
                repeat=repeat,
            )
        ) / number
        results[name] = {"prompt": prompt, "ms": seconds * 1000}

    return {"build_ms": build_time * 1000, "prompts": results}


class _Timeout(Exception):
    pass


def _timeout_handler(*_args):
    raise _Timeout()


def bench_scaling(timeout: float):
    parser = PromptParser()
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    results = {}
    try:
        for depth in range(1, 9):
            prompt = "(" * depth + "a cat" + ")" * depth + "+"
            signal.setitimer(signal.ITIMER_REAL, timeout)
            start = time.perf_counter()
            try:
                parser.parse_conjunction(prompt)
                results[depth] = {"prompt": prompt, "ms": (time.perf_counter() - start) * 1000}
            except _Timeout:
                results[depth] = {"prompt": prompt, "timeout": timeout}
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--number", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--scaling", action="store_true", help="measure cost vs nesting depth")
    ap.add_argument("--timeout", type=float, default=10.0, help="per-parse timeout for --scaling")
    args = ap.parse_args()

    if args.scaling:
        data = bench_scaling(args.timeout)
        if args.json:
            print(json.dumps(data, indent=2))
            return
        print(f"{'depth':<8} {'ms':>12}")
        print("-" * 22)
        for depth, entry in data.items():
            if "timeout" in entry:
                print(f"{depth:<8} {'TIMEOUT':>12} (>{entry['timeout']}s)")
            else:
                print(f"{depth:<8} {entry['ms']:>12.3f}")
        return

    data = bench(args.number, args.repeat)
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(f"PromptParser() construction: {data['build_ms']:.3f} ms")
    print()
    print(f"{'prompt':<20} {'ms':>10}")
    print("-" * 32)
    for name, entry in data["prompts"].items():
        if "error" in entry:
            print(f"{name:<20} {'ERROR':>10}  {entry['error']}")
        else:
            print(f"{name:<20} {entry['ms']:>10.3f}")
    total = sum(e["ms"] for e in data["prompts"].values() if "ms" in e)
    print("-" * 32)
    print(f"{'TOTAL':<20} {total:>10.3f}")


if __name__ == "__main__":
    main()
