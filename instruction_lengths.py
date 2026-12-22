#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.22.2"]
# ///
"""Reproduce the LIBERO-Plus instruction statistics in Section 4.4.

Place this script next to make_figures_tables.py in the repository root.
Run with Python 3.10+ (no GPU or model weights needed):

    python -m pip install tokenizers==0.22.2
    python instruction_lengths.py

Alternatively, run: uv run instruction_lengths.py
For machine-readable output: python instruction_lengths.py --json > lengths.json
For offline use, pass --tokenizer /path/to/tokenizer.json (same SHA-256).
By default the first invocation downloads and caches the pinned tokenizer.

B = benchmark prompt, C = prompt with non-language metadata removed.
Length statistics weight each variant once, retaining repeated base texts across
variants. Success rates pool all three completed rollouts per variant.
Token counts describe logged strings, before newline insertion, padding or
truncation. This analysis pin does not establish the historical runtime version.
"""
import argparse
import hashlib
import json
import statistics
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

MODEL = "HuggingFaceTB/SmolVLM2-500M-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
DIGEST = "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a"
URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer.json"
SUITES = {"spatial": 2402, "object": 2518, "goal": 2591, "10": 2519}


def load_tokenizer(local):
    try:
        import tokenizers
    except ImportError:
        raise SystemExit("Run: python -m pip install tokenizers==0.22.2") from None
    if tokenizers.__version__ != "0.22.2":
        raise SystemExit("For reproducibility, install tokenizers==0.22.2")
    path = local or Path.home() / ".cache" / "smolvla_eval_study" / REVISION / "tokenizer.json"
    download = local is None and not path.exists()
    if download:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected tokenizer SHA-256 at {path}. Expected file from {URL}")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    tokenizer = tokenizers.Tokenizer.from_str(data.decode("utf-8"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def read_suite(root, suite, mode):
    """Read only the archived main runs. Ignore pilots and failed attempts."""
    directory = root / "libero_plus_eval" / "results"
    name = f"liberoplus_{suite}"
    if mode == "clean":
        directory /= "clean"
        name += "_clean_stride_1"
    path = directory / name / (name + ".jsonl")
    rows = {}
    skipped = 0
    n = SUITES[suite]
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream, ""))
        env = header["env"]
        if not (header["record"] == "header" and header["benchmark"]["instruction"] == mode
                and env["suite"] == f"libero_{suite}" and env["repeats"] == 3
                and env["tasks"]["range"] == [0, n] and env["tasks"]["stride"] == 1
                and env["states"] == [0, 1]
                and header["policy"]["resolved"]["vlm_model_name"] == MODEL
                and header["policy"]["overrides"]["n_action_steps"] == 10):
            raise ValueError(f"Unexpected run configuration in {path}")
        for line_no, line in enumerate(stream, 2):
            row = json.loads(line)
            if "error" in row and "success" not in row:
                skipped += 1
                continue
            key = (row["suite"], row["task"], row["state"], row["repeat"])
            if (key in rows or key[0] != env["suite"] or key[1] not in range(n)
                    or key[2] != 0 or key[3] not in range(3)
                    or row["success"] not in (0, 1) or not row["prompt"].strip()):
                raise ValueError(f"{path}:{line_no}: duplicate or invalid outcome {key}")
            rows[key] = (row["prompt"], row["category"], row["base_task"], row["success"])
    if len(rows) != 3 * n:
        raise ValueError(f"{path}: expected {3*n} completed outcomes, found {len(rows)}")
    return rows, skipped


def summarize(values):
    return dict(min=min(values), median=statistics.median(values), max=max(values))


def analyze(root, tokenizer):
    @lru_cache(maxsize=None)
    def tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    prompts = {"original": [], "metadata": [], "rewritten": []}
    groups = defaultdict(list)
    skipped = {"benchmark": 0, "clean": 0}
    for suite, n in SUITES.items():
        b, errors_b = read_suite(root, suite, "benchmark")
        c, errors_c = read_suite(root, suite, "clean")
        skipped["benchmark"] += errors_b
        skipped["clean"] += errors_c
        if b.keys() != c.keys():
            raise ValueError(f"Unmatched episode keys in {suite}")
        for task in range(n):
            keys = [(f"libero_{suite}", task, 0, i) for i in range(3)]
            first = keys[0]
            for run in (b, c):
                if any(run[k][:3] != run[first][:3] for k in keys):
                    raise ValueError(f"Prompt or classification changed across repeats: {first}")
            if b[first][1:3] != c[first][1:3]:
                raise ValueError(f"Classification mismatch: {first}")
            full, category = b[first][:2]
            base = c[first][0]
            if category == "Language Instructions":
                if full != base:
                    raise ValueError(f"Different language prompts: {first}")
                prompts["rewritten"].append(full)
                continue
            if not full.startswith(base + " "):
                raise ValueError(f"Expected C to be a prefix of B: {first}")
            prompts["original"].append(base)
            prompts["metadata"].append(full)
            words = len(full.split()) - len(base.split())
            if words not in (2, 3, 8, 10):
                raise ValueError(f"Unrecognized suffix length {words}: {first}")
            # Subtract full prompt lengths to account for tokenization at the boundary.
            added = tokens(full) - tokens(base)
            wins_b = sum(b[k][3] for k in keys)
            wins_c = sum(c[k][3] for k in keys)
            groups["short" if words in (2, 3) else "long"].append(
                (words, added, wins_b, wins_c, category))

    lengths = {}
    for label, texts in prompts.items():
        lengths[label] = dict(
            variants=len(texts),
            words=summarize([len(p.split()) for p in texts]),
            tokens=summarize([tokens(p) for p in texts]),
            uppercase_variants=sum(p != p.lower() for p in texts),
            punctuation_variants=sum(any(unicodedata.category(ch).startswith("P")
                                         for ch in p) for p in texts))
    suffixes = {}
    for label in ("short", "long"):
        words, added, wins_b, wins_c, categories = zip(*groups[label])
        total = 3 * len(words)
        nb, nc = sum(wins_b), sum(wins_c)
        suffixes[label] = dict(
            variants=len(words), added_words=sorted(set(words)), added_tokens=summarize(added),
            categories=sorted(set(categories)), episodes_per_condition=total,
            successes_B=nb, successes_C=nc, percent_B=100*nb/total, percent_C=100*nc/total,
            gain_pp=100*(nc-nb)/total)
    return dict(tokenizer=URL, tokenizer_sha256=DIGEST, tokenizers_version="0.22.2",
                episodes_per_condition=3*sum(SUITES.values()), failed_attempts_skipped=skipped,
                lengths=lengths, suffixes=suffixes)


def display(result):
    print("Tokenizer:", result["tokenizer"])
    print("Completed episodes per condition:", result["episodes_per_condition"])
    print("Failed attempts skipped:", result["failed_attempts_skipped"])
    print("\nInstruction   Variants   Words median [min, max]   Tokens median [min, max]")
    for label, row in result["lengths"].items():
        words, tokens = ("{median:g} [{min}, {max}]".format(**row[x]) for x in ("words", "tokens"))
        print(f"{label:13} {row['variants']:8,}   {words:25} {tokens}")
    print("\nVariants containing uppercase letters or punctuation (separate counts)")
    for label, row in result["lengths"].items():
        print(f"{label}: {row['uppercase_variants']} uppercase, "
              f"{row['punctuation_variants']} punctuation")
    for label, row in result["suffixes"].items():
        added = row["added_tokens"]
        print(f"\n{label.capitalize()}: {row['variants']:,} variants, "
              f"added words {row['added_words']}, added tokens {added['min']}-{added['max']}")
        print(", ".join(row["categories"]))
        for mode in ("B", "C"):
            print(f"{mode}: {row['successes_'+mode]:,}/{row['episodes_per_condition']:,} "
                  f"({row['percent_'+mode]:.1f}%)")
        print(f"C - B: {row['gain_pp']:+.1f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Repository root (default: script directory)")
    parser.add_argument("--tokenizer", type=Path, help="Local pinned tokenizer.json for offline use")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = parser.parse_args()
    try:
        result = analyze(args.root, load_tokenizer(args.tokenizer))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        display(result)
