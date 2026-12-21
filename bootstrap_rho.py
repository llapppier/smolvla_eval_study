"""Reproduce LIBERO suite intervals using NumPy and Python 3.10+.

Run python bootstrap_rho.py smolvla_eval_study-main.zip
or pass the extracted repository root in place of the ZIP.
Only Condition A is read. No training or simulation is launched.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def read_suite(source, suite):
    suffix = f"libero_eval/results/{suite}/{suite}.jsonl"
    if isinstance(source, ZipFile):
        (member,) = [n for n in source.namelist() if n == suffix or n.endswith("/" + suffix)]
        stream = source.open(member)
    else:
        stream = (source / suffix).open("rb")
    outcomes = np.full((10, 50, 10), -1, dtype=np.int8)
    headers = 0
    with stream:
        for line in stream:
            row = json.loads(line)
            if row.get("record") == "header":
                headers += 1
                policy = row["policy"]
                config = policy["resolved"]
                if policy["path"] != "HuggingFaceVLA/smolvla_libero" or (
                    config["chunk_size"], config["num_steps"], config["n_action_steps"]
                ) != (50, 10, 10):
                    raise ValueError(f"Unexpected policy in {suite}")
                continue
            if row.get("success") not in (0, 1):
                continue
            key = row["task"], row["state"], row["repeat"]
            if row["suite"] != suite or min(key) < 0 or outcomes[key] != -1:
                raise ValueError(f"Unexpected or repeated episode in {suite}: {key}")
            outcomes[key] = row["success"]
    if not headers or (outcomes < 0).any():
        raise ValueError(f"Incomplete suite: {suite}")
    return outcomes.mean(axis=2)


def share(state_rates):
    """Untruncated method-of-moments share for 10 rollouts per state."""
    p = state_rates.mean(axis=-1)
    correction = (state_rates * (1 - state_rates)).mean(axis=-1) / 9
    return (state_rates.var(axis=-1, ddof=1) - correction) / (p * (1 - p))


def analyze(rates, seed):
    draws = 50_000
    rng = np.random.default_rng(seed)
    raw = share(rates)
    if not np.isfinite(raw).all():
        raise ValueError("Observed task has zero variance")
    replicates = np.empty((10, draws))
    rejected = 0
    for task, states in enumerate(rates):
        # Each rate retains the ten outcomes as a single state cluster.
        sample = states[rng.integers(50, size=(draws, 50))]
        while True:
            total = sample.sum(axis=1)
            bad = (total == 0) | (total == 50)
            if not bad.any():
                break
            rejected += int(bad.sum())
            sample[bad] = states[rng.integers(50, size=(bad.sum(), 50))]
        replicates[task] = np.maximum(0, share(sample))
    lo, hi = np.percentile(100 * replicates.mean(axis=0), [2.5, 97.5])
    print(f"negative task IDs {np.flatnonzero(raw < 0).tolist()}, redrawn task samples {rejected}")
    print(f"raw mean {100 * raw.mean():.4f}%, truncated mean {100 * raw.clip(0).mean():.4f}%, "
          f"95% percentile CI [{lo:.4f}%, {hi:.4f}%]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    path = parser.parse_args().source
    with (nullcontext(path) if path.is_dir() else ZipFile(path)) as data:
        for seed, suite in enumerate(("libero_spatial", "libero_object", "libero_goal", "libero_10"), 42):
            print(suite, "seed", seed)
            analyze(read_suite(data, suite), seed)
