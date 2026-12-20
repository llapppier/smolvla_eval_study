#!/usr/bin/env python3
"""Single-GPU SmolVLA profile. Run in the study's LIBERO environment.

python profile_smolvla_libero.py
python profile_smolvla_libero.py --nas 1 5 10 25 50

One reset, no env.step. Each measured cycle times the actual select_action
refill (including first action), then drains m-1 cached actions as one group.
Timing is synchronized host latency, excluding observation preparation,
action postprocessing, rendering, simulator steps and file I/O. Cycle latency
per action includes the synchronization boundary after the refill. Peaks are
absolute PyTorch allocator peaks during measurement, including model and
input, excluding non-PyTorch allocations. This does not estimate success.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("MUJOCO_GL", "egl")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path, nargs="?",
                   default=Path(__file__).with_suffix(".yaml"))
    p.add_argument("--nas", nargs="+", type=int, help="Override n_action_steps")
    p.add_argument("--check", action="store_true", help="Validate YAML only")
    a = p.parse_args()
    c = yaml.safe_load(a.config.read_text())
    if a.nas:
        c["n_action_steps"] = a.nas
    values = c["n_action_steps"]
    if (not isinstance(values, list) or not values or
            any(type(x) is not int or not 1 <= x <= c["expected_chunk_size"] for x in values)
            or len(set(values)) != len(values)):
        p.error("Use distinct positive NAS values up to expected_chunk_size.")
    for key in ("warmup_chunks", "measured_chunks", "expected_chunk_size"):
        if type(c[key]) is not int or c[key] < 1:
            p.error(f"Invalid {key}")
    if c["policy"]["device"] != "cuda" or c["policy"]["overrides"] != {"num_steps": 10}:
        p.error("This profile requires cuda and num_steps 10.")
    if a.check:
        print(json.dumps(c, indent=2))
        raise SystemExit(0)
    return c


# Policy, environment and seed helpers adapted from Kod/evalrun.py.
def load_policy(cfg):
    """Policy plus the pre/post processor pipelines that wrap it."""

    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAPolicy

    path = cfg["policy"]["path"]
    policy = SmolVLAPolicy.from_pretrained(path)
    policy.to(cfg["policy"]["device"])
    policy.eval()

    # Pin any config field explicitly rather than inheriting checkpoint defaults.
    # Whatever you set here shows up in the header, so the log proves what ran.
    for key, value in (cfg["policy"].get("overrides") or {}).items():
        if not hasattr(policy.config, key):
            raise KeyError(f"policy.config has no field '{key}'")
        setattr(policy.config, key, value)

    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=path,
        preprocessor_overrides={
            "device_processor": {"device": cfg["policy"]["device"]},
            "rename_observations_processor": {
                "rename_map": cfg["policy"].get("rename_map", {})
            },
        },
    )
    return policy, pre, post


# ── environment ──────────────────────────────────────────────────────────────

def make_env(suite_name, task_id, cfg, policy_cfg):
    """One task, one sub-env. Returns (vec_env, inner_env, env_preprocessor)."""
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors

    env_cfg = LiberoEnvConfig(
        task=suite_name,
        task_ids=[task_id],
        observation_height=cfg["render"]["height"],
        observation_width=cfg["render"]["width"],
        init_states=True,
    )
    envs = env_cfg.create_envs(n_envs=1, use_async_envs=False)  # sync: inner reachable

    # create_envs nests by suite and/or task id — unwrap until it isn't a mapping.
    while isinstance(envs, dict):
        if len(envs) != 1:
            raise RuntimeError(f"expected one env, got keys {list(envs)}")
        envs = next(iter(envs.values()))

    inner = envs.envs[0] if hasattr(envs, "envs") else envs
    inner = getattr(inner, "unwrapped", inner)
    if not hasattr(inner, "init_state_id"):
        raise RuntimeError(f"no init_state_id on {type(inner).__name__}")

    env_pre, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    return envs, inner, env_pre


# ── bookkeeping ──────────────────────────────────────────────────────────────

def episode_seed(suite, task, state, repeat):
    """Stable across processes and machines. Python's hash() is salted; this isn't."""
    key = f"{suite}|{task}|{state}|{repeat}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def observation(c, policy, pre, seed):
    from lerobot.envs.utils import preprocess_observation
    env, inner, env_pre = make_env(c["suite"], c["task"], c, policy.config)
    try:
        torch.manual_seed(seed)
        np.random.seed(seed % (2**31))
        inner.init_state_id = c["state"]
        raw, _ = env.reset(seed=seed)
        batch = preprocess_observation(raw)
        prompt = inner.task_description
        batch["task"] = [prompt]
        prepared = pre(env_pre(batch))
        # Keep an independent input after closing the environment.
        fixed = {k: v.clone() if torch.is_tensor(v) else v for k, v in prepared.items()}
        return fixed, prompt
    finally:
        env.close()


def verify_refills(policy, obs, m):
    """SmolVLA draws noise on generation. Check cadence outside timed calls."""
    def rng():
        return torch.get_rng_state(), torch.cuda.get_rng_state()
    before = rng()
    draws = []
    for i in range(m + 1):
        policy.select_action(dict(obs))
        after = rng()
        if any(not torch.equal(a, b) for a, b in zip(before, after)):
            draws.append(i)
        before = after
    if draws != [0, m]:
        raise RuntimeError(f"Expected noise draws at [0, {m}], observed {draws}. "
                           "Check SmolVLA queue behavior before reporting timings.")


def cycle(policy, obs, m):
    batch = dict(obs)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    policy.select_action(batch)
    torch.cuda.synchronize()
    refill = time.perf_counter_ns()
    end = refill
    if m > 1:
        for _ in range(m - 1):
            policy.select_action(dict(obs))
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
    return (refill - start) / 1e6, (end - start) / 1e6


def profile(policy, obs, c, m, seed):
    policy.config.n_action_steps = m
    policy.reset()
    torch.manual_seed(seed)
    verify_refills(policy, obs, m)
    policy.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    for _ in range(c["warmup_chunks"]):
        cycle(policy, obs, m)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    samples = [cycle(policy, obs, m) for _ in range(c["measured_chunks"])]
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    chunks, cycles = np.asarray(samples).T
    summary = dict(n_action_steps=m, chunks=len(samples),
                   mean_chunk_ms=float(chunks.mean()),
                   median_chunk_ms=float(np.median(chunks)),
                   p95_chunk_ms=float(np.percentile(chunks, 95)),
                   mean_cycle_ms=float(cycles.mean()),
                   mean_ms_per_action=float(cycles.mean()/m),
                   baseline_allocated_MiB=base/2**20,
                   peak_allocated_MiB=allocated/2**20,
                   peak_reserved_MiB=reserved/2**20)
    return summary, samples


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run(c):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Run in the original LIBERO environment.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    seed = episode_seed(c["suite"], c["task"], c["state"], 0)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path(c["output"]) / stamp
    out.mkdir(parents=True, exist_ok=False)
    print("Profile directory:", out.resolve(), flush=True)
    with sdpa_kernel(SDPBackend.MATH):
        policy, pre, _ = load_policy(c)
        pc = policy.config
        if pc.chunk_size != c["expected_chunk_size"] or pc.num_steps != 10:
            raise ValueError("Checkpoint chunk size or integration steps mismatch")
        obs, prompt = observation(c, policy, pre, seed)
        meta = dict(config=c, seed=seed, prompt=prompt, gpu=torch.cuda.get_device_name(),
                    python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, lerobot=version("lerobot"),
                    hf_libero=version("hf_libero"), dtype=str(next(policy.parameters()).dtype),
                    H=pc.chunk_size, K=pc.num_steps, loaded_m=pc.n_action_steps,
                    input_shapes={k: list(v.shape) for k,v in obs.items() if torch.is_tensor(v)},
                    tf32=False, cudnn_benchmark=False, sdpa="math", batch_size=1,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    protocol="Fixed LIBERO reset observation, synchronized select_action, "
                             "PyTorch allocator peaks, no environment steps")
        (out/"metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (out/"summary.csv").open("x", newline="") as sf, \
                (out/"chunks.csv").open("x", newline="") as rf, torch.inference_mode():
            raw = csv.writer(rf)
            raw.writerow(["n_action_steps", "chunk_index", "chunk_ms", "cycle_ms"])
            writer = None
            for m in c["n_action_steps"]:
                print(f"Profiling m={m} ...", flush=True)
                row, samples = profile(policy, obs, c, m, seed)
                if writer is None:
                    writer = csv.DictWriter(sf, fieldnames=list(row))
                    writer.writeheader()
                raw.writerows((m, i, *s) for i, s in enumerate(samples))
                writer.writerow(row)
                rf.flush()
                sf.flush()
                print(json.dumps(row, indent=2), flush=True)
    print("Complete:", out.resolve())


if __name__ == "__main__":
    config = options()
    import torch
    run(config)
