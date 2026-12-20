#!/usr/bin/env python3
"""
evalrun.py — run the episodes described by a config file, append one JSON line each.

    python evalrun.py eval_config.yaml

`output` in the config is a directory; the log lands at
<output>/<run_set>/<run_set>.jsonl.

Log format: the FIRST line of a run is a header holding everything constant for
that run (host, gpu, versions, the fully resolved policy config, determinism
settings). Every line after it is one episode, and carries only what varies:

    {"task":0,"state":0,"repeat":0,"success":1,"steps":68,"sec":3.78,"ms_p95":24.1}

An identical header is not rewritten on resume, so reruns do not pile up noise.

  * append-only          — a crash at episode 4000 does not cost you the first 3999
  * resumable            — rerun the same command, it skips what is already logged
  * pinned init states   — inner.init_state_id is set per episode, so the same
                           state is reused instead of auto-advancing
  * per-episode seeding  — seed = f(suite, task, state, repeat): repeats differ
                           from each other, but the whole run reproduces exactly

The seed excludes the policy and run_set on purpose. Two configurations evaluated
at the same (state, repeat) see the same initial state AND the same flow noise —
common random numbers on both, so the comparison is paired on both.
"""

import dataclasses
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from lerobot.envs.utils import preprocess_observation


# ── policy ───────────────────────────────────────────────────────────────────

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


def apply_determinism(cfg):
    """Pin the precision paths that otherwise vary by GPU architecture."""
    d = cfg.get("determinism", {})
    resolved = {}

    tf32 = bool(d.get("tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    resolved["tf32"] = tf32

    bench = bool(d.get("cudnn_benchmark", False))
    torch.backends.cudnn.benchmark = bench
    resolved["cudnn_benchmark"] = bench

    backend = d.get("sdpa_backend", "default")
    if backend != "default":
        try:  # torch >= 2.3
            from torch.nn.attention import SDPBackend, sdpa_kernel
            ctx = sdpa_kernel({
                "math": SDPBackend.MATH,
                "flash": SDPBackend.FLASH_ATTENTION,
                "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
            }[backend])
            ctx.__enter__()  # held for process lifetime
        except Exception as exc:
            print(f"[warn] could not pin sdpa backend: {exc}", file=sys.stderr)
            backend = "default (pin failed)"
    resolved["sdpa_backend"] = backend
    return resolved


def _flatten_config(obj):
    """Scalar fields of a policy config, JSON-safe. The evidentiary record."""
    try:
        src = dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else vars(obj)
    except Exception:
        src = vars(obj)
    out = {}
    for k, v in sorted(src.items()):
        if k.startswith("_"):
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(
            isinstance(x, (int, float, str, bool)) for x in v
        ):
            out[k] = list(v)
    return out


def build_header(cfg, resolved, policy, horizon):
    """Everything constant for this run. One line, written once."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        sha = None

    lock = Path(cfg.get("env_lock", "ENV.lock"))
    lock_sha = (
        hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else None
    )

    return {
        "record": "header",
        "run_set": cfg["run_set"],
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": {
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
        },
        "policy": {
            "path": cfg["policy"]["path"],
            "device": cfg["policy"]["device"],
            "overrides": cfg["policy"].get("overrides") or {},
            "resolved": _flatten_config(policy.config),
        },
        "env": {
            "suite": cfg["suite"],
            "tasks": cfg["tasks"],
            "states": cfg["states"],
            "repeats": cfg["repeats"],
            "horizon": horizon,
            "render": [cfg["render"]["height"], cfg["render"]["width"]],
        },
        "determinism": resolved,
        "code_sha": sha,
        "env_lock_sha": lock_sha,
    }


def scan_log(path, suite):
    """Returns (done_keys, last_header) for this suite's episodes.

    The suite filter matters if a log ever ends up holding more than one:
    (task, state, repeat) is not unique across suites, so without it a rerun
    would skip episodes it never ran. Episodes written before the per-episode
    suite field existed are treated as belonging to this suite.
    """
    done, last_header = set(), None
    if not path.exists():
        return done, last_header
    with path.open() as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated final line from a hard kill
            if rec.get("record") == "header":
                last_header = rec
            elif "success" in rec and rec.get("suite", suite) == suite:
                done.add((rec["task"], rec["state"], rec["repeat"]))
    return done, last_header


def _same_run(a, b):
    """Two headers describe the same run if everything but the timestamp matches."""
    if a is None or b is None:
        return False
    strip = lambda h: {k: v for k, v in h.items() if k != "started"}
    return strip(a) == strip(b)


# ── rollout ──────────────────────────────────────────────────────────────────

def _is_success(info):
    v = info.get("is_success")
    if v is None:
        fi = info.get("final_info")
        if fi is not None and len(fi) and fi[0]:
            v = fi[0].get("is_success")
    return bool(np.asarray(v).reshape(-1)[0]) if v is not None else False


def rollout(envs, inner, env_pre, policy, pre, post, state_id, seed, cap, debug=False,
            prompt=None, probe=None):
    """One episode from a pinned initial state.

    prompt: instruction to send instead of inner.task_description (evalrun_plus.py
            uses it; None reproduces the original behaviour exactly).
    probe:  optional dict; receives the unnormalised first observation.state.
    """
    torch.manual_seed(seed)          # drives the flow-matching noise draw
    np.random.seed(seed % (2**31))

    policy.reset()
    inner.init_state_id = state_id   # pin it; reset() would otherwise auto-advance
    obs, _ = envs.reset(seed=seed)

    latencies, success, steps = [], False, 0

    for steps in range(1, cap + 1):
        obs_t = preprocess_observation(obs)          # pixels/agent_pos -> observation.*
        obs_t["task"] = [prompt if prompt is not None else inner.task_description]
        obs_e = env_pre(obs_t)
        if probe is not None and steps == 1:
            probe["state0"] = [round(float(x), 5) for x in
                               obs_e["observation.state"].flatten()[:8].tolist()]
        obs_p = pre(obs_e)

        if debug and steps == 1:
            print("  keys :", sorted(obs_p.keys()))
            print("  state:", obs_p["observation.state"].flatten()[:7].tolist())
            print("  task :", obs_t["task"][0])
            print("  pinned init_state_id:", inner.init_state_id)

        t0 = time.perf_counter()
        with torch.inference_mode():
            action = policy.select_action(obs_p)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        action = post(action)

        act = (action.detach().cpu().numpy() if torch.is_tensor(action)
               else np.asarray(action))
        obs, _, terminated, truncated, info = envs.step(act.reshape(1, -1))
        if terminated[0] or truncated[0]:
            success = _is_success(info)
            break

    return success, steps, latencies


# ── main ─────────────────────────────────────────────────────────────────────

def main(config_path):
    cfg = yaml.safe_load(Path(config_path).read_text())

    # `output` names a DIRECTORY. Each run gets a folder under it named for
    # run_set, holding that run's episode log — and, once analyze.py runs, its
    # tables and figures too. One folder per run, everything in it.
    #
    # `output_file`, if present, overrides that with an exact path. shard.py
    # uses it to keep per-shard logs flat in the cache instead of nesting a
    # folder per shard; nothing else should set it.
    out = (Path(cfg["output_file"]) if cfg.get("output_file")
           else Path(cfg["output"]) / cfg["run_set"] / f"{cfg['run_set']}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    resolved = apply_determinism(cfg)
    done, last_header = scan_log(out, cfg["suite"])

    state_lo, state_hi = cfg["states"]
    plan = [
        (t, s, r)
        for t in cfg["tasks"]
        for s in range(state_lo, state_hi)
        for r in range(cfg["repeats"])
    ]
    todo = [k for k in plan if k not in done]
    print(f"{len(plan)} episodes planned, {len(done)} already logged, {len(todo)} to run")
    if not todo:
        return

    policy, pre, post = load_policy(cfg)
    debug_first = cfg.get("debug_first_batch", True)

    t_start = time.time()
    header_written = False
    envs = inner = env_pre = None
    current_task = None

    with out.open("a", buffering=1) as fh:
        for i, (task, state, repeat) in enumerate(todo, 1):
            if task != current_task:
                if envs is not None:
                    envs.close()
                envs, inner, env_pre = make_env(cfg["suite"], task, cfg, policy.config)
                current_task = task

            cap = cfg.get("max_steps") or getattr(inner, "_max_episode_steps", 500) + 5

            if not header_written:
                header = build_header(cfg, resolved, policy, cap)
                if not _same_run(header, last_header):
                    fh.write(json.dumps(header) + "\n")
                header_written = True

            seed = episode_seed(cfg["suite"], task, state, repeat)
            t0 = time.perf_counter()
            success, steps, lat = rollout(
                envs, inner, env_pre, policy, pre, post, state, seed, cap,
                debug=(debug_first and i == 1),
            )

            fh.write(json.dumps({
                "suite": cfg["suite"],
                "task": task,
                "state": state,
                "repeat": repeat,
                "success": int(success),
                "steps": steps,
                "sec": round(time.perf_counter() - t0, 2),
                "ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
            }) + "\n")

            print(f"  {i}/{len(todo)}  task {task} state {state} rep {repeat}  "
                  f"success={int(success)}  steps={steps}  "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)

        if envs is not None:
            envs.close()

    elapsed = time.time() - t_start
    print(f"done — {len(todo)} episodes in {elapsed / 60:.1f} min "
          f"({elapsed / len(todo):.1f} s/episode)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python evalrun.py <config.yaml>")
    main(sys.argv[1])