#!/usr/bin/env python3
"""
evalrun_plus.py — evalrun.py for LIBERO-plus. Same log format, same rollout.

    python evalrun_plus.py eval_configs/liberoplus_spatial.yaml
    python shard.py        eval_configs/liberoplus_spatial.yaml 4

WHAT IS DIFFERENT FROM LIBERO, AND WHY THIS IS A SEPARATE SCRIPT
LIBERO-plus replaces each suite's 10 tasks with ~2,400-2,600 perturbed variants
(10,030 across the four suites). Each variant is one task index in the suite,
and the official protocol runs it ONCE from shipped initial state 0. So the
design changes from   task x 50 states x repeats   to   variant x repeats,
with every variant carrying three labels read from the benchmark itself:

    base_task    which of the 10 original LIBERO tasks it perturbs (the same
                 index Study 1 logged as `task`, so the two can be paired)
    category     one of the 7 perturbation dimensions
    difficulty   1-5, as shipped in task_classification.json (null for a few)

Rollout, seeding discipline, determinism, header and resume behaviour all come
from evalrun.py unchanged — the episode code is literally the same function —
so a LIBERO-plus episode and a Study 1 episode differ only in the environment.

THE INSTRUCTION CAVEAT  (config field `instruction`, required)
LIBERO's task.language is built from the task FILENAME. LIBERO-plus encodes
each perturbation in the filename, so for every non-language variant (8,493 of
10,030) task.language carries the perturbation's metadata as extra words:

    "pick up the black bowl ... on the plate view 0 0 100 2 352 initstate 0"

lerobot-eval and the LIBERO-plus reference eval both send that string.
    benchmark  send task.language as-is — matches how published numbers were made
    clean      send the base task's training instruction; language variants
               still get their rewritten instruction, which is the perturbation
Both are deterministic, so the two can be compared episode-for-episode.

SEED = f("plus", suite, variant, repeat). Excludes the policy and the
instruction mode, so two configurations see the same flow noise per episode.

Log line (one per episode):
    {"suite":"libero_spatial","task":1234,"state":0,"repeat":0,"base_task":3,
     "category":"Camera Viewpoints","difficulty":2,"success":0,"steps":285,
     "sec":14.1,"ms_p95":24.3,"prompt":"...","state0":[...8 floats]}

state0 is the unnormalised observation.state at step 1 (eef pos, axis-angle,
gripper). analyze_plus.py uses it to check that robot-initial-state variants
actually start the arm somewhere different.

An exception inside one variant is logged as {"error": ...} and the run moves
on; errors are not counted as done, so rerunning retries them.
"""

import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from evalrun import (apply_determinism, build_header, load_policy, rollout,
                     scan_log, _same_run)

MAX_CONSECUTIVE_ERRORS = 10

# Perturbation suffixes on a variant name. Verified against all 10,030 names at
# LIBERO-plus 4976dc3: stripping them leaves exactly one of the 10 base tasks.
_SUFFIX = re.compile(
    r"(?:_(?:table|tb|light|add)_\d+|_language_\d+"
    r"|_view_[\d_]+initstate_\d+(?:_noise_\d+)?|(?:_moved)?_level\d+_sample\d+)+$"
)

# Task order of the ORIGINAL LIBERO suites — the `task` index in Study 1 logs.
# Vanilla LIBERO can't be imported alongside LIBERO-plus, hence the copy.
VANILLA_TASKS = {
    "libero_spatial": [
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
    ],
    "libero_object": [
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "pick_up_the_salad_dressing_and_place_it_in_the_basket",
        "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
        "pick_up_the_ketchup_and_place_it_in_the_basket",
        "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
        "pick_up_the_butter_and_place_it_in_the_basket",
        "pick_up_the_milk_and_place_it_in_the_basket",
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
        "pick_up_the_orange_juice_and_place_it_in_the_basket",
    ],
    "libero_goal": [
        "open_the_middle_drawer_of_the_cabinet",
        "put_the_bowl_on_the_stove",
        "put_the_wine_bottle_on_top_of_the_cabinet",
        "open_the_top_drawer_and_put_the_bowl_inside",
        "put_the_bowl_on_top_of_the_cabinet",
        "push_the_plate_to_the_front_of_the_stove",
        "put_the_cream_cheese_in_the_bowl",
        "turn_on_the_stove",
        "put_the_bowl_on_the_plate",
        "put_the_wine_bottle_on_the_rack",
    ],
    "libero_10": [
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    ],
}


# ── benchmark metadata ───────────────────────────────────────────────────────

def expand_tasks(tasks):
    """An explicit list, or {range: [lo, hi], stride: k}. Same as shard.py."""
    if isinstance(tasks, dict):
        lo, hi = tasks["range"]
        return list(range(lo, hi, int(tasks.get("stride", 1))))
    return list(tasks)


@contextlib.contextmanager
def quiet():
    """LIBERO-plus prints its full 2,400-entry task order on every suite load."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def load_variants(suite_name):
    """Per-variant metadata, cross-checked between the suite and the classification file."""
    import libero.libero as libero_pkg
    from libero.libero import benchmark
    from libero.libero.benchmark import grab_language_from_filename

    with quiet():
        suite = benchmark.get_benchmark_dict()[suite_name]()
    if len(suite.tasks) <= 90:
        sys.exit(f"{suite_name} has {len(suite.tasks)} tasks — this is vanilla LIBERO, "
                 "not LIBERO-plus. See docs/libero_plus in LeRobot for the install.")

    pkg = Path(libero_pkg.__file__).parent
    cls_path = pkg / "benchmark" / "task_classification.json"
    classification = json.loads(cls_path.read_text())[suite_name]
    by_id = {c["id"]: c for c in classification}

    base_index = {name: i for i, name in enumerate(VANILLA_TASKS[suite_name])}
    variants = []
    for i, task in enumerate(suite.tasks):
        c = by_id.get(i + 1)
        if c is None or c["name"] != task.name:
            raise RuntimeError(f"classification does not match suite order at index {i}")
        base = _SUFFIX.sub("", task.name)
        if base not in base_index:
            raise RuntimeError(f"cannot map variant {task.name} to a base task")
        clean = (task.language if "_language_" in task.name
                 else grab_language_from_filename(suite_name, base + ".bddl"))
        variants.append({
            "base_task": base_index[base],
            "category": c["category"],
            "difficulty": c["difficulty_level"],
            "prompt_benchmark": task.language,
            "prompt_clean": clean,
        })

    try:
        sha = subprocess.check_output(["git", "-C", str(pkg), "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        sha = None
    meta = {
        "libero_plus_sha": sha,
        "classification_sha": hashlib.sha256(cls_path.read_bytes()).hexdigest()[:16],
        "n_variants": len(variants),
    }
    return variants, meta


# ── environment ──────────────────────────────────────────────────────────────

def make_env(suite_name, variant, cfg, policy_cfg):
    """evalrun.make_env with the LIBERO-plus config class, and without the noise."""
    try:
        from lerobot.envs.configs import LiberoPlusEnv as EnvConfig
    except ImportError:
        sys.exit("this lerobot has no LiberoPlusEnv — upgrade lerobot (added Apr 2026)")
    from lerobot.envs.factory import make_env_pre_post_processors

    env_cfg = EnvConfig(
        task=suite_name,
        task_ids=[variant],
        observation_height=cfg["render"]["height"],
        observation_width=cfg["render"]["width"],
        init_states=True,
    )
    with quiet():
        envs = env_cfg.create_envs(n_envs=1, use_async_envs=False)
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


def episode_seed(suite, variant, repeat):
    key = f"plus|{suite}|{variant}|{repeat}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


# ── main ─────────────────────────────────────────────────────────────────────

def main(config_path):
    cfg = yaml.safe_load(Path(config_path).read_text())

    mode = cfg.get("instruction")
    if mode not in ("benchmark", "clean"):
        sys.exit("config must set `instruction: benchmark` or `instruction: clean` "
                 "— see the note at the top of evalrun_plus.py")
    if cfg.get("states", [0, 1]) != [0, 1]:
        sys.exit("LIBERO-plus variants are defined at initial state 0; remove `states`")
    cfg["states"] = [0, 1]                 # build_header and scan_log expect it

    out = (Path(cfg["output_file"]) if cfg.get("output_file")
           else Path(cfg["output"]) / cfg["run_set"] / f"{cfg['run_set']}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    resolved = apply_determinism(cfg)
    variants, bench_meta = load_variants(cfg["suite"])
    tasks = expand_tasks(cfg["tasks"])
    if max(tasks) >= len(variants):
        sys.exit(f"task {max(tasks)} out of range: {cfg['suite']} has {len(variants)} variants")

    done, last_header = scan_log(out, cfg["suite"])
    plan = [(t, 0, r) for t in tasks for r in range(cfg["repeats"])]
    todo = [k for k in plan if k not in done]
    print(f"{len(plan)} episodes planned, {len(done)} already logged, {len(todo)} to run")
    if not todo:
        return

    policy, pre, post = load_policy(cfg)
    debug_first = cfg.get("debug_first_batch", True)

    t_start = time.time()
    header_written = False
    envs = inner = env_pre = None
    current = None
    errors_in_a_row = 0

    with out.open("a", buffering=1) as fh:
        for i, (task, state, repeat) in enumerate(todo, 1):
            v = variants[task]
            prompt = v["prompt_clean"] if mode == "clean" else v["prompt_benchmark"]
            key = {"suite": cfg["suite"], "task": task, "state": state, "repeat": repeat}
            try:
                if task != current:
                    if envs is not None:
                        envs.close()
                    envs = None
                    envs, inner, env_pre = make_env(cfg["suite"], task, cfg, policy.config)
                    current = task

                cap = cfg.get("max_steps") or getattr(inner, "_max_episode_steps", 500) + 5

                if not header_written:
                    header = build_header(cfg, resolved, policy, cap)
                    header["benchmark"] = {"name": "libero_plus", "instruction": mode,
                                           **bench_meta, **_lerobot_version()}
                    if not _same_run(header, last_header):
                        fh.write(json.dumps(header) + "\n")
                    header_written = True

                probe = {}
                t0 = time.perf_counter()        # episode time only, as in evalrun.py
                success, steps, lat = rollout(
                    envs, inner, env_pre, policy, pre, post, state,
                    episode_seed(cfg["suite"], task, repeat), cap,
                    debug=(debug_first and i == 1), prompt=prompt, probe=probe,
                )
            except Exception as exc:
                errors_in_a_row += 1
                fh.write(json.dumps({**key, "error": f"{type(exc).__name__}: {exc}"[:500]}) + "\n")
                print(f"  {i}/{len(todo)}  variant {task} rep {repeat}  ERROR {exc}", flush=True)
                if envs is not None:
                    try:
                        envs.close()
                    except Exception:
                        pass
                envs, current = None, None
                if errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                    sys.exit(f"{errors_in_a_row} consecutive errors — stopping")
                continue
            errors_in_a_row = 0

            fh.write(json.dumps({
                **key,
                "base_task": v["base_task"],
                "category": v["category"],
                "difficulty": v["difficulty"],
                "success": int(success),
                "steps": steps,
                "sec": round(time.perf_counter() - t0, 2),
                "ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "prompt": prompt,
                "state0": probe.get("state0"),
            }) + "\n")

            print(f"  {i}/{len(todo)}  variant {task} [{v['category']} d{v['difficulty']}] "
                  f"base {v['base_task']} rep {repeat}  success={int(success)}  "
                  f"steps={steps}  {time.perf_counter() - t0:.1f}s", flush=True)

        if envs is not None:
            envs.close()

    elapsed = time.time() - t_start
    print(f"done — {len(todo)} episodes in {elapsed / 60:.1f} min "
          f"({elapsed / len(todo):.1f} s/episode)")


def _lerobot_version():
    try:
        from importlib.metadata import version
        return {"lerobot": version("lerobot")}
    except Exception:
        return {"lerobot": None}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python evalrun_plus.py <config.yaml>")
    main(sys.argv[1])
