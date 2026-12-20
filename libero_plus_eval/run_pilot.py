"""Run the Spatial benchmark-text repeatability check and compare binary outcomes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "eval_configs/pilot_spatial_benchmark.yaml"
REFERENCE = HERE / "results/liberoplus_spatial/liberoplus_spatial.jsonl"
DIGEST = "05e551518f871a7c08921e88d6bf6a99d554714f3da271bcb043a41efc154401"
TASKS = list(range(0, 2402, 25))
PLAN = {("libero_spatial", t, 0, r) for t in TASKS for r in range(2)}


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    headers, rows, errors = [], {}, 0
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            x = json.loads(line)
            if x.get("record") == "header":
                headers.append(x)
            elif "error" in x:
                errors += 1
            else:
                key = tuple(x[k] for k in ("suite", "task", "state", "repeat"))
                require(key not in rows, f"Duplicate outcome {key}")
                require(x["success"] in (0, 1) and 1 <= x["steps"] <= 285, f"Invalid outcome {key}")
                rows[key] = x
    require(len(headers) == 1, f"Expected one merged header in {path}")
    return headers[0], rows, errors


def reference():
    require(hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == DIGEST, "Archived reference changed")
    header, rows, _ = load(REFERENCE)
    require(PLAN <= rows.keys(), "Reference missing planned keys")
    return header, rows


def compare(path):
    ref, orig = reference()
    h, new, errors = load(path)
    require(h["env"]["tasks"] == {"range":[0, 2402], "stride":25} and
            h["env"]["repeats"] == 2 and h["shards"] == 4, "Unexpected sampling plan")
    for section, fields in (("env", ["suite","states","horizon","render"]),
                            ("benchmark", ["name","instruction","classification_sha","n_variants"]),
                            ("policy", ["path","device","overrides"])):
        for k in fields:
            require(h[section][k] == ref[section][k], f"Mismatch in {section}.{k}")
    for k in ("chunk_size","num_steps","n_action_steps"):
        require(h["policy"]["resolved"][k] == ref["policy"]["resolved"][k], f"Mismatch in {k}")
    require(h["determinism"] == ref["determinism"], "Precision settings differ")
    require(new.keys() <= PLAN, "Unexpected episode outside the planned sample")
    changes = []
    for section, fields in (("machine", ["gpu","torch","cuda","python","mujoco_gl"]),
                            ("benchmark", ["libero_plus_sha","lerobot"]), ("policy", ["resolved"])):
        changes.extend(f"{section}.{k}" for k in fields if h[section].get(k)!=ref[section].get(k))
    if h.get("env_lock_sha") != ref.get("env_lock_sha"):
        changes.append("env_lock_sha")
    counts = dict(both_success=0, both_failure=0, archived_only_success=0, rerun_only_success=0)
    records = []
    for key in sorted(PLAN):
        a, b = orig[key], new.get(key)
        status = "missing"
        if b is not None:
            for k in ("prompt","base_task","category","difficulty"):
                require(a[k] == b[k], f"Mismatch in {k} at {key}")
            status = (("both_failure","rerun_only_success"),("archived_only_success","both_success"))[int(a["success"])][int(b["success"])]
            counts[status] += 1
        suite, task, state, repeat = key
        seed = int.from_bytes(hashlib.sha256(f"plus|{suite}|{task}|{repeat}".encode()).digest()[:4],"big")
        records.append([*key,seed,a["category"],a["success"],a["steps"],
                        b["success"] if b else "",b["steps"] if b else "",status])
    matches = counts["both_success"] + counts["both_failure"]
    report = dict(planned=len(PLAN), paired=len(new), missing=len(PLAN)-len(new),
                  failed_attempts=errors, agreement_count=matches,
                  agreement_pct=100*matches/len(new) if new else None, **counts,
                  header_differences=changes, reference_sha256=DIGEST,
                  rerun_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with (path.parent/"pairs.csv").open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow("suite task state repeat derived_seed category archived_success archived_steps rerun_success rerun_steps comparison".split())
        writer.writerows(records)
    result = path.parent/"agreement.json"
    result.write_text(json.dumps(report,indent=2)+"\n")
    print(result, json.dumps(report,indent=2), sep="\n")
    if changes:
        print("Review header differences before interpreting agreement.")
    if len(new) != len(PLAN):
        raise SystemExit("Incomplete run. Check missing rows in pairs.csv and shard logs.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", type=Path, help="Only compare an existing merged rerun JSONL")
    p.add_argument("--check", action="store_true", help="Check config and reference offline")
    args = p.parse_args()
    if args.compare:
        compare(args.compare.resolve())
        return
    import yaml
    import shard
    cfg = yaml.safe_load(CONFIG.read_text())
    h, _ = reference()
    require(shard.expand_tasks(cfg["tasks"]) == TASKS and cfg["repeats"] == 2, "Unexpected pilot schedule")
    require(cfg["instruction"] == "benchmark" and cfg["suite"] == "libero_spatial"
            and cfg["max_steps"] == h["env"]["horizon"] and cfg["determinism"] == h["determinism"]
            and cfg["policy"]["path"] == h["policy"]["path"]
            and cfg["policy"]["overrides"] == h["policy"]["overrides"], "Unexpected pilot settings")
    print(f"Reference verified. {len(TASKS)} variants x 2 repeats = {len(PLAN)} episodes.",flush=True)
    if args.check:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    name = cfg["run_set"] + "_" + stamp
    cfg["run_set"] = name
    folder = HERE / cfg["output"] / name
    folder.mkdir(parents=True,exist_ok=False)
    cache = HERE/".evalcache"/name
    cache.mkdir(parents=True,exist_ok=False)
    used = folder/"config.yaml"
    used.write_text(yaml.safe_dump(cfg,sort_keys=False))
    print(f"Results: {folder}\nWorker logs: {cache}",flush=True)
    env = dict(os.environ, MUJOCO_GL="egl")
    cmd = [sys.executable,"-u","shard.py",str(used),"4","8"]
    with (folder/"run.log").open("w") as log:
        with subprocess.Popen(cmd,cwd=HERE,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True) as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise SystemExit("Sharding failed. See worker logs.")
    output = folder/(name+".jsonl")
    require(output.exists(),f"No merged file. Check {cache}")
    compare(output)
    log_text = (folder/"run.log").read_text()
    if "[warn]" in log_text:
        raise SystemExit("Shard warnings detected. Review run.log before using the result.")


if __name__ == "__main__":
    main()
