#!/usr/bin/env python3
"""
shard.py — run one eval config across N parallel processes, then merge.

    python shard.py eval_config.yaml 4              # cores/N threads each
    python shard.py eval_config.yaml 8 4            # or set threads explicitly

Splits the config's tasks across N shards, launches one evalrun.py process per
shard, reports aggregate progress, and concatenates the results into the
config's `output` path. results/ ends up holding exactly one file per run —
the merged log — and every regenerable intermediate lives under .evalcache/.

WHY SHARD RATHER THAN BATCH ENVS
Most of the wall clock is MuJoCo stepping and camera rendering — CPU work that
parallelises across cores. Each shard still runs episodes one at a time with a
batch size of 1, and the seed is a pure function of
(suite, task, state, repeat), so an episode is computed identically whether its
process handles ten tasks or three. Results are bit-identical to a single
sequential run. Batched envs would change the forward pass's batch dimension,
shifting floating-point reduction order, which can flip marginal episodes and
would force a rerun of everything already collected.

THREAD CAPPING
Each shard's CPU thread pool is capped at cores/N (override with a third
argument). Without this, N shards each size their pool to the full core count
and burn the parallelism on context switching — measured on a 32-core machine,
4 uncapped shards demanded ~2500% CPU and delivered 0.99x the throughput of a
single sequential process. Capped to 8 threads, one shard uses ~300% CPU, so
the real per-shard demand is about 3 cores.

WHY SEPARATE PROCESSES RATHER THAN THREADS OR multiprocessing
Each shard needs its own CUDA and EGL context. Separate processes give that for
free, and a shard that dies cannot take the others with it. CUDA does not
survive fork(), so multiprocessing would need spawn — all the cost of
subprocesses with more ways to go wrong.

LAYOUT
`output` in the config names a directory; each run gets a folder under it
named for run_set:

    results/study_01/study_01.jsonl                the merged log
    results/study_01/summary.txt, fig*.png         analyze.py writes here too
    .evalcache/study_01/shard0.jsonl              per-shard episodes (resume)
    .evalcache/study_01/shard0.log                per-shard stdout

Temp configs go to the system temp directory and are deleted on exit. The
cache is kept, because it is what makes resume work: rerunning the same
command skips episodes already recorded and fills only the gaps. Delete
.evalcache/<stem>/ to start that run clean; delete .evalcache/ to reclaim
everything. Worth adding to .gitignore.
"""

""" Command for running four suites back to back
nohup bash -c 'python shard.py eval_configs/libero_spatial.yaml 4 && \
               python shard.py eval_configs/libero_object.yaml 4 && \
               python shard.py eval_configs/libero_goal.yaml 4 && \
               python shard.py eval_configs/libero_10.yaml 4' > four_suites.log 2>&1 &
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

POLL_SECONDS = 30
EVALRUN = "evalrun.py"
CACHE = Path(".evalcache")   # shard logs and per-shard episode files


def build_shards(cfg, n_shards, shard_dir, tmpdir):
    """Round-robin the tasks and write one temp config per shard."""
    tasks = expand_tasks(cfg["tasks"])
    if n_shards > len(tasks):
        sys.exit(f"{n_shards} shards but only {len(tasks)} tasks")

    # Round-robin, not contiguous blocks: task difficulty varies a lot, and
    # interleaving keeps the shards finishing at roughly the same time.
    shards = []
    lo, hi = cfg.get("states", [0, 1])      # LIBERO-plus configs have no states
    n_states = hi - lo
    for i in range(n_shards):
        group = tasks[i::n_shards]
        # output_file bypasses evalrun's <output>/<run_set>/<run_set>.jsonl
        # convention, so shard logs stay flat in the cache.
        out = shard_dir / f"shard{i}.jsonl"

        c = dict(cfg)
        c["tasks"] = group
        c["run_set"] = f"shard{i}"
        c["output_file"] = str(out)
        c["debug_first_batch"] = (i == 0)   # one debug block, not N

        path = tmpdir / f"shard{i}.yaml"
        path.write_text(yaml.safe_dump(c, sort_keys=False))
        shards.append({
            "i": i, "cfg": path, "out": out, "tasks": group,
            "expected": len(group) * n_states * cfg["repeats"],
            "log": shard_dir / f"shard{i}.log",
            "runner": cfg.get("runner", EVALRUN),
        })
    return shards


def expand_tasks(tasks):
    """An explicit list, or {range: [lo, hi], stride: k} for 2,400-variant suites."""
    if isinstance(tasks, dict):
        lo, hi = tasks["range"]
        return list(range(lo, hi, int(tasks.get("stride", 1))))
    return list(tasks)


def count_done(path):
    """Episodes recorded so far. Cheap enough to poll."""
    if not path.exists():
        return 0
    try:
        with path.open() as fh:
            return sum(1 for line in fh if '"success"' in line)
    except OSError:
        return 0


def launch(shards, threads):
    """One process per shard, with the CPU thread pool capped.

    PyTorch and the BLAS libraries size their thread pools to the full core
    count by default, so N shards would each try to use every core and spend
    the difference on context switching rather than work. OpenMP reads these
    once at library load, which is why they go in the child's environment
    rather than through torch.set_num_threads() inside evalrun.py — by the
    time Python code runs there, `import torch` has already happened.
    """
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = str(threads)

    procs = []
    for s in shards:
        fh = open(s["log"], "a")
        p = subprocess.Popen([sys.executable, s["runner"], str(s["cfg"])],
                             stdout=fh, stderr=subprocess.STDOUT, env=env)
        procs.append((s, p, fh))
        t = s["tasks"]
        shown = t if len(t) <= 20 else f"{len(t)} ({t[0]}, {t[1]}, ... {t[-1]})"
        print(f"  shard {s['i']}  tasks {shown}  pid {p.pid}")
    return procs


def watch(procs, total_expected, already=0):
    """Report aggregate progress until every shard exits.

    The rate counts only episodes run in THIS session — episodes resumed from
    the cache are excluded, or a resumed run would report absurd throughput.
    """
    start = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(POLL_SECONDS)
        counts = [count_done(s["out"]) for s, _, _ in procs]
        done = sum(counts)
        elapsed = time.time() - start
        rate = (done - already) / elapsed if done > already else 0
        eta = (total_expected - done) / rate / 3600 if rate > 0 else float("nan")
        per_shard = "  ".join(
            f"{s['i']}:{c}/{s['expected']}"
            + ("" if p.poll() is None else "*")
            for (s, p, _), c in zip(procs, counts)
        )
        print(f"  [{elapsed/60:6.1f} min] {done}/{total_expected}  "
              f"{rate*3600:.0f} ep/h  eta {eta:.1f} h   {per_shard}", flush=True)
    return [p.returncode for _, p, _ in procs]


def _invariant(h):
    """The parts of a header that must agree across shards.

    Everything except run_set, the start time, and the task subset — those
    three differ by construction. If anything else differs, the shards were
    not running the same experiment.
    """
    # repeats may grow on resume (2 -> 3): same experiment, more episodes
    env = {k: v for k, v in h.get("env", {}).items() if k not in ("tasks", "repeats")}
    rest = {k: v for k, v in h.items() if k not in ("run_set", "started", "env")}
    rest["env"] = env
    return json.dumps(rest, sort_keys=True)


def merge(shards, cfg, out_path):
    """Concatenate shard logs under ONE reconstructed header.

    Each shard writes a header describing its own task subset. Keeping all of
    them would leave the merged file claiming, via whichever came last, that
    the run covered only that shard's tasks — analyze.py reads the last header
    it sees. So the invariant parts are checked for agreement across shards and
    a single header is emitted carrying the original run_set and full task list.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    headers = []
    for s in shards:
        if not s["out"].exists():
            print(f"  [warn] shard {s['i']} produced no output")
            continue
        with s["out"].open() as r:
            for line in r:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("record") == "header":
                    headers.append(rec)

    if not headers:
        print("  [warn] no headers found in any shard")
        return 0

    odd = [i for i, h in enumerate(headers) if _invariant(h) != _invariant(headers[0])]
    if odd:
        print("  [warn] shard headers disagree on machine, policy or determinism "
              "— the shards were not running the same experiment")

    merged = dict(headers[0])
    merged["run_set"] = cfg["run_set"]
    merged["started"] = min(h.get("started", "") for h in headers)
    merged["env"] = dict(headers[0].get("env", {}))
    merged["env"]["tasks"] = cfg["tasks"]
    merged["env"]["repeats"] = cfg["repeats"]
    merged["shards"] = len(shards)

    episodes, keys = 0, set()
    with out_path.open("w") as w:          # write, never append: reruns replace
        w.write(json.dumps(merged) + "\n")
        for s in shards:
            if not s["out"].exists():
                continue
            with s["out"].open() as r:
                for line in r:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("record") == "header":
                        continue
                    w.write(line)
                    if "success" in rec:
                        episodes += 1
                        keys.add((rec["task"], rec["state"], rec["repeat"]))

    if len(keys) != episodes:
        print(f"  [warn] {episodes - len(keys)} duplicate episodes across shards")
    return episodes


def main(config_path, n_shards):
    n_shards = int(n_shards)
    cfg = yaml.safe_load(Path(config_path).read_text())

    if cfg.get("determinism", {}).get("cudnn_benchmark"):
        sys.exit("determinism.cudnn_benchmark must be false for sharding: cuDNN "
                 "picks algorithms by timing them, and timings differ between "
                 "shards under contention")
    runner = cfg.get("runner", EVALRUN)
    if not Path(runner).exists():
        sys.exit(f"{runner} not found in the current directory")

    out_path = Path(cfg["output"]) / cfg["run_set"] / f"{cfg['run_set']}.jsonl"
    shard_dir = CACHE / cfg["run_set"]
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="evalshard-"))

    procs = []
    try:
        shards = build_shards(cfg, n_shards, shard_dir, tmpdir)
        total = sum(s["expected"] for s in shards)
        already = sum(count_done(s["out"]) for s in shards)

        print(f"{cfg['suite']}: {total} episodes across {n_shards} shards"
              + (f", {already} already recorded" if already else ""))
        cores = os.cpu_count() or 4
        threads = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, cores // n_shards)
        print(f"  {threads} threads per shard ({cores} cores / {n_shards} shards)")
        procs = launch(shards, threads)
        print(f"  cache: {shard_dir}/   (per-shard episodes and logs)\n")

        codes = watch(procs, total, already)

        print()
        episodes = merge(shards, cfg, out_path)
        bad = [s["i"] for s, c in zip(shards, codes) if c != 0]
        if bad:
            print(f"  [warn] shards {bad} exited non-zero — see "
                  f"{shard_dir}/shard*.log")
            print("  rerun the same command to resume the missing episodes")
        print(f"merged {episodes} episodes -> {out_path}")
        print(f"next:  python analyze.py {out_path}")

    except KeyboardInterrupt:
        print("\ninterrupted — stopping shards")
        for _, p, _ in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for _, p, _ in procs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        print("rerun the same command to resume from where each shard stopped")
        # Exit non-zero so a chained command (shard.py a && shard.py b) stops
        # here rather than starting the next run. 130 is the shell convention
        # for SIGINT. The finally block below still runs.
        sys.exit(130)
    finally:
        for _, _, fh in procs:
            fh.close()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: python shard.py <config.yaml> <n_shards> [threads_per_shard]")
    main(sys.argv[1], sys.argv[2])