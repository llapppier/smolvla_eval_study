# SmolVLA on LIBERO and LIBERO-Plus

This snapshot covers the submitted evaluation of `HuggingFaceVLA/smolvla_libero` with 50 predicted actions, 10 integration steps and 10 actions executed per chunk. The later GPU profiling workflow is optional and separate. The later RTX 4090 measurements for 11 settings are included. Companion-study success rates remain separate.

## Reproduce the figures and table fragments

On Linux with Python 3.12, run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python make_figures_tables.py
```

The last command verifies the 12 log checksums, runs the four LIBERO analyses and both directions of the LIBERO-Plus comparison, then generates the paper assets. It uses CPU only. No simulator, model download or manual file preparation is required. The script resolves input paths from its own location.

| Directory | Contents |
|---|---|
| `generated/analysis/libero/` | Suite statistics for condition A |
| `generated/analysis/libero_plus.csv` | One combined comparison of both Plus conditions and the weighted LIBERO baseline |
| `generated/zfigures/` | Figure1.pdf through Figure4.pdf |
| `generated/gen/` | Six LaTeX table fragments produced by the original plotting code |

Use `python make_figures_tables.py --figures-only` to reuse a completed analysis. Use `--out PATH` to select another output directory. Repeated runs replace generated files there. The published comparison values are constants in the plotting script. The fragments reflect the original generator and may differ from manually edited manuscript formatting.

## Data and interpretation

| Condition | Log location | Completed episodes |
|---|---|---:|
| A, LIBERO | `libero_eval/results/libero_*/` | 20,000 |
| B, benchmark instructions | `libero_plus_eval/results/liberoplus_*/` | 30,090 |
| C, cleaned instructions | `libero_plus_eval/results/clean/` | 30,090 |

Each JSONL contains configuration metadata and episode records. Count only completed outcomes with a success field. Failed attempts are retained for provenance. A local path was redacted in 40 failed attempts. Checksums refer to the distributed files. The Plus logs record the actual prompts. The 1,537 language variants retain the same rewrite under B and C. The combined file labels conditions B and C directly. Comparisons of C with A span different benchmark installations and initial-state designs.

The ZIP includes generated outputs for convenience. Git ignores this directory. The included diagnostic PNGs were rendered with Matplotlib 3.11.2. The tested offline requirements pin 3.10.8, so small layout differences are expected.

## Evaluation code

The two evaluation directories retain separate harnesses, seed functions, analysis scripts and YAML configurations. The supplied configurations direct fresh outputs to `new_runs/` to preserve the archived results. Launch harnesses from their respective directories in separate simulation environments. The offline requirements cover analysis only.

The study reports LeRobot 0.6.1, PyTorch 2.11.0 and CUDA 13.0 with hf_libero 0.1.4 for A and libero 0.1.0 from [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) for B and C. The recorded fog compatibility change for NumPy 2 replaces `dtype=np.float_` with `dtype=np.float64` in the map allocation inside `plasma_fractal()` in `libero/libero/envs/env_wrapper.py`. The exact weight revision is unverified. The original environments and the modified simulator are external dependencies.

## Reading libero_plus.csv

The 40 rows cover four suites and their pooled results, each with seven perturbations and a total. Filter to All suites and Total for the pooled comparison. B uses benchmark text. C removes metadata where present and keeps language rewrites unchanged. Success rates pool three repeats unless marked std (repeat 0) or repeat_0, repeat_1 or repeat_2. Counts apply to each condition. C_minus_B_pp is the change in percentage points. Suite-specific changes use the rounded cell rates. The paired intervals and discordant counts are available only for All suites. The A baseline and drop columns apply only to individual suites. Drop means the signed Plus rate minus the weighted A baseline. Empty cells indicate unavailable estimates. Intermediate Plus reports are temporary. Raw JSONL inputs stay separate and unchanged.

## Optional GPU profile report

The command below uses the included measurements. For a different profile, pass the one timestamped folder containing metadata.json, chunks.csv and summary.csv. This operation is offline.

```bash
python make_figures_tables.py --profile-only --profile-dir profiling/results/profile_smolvla_libero/20261220T123920_905650Z
```

Omit --profile-only to also rebuild the study. The command checks setting coverage, chunk indices, timing summaries and memory ordering. It prints the measured cycle time sum, excluding setup and warm-up, and writes generated/profiling/table_profile.tex and generated/profiling/profile.pdf. The table uses a standalone tabular environment. The three panels show synchronized refill time, cycle time per returned action and peak PyTorch memory. These measurements exclude the simulator. The consistency checks cannot independently prove CUDA execution or verify allocator readings.

To collect a fresh run, use the original CUDA LIBERO environment with PyYAML and the evaluation dependencies installed. The following example collects 11 settings using one fixed reset observation, 10 warm-up cycles and 100 timed cycles per setting. It measures latency and memory without completing episodes.

```bash
python profiling/profile_smolvla_libero.py --nas 1 5 10 15 20 25 30 35 40 45 50
```

The profiler writes under results/profile_smolvla_libero/ relative to the working directory. The bundled run was collected from the profiling directory. Use that directory's timestamped child as the report input. The NAS sweep here measures computation only.

## Spatial repeatability check

This optional rerun uses the archived Condition B logs as the reference. It is a new measurement. The configuration reconstructs the earlier pilot schedule from execution records. The original per-episode pilot files are unavailable.

Use the LIBERO-Plus simulation environment with PyYAML, the original checkpoint and the NumPy fog fix described above. From the repository root, run the offline input check and then the evaluation.

```bash
python libero_plus_eval/run_pilot.py --check
python libero_plus_eval/run_pilot.py
```

To run in the background on Linux, replace the second command with the following.

```bash
nohup python -u libero_plus_eval/run_pilot.py > pilot.log 2>&1 &
```

Monitor with `tail -f pilot.log`. The launcher starts four workers with eight CPU threads each and EGL rendering. It uses benchmark-provided text for Spatial variants 0, 25, ..., 2400 at state 0 and repeats 0 and 1. This gives 97 variants and 194 planned episodes. The seed uses the existing Plus rule for suite, variant and repeat. The policy executes 10 actions per chunk with 10 integration steps. The launcher creates a fresh timestamped run and shard cache for every invocation. It does not resume a previous pilot. No clean-instruction run is needed.

The comparison runs automatically. Disregard the generic analyze.py suggestion printed by shard.py. Keep the entire timestamped folder under `libero_plus_eval/new_runs/`. It includes the effective YAML, merged JSONL, execution log, pairs.csv and agreement.json. Worker logs live in `libero_plus_eval/.evalcache/`. Missing episodes trigger an incomplete-run warning and a nonzero exit. Errors are counted separately from completed outcomes. Check any environment or shard warnings before reporting. A missing ENV.lock leaves the lock hash unverified. Do not copy a historical lock into a different environment to match its hash.

Agreement counts equal binary success flags, including both failures. It does not require identical steps or trajectories. The denominator is the actual number of matched completed keys. Treat the result as a new Spatial-only check. Keep it separate from the historical 191/192 and from the main study totals. To reproduce the comparison offline use the following command, which writes reports beside the supplied file.

```bash
python libero_plus_eval/run_pilot.py --compare path/to/merged_rerun.jsonl
```
