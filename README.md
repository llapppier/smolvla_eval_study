# SmolVLA on LIBERO and LIBERO-Plus

## Study overview

We evaluated the released SmolVLA vision-language-action model on simulated robot manipulation tasks without retraining. We asked how much success rates vary across runs and how sensitive the model is to instruction wording. On LIBERO, SmolVLA succeeded in 69.5% of 20,000 episodes. On LIBERO-Plus, the task loader appended perturbation parameters to 8,493 of 10,030 instructions. Removing those parameters while preserving the benchmark’s language rewrites raised overall success from 5.3% to 34.0% across three rollouts per variant with matched seeds.

Run commands from the repository root on Linux.

## Reproduce the analysis, figures and tables

The included logs are sufficient. Use Python 3.12 on CPU.

```bash
python -m pip install -r requirements.txt
python make_figures_tables.py
```

Results appear in `generated/analysis/`, figures in `generated/zfigures/` and LaTeX tables in `generated/gen/`. Run `python bootstrap_rho.py .` for the variance-share confidence intervals.

## Rerun the evaluations

Use separate Python 3.12 environments with LeRobot 0.6.1, PyTorch 2.11.0, CUDA 13.0 and PyYAML.

- **LIBERO** uses `hf_libero==0.1.4`.
- **LIBERO-Plus** uses [commit 4976dc3](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182). For NumPy 2, replace `dtype=np.float_` with `dtype=np.float64` in the map allocation in `plasma_fractal()` in `libero/libero/envs/env_wrapper.py`.

Activate the matching environment and run the desired command. Each script runs four suites with four workers, replaces that condition’s logs and updates `SHA256SUMS`. Repeat the command to resume from `.evalcache/`. Run `python make_figures_tables.py` again to analyze the current logs.

| Evaluation | Command | Configs |
|---|---|---|
| LIBERO | `bash run_libero.sh` | `libero_eval/eval_configs/libero_*.yaml` |
| LIBERO-Plus, original loader text | `bash run_libero_plus_benchmark.sh` | `libero_plus_eval/eval_configs/liberoplus_*.yaml` |
| LIBERO-Plus, metadata removed and language rewrites retained | `bash run_libero_plus_clean.sh` | `libero_plus_eval/eval_configs/clean/liberoplus_*.yaml` |

Each YAML selects the suite, tasks, repeats and policy settings. LIBERO uses 50 states and 10 repeats per task. Plus uses state 0 and three repeats per variant. All runs use [HuggingFaceVLA/smolvla_libero](https://huggingface.co/HuggingFaceVLA/smolvla_libero) with 50 predicted actions, 10 integration steps and 10 executed actions per chunk ([default](used_smolvla_config/config.json) 1).

LIBERO logs identify instructions by `suite` and `task`. Both Plus conditions store the full text in `prompt`. Pair episodes by `suite`, `task`, `state` and `repeat`.
