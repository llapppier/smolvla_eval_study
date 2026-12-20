"""Validate a single profiler run and render the results offline."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate(folder, out):
    meta = json.loads((folder/"metadata.json").read_text())
    config = meta["config"]
    values, count = config["n_action_steps"], config["measured_chunks"]
    raw = pd.read_csv(folder/"chunks.csv")
    table = pd.read_csv(folder/"summary.csv").sort_values("n_action_steps")
    if (not values or count < 1 or len(set(values)) != len(values)
            or min(values) < 1 or max(values) > meta["H"]
            or sorted(values) != table.n_action_steps.tolist()
            or set(values) != set(raw.n_action_steps)):
        raise ValueError("Incomplete or duplicate action settings. Check metadata and both CSVs.")
    for r in table.itertuples():
        m = r.n_action_steps
        group = raw[raw.n_action_steps == m]
        if r.chunks != count or sorted(group.chunk_index) != list(range(count)):
            raise ValueError(f"Missing or duplicate chunk index for m={m}")
        t, d = group.chunk_ms.to_numpy(), group.cycle_ms.to_numpy()
        if not (np.isfinite([t,d]).all() and (t > 0).all() and (d >= t).all()
                and 0 < r.baseline_allocated_MiB <= r.peak_allocated_MiB <= r.peak_reserved_MiB
                and np.isfinite(r.peak_reserved_MiB)):
            raise ValueError(f"Invalid timing or memory values for m={m}")
        if not np.allclose([t.mean(), np.median(t), np.percentile(t,95), d.mean(), d.mean()/m],
                           [r.mean_chunk_ms, r.median_chunk_ms, r.p95_chunk_ms,
                            r.mean_cycle_ms, r.mean_ms_per_action], rtol=1e-6, atol=1e-8):
            raise ValueError(f"Raw and summary timings disagree for m={m}")
    print(f"Validated {len(values)} settings, {len(raw)} measured refills, "
          f"{raw.cycle_ms.sum()/1000:.2f} seconds inside measured cycles, GPU {meta['gpu']}")
    if meta["H"] != 50 or meta["K"] != 10 or not {1,10}.issubset(values):
        print("Warning: expected H=50, K=10 and both m=1 and m=10 for the reviewer comparison.")
    target = out/"profiling"
    target.mkdir(parents=True,exist_ok=True)
    lines = [r"\begin{tabular}{rrrrrrr}", r"\hline",
             r"$m$ & Mean & Median & P95 & ms/action & Allocated & Reserved \\",r"\hline"]
    for r in table.itertuples():
        lines.append(f"{r.n_action_steps} & {r.mean_chunk_ms:.2f} & {r.median_chunk_ms:.2f} & "
                     f"{r.p95_chunk_ms:.2f} & {r.mean_ms_per_action:.3f} & "
                     f"{r.peak_allocated_MiB:.1f} & {r.peak_reserved_MiB:.1f} "+r"\\")
    lines += [r"\hline",r"\end{tabular}",
              r"\par\smallskip {\footnotesize Mean, median and P95 in ms per refill. "
              r"Peak PyTorch allocated and reserved memory in MiB.}"]
    (target/"table_profile.tex").write_text("\n".join(lines)+"\n")
    # One synchronized refill plus m-1 cached selections, averaged over m actions.
    x = table.n_action_steps
    y = table.mean_ms_per_action
    fig, ax = plt.subplots(figsize=(6.7, 3.25), layout="constrained")
    ax.plot(x, y, color="#205781", linewidth=1.7, marker="o",
            markersize=5.4, markeredgecolor="white", markeredgewidth=0.8)
    ax.set_title("Mean policy inference time per action", fontsize=12, pad=10)
    ax.set_ylabel("Time (ms/action)")
    ax.set_xlabel(r"Actions per chunk before replanning ($m$)")
    ax.set_xticks(x if len(x) <= 15 else sorted(set(x.iloc[::4]) | {x.iloc[-1]}))
    ax.set_ylim(0, 1.15 * y.max())
    ax.margins(x=0.04)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d7dfe5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    # Highlight the two study settings and the largest measured action count.
    for m, value in zip(x, y):
        if m in {1, 10, x.iloc[-1]}:
            last = m == x.iloc[-1]
            ax.annotate(f"{value:.2f}", (m, value),
                        xytext=(-3 if last else 6, 7), textcoords="offset points",
                        ha="right" if last else "left", fontsize=9, color="#143b59")
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(target/"profile.pdf")
    plt.close(fig)
    print("Profile report:",target.resolve())
