#!/usr/bin/env python3
"""Regenerate the submitted study's analysis and paper assets from the archived logs."""
import argparse
import tempfile
import plus_results
import hashlib
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=ROOT / "generated")
parser.add_argument("--figures-only", action="store_true", help="Reuse the existing analysis under --out")
parser.add_argument("--profile-dir", type=Path, help="Directory containing metadata.json, chunks.csv, summary.csv")
parser.add_argument("--profile-only", action="store_true", help="Skip the study analysis and generate only the GPU profile")
args = parser.parse_args()
OUT = args.out.resolve()
A = ROOT / "libero_eval"
P = ROOT / "libero_plus_eval"
AN = OUT / "analysis"
PLUS_CSV = AN / "libero_plus.csv"
SUITES = ["spatial", "object", "goal", "10"]


def log(folder, name):
    return folder / name / (name + ".jsonl")


def rebuild():
    a = [log(A/"results", "libero_"+s) for s in SUITES]
    b = [log(P/"results", "liberoplus_"+s) for s in SUITES]
    c = [log(P/"results"/"clean", "liberoplus_"+s+"_clean_stride_1") for s in SUITES]
    for path in a+b+c:
        if not path.is_file():
            raise SystemExit(f"Missing study log: {path}")
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Archived log changed: {filename}. Restore it before reproducing the study.")
    for s, path in zip(SUITES, a):
        subprocess.run([sys.executable, A/"analyze.py", path, AN/"libero"/s], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        B, C = Path(tmp)/"B", Path(tmp)/"C"
        for primary, paired, target in [(b,c,B), (c,b,C)]:
            subprocess.run([sys.executable, P/"analyze_plus.py", *primary,
                            "--paired", *paired, "--baseline", *a, "--out", target], check=True)
        plus_results.combine(B, C, PLUS_CSV)


if args.profile_dir or args.profile_only:
    if not args.profile_dir:
        parser.error("--profile-only requires --profile-dir")
    from profile_report import generate
    generate(args.profile_dir, OUT)
    if args.profile_only:
        raise SystemExit(0)

if not args.figures_only:
    rebuild()
for name in ["zfigures", "gen"]:
    (OUT/name).mkdir(parents=True, exist_ok=True)

PLUS = {"spatial": "libero_spatial", "object": "libero_object",
        "goal": "libero_goal", "10": "libero_10"}
NAME = {"spatial": "Spatial", "object": "Object", "goal": "Goal", "10": "Long"}
# SmolVLA paper (arXiv:2506.01844), Table 2, SmolVLA (0.45B)
REPORTED = {"spatial": 90, "object": 96, "goal": 92, "10": 71}
CATS = ["Camera Viewpoints", "Robot Initial States", "Language Instructions",
        "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout"]
SHORT = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
BLUE, ORANGE, GREY, DARK = "#3b75af", "#c8622d", "#9a9a9a", "#22475f"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def f1(x):
    return f"{x:.1f}"


def signed(x):
    return f"{x:+.1f}".replace("-", "$-$").replace("+", "$+$")


# ---------------------------------------------------------------- Table 1
rows = []
for s in SUITES:
    pt = pd.read_csv(AN / "libero" / s / "per_task.csv")
    a = pt[pt.task.astype(str) == "all"].iloc[0]
    v = pd.read_csv(AN / "libero" / s / "variance.csv")
    icc = v[v.task.astype(str) == "all"].icc_scene_pct.iloc[0]
    rows.append(
        f"{NAME[s]} & {REPORTED[s]} & {f1(a.rate_pct)} ({f1(a.wilson_lo_pct)}--{f1(a.wilson_hi_pct)}) "
        f"& {f1(a.proto_once_pct)} ({f1(a.once_wilson_lo_pct)}--{f1(a.once_wilson_hi_pct)}) "
        f"& {f1(a.proto_lo_pct)}--{f1(a.proto_hi_pct)} & {f1(icc)} \\\\")
(OUT / "gen" / "table_libero.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Figure 1
# Published vs reproduced: SmolVLA paper (Table 2) against the pooled estimate of
# this study (10 rollouts from each initial state), with 95% Wilson intervals.
def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


rep_rate, rep_lo, rep_hi, k_all, n_all = [], [], [], 0, 0
for s in SUITES:
    a = pd.read_csv(AN / "libero" / s / "per_task.csv").query("task == 'all'").iloc[0]
    rep_rate.append(a.rate_pct); rep_lo.append(a.wilson_lo_pct); rep_hi.append(a.wilson_hi_pct)
    k_all += round(a.rate_pct * a.n / 100); n_all += int(a.n)
lo, hi = wilson(k_all, n_all)
rep_rate.append(100 * k_all / n_all); rep_lo.append(lo); rep_hi.append(hi)
pub = [REPORTED[s] for s in SUITES]
pub.append(87.3)                                       # average as printed in the SmolVLA paper (Table 2)
pub_txt = [str(REPORTED[s]) for s in SUITES] + ["87.3"]
labels1 = [NAME[s] for s in SUITES] + ["Average"]
x = np.arange(len(labels1))
w = 0.36
fig, ax = plt.subplots(figsize=(6.0, 2.7))
b1 = ax.bar(x - w / 2, pub, w, color=GREY, label="Reported in the SmolVLA paper")
b2 = ax.bar(x + w / 2, rep_rate, w, color=BLUE,
            yerr=[np.array(rep_rate) - rep_lo, np.array(rep_hi) - rep_rate],
            error_kw={"lw": 0.8, "capsize": 2},
            label="This study, 10 rollouts per initial state (95% Wilson interval)")
for bars, vals, txt in [(b1, pub, pub_txt), (b2, rep_rate, [f"{v:.1f}" for v in rep_rate])]:
    for b, v, t in zip(bars, vals, txt):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, t, ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(labels1)
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 112)
ax.set_yticks(range(0, 101, 20))
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "zfigures" / "Figure1.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Run-to-run variability of a single standard run, per task and per suite.
fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.2), sharey=True)
for ax, s in zip(axes.flat, SUITES):
    pt = pd.read_csv(AN / "libero" / s / "per_task.csv")
    tasks = pt[pt.task.astype(str) != "all"]
    allr = pt[pt.task.astype(str) == "all"].iloc[0]
    x = np.arange(len(tasks))
    xs = len(tasks) + 0.8
    for xi, r in zip(list(x) + [xs], list(tasks.itertuples()) + [allr]):
        lo, hi = r.proto_lo_pct, r.proto_hi_pct
        ax.add_patch(plt.Rectangle((xi - 0.28, lo), 0.56, hi - lo, color=BLUE, alpha=0.30, lw=0))
    ax.errorbar(list(x) + [xs], list(tasks.rate_pct) + [allr.rate_pct],
                yerr=[np.r_[tasks.rate_pct - tasks.wilson_lo_pct, allr.rate_pct - allr.wilson_lo_pct],
                      np.r_[tasks.wilson_hi_pct - tasks.rate_pct, allr.wilson_hi_pct - allr.rate_pct]],
                fmt="o", ms=3.6, color=DARK, lw=1.0, capsize=1.8, zorder=4)
    ax.scatter(list(x) + [xs], list(tasks.proto_once_pct) + [allr.proto_once_pct],
               marker="x", s=22, color=ORANGE, lw=1.1, zorder=5)
    ax.set_xticks(list(x) + [xs])
    ax.set_xticklabels([str(int(t)) for t in tasks.task] + ["All"], fontsize=6.5)
    ax.tick_params(axis="y", labelsize=7)
    ax.axvline(len(tasks) - 0.1, color="#cccccc", lw=0.8)
    ax.set_title(f"LIBERO-{NAME[s]}", fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0][0].set_ylabel("Success rate (%)", fontsize=8)
axes[1][0].set_ylabel("Success rate (%)", fontsize=8)
handles = [
    plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.30, lw=0),
    plt.Line2D([], [], color=DARK, marker="o", ms=3.6, lw=1.0),
    plt.Line2D([], [], color=ORANGE, marker="x", ls="none", ms=5),
]
labels = ["Run-to-run range of a single standard run (95%)",
          "Pooled estimate over 10 rollouts per state (95% Wilson interval)",
          "Observed standard run (rollout 0)"]
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=6.8,
           columnspacing=1.2, handlelength=1.4, handletextpad=0.4)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6)
fig.savefig(OUT / "zfigures" / "Figure2.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Tables 2, 4, 5
cb, cc, pb = plus_results.read(PLUS_CSV)


def rate_block(c):
    out = []
    for s in SUITES + ["Avg"]:
        key = PLUS.get(s, "Avg")
        r = c[c.suite == key].set_index("category")
        name = NAME.get(s, "All")
        vals = [f1(r.loc[k, "rate_pct"]) for k in CATS + ["Total"]]
        out.append(f"{name} & " + " & ".join(vals) + f" & {f1(r.loc['Total', 'std_rate_pct'])} \\\\")
    return out


counts = cb[cb.suite == "Avg"].set_index("category")
count_row = "Perturbed tasks & " + " & ".join(
    f"{int(counts.loc[k, 'n_variants']):,}" for k in CATS + ["Total"]) + " & \\\\"
t2 = (["\\multicolumn{10}{l}{\\textit{(a) Benchmark-provided instruction (perturbation metadata appended)}}\\\\",
       "\\midrule"] + rate_block(cb) +
      ["\\midrule",
       "\\multicolumn{10}{l}{\\textit{(b) Original instruction of the base task}}\\\\",
       "\\midrule"] + rate_block(cc) + ["\\midrule", count_row])
(OUT / "gen" / "table_plus_rates.tex").write_text("\n".join(t2).replace(",", "{,}") + "\n")

t4 = []
for k, sname in zip(CATS + ["Total"], SHORT + ["Total"]):
    r = pb.loc[k]
    t4.append(f"{sname} & {int(r.n_pairs):,} & {f1(r.rate_a_pct)} & {f1(r.rate_b_pct)} & "
              f"{signed(r.diff_pp)} ({signed(r.diff_lo_pp)}, {signed(r.diff_hi_pp)}) & "
              f"{int(r.a_only):,} & {int(r.b_only):,} \\\\")
(OUT / "gen" / "table_paired.tex").write_text(
    "\n".join(t4).replace(",", "{,}").replace("({,}", "(").replace("{,} ", ", ") + "\n")

dc = cc
t5 = []
for k, sname in zip(CATS + ["Total"], SHORT + ["Total"]):
    cells = []
    for s in SUITES:
        r = dc[(dc.suite == PLUS[s]) & (dc.category == k)].iloc[0]
        cells.append(f"{signed(r.drop_pp)} ({signed(r.drop_lo_pp)}, {signed(r.drop_hi_pp)})")
    t5.append(f"{sname} & " + " & ".join(cells) + " \\\\")
(OUT / "gen" / "table_drop.tex").write_text("\n".join(t5) + "\n")

# ---------------------------------------------------------------- Table 3 (context)
# Published LIBERO-Plus results, arXiv:2510.13626v3: "Original" from Table 1,
# "Language" and "Total" from Table 2. Transcribed once here, not in the text.
PUB = [("OpenVLA", 76.5, 23.0, 15.6), ("OpenVLA-OFT", 97.1, 79.5, 69.6),
       ("OpenVLA-OFT$_w$", 95.3, 70.5, 55.8), ("OpenVLA-OFT$_m$", 97.6, 81.0, 67.9),
       ("$\\pi_0$", 94.2, 58.8, 53.6), ("$\\pi_0$-FAST", 85.5, 61.0, 61.6),
       ("NORA", 87.9, 65.1, 39.0), ("WorldVLA", 79.1, 41.6, 25.0),
       ("UniVLA", 95.2, 69.6, 42.9), ("RIPT-VLA", 97.5, 77.6, 68.4)]
t3 = [f"{m} & {f1(o)} & {f1(l)} & {f1(t)} \\\\" for m, o, l, t in PUB]
libero_mean = np.mean([pd.read_csv(AN / "libero" / s / "per_task.csv").query("task == 'all'").rate_pct.iloc[0]
                       for s in SUITES])
b_avg = cb[cb.suite == "Avg"].set_index("category")
c_avg = cc[cc.suite == "Avg"].set_index("category")
t3 += ["\\midrule",
       f"SmolVLA, benchmark-provided instruction (this study) & {f1(libero_mean)} & "
       f"{f1(b_avg.loc['Language Instructions', 'std_rate_pct'])} & {f1(b_avg.loc['Total', 'std_rate_pct'])} \\\\",
       f"SmolVLA, original instruction (this study) & {f1(libero_mean)} & "
       f"{f1(c_avg.loc['Language Instructions', 'std_rate_pct'])} & {f1(c_avg.loc['Total', 'std_rate_pct'])} \\\\"]
(OUT / "gen" / "table_context.tex").write_text("\n".join(t3) + "\n")

# ---------------------------------------------------------------- official-protocol table
# arXiv:2510.13626v3, Table 2 (dimensions, Total) and Table 1 ("Original" = unperturbed LIBERO).
# Check: each row's dimensions, weighted by the perturbed-task counts, reproduce its Total within 0.05 pp.
PUB_FULL = [("OpenVLA", 76.5, [0.8, 3.5, 23.0, 8.1, 34.8, 15.2, 28.5], 15.6),
            ("OpenVLA-OFT", 97.1, [56.4, 31.9, 79.5, 88.7, 93.3, 75.8, 74.2], 69.6),
            ("OpenVLA-OFT$_w$", 95.3, [10.4, 38.7, 70.5, 76.8, 93.6, 49.9, 69.9], 55.8),
            ("OpenVLA-OFT$_m$", 97.6, [55.6, 21.7, 81.0, 92.7, 91.0, 78.6, 68.7], 67.9),
            ("$\\pi_0$", 94.2, [13.8, 6.0, 58.8, 85.0, 81.4, 79.0, 68.9], 53.6),
            ("$\\pi_0$-FAST", 85.5, [65.1, 21.6, 61.0, 73.2, 73.2, 74.4, 68.8], 61.6),
            ("NORA", 87.9, [2.2, 37.0, 65.1, 45.7, 58.6, 12.8, 62.1], 39.0),
            ("WorldVLA", 79.1, [0.1, 27.9, 41.6, 43.7, 17.1, 10.9, 38.0], 25.0),
            ("UniVLA", 95.2, [1.8, 46.2, 69.6, 69.0, 81.0, 21.2, 31.9], 42.9),
            ("RIPT-VLA", 97.5, [55.2, 31.2, 77.6, 88.4, 91.6, 73.5, 74.2], 68.4)]
wts = cb[cb.suite == "Avg"].set_index("category").loc[CATS, "n_variants"].to_numpy(float)
for m, _, dims, tot in PUB_FULL:
    assert abs(np.dot(wts / wts.sum(), dims) - tot) < 0.06, m
libero_std = np.mean([pd.read_csv(AN / "libero" / s / "per_task.csv").query("task == 'all'").proto_once_pct.iloc[0]
                      for s in SUITES])
t6 = [f"{m} & {f1(o)} & " + " & ".join(f1(x) for x in dims) + f" & {f1(tot)} \\\\" for m, o, dims, tot in PUB_FULL]
t6.append("\\midrule")
for label, c in [("SmolVLA$^{\\mathrm{a}}$", cb), ("SmolVLA$^{\\mathrm{b}}$", cc)]:
    r = c[c.suite == "Avg"].set_index("category")
    t6.append(f"{label} & {f1(libero_std)} & " + " & ".join(f1(r.loc[k, 'std_rate_pct']) for k in CATS)
              + f" & {f1(r.loc['Total', 'std_rate_pct'])} \\\\")
(OUT / "gen" / "table_official.tex").write_text("\n".join(t6) + "\n")

# ---------------------------------------------------------------- Figure 3
# Instruction artifact: the same LIBERO-Plus episodes (shared seeds) with the
# benchmark-provided and the original instruction, pooled over the four suites.
pb3 = pb
avg_b = cb[cb.suite == "Avg"].set_index("category")
avg_c = cc[cc.suite == "Avg"].set_index("category")
keys = CATS + ["Total"]
xl = ["Camera", "Robot", "Language\n(control)", "Light", "Background", "Noise", "Layout", "Total"]
x = np.arange(len(keys))
w = 0.38
fig, ax = plt.subplots(figsize=(7.0, 2.8))
for off, r, col, lab in [(-w / 2, avg_b, ORANGE, "Benchmark-provided instruction"),
                         (w / 2, avg_c, BLUE, "Original instruction")]:
    y = np.array([r.loc[k, "rate_pct"] for k in keys])
    elo = np.clip(y - np.array([r.loc[k, "wilson_lo_pct"] for k in keys]), 0, None)
    ehi = np.clip(np.array([r.loc[k, "wilson_hi_pct"] for k in keys]) - y, 0, None)
    ax.bar(x + off, y, w, color=col, label=lab, yerr=[elo, ehi], error_kw={"lw": 0.7, "capsize": 1.5})
for xi, k in zip(x, keys):
    top = max(avg_b.loc[k, "wilson_hi_pct"], avg_c.loc[k, "wilson_hi_pct"])
    ax.text(xi, top + 2.5, f"{pb3.loc[k, 'diff_pp']:+.1f} pp", ha="center", va="bottom", fontsize=7.2)
ax.axvline(len(keys) - 1.5, color="#cccccc", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(xl, fontsize=7.8)
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 80)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "zfigures" / "Figure3.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4
# Robustness profile with the original instruction: change from LIBERO (reweighted
# by base-task composition) per dimension and suite, with 95% bootstrap intervals.
order = sorted(CATS, key=lambda k: dc[dc.category == k].drop_pp.mean())  # most damaging first
rows4 = order + ["Total"]
names4 = [SHORT[CATS.index(k)] if k in CATS else "Total" for k in rows4]
SUITE_STYLE = {"spatial": ("#0072B2", "o"), "object": ("#E69F00", "s"),
               "goal": ("#009E73", "^"), "10": ("#CC79A7", "D")}
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ypos = np.arange(len(rows4))[::-1].astype(float)
ypos[-1] -= 0.4                                        # small gap before Total
for j, s in enumerate(SUITES):
    col, mk = SUITE_STYLE[s]
    d = dc[dc.suite == PLUS[s]].set_index("category").loc[rows4]
    yy = ypos + (1.5 - j) * 0.17
    ax.errorbar(d.drop_pp, yy, xerr=[d.drop_pp - d.drop_lo_pp, d.drop_hi_pp - d.drop_pp],
                fmt=mk, ms=4, color=col, lw=0.9, capsize=1.5, label=NAME[s])
ax.axvline(0, color="#555555", lw=0.8)
ax.axhline(ypos[-1] + 0.7, color="#cccccc", lw=0.8)
ax.set_yticks(ypos)
ax.set_yticklabels(names4)
ax.set_xlabel("Change in success from LIBERO, original instruction (pp)")
ax.set_xlim(-80, 10)
ax.grid(axis="x", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower left", ncol=4, frameon=False, fontsize=7.5, title="Suite", title_fontsize=7.5,
          bbox_to_anchor=(0.0, 1.0))
fig.tight_layout()
fig.savefig(OUT / "zfigures" / "Figure4.pdf")
plt.close(fig)

print("wrote zfigures/Figure1.pdf to Figure4.pdf and gen/table_*.tex")
print("Output:", OUT)
