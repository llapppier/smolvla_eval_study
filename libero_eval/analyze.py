#!/usr/bin/env python3
"""
analyze.py — Study 1 tables, figures and report from an evalrun.py log.

    python analyze.py results/study_01/study_01.jsonl [outdir]

Outputs land beside the log by default, so everything for one run — the
episode log, the tables, the figures — lives in a single folder:

    results/study_01/study_01.jsonl  ->  results/study_01/
    summary.txt           everything printed to the terminal, kept
    per_task.csv          one row per task: estimate, CIs, protocol band
    variance.csv          scene vs policy variance decomposition per task
    fig1_per_task.png     the paper figure — protocol band per task
    fig2_suite_mean.png   suite-mean protocol band, published numbers marked
    fig3_width_vs_n.png   how the band narrows with rollouts per state
    fig4_states.png       per-state rates — scene difficulty spread
    fig5_steps.png        episode length, successes vs timeouts

The analysis is deterministic: the RNG seed, input file hash and draw count
are recorded in summary.txt, so a rerun reproduces every number exactly.
═══════════════════════════════════════════════════════════════════════════
  COLUMN REFERENCE

  UNITS ARE IN THE COLUMN NAME. Three suffixes, no exceptions:
      _pct   a rate or interval endpoint, 0-100
      _pp    a width or difference, in percentage points
      _var   a variance of a proportion, squared-fraction units (0-0.25)
  A rate of 71.2 and a width of 22.0 are not the same kind of number: the
  first is a position, the second is a distance. Never compare them directly.

  ---- per_task.csv --------------------------------------------------------

  task            Task index within the suite (0-9 for most LIBERO suites).

  n               Episodes actually run. Normally states x repeats. Lower
                  means some failed to execute and were excluded; nothing is
                  ever imputed.

  rate_pct        Observed success rate over all n episodes. Your best point
                  estimate of this policy's true rate on this task.

  wilson_lo_pct / wilson_hi_pct
                  95% Wilson score interval on rate_pct.
                  ANSWERS: "given my n episodes, where is the true rate?"
                  Preferred over the textbook Wald interval, which misbehaves
                  near 0 and 1 — at 48/50 Wald gives an upper limit of 101.4%.
                  Cite: Wilson (1927); Brown, Cai & DasGupta (2001).

  cp_lo_pct / cp_hi_pct
                  95% Clopper-Pearson interval — same question, from exact
                  binomial tails instead of a normal approximation. Slightly
                  conservative. A cross-check: if it disagrees materially
                  with Wilson, the normal approximation is straining.
                  Cite: Clopper & Pearson (1934).

  proto_once_pct  The standard run as actually executed: repeat 0 at every
                  state, one rollout per state. The number you would have
                  published had you stopped after the first pass.

  proto_lo_pct / proto_hi_pct                            *** THE HEADLINE ***
                  Run-to-run range: where 95% of single standard runs (one
                  rollout per shipped initial state) land when only the seed
                  changes. rate_pct +/- 1.96 SD, clipped to 0-100, with
                      SD = sqrt( sum_s k_s (n_s - k_s) / (n_s (n_s - 1)) ) / S
                  over the S states of the task (k_s successes in n_s repeats
                  at state s). Analytic and unbiased; the same estimator as
                  analyze_plus.py. (Earlier versions drew one repeat per state
                  B times, which understates the variance by the factor
                  1 - 1/n and gave ranges ~5% too narrow at n = 10.)
                  ANSWERS: "what number would a paper have printed?"
                  All spread here is policy stochasticity at fixed states —
                  for a deterministic policy this range collapses to zero.
                  Not a confidence interval: it does not shrink with more data.

  proto_width_pp  2 x 1.96 x SD (before clipping). The number to hold against
                  the size of improvements claimed in the literature (2-5 pp).

  proto_min_pct / proto_max_pct
                  Most extreme values over B resampled standard runs (one
                  observed repeat drawn per state). DESCRIPTIVE ONLY —
                  extremes grow with B, so they are not a stable statistic.
                  Fine for a sentence ("could be reported as X or as Y"),
                  never as an interval, and always quote B alongside.

  stateboot_width_pp
                  Width of a band that ALSO bootstraps which states you got,
                  treating the shipped 50 as a sample rather than as the
                  fixed test set.
                  ANSWERS: "what if the benchmark shipped a different 50?"
                  Wider. A robustness paragraph, not the headline — everyone
                  shares the same 50. But it is the ONLY uncertainty left for
                  a deterministic policy, where proto_width_pp would be 0.
                  Still computed by resampling (states and repeats).

  once_wilson_lo_pct / once_wilson_hi_pct
                  95% Wilson interval on proto_once_pct, from that single run
                  alone: the interval a paper reporting one run should print.

  proto_sd_pp     The SD above, in percentage points.

  p_diff2_pct     Chance that two independent standard runs differ by >= 2 pp.
                  Normal approximation, D ~ N(0, 2 SD^2), with a continuity
                  correction of half a score step (100/S pp for S states).

  mdd_pp          Minimum detectable difference between two single standard
                  runs at 80% power, alpha = 0.05: (z_0.975 + z_0.80) sqrt(2) SD.

  The last row, task = "all", is the suite: pooled rate, repeat-0 suite score,
  and SD_suite = sqrt(sum_t SD_t^2) / T over the T tasks (the suite score is
  the mean of the task scores, which are independent).

  ---- variance.csv --------------------------------------------------------

  Splits episode-level variance into its two sources via the law of total
  variance on a two-level nested design (repeats nested within states).
  Method-of-moments estimator. Cite: Searle, Casella & McCulloch (1992).

  task            As above.

  p_bar_pct       Episode-weighted mean success rate. Equals rate_pct when
                  every cell has the same repeat count; differs slightly
                  when one does not.

  scene_var       Variance from WHICH initial state you got — some scenes are
                  genuinely harder than others. Clamped at 0.

  scene_var_raw   The same estimate BEFORE clamping. Method of moments can go
                  negative when true scene variance is near zero; that is a
                  known property, not a bug. A negative raw value is itself a
                  finding and should be reported, not hidden.

  policy_var      Remaining variance: the policy's own stochasticity at a
                  FIXED state. For SmolVLA, the flow-matching noise draw.
                  Computed as p_bar(1 - p_bar) - scene_var.

  icc_scene_pct                                 *** THE REGIME DIAGNOSTIC ***
                  scene_var / (scene_var + policy_var), as a percentage.
                  Intraclass correlation: the share of episode-outcome
                  variance that is scene rather than policy. Report this, not
                  the raw variances, which are in squared-proportion units
                  and mean nothing to a reader. The last row, task = "all",
                  holds the pooled p_bar and the mean of each column over tasks.
                    ~100  all variance is scene  -> effectively deterministic
                    ~0    all variance is policy -> protocol reruns disagree
                  Also says where to spend compute: a low value means extra
                  rollouts per state buy more precision than extra states.
 ═══════════════════════════════════════════════════════════════════════════
 ═══════════════════════════════════════════════════════════════════════════
  HOW TO READ THE NUMBERS

  1. WILSON vs PROTO. Wilson is YOUR uncertainty from n=500. Proto is a
     PAPER'S uncertainty from n=50. Proto is always wider, by roughly
     sqrt(500/50) ~ 3.2, and that gap is the whole study.

  2. COMPARE LIKE WITH LIKE. Papers report per-SUITE averages, so the honest
     comparison against published gains is the suite-mean band, not the
     per-task band. The per-task band is ~3x wider, and using it to argue
     about suite-level claims is overclaiming — a reviewer will catch it.

  3. HALVING A BAND COSTS 4x THE COMPUTE. Standard error goes like
     1/sqrt(n). fig3 shows this on your data; it is why protocol design
     matters more than buying GPU time.

  4. NEAR THE CEILING, BANDS SHRINK FOR A BORING REASON. Binomial variance
     is p(1-p), maximal at 50% and near zero at 99%. A policy at 98% shows
     narrow bands regardless of protocol. Never read a narrow band as
     evidence of a careful protocol without checking the rate.

  5. OVERLAPPING INTERVALS DO NOT MEAN "NO DIFFERENCE". Two 95% intervals
     can overlap while a paired test rejects. To compare two configurations,
     run the paired test on shared states (McNemar), not an eyeball
     comparison of error bars.

  6. THE DISAGREEMENT RATE IS THE QUOTABLE NUMBER. "Evaluate the same policy
     twice and the two numbers differ by >= 5 pp more than half the time"
     lands harder than any interval, and it is computed below.

  7. CHECK icc_scene FIRST. It tells you which regime you are in, and the
     headline claim is conditional on it. Low icc -> the protocol is not
     reproducible. High icc -> it is reproducible, but still an estimate
     from a small fixed set of scenes.
═══════════════════════════════════════════════════════════════════════════
"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, norm

B = 10_000        # resampling draws; MC error on a 2.5% endpoint ~ 1/sqrt(B)
SEED = 0
Z = 1.96          # 95% two-sided normal quantile

# Colourblind-safe: blue and orange rather than red and green.
FILL, DARK, ACCENT = "#8ab4d8", "#22475f", "#c8622d"

# Published numbers for this suite, for the marks on fig2. Fill in from your
# literature table; leave empty to omit. Values in percent.
PUBLISHED = {
    # "SmolVLA (paper)": 90.0,
    # "OpenVLA-OFT":     97.6,
}


class Tee:
    """Print to the terminal and keep a copy for summary.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s)
        self.lines.append(s)

    def save(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n")


# ── loading ──────────────────────────────────────────────────────────────────

def load(path):
    """Returns (last_header, DataFrame of episodes, n_error_records)."""
    header, rows, errors = None, [], 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("record") == "header":
            header = rec
        elif "success" in rec:
            rows.append(rec)
        elif "error" in rec:
            errors += 1
    if not rows:
        sys.exit(f"no episodes found in {path}")
    return header, pd.DataFrame(rows), errors


def grid(df, tasks, states, max_rep, say):
    """Outcomes left-compacted per cell, plus a per-cell count.

    Tolerates missing episodes: a cell with 9 of 10 repeats is a cell with
    n=9, and every statistic below reads its own n. Nothing is imputed.
    """
    if df.duplicated(["task", "state", "repeat"]).any():
        k = int(df.duplicated(["task", "state", "repeat"]).sum())
        sys.exit(f"{k} duplicate (task,state,repeat) rows — the log is corrupt")
    if df["suite"].nunique() > 1:
        sys.exit(f"multiple suites in one file: {sorted(df['suite'].unique())}")

    g = np.zeros((len(tasks), len(states), max_rep), dtype=np.int8)
    n = np.zeros((len(tasks), len(states)), dtype=np.int32)
    ti = {t: i for i, t in enumerate(tasks)}
    si = {s: i for i, s in enumerate(states)}
    for t, s, _r, ok in df[["task", "state", "repeat", "success"]].itertuples(index=False):
        i, j = ti[t], si[s]
        g[i, j, n[i, j]] = ok
        n[i, j] += 1

    if (n < 2).any():
        bad = [(tasks[i], states[j]) for i, j in zip(*np.where(n < 2))]
        sys.exit(f"cells with fewer than 2 repeats, cannot decompose: {bad}")
    if n.min() != n.max():
        say(f"  [note] {int((n < n.max()).sum())} of {n.size} cells have fewer than "
            f"{n.max()} repeats — handled per cell, nothing imputed")
    return g, n


# ── interval estimators ──────────────────────────────────────────────────────

def wilson(k, n, z=Z):
    """Correct near 0 and 1, where the textbook Wald interval is not."""
    if n == 0:
        return (np.nan, np.nan)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return (lo, hi)


# ── run-to-run variability (analytic) ───────────────────────────────────────

def protocol_sd(g_task, n_task):
    """SD of a one-rollout-per-state score. Unbiased; needs every n >= 2.

    Same estimator as analyze_plus.py: the within-state variance p_s(1 - p_s)
    is estimated by k_s(n_s - k_s)/(n_s(n_s - 1)), and the score averages S
    independent outcomes, so Var = sum_s p_s(1 - p_s) / S^2.
    """
    k = g_task.sum(axis=1)
    return float(np.sqrt((k * (n_task - k) / (n_task * (n_task - 1))).sum()) / len(n_task))


# ── resampling (descriptive extremes, state bootstrap and figure shapes only) ─

def protocol_band(g_task, n_task, rng, draws=B):
    """One rollout per state, as the published protocol does. Returns `draws` means.

    Drawing one of the n observed repeats understates the within-state variance
    by the factor 1 - 1/n, so the headline range uses protocol_sd instead.
    """
    ns = g_task.shape[0]
    pick = (rng.random((draws, ns)) * n_task[None, :]).astype(np.int64)
    return g_task[np.arange(ns)[None, :], pick].mean(axis=1)


def state_bootstrap_band(g_task, n_task, rng, draws=B):
    """Also resample which states — treats the shipped set as a sample."""
    ns = g_task.shape[0]
    which = rng.integers(0, ns, size=(draws, ns))
    pick = (rng.random((draws, ns)) * n_task[which]).astype(np.int64)
    return g_task[which, pick].mean(axis=1)


def decompose(g_task, n_task):
    """Split episode-level variance into scene difficulty and policy noise.

    Method of moments on a two-level nested design. The scene term can come
    out negative when true scene variance is near zero; that is a property of
    the estimator, so the raw value is reported beside the clamped one.
    """
    p_s = g_task.sum(axis=1) / n_task
    p_bar = g_task.sum() / n_task.sum()
    between = p_s.var(ddof=1)
    within = (p_s * (1 - p_s) / (n_task - 1)).mean()
    scene_raw = between - within
    scene = max(scene_raw, 0.0)
    total = p_bar * (1 - p_bar)
    return {
        "p_bar_pct": 100 * p_bar,
        "scene_var": scene,
        "scene_var_raw": scene_raw,
        "policy_var": max(total - scene, 0.0),
        "icc_scene_pct": 100 * scene / total if total > 0 else np.nan,
    }


# ── decision-relevant quantities ─────────────────────────────────────────────

def disagreement(sd, n_units, thresholds=(2, 5, 10)):
    """P(two independent standard runs of the SAME policy differ by >= x pp).

    The difference of two runs is ~ N(0, 2 SD^2). A score over n_units states
    moves in steps of 100/n_units pp, so each threshold gets a continuity
    correction of half a step.
    """
    out = {}
    for x in thresholds:
        edge = max(x - 50.0 / n_units, 0.0)
        out[x] = 0.0 if sd <= 0 else float(2 * norm.sf(edge / (100 * sd * np.sqrt(2))))
    return out


def mde_pp(sd, power=0.8, alpha=0.05):
    """Smallest true gap two single runs could detect, at the stated power:
    (z_{1-a/2} + z_{power}) * sqrt(2) * SD, in pp.
    """
    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.sqrt(2) * sd * 100


# ── tables ───────────────────────────────────────────────────────────────────

def band_row(label, k, nn, sd, n_units, once, draws, sb):
    """One per_task.csv row. `once` holds the repeat-0 outcomes (the standard run)."""
    p = k / nn
    wlo, whi = wilson(k, nn)
    clo, chi = clopper_pearson(k, nn)
    ok, on = int(once.sum()), len(once)
    olo, ohi = wilson(ok, on)
    slo, shi = np.percentile(sb, [2.5, 97.5])
    return {
        "task": label, "n": nn,
        "rate_pct": 100 * p,
        "proto_once_pct": 100 * ok / on if on else np.nan,
        "wilson_lo_pct": 100 * wlo, "wilson_hi_pct": 100 * whi,
        "cp_lo_pct": 100 * clo, "cp_hi_pct": 100 * chi,
        "proto_lo_pct": max(0.0, 100 * (p - Z * sd)),
        "proto_hi_pct": min(100.0, 100 * (p + Z * sd)),
        "proto_width_pp": 100 * 2 * Z * sd,
        "proto_min_pct": 100 * draws.min(), "proto_max_pct": 100 * draws.max(),
        "stateboot_width_pp": 100 * (shi - slo),
        "once_wilson_lo_pct": 100 * olo, "once_wilson_hi_pct": 100 * ohi,
        "proto_sd_pp": 100 * sd,
        "p_diff2_pct": 100 * disagreement(sd, n_units, (2,))[2],
        "mdd_pp": mde_pp(sd),
    }


def per_task_table(g, n, tasks, rng, df):
    """Per-task rows plus the suite row (task = "all")."""
    first = df[df["repeat"] == 0]
    rows, sds, bands, sbs = [], [], [], []
    for i, t in enumerate(tasks):
        sd = protocol_sd(g[i], n[i])
        band = protocol_band(g[i], n[i], rng)
        sb = state_bootstrap_band(g[i], n[i], rng)
        sds.append(sd)
        bands.append(band)
        sbs.append(sb)
        rows.append(band_row(t, int(g[i].sum()), int(n[i].sum()), sd, g.shape[1],
                             first.loc[first["task"] == t, "success"], band, sb))
    sd_suite = float(np.sqrt(np.sum(np.square(sds))) / len(tasks))
    rows.append(band_row("all", int(g.sum()), int(n.sum()), sd_suite, g.shape[0] * g.shape[1],
                         first["success"], np.mean(bands, axis=0), np.mean(sbs, axis=0)))
    return pd.DataFrame(rows)


def variance_table(g, n, tasks):
    rows = []
    for i, t in enumerate(tasks):
        d = decompose(g[i], n[i])
        d["task"] = t
        rows.append(d)
    cols = ["task", "p_bar_pct", "scene_var", "scene_var_raw",
            "policy_var", "icc_scene_pct"]
    vt = pd.DataFrame(rows)[cols]
    suite = {"task": "all", "p_bar_pct": 100 * g.sum() / n.sum()}
    suite.update({c: vt[c].mean() for c in cols[2:]})
    return pd.concat([vt, pd.DataFrame([suite])], ignore_index=True)


# ── figures ──────────────────────────────────────────────────────────────────

def fig_per_task(g, n, tasks, pt, rng, out):
    bands = [protocol_band(g[i], n[i], rng) * 100 for i in range(len(tasks))]
    fig, ax = plt.subplots(figsize=(1.0 * len(tasks) + 3, 4.6))
    for b in ax.violinplot(bands, showextrema=False, widths=0.8)["bodies"]:
        b.set_facecolor(FILL)
        b.set_alpha(0.75)
        b.set_edgecolor("none")
    x = np.arange(1, len(tasks) + 1)
    ax.vlines(x, pt["proto_lo_pct"], pt["proto_hi_pct"], color=DARK, lw=1.6, zorder=4,
              label="run-to-run range (analytic, 95%)")
    ax.scatter(x, pt["rate_pct"], color=ACCENT, zorder=5, s=28,
               label=f"point estimate (n\u2248{int(pt['n'].mean())} per task)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t}" for t in tasks])
    ax.set_ylabel("success rate (%)")
    ax.set_title("What a 50-episode evaluation would have reported\n"
                 f"violins: {B:,} resampled runs; lines: analytic range", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_suite_mean(g, n, rng, out, lo, hi):
    """Histogram of resampled suite means; the shaded range is the analytic one."""
    suite = np.stack([protocol_band(g[i], n[i], rng)
                      for i in range(g.shape[0])]).mean(axis=0) * 100
    point = g.sum() / n.sum() * 100
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.hist(suite, bins=60, color=FILL, edgecolor="none")
    ax.axvspan(lo, hi, color=DARK, alpha=0.12,
               label=f"95% band {lo:.1f}-{hi:.1f} ({hi - lo:.1f} pp)")
    ax.axvline(point, color=ACCENT, lw=2, label=f"full-pool estimate {point:.1f}%")
    for name, val in PUBLISHED.items():
        ax.axvline(val, color="#555", ls="--", lw=1.2)
        ax.text(val, ax.get_ylim()[1] * 0.96, f" {name}", rotation=90,
                va="top", fontsize=8, color="#555")
    ax.set_xlabel("reported suite mean (%)")
    ax.set_ylabel(f"draws (of {B:,})")
    ax.set_title("Suite mean under the 50-episode protocol", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_width_vs_n(g, n, out):
    """Analytic width of the suite range with r rollouts per state: SD / sqrt(r)."""
    reps = [1, 2, 5, 10, 20, 50]
    sd1 = np.sqrt(np.sum([protocol_sd(g[i], n[i]) ** 2 for i in range(g.shape[0])])) / g.shape[0]
    widths = [100 * 2 * Z * sd1 / np.sqrt(r) for r in reps]

    total = [r * g.shape[1] for r in reps]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(total, widths, "o-", color=DARK, lw=1.8)
    for x, y in zip(total, widths):
        ax.annotate(f"{y:.1f} pp", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(total)
    ax.set_xticklabels([str(t) for t in total])
    ax.set_xlabel("episodes per task")
    ax.set_ylabel("95% band width (pp)")
    ax.set_title("Halving the band costs four times the episodes", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_states(g, n, tasks, vt, out):
    ncol = 5
    nrow = int(np.ceil(len(tasks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.2 * nrow),
                             sharey=True, squeeze=False)
    for i, t in enumerate(tasks):
        ax = axes[i // ncol][i % ncol]
        p_s = np.sort(g[i].sum(axis=1) / n[i])[::-1] * 100
        ax.bar(range(len(p_s)), p_s, color=FILL, width=1.0)
        ax.axhline(g[i].sum() / n[i].sum() * 100, color=ACCENT, lw=1.2)
        icc = vt.loc[vt.task == t, "icc_scene_pct"].iloc[0]
        ax.set_title(f"T{t}   scene {icc:.0f}%", fontsize=9)
        ax.set_xticks([])
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(len(tasks), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("Success rate per initial state, sorted — flat means policy noise "
                 "dominates, steep means scene difficulty does", fontsize=10)
    fig.supylabel("success rate (%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_steps(df, out):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ok, no = df.loc[df.success == 1, "steps"], df.loc[df.success == 0, "steps"]
    bins = np.linspace(0, df["steps"].max(), 60)
    ax.hist(ok, bins=bins, color=FILL, alpha=0.9, label=f"success (n={len(ok)})")
    ax.hist(no, bins=bins, color=ACCENT, alpha=0.75, label=f"failure (n={len(no)})")
    ax.set_xlabel("steps")
    ax.set_ylabel("episodes")
    ax.set_title("Episode length — a spike at the horizon means timeouts", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────

def main(log_path, outdir=None):
    # By default, write alongside the log: evalrun puts each run in its own
    # folder, so the tables and figures belong in that same folder. Pass an
    # explicit directory to override.
    out = Path(log_path).parent if outdir is None else Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    say = Tee()
    rng = np.random.default_rng(SEED)

    header, df, n_err = load(log_path)
    tasks = sorted(df["task"].unique())
    states = sorted(df["state"].unique())
    max_rep = int(df.groupby(["task", "state"]).size().max())

    say(f"analyze.py — {Path(log_path).name}")
    say(f"  sha256 {hashlib.sha256(Path(log_path).read_bytes()).hexdigest()[:16]}  "
        f"seed {SEED}  draws {B:,}")
    if n_err:
        say(f"  [note] {n_err} error records in log — those episodes did not run")
    g, n = grid(df, tasks, states, max_rep, say)

    say(f"\n{df['suite'].iloc[0]}: {len(tasks)} tasks x {len(states)} states x up to "
        f"{max_rep} repeats = {int(n.sum())} episodes")
    if header:
        m, p = header.get("machine", {}), header.get("policy", {})
        say(f"  {m.get('gpu')} | torch {m.get('torch')} | overrides {p.get('overrides')} "
            f"| horizon {header.get('env', {}).get('horizon')}")

    table = per_task_table(g, n, tasks, rng, df)
    vtable = variance_table(g, n, tasks)
    table.round(4).to_csv(out / "per_task.csv", index=False)
    vtable.round(6).to_csv(out / "variance.csv", index=False)
    pt, sr = table.iloc[:-1], table.iloc[-1]          # task rows, suite row
    vt = vtable.iloc[:-1]

    say("\n-- per task --------------------------------------------------------")
    say(f"{'task':>5} {'pooled':>7} {'1 run':>7} {'Wilson (full pool)':>20} "
        f"{'run-to-run (95%)':>19} {'width':>8}")
    for _, r in pt.iterrows():
        say(f"{int(r.task):>5} {r.rate_pct:>6.1f}% {r.proto_once_pct:>6.1f}% "
            f"{r.wilson_lo_pct:>8.1f}-{r.wilson_hi_pct:<11.1f} "
            f"{r.proto_lo_pct:>8.1f}-{r.proto_hi_pct:<10.1f} "
            f"{r.proto_width_pp:>6.1f}pp")
    say("  pooled: every episode you ran.")
    say("  1 run:  repeat 0 at each state, one rollout per state. This is the")
    say("          number you would have published had you stopped after one pass.")
    say("  Wilson: where the true rate is, given the pooled episodes.")
    say("  Run-to-run: where a single 50-episode run lands when only the seed")
    say("          changes (analytic, rate +/- 1.96 SD). Always wider than Wilson.")

    sd_suite = sr.proto_sd_pp / 100
    pos = norm.cdf((sr.proto_once_pct - sr.rate_pct) / sr.proto_sd_pp) if sd_suite > 0 else 0.5
    say("\n-- suite mean ------------------------------------------------------")
    say(f"  full pool ({int(sr.n)} episodes)   {sr.rate_pct:.2f}%   "
        f"Wilson {sr.wilson_lo_pct:.2f}-{sr.wilson_hi_pct:.2f}")
    say(f"  standard run (repeat 0)        {sr.proto_once_pct:.2f}%   "
        f"Wilson {sr.once_wilson_lo_pct:.2f}-{sr.once_wilson_hi_pct:.2f}   "
        f"(sits at the {100 * pos:.0f}th percentile of the range)")
    say(f"  run-to-run range (analytic)    {sr.proto_lo_pct:.2f}-{sr.proto_hi_pct:.2f}   "
        f"({sr.proto_width_pp:.2f} pp wide, SD {sr.proto_sd_pp:.2f} pp)")
    say(f"  extremes over {B:,} draws      {sr.proto_min_pct:.2f}-"
        f"{sr.proto_max_pct:.2f}   (descriptive only, grows with draw count)")
    say("  Compare published gains against THIS range, not the per-task one —")
    say("  papers report suite averages, and the per-task range is ~3x wider.")

    say("\n-- can this protocol tell two policies apart? ----------------------")
    say("  Same policy evaluated twice: how often do the two numbers differ by")
    say(f"{'':26} {'>=2 pp':>9} {'>=5 pp':>9} {'>=10 pp':>9}")
    task_sd = pt.iloc[0].proto_sd_pp / 100
    for label, sd, units in [("one task (task %d)" % tasks[0], task_sd, g.shape[1]),
                             ("the suite mean", sd_suite, g.shape[0] * g.shape[1])]:
        d = disagreement(sd, units)
        say(f"  {label:24} {100 * d[2]:>8.0f}% {100 * d[5]:>8.0f}% "
            f"{100 * d[10]:>8.0f}%")
    say("\n  Smallest true gap detectable at 80% power, alpha=0.05:")
    say(f"    per task     {mde_pp(task_sd):>5.1f} pp")
    say(f"    suite mean   {mde_pp(sd_suite):>5.1f} pp")
    say("  Published improvements smaller than the suite-mean figure are not")
    say("  distinguishable from noise under this protocol.")

    say("\n-- where the variance lives ----------------------------------------")
    say(f"{'task':>5} {'mean':>7} {'scene_var':>11} {'policy_var':>12} "
        f"{'scene share':>13}")
    for _, r in vt.iterrows():
        flag = "  (raw < 0)" if r.scene_var_raw < 0 else ""
        say(f"{int(r.task):>5} {r.p_bar_pct:>6.1f}% {r.scene_var:>11.4f} "
            f"{r.policy_var:>12.4f} {r.icc_scene_pct:>11.1f}%{flag}")
    icc = vt["icc_scene_pct"].mean()
    say(f"\n  On average {icc:.0f}% of episode-outcome variance is which initial "
        f"state you")
    say(f"  got; the other {100 - icc:.0f}% is the policy's own stochasticity at a "
        f"fixed state.")
    if icc < 35:
        say("  -> Stochastic regime. The protocol is not reproducible: rerunning it")
        say("     unchanged gives a different number. Extra rollouts per state buy")
        say("     more precision than extra states would.")
    elif icc > 65:
        say("  -> Scene-dominated, close to deterministic. The protocol IS")
        say("     reproducible; the open question is whether these states represent")
        say("     the task — see stateboot_width_pp.")
    else:
        say("  -> Mixed regime. Report both bands; neither source dominates.")

    fig_per_task(g, n, tasks, pt, rng, out / "fig1_per_task.png")
    fig_suite_mean(g, n, rng, out / "fig2_suite_mean.png", sr.proto_lo_pct, sr.proto_hi_pct)
    fig_width_vs_n(g, n, out / "fig3_width_vs_n.png")
    fig_states(g, n, tasks, vt, out / "fig4_states.png")
    fig_steps(df, out / "fig5_steps.png")

    say(f"\nwrote summary.txt, 2 tables and 5 figures to {out}/")
    say("Units are in the column names: _pct (0-100), _pp (a difference), "
        "_var (squared fraction).")
    say.save(out / "summary.txt")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python analyze.py <log.jsonl> [outdir]")
    main(*sys.argv[1:])
