#!/usr/bin/env python3
"""
analyze_plus.py — LIBERO-plus tables, figures and report from evalrun_plus.py logs.

    python analyze_plus.py results/lp_spatial/lp_spatial.jsonl results/lp_object/... \
        [--baseline results/study_01_spatial/study_01_spatial.jsonl ...] \
        [--paired  results/lp_spatial_clean/lp_spatial_clean.jsonl ...] \
        [--out results/liberoplus_summary]

Pass one log per suite. --baseline takes Study 1 (vanilla LIBERO) logs, matched
by suite. --paired takes a second LIBERO-plus run of the same variants under a
different configuration (instruction mode, n_action_steps, ...), matched by
(suite, variant, repeat) — the seed makes that an episode-for-episode pairing.

Estimators are imported from analyze.py so both studies use the same code.
═══════════════════════════════════════════════════════════════════════════
  WHAT CHANGES FROM analyze.py

  The unit is a VARIANT, not an initial state. Every (suite, category) cell is
  a set of variants, each run `repeats` times. So:
      scene variance   -> between-variant variance (which perturbation you got)
      policy variance  -> within-variant variance (flow noise at a fixed variant)
  and the published protocol is one rollout per variant.

  PROTOCOL BAND IS ANALYTIC HERE, NOT RESAMPLED.
  Resampling one of n observed repeats per unit understates the protocol
  variance by a factor (1 - 1/n): E[p̂(1-p̂)] = p(1-p)(1-1/n). At n = 10 that is
  a 5% narrow band; at the n = 2 or 3 affordable on LIBERO-plus it would be
  29% / 18% narrow. This script uses the unbiased per-variant estimate
  k(n-k) / (n(n-1)) instead, and a normal band — safe with hundreds of
  variants per cell. It needs repeats >= 2; with repeats = 1 only point
  estimates and Wilson intervals are reported.

  AVERAGING. "Avg" rows and "Total" columns pool variants (variant-weighted),
  not means of suite or category means. Published tables do not say which
  they used; with unequal cell sizes the two differ by up to ~1 pp.
═══════════════════════════════════════════════════════════════════════════
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analyze import ACCENT, DARK, FILL, SEED, Z, Tee, decompose, load, wilson

B_BOOT = 2000
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SHORT = {"libero_spatial": "Spatial", "libero_object": "Object",
         "libero_goal": "Goal", "libero_10": "Long"}
CATS = ["Camera Viewpoints", "Robot Initial States", "Language Instructions",
        "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout"]
CAT_SHORT = dict(zip(CATS, ["Camera", "Robot", "Language", "Light",
                            "Background", "Noise", "Layout"]))


# ── loading ──────────────────────────────────────────────────────────────────

def load_many(paths, say, need_plus=True):
    headers, frames, errors = [], [], 0
    for p in paths:
        h, df, e = load(p)
        if need_plus and not (h or {}).get("benchmark", {}).get("name") == "libero_plus":
            raise SystemExit(f"{p} has no LIBERO-plus header — is it an evalrun_plus.py log?")
        headers.append(h)
        frames.append(df)
        errors += e
        say(f"  {Path(p).name}  sha256 "
            f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]}  {len(df)} episodes")
    df = pd.concat(frames, ignore_index=True)
    key = ["suite", "task", "state", "repeat"]
    if df.duplicated(key).any():
        raise SystemExit(f"{int(df.duplicated(key).sum())} duplicate {key} rows")
    return headers, df, errors


def check_headers(headers, say):
    """Runs being pooled must share the policy, determinism and instruction mode."""
    def sig(h):
        return json.dumps({"resolved": h["policy"]["resolved"],
                           "determinism": h["determinism"],
                           "instruction": h["benchmark"]["instruction"]}, sort_keys=True)
    if len({sig(h) for h in headers}) > 1:
        say("  [warn] logs disagree on policy config, determinism or instruction mode "
            "— they are not one experiment and should not be pooled")


# ── estimators ───────────────────────────────────────────────────────────────

def cell_matrix(d):
    """Outcomes as (variants, max_repeats), left-compacted, plus per-variant n."""
    grp = d.groupby("task")["success"].apply(list)
    n = grp.apply(len).to_numpy()
    g = np.zeros((len(grp), n.max()), dtype=np.int8)
    for i, xs in enumerate(grp):
        g[i, :len(xs)] = xs
    return g, n


def protocol_sd(g, n):
    """SD of a one-rollout-per-variant mean. Unbiased; needs every n >= 2."""
    k = g.sum(axis=1)
    return np.sqrt((k * (n - k) / (n * (n - 1))).sum()) / len(n)


def summarize(d):
    g, n = cell_matrix(d)
    k, N = int(g.sum()), int(n.sum())
    lo, hi = wilson(k, N)
    row = {"n_variants": len(n), "n_episodes": N, "rate_pct": 100 * k / N,
           "wilson_lo_pct": 100 * lo, "wilson_hi_pct": 100 * hi}
    if n.min() >= 2:
        sd = protocol_sd(g, n)
        row.update({"proto_lo_pct": max(0.0, 100 * (k / N - Z * sd)),
                    "proto_hi_pct": min(100.0, 100 * (k / N + Z * sd)),
                    "proto_width_pp": 100 * 2 * Z * sd})
        dec = decompose(g, n)
        row.update({"icc_scene_pct": dec["icc_scene_pct"],
                    "scene_var_raw": dec["scene_var_raw"]})
    return row


def cells(df):
    """Every (suite, category) cell plus the pooled Avg row and Total column."""
    rows = []
    for suite in SUITES + ["Avg"]:
        ds = df if suite == "Avg" else df[df.suite == suite]
        if ds.empty:
            continue
        for cat in CATS + ["Total"]:
            d = ds if cat == "Total" else ds[ds.category == cat]
            if d.empty:
                continue
            # Variant ids repeat across suites, so key cells by (suite, task).
            d = d.assign(task=d.suite + ":" + d.task.astype(str))
            rows.append({"suite": suite, "category": cat, **summarize(d)})
    return pd.DataFrame(rows)


def baseline_drop(df, base, rng):
    """Perturbed minus unperturbed success, matched on base-task composition.

    Each category draws its variants unevenly from the 10 base tasks, so a raw
    difference would mix robustness with task difficulty. The baseline for a
    cell is each base task's Study 1 rate, weighted by that task's share of the
    cell's variants. CI: bootstrap variants within base task (LIBERO-plus) and
    episodes within base task (Study 1), independently.
    """
    rows = []
    for suite in SUITES:
        dp, db = df[df.suite == suite], base[base.suite == suite]
        if dp.empty or db.empty:
            continue
        b_eps = {t: x.to_numpy() for t, x in db.groupby("task")["success"]}
        b_eps0 = {t: x.to_numpy() for t, x in db[db.state == 0].groupby("task")["success"]}
        for cat in CATS + ["Total"]:
            d = dp if cat == "Total" else dp[dp.category == cat]
            if d.empty:
                continue
            per_var = d.groupby(["base_task", "task"])["success"].mean()
            tasks = sorted(per_var.index.get_level_values(0).unique())
            if any(t not in b_eps for t in tasks):
                continue
            w = np.array([(per_var.loc[t].size) for t in tasks], float)
            w /= w.sum()
            pert = np.array([per_var.loc[t].mean() for t in tasks])
            orig = np.array([b_eps[t].mean() for t in tasks])
            orig0 = np.array([b_eps0[t].mean() if t in b_eps0 else np.nan for t in tasks])
            point = float(w @ (pert - orig))

            def boot_means(arr):
                return arr[rng.integers(0, arr.size, size=(B_BOOT, arr.size))].mean(axis=1)
            boots = sum(wi * (boot_means(per_var.loc[t].to_numpy()) - boot_means(b_eps[t]))
                        for wi, t in zip(w, tasks))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"suite": suite, "category": cat,
                         "original_pct": 100 * float(w @ orig),
                         "original_state0_pct": 100 * float(w @ orig0),
                         "perturbed_pct": 100 * float(w @ pert),
                         "drop_pp": 100 * point, "drop_lo_pp": 100 * lo, "drop_hi_pp": 100 * hi})
    return pd.DataFrame(rows)


def paired_compare(df_a, df_b, rng):
    """Same variants, same repeats, same seeds — different configuration."""
    key = ["suite", "task", "repeat"]
    m = df_a.merge(df_b[key + ["success"]], on=key, suffixes=("_a", "_b"))
    rows = []
    for cat in CATS + ["Total"]:
        d = m if cat == "Total" else m[m.category == cat]
        if d.empty:
            continue
        b01 = int(((d.success_a == 0) & (d.success_b == 1)).sum())
        b10 = int(((d.success_a == 1) & (d.success_b == 0)).sum())
        p = binomtest(b01, b01 + b10).pvalue if b01 + b10 else 1.0
        # Cluster bootstrap over variants: repeats of one variant are not independent.
        diff = (d.success_b - d.success_a).groupby([d.suite, d.task]).agg(["sum", "size"])
        s, z = diff["sum"].to_numpy(), diff["size"].to_numpy()
        idx = rng.integers(0, len(s), size=(B_BOOT, len(s)))
        boots = s[idx].sum(axis=1) / z[idx].sum(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"category": cat, "n_pairs": len(d),
                     "rate_a_pct": 100 * d.success_a.mean(), "rate_b_pct": 100 * d.success_b.mean(),
                     "diff_pp": 100 * (d.success_b.mean() - d.success_a.mean()),
                     "diff_lo_pp": 100 * lo, "diff_hi_pp": 100 * hi,
                     "a_only": b10, "b_only": b01, "mcnemar_p": p})
    return pd.DataFrame(rows), len(m)


def robot_audit(df):
    """Do robot-initial-state variants start the arm somewhere else?

    Within a base task, every non-robot, non-layout variant starts from the same
    state 0, so their step-1 end-effector positions should coincide. Robot
    variants should not. Median distance to that reference, in millimetres.
    """
    if "state0" not in df:
        return None
    d = df[df.state0.notna()].copy()
    if d.empty:
        return None
    d["eef"] = d.state0.apply(lambda s: np.asarray(s[:3], float))
    out = {}
    for cat in ["Robot Initial States", "Camera Viewpoints", "Light Conditions"]:
        dist = []
        for (suite, bt), grp in d.groupby(["suite", "base_task"]):
            ref = grp[~grp.category.isin(["Robot Initial States", "Objects Layout"])]
            if ref.empty:
                continue
            r = np.median(np.stack(ref.eef.to_numpy()), axis=0)
            dist += [1000 * np.linalg.norm(e - r) for e in grp[grp.category == cat].eef]
        if dist:
            out[cat] = float(np.median(dist))
    return out


# ── figures ──────────────────────────────────────────────────────────────────

def fig_categories(ct, drop, out):
    avg = ct[(ct.suite == "Avg") & (ct.category.isin(CATS))].set_index("category").loc[
        [c for c in CATS if c in set(ct.category)]]
    x = np.arange(len(avg))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(x, avg.rate_pct, color=FILL, width=0.62, label="full-pool estimate")
    if "proto_lo_pct" in avg:
        ax.vlines(x, avg.proto_lo_pct, avg.proto_hi_pct, color=DARK, lw=2.2,
                  label="95% band of a one-rollout-per-variant evaluation")
    if drop is not None and not drop.empty:
        tot = drop[drop.category == "Total"]
        if not tot.empty:
            ax.axhline(tot.original_pct.mean(), color=ACCENT, ls="--", lw=1.4,
                       label="unperturbed LIBERO (Study 1, mean of suites)")
    ax.set_xticks(x)
    ax.set_xticklabels([CAT_SHORT[c] for c in avg.index])
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("LIBERO-plus success by perturbation dimension, pooled over suites", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_difficulty(df, out):
    d = df[df.difficulty.notna()]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for j, cat in enumerate([c for c in CATS if c in set(d.category)]):
        dc = d[d.category == cat].groupby("difficulty")["success"].agg(["sum", "size"])
        lv = dc.index.to_numpy(float) + (j - 3) * 0.05
        r = 100 * dc["sum"] / dc["size"]
        ci = np.array([wilson(k, n) for k, n in zip(dc["sum"], dc["size"])]) * 100
        # clip: at k = 0 or k = n the Wilson bound and the point estimate can
        # differ by a float rounding error, which errorbar rejects as negative
        lo_err = np.clip(r - ci[:, 0], 0, None)
        hi_err = np.clip(ci[:, 1] - r, 0, None)
        ax.errorbar(lv, r, yerr=[lo_err, hi_err], marker="o", ms=4,
                    lw=1.3, capsize=2, label=CAT_SHORT[cat])
    ax.set_xlabel("difficulty level (as shipped)")
    ax.set_ylabel("success rate (%)")
    ax.set_title("Success vs perturbation difficulty (Wilson 95%)", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────

def fmt_table(ct, value, say):
    cols = [c for c in CATS + ["Total"] if c in set(ct.category)]
    say(f"{'':9}" + "".join(f"{CAT_SHORT.get(c, c):>11}" for c in cols))
    for suite in [s for s in SUITES + ["Avg"] if s in set(ct.suite)]:
        r = ct[ct.suite == suite].set_index("category")
        cells_ = "".join(f"{r.loc[c, value]:>11.1f}" if c in r.index and
                         pd.notna(r.loc[c, value]) else f"{'-':>11}" for c in cols)
        say(f"{SHORT.get(suite, suite):9}{cells_}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--baseline", nargs="*", default=[])
    ap.add_argument("--paired", nargs="*", default=[])
    ap.add_argument("--out", default="results/liberoplus_summary")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    say = Tee()
    rng = np.random.default_rng(SEED)

    say("analyze_plus.py")
    headers, df, n_err = load_many(args.logs, say)
    check_headers(headers, say)
    h = headers[0]
    say(f"  instruction={h['benchmark']['instruction']} | libero_plus "
        f"{(h['benchmark'].get('libero_plus_sha') or '?')[:7]} | lerobot "
        f"{h['benchmark'].get('lerobot')} | overrides {h['policy']['overrides']}")
    if n_err:
        say(f"  [note] {n_err} error records — those episodes did not run")
    reps = df.groupby(["suite", "task"]).size()
    say(f"  {len(reps)} variants, {len(df)} episodes, repeats per variant "
        f"{reps.min()}-{reps.max()}")
    if reps.min() < 2:
        say("  [note] some variants have 1 repeat: protocol bands and the variance "
            "split are skipped for any cell containing them")

    ct = cells(df)

    say("\n-- success rate (%), full pool — same layout as the LIBERO-plus table --")
    fmt_table(ct, "rate_pct", say)
    if "proto_width_pp" in ct:
        say("\n-- width (pp) of the 95% band a one-rollout-per-variant run would have --")
        fmt_table(ct, "proto_width_pp", say)
        say("\n-- scene share of outcome variance (%): which variant vs flow noise --")
        fmt_table(ct, "icc_scene_pct", say)
        say("  Study 1 on vanilla LIBERO pooled ~10% scene / ~90% policy.")

    # Standard protocol: one rollout per variant. Repeat 0 alone is exactly the
    # published LIBERO-plus protocol, and every other repeat index is another
    # independent run of it — so the spread across repeats is the protocol's
    # run-to-run variation, observed rather than modelled.
    runs = {r: cells(df[df.repeat == r]) for r in sorted(df.repeat.unique())}
    pd.concat([c.assign(repeat=r) for r, c in runs.items()]).round(4).to_csv(
        out / "protocol.csv", index=False)
    std = runs[0][["suite", "category", "n_variants", "rate_pct",
                   "wilson_lo_pct", "wilson_hi_pct"]].rename(columns={
        "n_variants": "std_n_variants", "rate_pct": "std_rate_pct",
        "wilson_lo_pct": "std_wilson_lo_pct", "wilson_hi_pct": "std_wilson_hi_pct"})
    ct.merge(std, on=["suite", "category"], how="left").round(4).to_csv(
        out / "cells.csv", index=False)
    say("\n-- standard protocol: repeat 0 only, one rollout per variant ---------")
    say("   (the number to compare with the LIBERO-plus leaderboard)")
    fmt_table(runs[0], "rate_pct", say)
    if len(runs) > 1:
        say("\n-- Total as separate protocol runs: one column per repeat index -----")
        say(f"{'':9}" + "".join(f"{'run ' + str(r):>9}" for r in runs)
            + f"{'pooled':>9}{'max gap':>9}")
        for suite in [x for x in SUITES + ["Avg"] if x in set(ct.suite)]:
            vals = [c[(c.suite == suite) & (c.category == "Total")].rate_pct.iloc[0]
                    for c in runs.values()]
            pooled = ct[(ct.suite == suite) & (ct.category == "Total")].rate_pct.iloc[0]
            say(f"{SHORT.get(suite, suite):9}" + "".join(f"{v:>9.1f}" for v in vals)
                + f"{pooled:>9.1f}{max(vals) - min(vals):>9.1f}")
        say("  Each run is a faithful one-rollout-per-variant evaluation of the same")
        say("  model. The gap between them is what a single published number hides.")

    drop = None
    if args.baseline:
        say("\n-- against unperturbed LIBERO (Study 1) ----------------------------")
        _, base, _ = load_many(args.baseline, say, need_plus=False)
        drop = baseline_drop(df, base, rng)
        drop.round(4).to_csv(out / "drop_vs_libero.csv", index=False)
        say(f"{'':9}{'category':>12}{'original':>10}{'state 0':>9}{'perturbed':>11}"
            f"{'drop (95% CI)':>24}")
        for _, r in drop.iterrows():
            say(f"{SHORT[r.suite]:9}{CAT_SHORT.get(r.category, r.category):>12}"
                f"{r.original_pct:>9.1f}%{r.original_state0_pct:>8.1f}%"
                f"{r.perturbed_pct:>10.1f}%   {r.drop_pp:>+6.1f} ({r.drop_lo_pp:+.1f}, "
                f"{r.drop_hi_pp:+.1f})")
        say("  original = Study 1 over all states, weighted to each cell's base-task mix;")
        say("  state 0 = the same, using only initial state 0, which is where the")
        say("  perturbed variants start.")

    if args.paired:
        say("\n-- paired comparison: A = logs, B = --paired ---------------------")
        hb, df_b, _ = load_many(args.paired, say)
        say(f"  A instruction={h['benchmark']['instruction']}  "
            f"B instruction={hb[0]['benchmark']['instruction']}")
        pc, n_pairs = paired_compare(df, df_b, rng)
        pc.round(5).to_csv(out / "paired.csv", index=False)
        say(f"  {n_pairs} matched episodes")
        say(f"{'category':>12}{'A':>8}{'B':>8}{'B-A (95% CI)':>24}{'A only':>8}"
            f"{'B only':>8}{'McNemar p':>11}")
        for _, r in pc.iterrows():
            say(f"{CAT_SHORT.get(r.category, r.category):>12}{r.rate_a_pct:>7.1f}%"
                f"{r.rate_b_pct:>7.1f}%   {r.diff_pp:>+6.1f} ({r.diff_lo_pp:+.1f}, "
                f"{r.diff_hi_pp:+.1f}){r.a_only:>8}{r.b_only:>8}{r.mcnemar_p:>11.2g}")
        say("  CI: variant-cluster bootstrap (use this). McNemar treats repeats of one")
        say("  variant as independent pairs, so it is exact only at repeats = 1.")

    audit = robot_audit(df)
    if audit:
        say("\n-- robot initial state audit: median step-1 eef offset (mm) ---------")
        for cat, mm in audit.items():
            say(f"  {CAT_SHORT[cat]:>10}  {mm:6.1f} mm")
        say("  Robot should be clearly non-zero and the others ~0. If Robot is ~0,")
        say("  the perturbation is being overwritten by the pinned initial state.")

    fig_categories(ct, drop, out / "fig1_categories.png")
    fig_difficulty(df, out / "fig2_difficulty.png")
    say(f"\nwrote summary.txt, cells.csv, protocol.csv"
        + (", drop_vs_libero.csv" if drop is not None else "")
        + (", paired.csv" if args.paired else "") + f" and 2 figures to {out}/")
    say.save(out / "summary.txt")


if __name__ == "__main__":
    main()