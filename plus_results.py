"""Combine the two directions of Plus analysis without reversing the paired contrast."""
import pandas as pd
import numpy as np

KEY = ["suite", "category"]
LABELS = ("B_benchmark_", "C_metadata_removed_")
PAIRS = {"n_pairs":"paired_episodes", "a_only":"B_only_successes","b_only":"C_only_successes",
         "rate_a_pct":"paired_B_pct","rate_b_pct":"paired_C_pct",
         "diff_pp":"paired_C_minus_B_pp","diff_lo_pp":"paired_ci95_low_pp",
         "diff_hi_pp":"paired_ci95_high_pp","mcnemar_p":"unclustered_mcnemar_p"}


def combine(benchmark, clean, dest):
    frames = []
    for directory, label in zip((benchmark, clean), LABELS):
        cells = pd.read_csv(directory/"cells.csv").set_index(KEY)
        repeats = pd.read_csv(directory/"protocol.csv").pivot(
            index=KEY, columns="repeat", values="rate_pct").add_prefix("repeat_").add_suffix("_pct")
        baseline = pd.read_csv(directory/"drop_vs_libero.csv").set_index(KEY)
        frame = cells.join(repeats).join(baseline.drop(columns="perturbed_pct"))
        frames.append(frame.add_prefix(label))
    if not frames[0].index.equals(frames[1].index) or len(frames[0]) != 40:
        raise ValueError("Expected 40 matching suite/category rows")
    merged = frames[0].join(frames[1], validate="one_to_one")
    for name in ["n_variants","n_episodes","original_pct","original_state0_pct"]:
        v, w = [merged.pop(label+name) for label in LABELS]
        if not v.equals(w):
            raise ValueError(f"Plus conditions disagree on {name}")
        merged[name] = v
    merged = merged.rename(columns={"original_pct":"A_weighted_pct",
                                    "original_state0_pct":"A_weighted_state0_pct"})
    paired = pd.read_csv(benchmark/"paired.csv").rename(columns=PAIRS).assign(suite="Avg")
    merged = merged.join(paired.set_index(KEY), validate="one_to_one")
    if merged.paired_episodes.count()!=8 or merged.loc[("Avg","Total"),"paired_episodes"]!=30090:
        raise ValueError("Incomplete paired analysis")
    merged["C_minus_B_pp"] = (merged[LABELS[1]+"rate_pct"]-merged[LABELS[0]+"rate_pct"]).round(4)
    mask = merged.paired_episodes.notna()
    if not np.allclose(merged.loc[mask,"C_minus_B_pp"], merged.loc[mask,"paired_C_minus_B_pp"],atol=0.00012):
        raise ValueError("Paired comparison direction mismatch")
    merged.loc[mask,"C_minus_B_pp"] = merged.loc[mask,"paired_C_minus_B_pp"]
    first = ["n_variants","n_episodes", *(p+"rate_pct" for p in LABELS),"C_minus_B_pp",
             *(p+"std_rate_pct" for p in LABELS),"A_weighted_pct",LABELS[1]+"drop_pp",
             "paired_ci95_low_pp","paired_ci95_high_pp","B_only_successes","C_only_successes"]
    merged = merged[first + [c for c in merged if c not in first]].reset_index()
    for name in ["paired_episodes","B_only_successes","C_only_successes"]:
        merged[name] = merged[name].astype("Int64")
    merged["suite"] = merged.suite.replace({"Avg":"All suites","libero_10":"Long",
         "libero_spatial":"Spatial","libero_goal":"Goal","libero_object":"Object"})
    merged.to_csv(dest,index=False)


def read(path):
    full = pd.read_csv(path)
    full["suite"] = full.suite.replace({"All suites":"Avg","Long":"libero_10",
        "Spatial":"libero_spatial","Goal":"libero_goal","Object":"libero_object"})
    frames = []
    for label in LABELS:
        cols = [c for c in full if c.startswith(label)]
        frames.append(full[KEY+["n_variants","n_episodes"]+cols].rename(
            columns={c:c[len(label):] for c in cols}))
    paired = full[full.suite=="Avg"].set_index("category").rename(columns={v:k for k,v in PAIRS.items()})
    return *frames, paired
