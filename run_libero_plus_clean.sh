#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/libero_plus_eval"
export MUJOCO_GL=egl
declare -A expected=([spatial]=7206 [object]=7554 [goal]=7773 [10]=7557)

for suite in spatial object goal 10; do
    cfg="eval_configs/clean/liberoplus_$suite.yaml"
    name="liberoplus_${suite}_clean_stride_1"
    log="results/clean/$name/$name.jsonl"
    python shard.py "$cfg" 4

    # shard.py can return success even when a worker failed.
    if [[ $(grep -c '"success":' "$log") != "${expected[$suite]}" ]]; then
        echo "Incomplete $name. Check .evalcache/$name/ and rerun." >&2
        exit 1
    fi

    # Refresh only this log's entry for make_figures_tables.py.
    digest=$(sha256sum "$log" | cut -d' ' -f1)
    sed -i "\|  ./libero_plus_eval/$log$|s/^[0-9a-f]\{64\}/$digest/" ../SHA256SUMS
done
