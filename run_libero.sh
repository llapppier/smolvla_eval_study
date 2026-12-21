#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/libero_eval"
export MUJOCO_GL=egl
declare -A expected=([spatial]=5000 [object]=5000 [goal]=5000 [10]=5000)

for suite in spatial object goal 10; do
    cfg="eval_configs/libero_$suite.yaml"
    name="libero_${suite}"
    log="results/$name/$name.jsonl"
    python shard.py <(sed 's|^output: new_runs$|output: results|' "$cfg") 4

    # shard.py can return success even when a worker failed.
    if [[ $(grep -c '"success":' "$log") != "${expected[$suite]}" ]]; then
        echo "Incomplete $name. Check .evalcache/$name/ and rerun." >&2
        exit 1
    fi

    # Refresh only this log's entry for make_figures_tables.py.
    digest=$(sha256sum "$log" | cut -d' ' -f1)
    sed -i "\|  ./libero_eval/$log$|s/^[0-9a-f]\{64\}/$digest/" ../SHA256SUMS
done
