#!/usr/bin/env bash
# Convert a range of Ling-3.2-flash MoE layers to TFP6 as soon as each layer's source shards are on disk.
# Usage: moe_worker.sh FIRST LAST [PULL_FROM]
#   PULL_FROM: optional ssh host to copy finished shards from (the machine doing the download).
set -euo pipefail
first=$1 last=$2 pull=${3:-}
src=$HOME/models/Ling-3.2-flash          # source shards, filled by the download or by the pull below
hdr=$HOME/scratch/ling32-headers         # header-only copy of every shard plus the index and configs
mix=$HOME/scratch/ling32-mix-$first      # real shards where present, header-only copies elsewhere
out=$HOME/models/Ling-3.2-flash-TFQ6
conv=$HOME/.local/lib/tfq3/tfq6-moe-convert-cuda
mkdir -p "$src" "$out" "$mix"

shards_for() {  # the shards one layer's tensors live in
    python3 - "$hdr/model.safetensors.index.json" "$1" <<'PY'
import json, sys
wm = json.load(open(sys.argv[1]))["weight_map"]
p = f"model.layers.{sys.argv[2]}."
print(" ".join(sorted({f for n, f in wm.items() if n.startswith(p)})))
PY
}

for l in $(seq "$first" "$last"); do
    name=$(printf "moe_L%02d.tffp6" "$l")
    [ -f "$out/$name" ] && { echo "L$l done already"; continue; }
    need=$(shards_for "$l")
    all_present() { for f in $need; do [ -f "$src/$f" ] || return 1; done; }
    until all_present; do
        if [ -n "$pull" ]; then
            for f in $need; do
                [ -f "$src/$f" ] && continue
                ssh "$pull" "test -f models/Ling-3.2-flash/$f" && rsync -a "$pull:models/Ling-3.2-flash/$f" "$src/$f.part" && mv "$src/$f.part" "$src/$f"
            done
        fi
        all_present || sleep 60
    done
    for f in "$hdr"/*; do
        b=$(basename "$f")
        if [[ $b == *.safetensors ]] && [ -f "$src/$b" ]; then ln -sfn "$src/$b" "$mix/$b"; else ln -sfn "$f" "$mix/$b"; fi
    done
    s=$(date +%s)
    "$conv" --model "$mix" --out "$out" --layers "$l" "$l" --mode heat43525 --shared-bits 5 --quality fast --eq signs \
        > "$HOME/scratch/moe-L$l.log" 2>&1
    echo "L$l $(grep -o 'avg=[0-9.]* bpw' "$HOME/scratch/moe-L$l.log") $(( $(date +%s) - s ))s"
done
echo "worker $first-$last finished"
