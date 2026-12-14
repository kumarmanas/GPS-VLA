#!/usr/bin/env bash
# Symbolic records for training: runs the rule-based Writer over recorded episodes and stores its memory at
# every step in one cache (.npz) that the dataloader reads.
#
#   scripts/build_records.sh <output.npz> <root>=<raw dir> [<root>=<raw dir> ...]
#
#   # benchmark demonstrations only (1x); the default cache location of the model yamls
#   scripts/build_records.sh data/robomme_preprocessed_data/records/memory.npz \
#       data/robomme_preprocessed_data=data/robomme_data_h5
#
#   # benchmark demonstrations + generated data (2.2x): one combined cache, then
#   #   export GPS_VLA_RECORDS=$PWD/data/records/memory_combined.npz
#   scripts/build_records.sh data/records/memory_combined.npz \
#       data/robomme_preprocessed_data=data/robomme_data_h5 \
#       data/generated/corrections_r1b=data/generated_raw/corrections_r1b ...
#
# <root> is a preprocessed data root (scripts/build_dataset.py) with meta/episodes.json; <raw dir> holds its
# record_dataset_<Task>.h5 files. Episode ids must be unique across roots (build_dataset.py --episode_offset).
# Per root it writes <root>/annotations/ and <root>/records/writer_stream.jsonl (kept if they exist).
# The Writer sees only what the policy sees at test time: front image, end-effector pose, gripper opening,
# camera extrinsic and the instruction. The annotations supply the instruction text and a timeline check.
# SIM_PYTHON: interpreter of the simulator environment (default "python"); WORKERS (default 8).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out="${1:?Usage: scripts/build_records.sh <output.npz> <root>=<raw dir> [...]}"; shift
[[ $# -ge 1 ]] || { echo "Give at least one <root>=<raw dir> pair" >&2; exit 2; }
[[ -e "$out" ]] && { echo "Cache exists: $out" >&2; exit 1; }
read -r -a py <<<"${SIM_PYTHON:-python}"
workers="${WORKERS:-8}"
export PYTHONPATH="${PWD}/src:${PWD}/packages/openpi-client/src:${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONHASHSEED=0

streams=(); maps=()
for pair in "$@"; do
  root="${pair%%=*}"; raw="${pair#*=}"
  [[ -f "${root}/meta/episodes.json" ]] || { echo "Missing ${root}/meta/episodes.json (scripts/build_episode_map.py)" >&2; exit 1; }
  if [[ ! -d "${root}/annotations" ]]; then
    "${py[@]}" scripts/extract_annotations.py --raw "$raw" --output "${root}/annotations" --workers "$workers" --allow-partial
  fi
  if [[ ! -f "${root}/records/writer_stream.jsonl" ]]; then
    "${py[@]}" scripts/write_records_stream.py --episodes "${root}/meta/episodes.json" --annotations "${root}/annotations" \
      --raw "$raw" --scene --workers "$workers" --output "${root}/records/writer_stream.jsonl"
  fi
  streams+=("${root}/records/writer_stream.jsonl"); maps+=("${root}/meta/episodes.json")
done

mkdir -p "$(dirname "$out")"
stem="${out%.npz}"
cat "${streams[@]}" > "${stem}.writer_stream.jsonl"
"${py[@]}" - "${stem}.episodes.json" "${maps[@]}" <<'PY'
import json, sys
out, parts = sys.argv[1], [json.load(open(p)) for p in sys.argv[2:]]
ids = [e["episode"] for part in parts for e in part]
assert len(ids) == len(set(ids)), "episode ids collide across roots"
json.dump([e for part in parts for e in part], open(out, "w"), indent=1)
print({"roots": len(parts), "episodes": len(ids), "per_root": [len(p) for p in parts]})
PY
"${py[@]}" scripts/build_records_cache.py --writer "${stem}.writer_stream.jsonl" --episodes "${stem}.episodes.json" --output "$out"
