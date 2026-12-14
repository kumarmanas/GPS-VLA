#!/usr/bin/env bash
# Turn collected rounds (scripts/collect_generated_data.sh) into one training root with the layout of
# data/robomme_preprocessed_data: samples and SigLIP features, the 4-token learned features and the episode map.
#
#   ROUNDS="demos_r1" OUT=demos_r1 EPISODE_OFFSET=3000 scripts/build_generated_root.sh
#
# Required: ROUNDS (space-separated round folders under RAW), OUT (root name), EPISODE_OFFSET (first episode id;
#           ids must not overlap with the 1,600 benchmark demonstrations or with another root).
# Optional: RAW (default data/generated_raw), DEST (default data/generated), TASKS (comma-separated subset),
#           MAX_EPISODES, COMPRESSOR (default runs/token_compressor/latest.pt),
#           POLICY_PYTHON / SIM_PYTHON (default "uv run python" / "python").
# Output: <DEST>/<OUT> (training root) and <RAW>/<OUT>_merged (its raw H5 files, needed by scripts/build_records.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${ROUNDS:?Set ROUNDS}" "${OUT:?Set OUT}" "${EPISODE_OFFSET:?Set EPISODE_OFFSET}"
RAW="${RAW:-data/generated_raw}"
root="${DEST:-data/generated}/${OUT}"
raw="${RAW}/${OUT}_merged"
read -r -a policy_python <<<"${POLICY_PYTHON:-uv run python}"
read -r -a sim_python <<<"${SIM_PYTHON:-python}"
export PYTHONPATH="${PWD}/src:${PWD}/packages/openpi-client/src:${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONHASHSEED=0
[[ -e "$root" || -e "$raw" ]] && { echo "Refusing to overwrite ${root} / ${raw}" >&2; exit 1; }
rounds=()
for r in $ROUNDS; do rounds+=("${RAW}/${r}"); done

echo "== merge rounds: ${rounds[*]}"
"${sim_python[@]}" scripts/merge_correction_rounds.py --rounds "${rounds[@]}" --output "$raw" ${TASKS:+--tasks "$TASKS"}

echo "== samples and SigLIP features (episode ids from ${EPISODE_OFFSET})"
"${policy_python[@]}" scripts/build_dataset.py --raw_data_path "$raw" --preprocessed_data_path "$root" \
  --episode_offset "$EPISODE_OFFSET" ${MAX_EPISODES:+--max_episodes "$MAX_EPISODES"}

echo "== learned features"
"${policy_python[@]}" scripts/precompute_token_compressor.py --dataset-path "$root" \
  --checkpoint "${COMPRESSOR:-runs/token_compressor/latest.pt}" \
  --output-root "${root}/learned_features/token_compressor_v1_uniform4" --output-tokens 4 --batch-size 256 --num-workers 8

cat "${root}/meta/stats.json"
echo "DONE ${root} (raw files: ${raw}). Next: scripts/build_records.sh"
