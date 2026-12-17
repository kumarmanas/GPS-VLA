#!/usr/bin/env bash
# Closed-loop evaluation of one checkpoint on RoboMME (or RoboMME-Plus): starts the policy server, runs the
# simulator client against it, and writes <OUT>/<NAME>/ckpt<step>/seed<SEED>/progress.json.
#
#   CKPT=runs/ckpts/gps_vla/<exp>/109999 NAME=gps_vla-s7 SEED=7 scripts/eval.sh
#
# Required
#   CKPT      checkpoint step directory (contains params/ and assets/)
#   NAME      label of this run; use a new one per shard and whenever the code changes
# Optional
#   CONFIG    training config name                       (default gps_vla)
#   YAML      serving yaml in src/mme_vla_suite/models/config/robomme   (default gps-vla-eval.yaml)
#   SPLIT     train | val | test | ood_test              (default test; ood_test needs a benchmark revision with it)
#   SEED      evaluation seed                            (default 7; the paper uses 7, 17, 27)
#   TASKS     comma-separated task subset                (default all 16)
#   EPISODES  comma-separated episode ids                (default all 50)
#   BENCHMARK robomme | plus                             (default robomme)
#   OUT       result root                                (default runs/evaluation, or runs/evaluation_plus)
#   PORT      server port                                (default 8000)
#   POLICY_GPU, SIM_GPU    GPU ids of the server and of the simulator (default 0 and 1)
#   POLICY_PYTHON, SIM_PYTHON   interpreters of the two environments (default "uv run python" and "python")
#
# The server and the client need separate environments (see README, Installation). Shards can run in parallel
# with different NAME, TASKS and EPISODES; scripts/summarize_results.py merges them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${CKPT:?Set CKPT=<checkpoint step directory>}" "${NAME:?Set NAME=<run label>}"
CONFIG="${CONFIG:-gps_vla}"
YAML="${YAML:-gps-vla-eval.yaml}"
SPLIT="${SPLIT:-test}"
SEED="${SEED:-7}"
BENCHMARK="${BENCHMARK:-robomme}"
PORT="${PORT:-8000}"
read -r -a policy_python <<<"${POLICY_PYTHON:-uv run python}"
read -r -a sim_python <<<"${SIM_PYTHON:-python}"
[[ "$BENCHMARK" =~ ^(robomme|plus)$ ]] || { echo "BENCHMARK must be robomme or plus" >&2; exit 2; }
[[ -f "${CKPT}/params/manifest.ocdbt" ]] || { echo "No checkpoint at ${CKPT}" >&2; exit 2; }
ckpt_id="$(basename "$CKPT")"
audit=(--args.audit-identity)
if [[ "$BENCHMARK" == plus ]]; then
  export ROBOMME_BENCHMARK=plus
  export ROBOMME_MEMORY_MAX_STEPS=8192  # demonstration + execution can exceed the default 4096 frames
  OUT="${OUT:-runs/evaluation_plus}"
  audit=()
fi
limits=()
if [[ "$SPLIT" == ood_test ]]; then
  # RoboMME OOD split: 1,500 execution steps per episode (protocol of the split) and longer episodes in memory.
  export ROBOMME_MEMORY_MAX_STEPS=8192
  limits=(--args.max-steps=1500)
  OUT="${OUT:-runs/evaluation_ood}"
fi
OUT="${OUT:-runs/evaluation}"
export PYTHONPATH="${PWD}/src:${PWD}/packages/openpi-client/src:${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONHASHSEED=0
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

run="${OUT}/${NAME}"
mkdir -p "$run"
cleanup() {
  if [[ -n "${server_pid:-}" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM
CUDA_VISIBLE_DEVICES="${POLICY_GPU:-0}" "${policy_python[@]}" scripts/serve_policy.py "--seed=${SEED}" "--port=${PORT}" \
  "--history-config-override=src/mme_vla_suite/models/config/robomme/${YAML}" \
  policy:checkpoint "--policy.config=${CONFIG}" "--policy.dir=${CKPT}" >"${run}/server.log" 2>&1 &
server_pid=$!
for ((attempt = 0; attempt < 600; attempt++)); do
  kill -0 "$server_pid" 2>/dev/null || { echo "Policy server exited; see ${run}/server.log" >&2; exit 1; }
  if (echo >/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then break; fi
  sleep 2
done
(echo >/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null || { echo "Policy server did not come up; see ${run}/server.log" >&2; exit 1; }

restrict=()
[[ -n "${EPISODES:-}" ]] && restrict+=("--args.episode-ids=${EPISODES}")
[[ -n "${TASKS:-}" ]] && restrict+=("--args.only-tasks=${TASKS}")

results="${OUT}/${NAME}"  # the client saves splits other than test under <OUT>/<SPLIT>/<NAME>
[[ "$SPLIT" != test ]] && results="${OUT}/${SPLIT}/${NAME}"
count_outcomes() {
  "${sim_python[@]}" - "$results" "ckpt${ckpt_id}/seed${SEED}" <<'PY'
import json
from pathlib import Path
import sys
found = sorted(Path(sys.argv[1]).glob(f"**/{sys.argv[2]}/progress.json"))
progress = json.loads(found[0].read_text()) if found else {}
print(sum(value != "error" for episodes in progress.values() for value in episodes.values()))
PY
}
# One simulator process can fail after a few dozen environments on some GPU drivers (Vulkan instance creation).
# The client resumes from progress.json and retries errored episodes, so it is restarted until it reports a
# complete run; three attempts in a row without a new outcome stop the loop.
stalled=0
for attempt in $(seq 1 "${MAX_EVAL_ATTEMPTS:-120}"); do
  before=$(count_outcomes)
  status=0
  CUDA_VISIBLE_DEVICES="${SIM_GPU:-1}" "${sim_python[@]}" examples/robomme/eval.py \
    "${audit[@]}" "--args.dataset=${SPLIT}" "--args.model-seed=${SEED}" "--args.model-ckpt-id=${ckpt_id}" \
    "--args.policy-name=${NAME}" "--args.port=${PORT}" --args.obs-horizon=16 \
    "--args.save-dir=${OUT}" --args.structured-memory --args.symbolic-memory "${limits[@]}" "${restrict[@]}" || status=$?
  after=$(count_outcomes)
  echo "Evaluator attempt ${attempt}: exit ${status}, outcomes ${before} -> ${after}"
  [[ "$status" == 0 ]] && exit 0
  if ((after > before)); then stalled=0; else stalled=$((stalled + 1)); fi
  ((stalled < 3)) || { echo "No progress in three attempts" >&2; exit 1; }
done
exit 1
