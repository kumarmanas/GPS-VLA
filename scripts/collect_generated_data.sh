#!/usr/bin/env bash
# Collect generated training episodes for one task on scenes that are in no benchmark split.
#
#   # solver demonstrations on new scenes (no policy needed)
#   SOLVER_ONLY=1 TASK=InsertPeg ROUND=demos_r1 EPISODES=300 scripts/collect_generated_data.sh
#
#   # corrections: the policy acts until it stalls or fails, then the benchmark's scripted solver finishes the
#   # episode in the same environment; the policy's steps are context only, the solver's steps carry the action labels
#   CKPT=runs/ckpts/gps_vla_1x/<exp>/59999 TASK=StopCube ROUND=corrections_r1 EPISODES=60 SOURCE=new \
#     scripts/collect_generated_data.sh
#
# Required: TASK, ROUND (name of the output folder), EPISODES (number of scenes); CKPT unless SOLVER_ONLY=1.
# Optional: SOURCE=train|new (default train), FIRST (first scene index, default 0), SEED (default 7),
#           CONFIG (default gps_vla), YAML (default gps-vla-eval.yaml), STALL, BUDGET, RANDOM_RATE, DEMO_RETRIES (default 5),
#           OUT (default data/generated_raw), PORT (default 8100), POLICY_GPU / SIM_GPU (default 0 / 1),
#           POLICY_PYTHON / SIM_PYTHON (default "uv run python" / "python").
# Output: <OUT>/<ROUND>/record_dataset_<Task>.h5 (raw benchmark layout), handoffs.jsonl, progress.json, videos/.
# The collector is resumable. scripts/build_generated_root.sh turns one or more rounds into a training root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${TASK:?Set TASK}" "${ROUND:?Set ROUND}" "${EPISODES:?Set EPISODES}"
SEED="${SEED:-7}"
PORT="${PORT:-8100}"
read -r -a policy_python <<<"${POLICY_PYTHON:-uv run python}"
read -r -a sim_python <<<"${SIM_PYTHON:-python}"
export PYTHONPATH="${PWD}/src:${PWD}/packages/openpi-client/src:${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONHASHSEED=0
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
out="${OUT:-data/generated_raw}/${ROUND}"
mkdir -p "$out"
cleanup() {
  if [[ -n "${server_pid:-}" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM
ckpt_id=0
collector_gpu="${SIM_GPU:-1}"
if [[ "${SOLVER_ONLY:-0}" == 1 ]]; then
  collector_gpu="${SIM_GPU:-0}"
else
  : "${CKPT:?Set CKPT=<checkpoint step directory> or SOLVER_ONLY=1}"
  [[ -f "${CKPT}/params/manifest.ocdbt" ]] || { echo "No checkpoint at ${CKPT}" >&2; exit 2; }
  ckpt_id="$(basename "$CKPT")"
  CUDA_VISIBLE_DEVICES="${POLICY_GPU:-0}" "${policy_python[@]}" scripts/serve_policy.py "--seed=${SEED}" "--port=${PORT}" \
    "--history-config-override=src/mme_vla_suite/models/config/robomme/${YAML:-gps-vla-eval.yaml}" \
    policy:checkpoint "--policy.config=${CONFIG:-gps_vla}" "--policy.dir=${CKPT}" >"${out}/server_${TASK}.log" 2>&1 &
  server_pid=$!
  for ((attempt = 0; attempt < 600; attempt++)); do
    kill -0 "$server_pid" 2>/dev/null || { echo "Policy server exited; see ${out}/server_${TASK}.log" >&2; exit 1; }
    if (echo >/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then break; fi
    sleep 2
  done
  (echo >/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null || exit 1
fi
# The collector resumes from progress.json, so it is restarted until a run finishes without error; three runs in
# a row without a new outcome stop the loop (see scripts/eval.sh for why a simulator process may need a restart).
count() {
  "${sim_python[@]}" -c "import json,os; p=json.load(open('$out/progress.json')) if os.path.exists('$out/progress.json') else {}; print(sum(v!='error' for k,v in p.items() if k.startswith('${TASK}/')))"
}
stalled=0
for attempt in $(seq 1 "${MAX_ATTEMPTS:-60}"); do
  before=$(count); status=0
  extra=()
  [[ -n "${STALL:-}" ]] && extra+=(--stall-queries "$STALL")
  [[ -n "${BUDGET:-}" ]] && extra+=(--policy-budget "$BUDGET")
  [[ -n "${RANDOM_RATE:-}" ]] && extra+=(--random-rate "$RANDOM_RATE")
  [[ "${SOLVER_ONLY:-0}" == 1 ]] && extra+=(--solver-only --demo-retries "${DEMO_RETRIES:-5}")
  CUDA_VISIBLE_DEVICES=$collector_gpu "${sim_python[@]}" scripts/collect_corrections.py --port "$PORT" --out "$out" --round "$ROUND" \
    --task "$TASK" --source "${SOURCE:-train}" --episodes "$EPISODES" --first-episode "${FIRST:-0}" --ckpt-id "$ckpt_id" \
    --seed "$SEED" "${extra[@]}" || status=$?
  after=$(count)
  echo "Collector attempt ${attempt}: exit ${status}, outcomes ${before} -> ${after}"
  [[ "$status" == 0 ]] && { "${sim_python[@]}" scripts/collect_corrections.py --validate "$out"; exit 0; }
  if ((after > before)); then stalled=0; else stalled=$((stalled + 1)); fi
  ((stalled < 3)) || { echo "No progress in three attempts" >&2; exit 1; }
done
exit 1
