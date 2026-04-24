#!/usr/bin/env bash
set -euo pipefail

# Exemplar-style experience injection for HellaSwag (MCQA).
#
# Motivation:
# - Instruction-like "experiences as rules" can hurt on HellaSwag (misapplication).
# - Treating retrieved docs as solved examples (exemplars) is a more general memory form for MCQA.
# - This pipeline also includes a compute-matched retry control (same second-pass rate, no exemplars).

MODEL_PATH="${MODEL_PATH:-/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"
EXEMPLAR_JSON="${EXEMPLAR_JSON:-artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json}"

SPLIT="${SPLIT:-validation}"
EVAL_SIZE="${EVAL_SIZE:-200}"

# Decoding: keep generous headroom so forced </think> doesn't truncate the answer span.
MAX_THINK_TOKENS="${MAX_THINK_TOKENS:-256}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
FORCE_CLOSE_THINK_BIAS="${FORCE_CLOSE_THINK_BIAS:-8}"

RETRIEVAL_TOP_K="${RETRIEVAL_TOP_K:-1}"
CONF_PERCENTILE="${CONF_PERCENTILE:-30}"

# Optional tag to keep multiple runs side-by-side.
RUN_TAG="${RUN_TAG:-mt${MAX_THINK_TOKENS}_max${MAX_NEW_TOKENS}_p${CONF_PERCENTILE}}"

export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

echo "[config] dataset=hellaswag split=${SPLIT} eval_size=${EVAL_SIZE} seeds=0,1,2"
echo "[config] model_path=${MODEL_PATH}"
echo "[config] exemplar_json=${EXEMPLAR_JSON} top_k=${RETRIEVAL_TOP_K}"
echo "[config] decode: max_think_tokens=${MAX_THINK_TOKENS} max_new_tokens=${MAX_NEW_TOKENS} force_close_think_bias=${FORCE_CLOSE_THINK_BIAS}"
echo "[config] gate: conf_percentile=p${CONF_PERCENTILE}"
echo "[config] run_tag=${RUN_TAG}"

baseline_path() {
  local seed="$1"
  echo "artifacts/hellaswag_baseline_eval${EVAL_SIZE}_seed${seed}_conf_${RUN_TAG}.json"
}

retrieval_path() {
  local seed="$1"
  echo "artifacts/hellaswag_exemplar_retrieval${RETRIEVAL_TOP_K}_seed${seed}_eval${EVAL_SIZE}_${RUN_TAG}.json"
}

gate_path() {
  local seed="$1"
  echo "artifacts/hellaswag_exemplar_conf_gate_seed${seed}_eval${EVAL_SIZE}_p${CONF_PERCENTILE}_${RUN_TAG}.json"
}

retry_path() {
  local seed="$1"
  echo "artifacts/hellaswag_exemplar_retrybaseline_seed${seed}_eval${EVAL_SIZE}_p${CONF_PERCENTILE}_${RUN_TAG}.json"
}

run_baseline() {
  local seed="$1"
  python scripts/eval_hellaswag.py \
    --model_path "${MODEL_PATH}" \
    --split "${SPLIT}" --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --log_confidence \
    --save_every 20 --resume \
    --out_json "$(baseline_path "${seed}")"
}

run_retrieval() {
  local seed="$1"
  python scripts/eval_hellaswag.py \
    --model_path "${MODEL_PATH}" \
    --split "${SPLIT}" --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --experiences_json "${EXEMPLAR_JSON}" \
    --retrieval_top_k "${RETRIEVAL_TOP_K}" \
    --retrieval_dedup \
    --experience_prompt_format exemplar_v1 \
    --save_every 20 --resume \
    --out_json "$(retrieval_path "${seed}")"
}

run_gate_inject() {
  local seed="$1"
  python scripts/eval_hellaswag_conf_gate.py \
    --model_path "${MODEL_PATH}" \
    --split "${SPLIT}" --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --second_pass_mode inject \
    --experiences_json "${EXEMPLAR_JSON}" \
    --retrieval_top_k "${RETRIEVAL_TOP_K}" \
    --retrieval_dedup \
    --experience_prompt_format exemplar_v1 \
    --baseline_conf_json "$(baseline_path "${seed}")" \
    --conf_key answer_logprob_mean \
    --conf_percentile "${CONF_PERCENTILE}" \
    --inject_when lt \
    --save_every 20 --resume \
    --out_json "$(gate_path "${seed}")"
}

run_retry_baseline() {
  local seed="$1"
  python scripts/eval_hellaswag_conf_gate.py \
    --model_path "${MODEL_PATH}" \
    --split "${SPLIT}" --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --second_pass_mode baseline \
    --baseline_conf_json "$(baseline_path "${seed}")" \
    --conf_key answer_logprob_mean \
    --conf_percentile "${CONF_PERCENTILE}" \
    --inject_when lt \
    --save_every 20 --resume \
    --out_json "$(retry_path "${seed}")"
}

echo "[stage] baseline (log_confidence)"
for seed in 0 1 2; do
  echo "[run] baseline seed=${seed}"
  run_baseline "${seed}"
done

echo "[stage] exemplar retrieval-${RETRIEVAL_TOP_K} (always inject)"
for seed in 0 1 2; do
  echo "[run] retrieval seed=${seed}"
  run_retrieval "${seed}"
done

echo "[stage] confidence gate p${CONF_PERCENTILE} (+exemplar) [online second-pass]"
for seed in 0 1 2; do
  echo "[run] gate+inject seed=${seed}"
  run_gate_inject "${seed}"
done

echo "[stage] compute-matched retry baseline (no exemplar) [online second-pass]"
for seed in 0 1 2; do
  echo "[run] retry-baseline seed=${seed}"
  run_retry_baseline "${seed}"
done

echo "[stage] offline sweep (baseline_conf -> choose baseline vs retrieval)"
python scripts/sweep_baseline_conf_gate.py \
  --baselines_conf \
    "$(baseline_path 0)" \
    "$(baseline_path 1)" \
    "$(baseline_path 2)" \
  --retrievals \
    "$(retrieval_path 0)" \
    "$(retrieval_path 1)" \
    "$(retrieval_path 2)" \
  --conf_key answer_logprob_mean \
  --inject_when lt \
  --title "HellaSwag ${SPLIT} eval${EVAL_SIZE}: offline conf sweep (exemplar retrieval-${RETRIEVAL_TOP_K})" \
  --out_csv "artifacts/hellaswag_exemplar_offline_conf_sweep_eval${EVAL_SIZE}_${RUN_TAG}_seeds012.csv" \
  --out_png "artifacts/hellaswag_exemplar_offline_conf_sweep_eval${EVAL_SIZE}_${RUN_TAG}_seeds012.png"

echo "[stage] compute-matched plot"
python scripts/plot_compute_matched_retry.py \
  --baselines \
    "$(baseline_path 0)" \
    "$(baseline_path 1)" \
    "$(baseline_path 2)" \
  --retrievals \
    "$(retrieval_path 0)" \
    "$(retrieval_path 1)" \
    "$(retrieval_path 2)" \
  --retries \
    "$(retry_path 0)" \
    "$(retry_path 1)" \
    "$(retry_path 2)" \
  --gates \
    "$(gate_path 0)" \
    "$(gate_path 1)" \
    "$(gate_path 2)" \
  --title "HellaSwag ${SPLIT} eval${EVAL_SIZE}: compute-matched retry vs gate(+exemplar) (p${CONF_PERCENTILE})" \
  --out_csv "artifacts/hellaswag_exemplar_compute_matched_retry_eval${EVAL_SIZE}_${RUN_TAG}_seeds012.csv" \
  --out_png "artifacts/hellaswag_exemplar_compute_matched_retry_eval${EVAL_SIZE}_${RUN_TAG}_seeds012.png"

echo "[done]"

