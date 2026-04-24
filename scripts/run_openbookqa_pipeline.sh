#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"
EXP_JSON="${EXP_JSON:-artifacts/exp_lib_raw_big_x20.json}"

EVAL_SIZE="${EVAL_SIZE:-200}"
DATASET_CONFIG="${DATASET_CONFIG:-main}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_THINK_TOKENS="${MAX_THINK_TOKENS:-64}"
FORCE_CLOSE_THINK_BIAS="${FORCE_CLOSE_THINK_BIAS:-8}"

EXPERIENCE_LIMIT="${EXPERIENCE_LIMIT:-200}"
RETRIEVAL_TOP_K="${RETRIEVAL_TOP_K:-5}"

CONF_PERCENTILE="${CONF_PERCENTILE:-35}"

export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

echo "[config] dataset=openbookqa/${DATASET_CONFIG} eval_size=${EVAL_SIZE} seeds=0,1,2"
echo "[config] model_path=${MODEL_PATH}"
echo "[config] exp_json=${EXP_JSON} exp_limit=${EXPERIENCE_LIMIT} top_k=${RETRIEVAL_TOP_K}"
echo "[config] decode: max_new_tokens=${MAX_NEW_TOKENS} max_think_tokens=${MAX_THINK_TOKENS} force_close_think_bias=${FORCE_CLOSE_THINK_BIAS}"
echo "[config] gate: conf_percentile=p${CONF_PERCENTILE}"

run_baseline() {
  local seed="$1"
  python scripts/eval_openbookqa.py \
    --model_path "${MODEL_PATH}" \
    --dataset_config "${DATASET_CONFIG}" \
    --split test --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --log_confidence \
    --save_every 20 --resume \
    --out_json "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed${seed}_conf.json" \
    --no_tqdm
}

run_retrieval() {
  local seed="$1"
  python scripts/eval_openbookqa.py \
    --model_path "${MODEL_PATH}" \
    --dataset_config "${DATASET_CONFIG}" \
    --split test --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --experiences_json "${EXP_JSON}" \
    --experience_limit "${EXPERIENCE_LIMIT}" \
    --retrieval_top_k "${RETRIEVAL_TOP_K}" \
    --retrieval_dedup \
    --save_every 20 --resume \
    --out_json "artifacts/openbookqa_retrieval${RETRIEVAL_TOP_K}_rawbig_x20_L${EXPERIENCE_LIMIT}_seed${seed}_eval${EVAL_SIZE}_dedup.json" \
    --no_tqdm
}

run_gate_inject() {
  local seed="$1"
  python scripts/eval_openbookqa_conf_gate.py \
    --model_path "${MODEL_PATH}" \
    --dataset_config "${DATASET_CONFIG}" \
    --split test --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --second_pass_mode inject \
    --experiences_json "${EXP_JSON}" \
    --experience_limit "${EXPERIENCE_LIMIT}" \
    --retrieval_top_k "${RETRIEVAL_TOP_K}" \
    --retrieval_dedup \
    --baseline_conf_json "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed${seed}_conf.json" \
    --conf_key answer_logprob_mean \
    --conf_percentile "${CONF_PERCENTILE}" \
    --inject_when lt \
    --save_every 20 --resume \
    --out_json "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed${seed}_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    --no_tqdm
}

run_gate_retry_baseline() {
  local seed="$1"
  python scripts/eval_openbookqa_conf_gate.py \
    --model_path "${MODEL_PATH}" \
    --dataset_config "${DATASET_CONFIG}" \
    --split test --eval_size "${EVAL_SIZE}" --seed "${seed}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --max_think_tokens "${MAX_THINK_TOKENS}" \
    --force_close_think_bias "${FORCE_CLOSE_THINK_BIAS}" \
    --second_pass_mode baseline \
    --baseline_conf_json "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed${seed}_conf.json" \
    --conf_key answer_logprob_mean \
    --conf_percentile "${CONF_PERCENTILE}" \
    --inject_when lt \
    --save_every 20 --resume \
    --out_json "artifacts/openbookqa_conf_gate_retrybaseline_seed${seed}_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    --no_tqdm
}

echo "[stage] baseline (log_confidence)"
for seed in 0 1 2; do
  echo "[run] baseline seed=${seed}"
  run_baseline "${seed}"
done

echo "[stage] retrieval-only (always inject)"
for seed in 0 1 2; do
  echo "[run] retrieval seed=${seed}"
  run_retrieval "${seed}"
done

echo "[stage] confidence gate p${CONF_PERCENTILE} (+exp) [online second-pass]"
for seed in 0 1 2; do
  echo "[run] gate+inject seed=${seed}"
  run_gate_inject "${seed}"
done

echo "[stage] compute-matched retry baseline (no exp) [online second-pass]"
for seed in 0 1 2; do
  echo "[run] retry-baseline seed=${seed}"
  run_gate_retry_baseline "${seed}"
done

echo "[stage] plots"
python scripts/plot_conf_gate_multiseed.py \
  --baselines \
    "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed0_conf.json" \
    "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed1_conf.json" \
    "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed2_conf.json" \
  --gates \
    "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed0_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed1_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed2_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
  --title "OpenBookQA eval${EVAL_SIZE}: conf gate p${CONF_PERCENTILE} (seeds 0/1/2)" \
  --out_csv "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_eval${EVAL_SIZE}_p${CONF_PERCENTILE}_seeds012.csv" \
  --out_png "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_eval${EVAL_SIZE}_p${CONF_PERCENTILE}_seeds012.png"

python scripts/plot_compute_matched_retry.py \
  --baselines \
    "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed0_conf.json" \
    "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed1_conf.json" \
    "artifacts/openbookqa_baseline_eval${EVAL_SIZE}_seed2_conf.json" \
  --retrievals \
    "artifacts/openbookqa_retrieval${RETRIEVAL_TOP_K}_rawbig_x20_L${EXPERIENCE_LIMIT}_seed0_eval${EVAL_SIZE}_dedup.json" \
    "artifacts/openbookqa_retrieval${RETRIEVAL_TOP_K}_rawbig_x20_L${EXPERIENCE_LIMIT}_seed1_eval${EVAL_SIZE}_dedup.json" \
    "artifacts/openbookqa_retrieval${RETRIEVAL_TOP_K}_rawbig_x20_L${EXPERIENCE_LIMIT}_seed2_eval${EVAL_SIZE}_dedup.json" \
  --retries \
    "artifacts/openbookqa_conf_gate_retrybaseline_seed0_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    "artifacts/openbookqa_conf_gate_retrybaseline_seed1_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    "artifacts/openbookqa_conf_gate_retrybaseline_seed2_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
  --gates \
    "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed0_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed1_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
    "artifacts/openbookqa_conf_gate_rawbig_x20_L${EXPERIENCE_LIMIT}_seed2_eval${EVAL_SIZE}_p${CONF_PERCENTILE}.json" \
  --title "OpenBookQA eval${EVAL_SIZE}: compute-matched retry vs gate(+exp) (p${CONF_PERCENTILE})" \
  --out_csv "artifacts/openbookqa_compute_matched_retry_eval${EVAL_SIZE}_p${CONF_PERCENTILE}_seeds012.csv" \
  --out_png "artifacts/openbookqa_compute_matched_retry_eval${EVAL_SIZE}_p${CONF_PERCENTILE}_seeds012.png"

echo "[done]"

