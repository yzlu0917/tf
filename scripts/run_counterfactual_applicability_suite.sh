#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/lean/bin/python}"
MODEL_PATH="${MODEL_PATH:-/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"
DATASETS="${DATASETS:-asdiv multiarith}"
VARIANTS="${VARIANTS:-repair corrupt}"
SEEDS="${SEEDS:-0 1 2}"

run_one() {
  local dataset="$1"
  local variant="$2"
  local seed="$3"

  local script=""
  local eval_size=""
  local baseline_json=""
  local experiences_json=""
  local out_json=""
  local extra_flags=()

  case "$dataset" in
    asdiv)
      script="scripts/eval_asdiv_conf_gate.py"
      eval_size="200"
      baseline_json="artifacts/asdiv_baseline_eval200_seed${seed}_conf.json"
      experiences_json="artifacts/exp_lib_refined5_asdiv_counterfactual_${variant}_v1.json"
      out_json="artifacts/asdiv_conf_gate_refined5_counterfactual_${variant}_v1_eval200_seed${seed}_p35.json"
      extra_flags+=(--retrieval_dedup)
      ;;
    multiarith)
      script="scripts/eval_multiarith_conf_gate.py"
      eval_size="180"
      baseline_json="artifacts/multiarith_baseline_eval180_seed${seed}_conf.json"
      experiences_json="artifacts/exp_lib_refined5_multiarith_counterfactual_${variant}_v1.json"
      out_json="artifacts/multiarith_conf_gate_refined5_counterfactual_${variant}_v1_eval180_seed${seed}_p35.json"
      ;;
    *)
      echo "unsupported dataset: ${dataset}" >&2
      return 1
      ;;
  esac

  echo "[run] dataset=${dataset} variant=${variant} seed=${seed}"
  "$PYTHON_BIN" "$script" \
    --model_path "$MODEL_PATH" \
    --split test \
    --eval_size "$eval_size" \
    --seed "$seed" \
    --max_new_tokens 512 \
    --max_think_tokens 0 \
    --force_close_think_bias 8.0 \
    --second_pass_mode inject \
    --experiences_json "$experiences_json" \
    --experience_prompt_format schema_v1 \
    --max_exps 5 \
    --retrieval_top_k 5 \
    --conf_key answer_logprob_mean \
    --conf_percentile 35 \
    --inject_when lt \
    --baseline_conf_json "$baseline_json" \
    --save_every 20 \
    --resume \
    --no_tqdm \
    "${extra_flags[@]}" \
    --out_json "$out_json"
}

for dataset in $DATASETS; do
  for variant in $VARIANTS; do
    for seed in $SEEDS; do
      run_one "$dataset" "$variant" "$seed"
    done
  done
done

