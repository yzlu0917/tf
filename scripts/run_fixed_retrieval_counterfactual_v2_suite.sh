#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/lean/bin/python}"
MODEL_PATH="${MODEL_PATH:-/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"
ORIGINAL_EXPERIENCES_JSON="${ORIGINAL_EXPERIENCES_JSON:-artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json}"
DATASETS="${DATASETS:-asdiv multiarith}"
VARIANTS="${VARIANTS:-repair corrupt}"
SEEDS="${SEEDS:-0}"
VERSION="${VERSION:-v2}"
MAX_STEPS="${MAX_STEPS:-0}"

run_one() {
  local dataset="$1"
  local variant="$2"
  local seed="$3"

  local eval_size=""
  local reference_json=""
  local edited_experiences_json=""
  local out_json=""

  case "$dataset" in
    asdiv)
      eval_size="200"
      reference_json="artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed${seed}_p35.json"
      edited_experiences_json="artifacts/exp_lib_refined5_asdiv_counterfactual_${variant}_${VERSION}.json"
      out_json="artifacts/asdiv_fixed_retrieval_counterfactual_${variant}_${VERSION}_seed${seed}.json"
      ;;
    multiarith)
      eval_size="180"
      reference_json="artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed${seed}_p35.json"
      edited_experiences_json="artifacts/exp_lib_refined5_multiarith_counterfactual_${variant}_${VERSION}.json"
      out_json="artifacts/multiarith_fixed_retrieval_counterfactual_${variant}_${VERSION}_seed${seed}.json"
      ;;
    *)
      echo "unsupported dataset: ${dataset}" >&2
      return 1
      ;;
  esac

  echo "[run] dataset=${dataset} variant=${variant} seed=${seed}"
  local cmd=(
    "$PYTHON_BIN" scripts/eval_fixed_retrieval_counterfactual.py
    --dataset "$dataset" \
    --split test \
    --model_path "$MODEL_PATH" \
    --reference_json "$reference_json" \
    --edited_experiences_json "$edited_experiences_json" \
    --original_experiences_json "$ORIGINAL_EXPERIENCES_JSON" \
    --max_new_tokens 512 \
    --max_exps 5 \
    --experience_prompt_format schema_v1 \
    --save_every 20 \
    --resume \
    --no_tqdm \
    --out_json "$out_json"
  )
  if [[ "$MAX_STEPS" != "0" ]]; then
    cmd+=(--max_steps "$MAX_STEPS")
  fi
  "${cmd[@]}"
}

for dataset in $DATASETS; do
  for variant in $VARIANTS; do
    for seed in $SEEDS; do
      run_one "$dataset" "$variant" "$seed"
    done
  done
done
