#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/lean/bin/python}"
MODEL_PATH="${MODEL_PATH:-/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"
EXP_JSON="${EXP_JSON:-$ROOT_DIR/artifacts/exp_lib_raw_big_x20.json}"
EVAL_SIZE="${EVAL_SIZE:-20}"
SEED="${SEED:-0}"
EXPERIENCE_LIMIT="${EXPERIENCE_LIMIT:-50}"
RETRIEVAL_TOP_K="${RETRIEVAL_TOP_K:-5}"

cd "$ROOT_DIR"

echo "[tfgrpo-vanilla] svamp smoke"
"$PYTHON_BIN" scripts/eval_svamp.py \
  --model_path "$MODEL_PATH" \
  --split test \
  --eval_size "$EVAL_SIZE" \
  --seed "$SEED" \
  --experiences_json "$EXP_JSON" \
  --experience_limit "$EXPERIENCE_LIMIT" \
  --retrieval_top_k "$RETRIEVAL_TOP_K" \
  --out_json "artifacts/tfgrpo_vanilla_svamp_smoke_seed${SEED}_eval${EVAL_SIZE}.json" \
  --save_every 10 \
  --retrieval_dedup \
  --no_tqdm

echo "[tfgrpo-vanilla] asdiv smoke"
"$PYTHON_BIN" scripts/eval_asdiv.py \
  --model_path "$MODEL_PATH" \
  --split validation \
  --eval_size "$EVAL_SIZE" \
  --seed "$SEED" \
  --experiences_json "$EXP_JSON" \
  --experience_limit "$EXPERIENCE_LIMIT" \
  --retrieval_top_k "$RETRIEVAL_TOP_K" \
  --out_json "artifacts/tfgrpo_vanilla_asdiv_smoke_seed${SEED}_eval${EVAL_SIZE}.json" \
  --save_every 10 \
  --retrieval_dedup \
  --no_tqdm

echo "[tfgrpo-vanilla] multiarith smoke"
"$PYTHON_BIN" scripts/eval_multiarith.py \
  --model_path "$MODEL_PATH" \
  --split test \
  --eval_size "$EVAL_SIZE" \
  --seed "$SEED" \
  --experiences_json "$EXP_JSON" \
  --experience_limit "$EXPERIENCE_LIMIT" \
  --retrieval_top_k "$RETRIEVAL_TOP_K" \
  --out_json "artifacts/tfgrpo_vanilla_multiarith_smoke_seed${SEED}_eval${EVAL_SIZE}.json" \
  --save_every 10 \
  --retrieval_dedup \
  --no_tqdm
