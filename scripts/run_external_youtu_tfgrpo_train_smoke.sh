#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${ROOT_DIR}/external_baselines/youtu-agent"
VENV_PY="${EXT_DIR}/.venv/bin/python"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_external_youtu_tfgrpo_train_smoke.sh \
    --domain math \
    --dataset DAPO-Math-17k \
    --experiment-name ext_dapo_smoke \
    --dataset-truncate 2 \
    --epochs 1 \
    --batchsize 2 \
    --grpo-n 2 \
    [--mode prompt] \
    [--model-config external_baselines/model_api_qwen06b_local_vllm.json]
EOF
}

DOMAIN=""
DATASET=""
EXPERIMENT_NAME=""
DATASET_TRUNCATE="2"
EPOCHS="1"
BATCHSIZE="2"
GRPO_N="2"
ROLLOUT_CONCURRENCY="1"
ROLLOUT_TEMPERATURE="0.7"
ROLLOUT_MAX_TOKENS="1024"
TASK_TIMEOUT="600"
MODE="prompt"
MODEL_CONFIG="${ROOT_DIR}/external_baselines/model_api_qwen06b_local_vllm.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --experiment-name) EXPERIMENT_NAME="$2"; shift 2 ;;
    --dataset-truncate) DATASET_TRUNCATE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batchsize) BATCHSIZE="$2"; shift 2 ;;
    --grpo-n) GRPO_N="$2"; shift 2 ;;
    --rollout-concurrency) ROLLOUT_CONCURRENCY="$2"; shift 2 ;;
    --rollout-temperature) ROLLOUT_TEMPERATURE="$2"; shift 2 ;;
    --rollout-max-tokens) ROLLOUT_MAX_TOKENS="$2"; shift 2 ;;
    --task-timeout) TASK_TIMEOUT="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --model-config) MODEL_CONFIG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${DOMAIN}" || -z "${DATASET}" || -z "${EXPERIMENT_NAME}" ]]; then
  echo "Missing required arguments." >&2
  usage
  exit 1
fi

if [[ ! -x "${VENV_PY}" ]]; then
  echo "Missing external baseline venv python: ${VENV_PY}" >&2
  exit 1
fi

readarray -t CFG_LINES < <("${VENV_PY}" - <<'PY' "${MODEL_CONFIG}"
import json
import os
import sys

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
base_url = str(cfg.get("base_url") or "").strip()
model = str(cfg.get("model") or "").strip()
api_key_env = str(cfg.get("api_key_env") or "OPENAI_API_KEY").strip()
api_key = str(os.environ.get(api_key_env) or "").strip()
print(base_url)
print(model)
print(api_key_env)
print(api_key)
PY
)

UTU_LLM_BASE_URL="${CFG_LINES[0]}"
UTU_LLM_MODEL="${CFG_LINES[1]}"
API_KEY_ENV_NAME="${CFG_LINES[2]}"
UTU_LLM_API_KEY="${CFG_LINES[3]}"

if [[ -z "${UTU_LLM_BASE_URL}" || -z "${UTU_LLM_MODEL}" ]]; then
  echo "Model config must provide non-empty base_url and model." >&2
  exit 1
fi

if [[ -z "${UTU_LLM_API_KEY}" ]]; then
  case "${UTU_LLM_BASE_URL}" in
    http://127.0.0.1:*|http://localhost:*|https://127.0.0.1:*|https://localhost:*)
      UTU_LLM_API_KEY="dummy"
      ;;
  esac
fi

if [[ -z "${UTU_LLM_API_KEY}" ]]; then
  echo "Required API key env var is empty: ${API_KEY_ENV_NAME}" >&2
  exit 2
fi

export UTU_LLM_TYPE="chat.completions"
export UTU_LLM_BASE_URL
export UTU_LLM_MODEL
export UTU_LLM_API_KEY

case "${UTU_LLM_BASE_URL}" in
  http://127.0.0.1:*|http://localhost:*|https://127.0.0.1:*|https://localhost:*)
    export NO_PROXY="127.0.0.1,localhost"
    export no_proxy="127.0.0.1,localhost"
    ;;
esac

cd "${EXT_DIR}"
cp -n .env.example .env >/dev/null 2>&1 || true

"${VENV_PY}" - <<'PY' .env
from pathlib import Path
import os
import sys

env_path = Path(sys.argv[1])
existing = {}
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            existing[k] = v

existing["UTU_LLM_TYPE"] = os.environ["UTU_LLM_TYPE"]
existing["UTU_LLM_BASE_URL"] = os.environ["UTU_LLM_BASE_URL"]
existing["UTU_LLM_MODEL"] = os.environ["UTU_LLM_MODEL"]
existing["UTU_LLM_API_KEY"] = os.environ["UTU_LLM_API_KEY"]

keys = sorted(existing)
env_path.write_text("".join(f"{k}={existing[k]}\n" for k in keys), encoding="utf-8")
PY

echo "[external-tfgrpo-train] repo=${EXT_DIR}"
echo "[external-tfgrpo-train] mode=${MODE} domain=${DOMAIN} dataset=${DATASET} truncate=${DATASET_TRUNCATE}"
echo "[external-tfgrpo-train] epochs=${EPOCHS} batchsize=${BATCHSIZE} grpo_n=${GRPO_N}"
echo "[external-tfgrpo-train] base_url=${UTU_LLM_BASE_URL} model=${UTU_LLM_MODEL} api_key_env=${API_KEY_ENV_NAME}"

"${VENV_PY}" training_free_grpo/train.py \
  --mode "${MODE}" \
  --domain "${DOMAIN}" \
  --experiment_name "${EXPERIMENT_NAME}" \
  --dataset "${DATASET}" \
  --dataset_truncate "${DATASET_TRUNCATE}" \
  --epochs "${EPOCHS}" \
  --batchsize "${BATCHSIZE}" \
  --grpo_n "${GRPO_N}" \
  --rollout_concurrency "${ROLLOUT_CONCURRENCY}" \
  --rollout_temperature "${ROLLOUT_TEMPERATURE}" \
  --rollout_max_tokens "${ROLLOUT_MAX_TOKENS}" \
  --task_timeout "${TASK_TIMEOUT}"
