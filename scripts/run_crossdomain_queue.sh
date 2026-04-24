#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate lean
fi

wait_for_file() {
  local path="$1"
  local interval="${2:-300}"
  echo "[wait] waiting for ${path}"
  while [[ ! -f "${path}" ]]; do
    sleep "${interval}"
  done
}

# If OpenBookQA pipeline is already running, just wait for its final compute-matched CSV.
# Otherwise, run it.
if [[ -f artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.csv ]]; then
  echo "[skip] OpenBookQA already done"
else
  if pgrep -f "scripts/run_openbookqa_pipeline.sh" >/dev/null 2>&1; then
    echo "[wait] OpenBookQA pipeline detected (pgrep)."
  else
    echo "[run] starting OpenBookQA pipeline"
    bash scripts/run_openbookqa_pipeline.sh > artifacts/openbookqa_pipeline.runlog 2>&1
  fi
  wait_for_file "artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.csv" 300
fi

if [[ -f artifacts/hellaswag_compute_matched_retry_eval200_p35_seeds012.csv ]]; then
  echo "[skip] HellaSwag already done"
else
  echo "[run] starting HellaSwag pipeline"
  bash scripts/run_hellaswag_pipeline.sh > artifacts/hellaswag_pipeline.runlog 2>&1
fi

echo "[done] cross-domain queue"
