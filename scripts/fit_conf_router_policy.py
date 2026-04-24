from __future__ import annotations

"""Alias for `train_conf_router_policy.py` (training-free threshold search).

This repo distinguishes:
  - parameter-free / training-free policy selection (threshold/grid search over logged evals),
  - vs learned applicability models (which fit weights).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.train_conf_router_policy import main  # noqa: E402


if __name__ == "__main__":
    main()
