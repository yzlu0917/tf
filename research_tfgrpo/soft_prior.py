from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch
from transformers import LogitsProcessor


@dataclasses.dataclass
class TokenLogOddsPrior:
    pos: np.ndarray  # float32[vocab]
    neg: np.ndarray  # float32[vocab]

    @classmethod
    def zeros(cls, vocab_size: int) -> "TokenLogOddsPrior":
        return cls(pos=np.zeros((vocab_size,), dtype=np.float32), neg=np.zeros((vocab_size,), dtype=np.float32))

    def update_counts(self, token_ids: list[int], *, reward: float) -> None:
        if not token_ids:
            return
        vocab_size = int(self.pos.shape[0])
        token_ids = [t for t in token_ids if 0 <= t < vocab_size]
        if not token_ids:
            return
        if reward > 0:
            np.add.at(self.pos, token_ids, reward)
        else:
            np.add.at(self.neg, token_ids, -reward)

    def to_logit_bias(self, *, smoothing: float = 1.0, scale: float = 0.15, clip: float = 1.5) -> np.ndarray:
        bias = np.log((self.pos + smoothing) / (self.neg + smoothing)).astype(np.float32)
        bias *= scale
        if clip is not None:
            bias = np.clip(bias, -clip, clip)
        return bias


class LogitBiasProcessor(LogitsProcessor):
    def __init__(self, bias: torch.Tensor):
        self.bias = bias

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return scores + self.bias


def save_logit_bias(path: str | Path, bias: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, bias)


def load_logit_bias(path: str | Path) -> np.ndarray:
    return np.load(Path(path), allow_pickle=False)
