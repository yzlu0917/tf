from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .applicability_policy import BankConfig, PreparedBank, compute_bank_features


@dataclass(frozen=True)
class ConfRouterPolicy:
    """A simple, learnable applicability router.

    Decision rule:
      1) Run baseline once and obtain baseline confidence.
      2) If confidence meets the injection condition -> consider injection.
      3) Pick the best bank by retrieval_top_score subject to bank-specific min_score and other cheap guards.
    """

    version: int
    conf_key: str
    inject_when: str  # lt|gt
    conf_threshold: float
    tau_score_by_bank: dict[str, float | None]
    banks: dict[str, BankConfig]
    choose_by_confidence: bool = False
    choose_conf_key: str | None = None
    choose_margin: float = 0.0

    def accept_injected(self, *, baseline_conf: float | None, injected_conf: float | None) -> bool:
        """Whether to accept the injected answer (vs fall back to baseline) after paying the second-pass cost."""
        if not bool(self.choose_by_confidence):
            return True

        inj = float(injected_conf) if injected_conf is not None and np.isfinite(float(injected_conf)) else float("nan")
        if np.isnan(inj):
            return False

        base = float(baseline_conf) if baseline_conf is not None and np.isfinite(float(baseline_conf)) else float("nan")
        if np.isnan(base):
            return True

        return inj >= base + float(self.choose_margin)

    def decide(
        self,
        *,
        baseline_conf: float | None,
        query: str,
        prepared: dict[str, PreparedBank],
    ) -> tuple[str, dict]:
        # Match the existing conf-gate scripts' behavior: if conf is missing/NaN, treat it as "inject" when inject_when=lt.
        conf = float(baseline_conf) if baseline_conf is not None and np.isfinite(float(baseline_conf)) else float("nan")
        if np.isnan(conf):
            wants = self.inject_when == "lt"
        else:
            wants = (conf < float(self.conf_threshold)) if self.inject_when == "lt" else (conf > float(self.conf_threshold))
        debug: dict = {"conf": (None if np.isnan(conf) else float(conf)), "wants_inject": bool(wants), "banks": {}}
        if not wants:
            return "baseline", debug

        best_bank = "baseline"
        best_score = -1e9
        for name, bank in prepared.items():
            feats = compute_bank_features(bank, query=query)
            top_score = float(feats.get("retrieval_top_score", 0.0))
            any_doc = bool(feats.get("retrieval_any", 0.0) > 0.0)
            blacklisted = bool(feats.get("doc_blacklisted", 0.0) > 0.0)
            min_score = self.tau_score_by_bank.get(name)
            meets = any_doc and (min_score is None or top_score >= float(min_score)) and (not blacklisted)
            debug["banks"][name] = {"top_score": top_score, "min_score": min_score, "meets": bool(meets)}
            if meets and top_score > best_score:
                best_score = top_score
                best_bank = name

        return best_bank, debug

    def to_json(self) -> dict:
        return {
            "version": int(self.version),
            "conf_key": str(self.conf_key),
            "inject_when": str(self.inject_when),
            "conf_threshold": float(self.conf_threshold),
            "tau_score_by_bank": {k: (None if v is None else float(v)) for k, v in self.tau_score_by_bank.items()},
            "banks": {k: dataclasses.asdict(v) for k, v in self.banks.items()},
            "choose_by_confidence": bool(self.choose_by_confidence),
            "choose_conf_key": (None if self.choose_conf_key is None else str(self.choose_conf_key)),
            "choose_margin": float(self.choose_margin),
        }

    @classmethod
    def from_json(cls, obj: dict) -> "ConfRouterPolicy":
        banks: dict[str, BankConfig] = {}
        for name, cfg in (obj.get("banks") or {}).items():
            if not isinstance(cfg, dict):
                continue
            banks[str(name)] = BankConfig(**cfg)
        tau_score_by_bank = {}
        raw = obj.get("tau_score_by_bank") or {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                if v is None:
                    tau_score_by_bank[str(k)] = None
                else:
                    tau_score_by_bank[str(k)] = float(v)
        return cls(
            version=int(obj.get("version", 1)),
            conf_key=str(obj.get("conf_key", "answer_logprob_mean")),
            inject_when=str(obj.get("inject_when", "lt")),
            conf_threshold=float(obj.get("conf_threshold", 0.0)),
            tau_score_by_bank=tau_score_by_bank,
            banks=banks,
            choose_by_confidence=bool(obj.get("choose_by_confidence", False)),
            choose_conf_key=(str(obj["choose_conf_key"]) if obj.get("choose_conf_key") else None),
            choose_margin=float(obj.get("choose_margin", 0.0)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ConfRouterPolicy":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
