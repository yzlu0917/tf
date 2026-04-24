from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .experience import (
    Experience,
    canonicalize_experience_text,
    experience_index_text,
    experience_tags,
    experience_triggers,
    load_experiences,
)
from .retrieval import BM25Index
from .schema_applicability import allow_experience_for_query, prepare_query
from .tags import allow_doc_for_query as allow_doc_for_query_tags
from .tags import extract_tags
from .triggers import allow_doc_for_query as allow_doc_for_query_triggers
from .triggers import extract_triggers
from .triggers import filter_ranked_by_triggers


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class LinearBinaryModel:
    feature_names: list[str]
    coef: list[float]
    intercept: float
    mean: list[float]
    scale: list[float]

    def predict_proba(self, features: dict[str, float]) -> float:
        z = float(self.intercept)
        for i, name in enumerate(self.feature_names):
            x = float(features.get(name, 0.0))
            mu = float(self.mean[i])
            sc = float(self.scale[i]) if float(self.scale[i]) != 0.0 else 1.0
            x = (x - mu) / sc
            z += float(self.coef[i]) * x
        return _sigmoid(z)


@dataclass(frozen=True)
class BankConfig:
    name: str
    experiences_json: str
    kind: str = "rule"  # rule|exemplar
    experience_limit: int | None = None
    experience_shuffle_seed: int | None = None
    retrieval_top_k: int = 5
    retrieval_dedup: bool = True
    retrieval_tag_filter: bool = False
    retrieval_trigger_filter: bool = False
    retrieval_trigger_filter_mode: str = "loose"
    retrieval_trigger_backfill: bool = False
    retrieval_min_score: float | None = None
    retrieval_schema_filter: bool = False
    retrieval_schema_filter_mode: str = "loose"  # loose|strict
    retrieval_schema_filter_min_token_len: int = 4
    blacklist_json: str | None = None


@dataclass(frozen=True)
class PreparedBank:
    cfg: BankConfig
    experiences: list[Experience]
    index_texts: list[str]
    surface_texts: list[str]
    doc_tags: list[set[str]]
    doc_triggers: list[set[str]]
    bm25_to_exp_idx: list[int]
    bm25: BM25Index
    blacklist: set[str]

    @classmethod
    def from_config(cls, cfg: BankConfig) -> "PreparedBank":
        exps = load_experiences(cfg.experiences_json)
        if cfg.experience_shuffle_seed is not None:
            import random

            rng = random.Random(int(cfg.experience_shuffle_seed))
            exps = list(exps)
            rng.shuffle(exps)
        if cfg.experience_limit is not None and int(cfg.experience_limit) > 0:
            exps = exps[: int(cfg.experience_limit)]

        # Bank-level governance: if an experience is marked disabled, keep it out of the index.
        exps = [e for e in exps if not bool((e.meta or {}).get("disabled"))]

        texts: list[str] = []
        surface_texts: list[str] = []
        bm25_to_exp_idx: list[int] = []
        doc_tags: list[set[str]] = []
        doc_triggers: list[set[str]] = []
        if cfg.retrieval_dedup:
            seen: set[str] = set()
            for i, e in enumerate(exps):
                key = canonicalize_experience_text(e.text)
                if key in seen:
                    continue
                seen.add(key)
                bm25_to_exp_idx.append(i)
                texts.append(experience_index_text(e))
                surface_texts.append(e.text)
                doc_tags.append(experience_tags(e))
                doc_triggers.append(experience_triggers(e))
        else:
            bm25_to_exp_idx = list(range(len(exps)))
            texts = [experience_index_text(e) for e in exps]
            surface_texts = [e.text for e in exps]
            doc_tags = [experience_tags(e) for e in exps]
            doc_triggers = [experience_triggers(e) for e in exps]

        bm25 = BM25Index.from_texts(texts)

        blacklist: set[str] = set()
        if cfg.blacklist_json:
            raw = json.loads(Path(cfg.blacklist_json).read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("--blacklist_json must be a JSON list")
            for item in raw:
                if isinstance(item, str):
                    t = item
                elif isinstance(item, dict) and "text" in item:
                    t = str(item.get("text", ""))
                else:
                    continue
                key = canonicalize_experience_text(t)
                if key:
                    blacklist.add(key)

        return cls(
            cfg=cfg,
            experiences=exps,
            index_texts=texts,
            surface_texts=surface_texts,
            doc_tags=doc_tags,
            doc_triggers=doc_triggers,
            bm25_to_exp_idx=bm25_to_exp_idx,
            bm25=bm25,
            blacklist=blacklist,
        )


def _ranked_docs_for_query(bank: PreparedBank, *, query: str) -> tuple[list[int], list[float]]:
    scores = bank.bm25.score(query)
    ranked = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    if not ranked:
        return [], scores

    if bank.cfg.retrieval_schema_filter:
        q_norm, q_tokens = prepare_query(query)
        ranked = [
            i
            for i in ranked
            if allow_experience_for_query(
                bank.experiences[int(bank.bm25_to_exp_idx[int(i)])],
                query_norm=q_norm,
                query_tokens=q_tokens,
                mode=str(bank.cfg.retrieval_schema_filter_mode),
                min_token_len=int(bank.cfg.retrieval_schema_filter_min_token_len),
            )
        ]

    if bank.cfg.retrieval_tag_filter:
        q_tags = extract_tags(query)
        ranked = [i for i in ranked if allow_doc_for_query_tags(doc_tags=bank.doc_tags[i], query_tags=q_tags)]

    if bank.cfg.retrieval_trigger_filter:
        q_triggers = extract_triggers(query)
        ranked = filter_ranked_by_triggers(
            ranked,
            doc_triggers=bank.doc_triggers,
            query_triggers=q_triggers,
            mode=str(bank.cfg.retrieval_trigger_filter_mode),
            k=int(bank.cfg.retrieval_top_k),
            backfill=bool(bank.cfg.retrieval_trigger_backfill),
        )

    # Apply blacklist as a doc-level filter: blacklisted docs are simply unavailable for injection.
    if bank.blacklist:
        ranked = [i for i in ranked if canonicalize_experience_text(bank.surface_texts[int(i)]) not in bank.blacklist]
    return ranked, scores


def compute_bank_features(bank: PreparedBank, *, query: str) -> dict[str, float]:
    ranked, scores = _ranked_docs_for_query(bank, query=query)
    k = int(bank.cfg.retrieval_top_k)
    chosen = ranked[:k] if k > 0 else []

    feats: dict[str, float] = {}
    feats["retrieval_any"] = 1.0 if chosen else 0.0
    feats["retrieval_n_ranked"] = float(len(ranked))
    feats["retrieval_n_chosen"] = float(len(chosen))

    top_score = float(scores[chosen[0]]) if chosen else 0.0
    second_score = float(scores[chosen[1]]) if len(chosen) >= 2 else 0.0
    feats["retrieval_top_score"] = float(top_score)
    feats["retrieval_top_gap"] = float(top_score - second_score)

    # Overlap signals on the top doc (if present).
    q_tags = extract_tags(query)
    q_triggers = extract_triggers(query)
    feats["q_len_words"] = float(len([w for w in query.split() if w.strip()]))
    feats["q_len_chars"] = float(len(query))
    feats["q_tags_n"] = float(len(q_tags))
    feats["q_triggers_n"] = float(len(q_triggers))

    if chosen:
        top_i = int(chosen[0])
        d_tags = bank.doc_tags[top_i]
        d_trig = bank.doc_triggers[top_i]
        feats["doc_tags_n"] = float(len(d_tags))
        feats["doc_triggers_n"] = float(len(d_trig))
        feats["tag_overlap_n"] = float(len(d_tags & q_tags))
        feats["trigger_overlap_n"] = float(len(d_trig & q_triggers))
        feats["doc_is_generic"] = 1.0 if not d_trig else 0.0
        feats["doc_blacklisted"] = 1.0 if canonicalize_experience_text(bank.surface_texts[top_i]) in bank.blacklist else 0.0
    else:
        feats["doc_tags_n"] = 0.0
        feats["doc_triggers_n"] = 0.0
        feats["tag_overlap_n"] = 0.0
        feats["trigger_overlap_n"] = 0.0
        feats["doc_is_generic"] = 0.0
        feats["doc_blacklisted"] = 0.0

    # If bank has a strict min_score gate, expose it as a feature (policy can learn to respect it).
    feats["retrieval_min_score"] = float(bank.cfg.retrieval_min_score) if bank.cfg.retrieval_min_score is not None else -1.0
    feats["retrieval_top_meets_min"] = (
        1.0 if (bank.cfg.retrieval_min_score is not None and top_score >= float(bank.cfg.retrieval_min_score)) else 0.0
    )

    return feats


def compute_shared_features(*, query: str, baseline_conf: float | None) -> dict[str, float]:
    feats: dict[str, float] = {}
    if baseline_conf is None or not np.isfinite(float(baseline_conf)):
        feats["base_conf_missing"] = 1.0
        feats["base_conf"] = 0.0
    else:
        feats["base_conf_missing"] = 0.0
        feats["base_conf"] = float(baseline_conf)

    # Reuse trigger vocabulary as one-hot features (cheap, schema-friendly).
    q_triggers = extract_triggers(query)
    for name in sorted(q_triggers):
        feats[f"q_trig_{name}"] = 1.0
    feats["q_trig_any"] = 1.0 if q_triggers else 0.0
    return feats


@dataclass(frozen=True)
class BankModels:
    help_model: LinearBinaryModel
    hurt_model: LinearBinaryModel

    def net_score(self, features: dict[str, float]) -> float:
        return float(self.help_model.predict_proba(features) - self.hurt_model.predict_proba(features))


@dataclass(frozen=True)
class ApplicabilityPolicy:
    version: int
    tau: float
    banks: dict[str, BankConfig]
    models: dict[str, BankModels]

    def decide(self, *, query: str, baseline_conf: float | None, prepared: dict[str, PreparedBank]) -> tuple[str, dict]:
        """Return (action, debug). action is 'baseline' or bank name."""
        shared = compute_shared_features(query=query, baseline_conf=baseline_conf)
        best_bank = "baseline"
        best_score = float(self.tau)
        debug: dict = {"tau": float(self.tau), "banks": {}}
        for name, bank in prepared.items():
            feats = {**shared, **compute_bank_features(bank, query=query)}
            score = float(self.models[name].net_score(feats))
            debug["banks"][name] = {"score": score}
            if score > best_score:
                best_score = score
                best_bank = name
        return best_bank, debug

    def to_json(self) -> dict:
        def _dump_model(m: LinearBinaryModel) -> dict:
            return {
                "feature_names": list(m.feature_names),
                "coef": list(m.coef),
                "intercept": float(m.intercept),
                "mean": list(m.mean),
                "scale": list(m.scale),
            }

        return {
            "version": int(self.version),
            "tau": float(self.tau),
            "banks": {k: dataclasses.asdict(v) for k, v in self.banks.items()},
            "models": {
                k: {"help_model": _dump_model(v.help_model), "hurt_model": _dump_model(v.hurt_model)}
                for k, v in self.models.items()
            },
        }

    @classmethod
    def from_json(cls, obj: dict) -> "ApplicabilityPolicy":
        def _load_model(d: dict) -> LinearBinaryModel:
            return LinearBinaryModel(
                feature_names=[str(x) for x in d.get("feature_names", [])],
                coef=[float(x) for x in d.get("coef", [])],
                intercept=float(d.get("intercept", 0.0)),
                mean=[float(x) for x in d.get("mean", [])],
                scale=[float(x) for x in d.get("scale", [])],
            )

        banks_raw = obj.get("banks", {})
        banks: dict[str, BankConfig] = {}
        for name, cfg in (banks_raw or {}).items():
            if not isinstance(cfg, dict):
                continue
            banks[str(name)] = BankConfig(**cfg)

        models_raw = obj.get("models", {})
        models: dict[str, BankModels] = {}
        for name, m in (models_raw or {}).items():
            if not isinstance(m, dict):
                continue
            models[str(name)] = BankModels(help_model=_load_model(m.get("help_model", {})), hurt_model=_load_model(m.get("hurt_model", {})))

        return cls(version=int(obj.get("version", 1)), tau=float(obj.get("tau", 0.0)), banks=banks, models=models)


def fit_logistic_models(
    *,
    feature_rows: list[dict[str, float]],
    help_labels: list[int],
    hurt_labels: list[int],
    feature_names: list[str] | None = None,
    seed: int = 0,
) -> BankModels:
    """Fit two logistic regressions (help vs hurt) with standardization; return JSON-serializable models."""
    if len(feature_rows) != len(help_labels) or len(feature_rows) != len(hurt_labels):
        raise ValueError("feature_rows and labels must have the same length")
    if not feature_rows:
        raise ValueError("empty training data")

    # Determine feature set.
    if feature_names is None:
        keys: set[str] = set()
        for r in feature_rows:
            keys.update(str(k) for k in r.keys())
        feature_names = sorted(keys)

    X = np.zeros((len(feature_rows), len(feature_names)), dtype=np.float32)
    for i, r in enumerate(feature_rows):
        for j, name in enumerate(feature_names):
            X[i, j] = float(r.get(name, 0.0))

    # Standardize.
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    Xn = (X - mean) / scale

    # Lazy import (sklearn is used elsewhere in this repo; keep this module import-light).
    from sklearn.linear_model import LogisticRegression

    def _fit(y: list[int]) -> LinearBinaryModel:
        y_arr = np.asarray(y, dtype=np.int64)
        clf = LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="liblinear",
            class_weight="balanced",
            random_state=int(seed),
            max_iter=200,
        )
        clf.fit(Xn, y_arr)
        coef = clf.coef_.reshape(-1).astype(np.float64)
        intercept = float(clf.intercept_.reshape(-1)[0])
        return LinearBinaryModel(
            feature_names=list(feature_names or []),
            coef=[float(x) for x in coef.tolist()],
            intercept=float(intercept),
            mean=[float(x) for x in mean.astype(np.float64).tolist()],
            scale=[float(x) for x in scale.astype(np.float64).tolist()],
        )

    return BankModels(help_model=_fit(help_labels), hurt_model=_fit(hurt_labels))
