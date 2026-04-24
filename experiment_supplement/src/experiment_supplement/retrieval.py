from __future__ import annotations

import dataclasses
import math
import os
import re
from collections import Counter


_WORD_RE = re.compile(r"[a-z]+")
_STOPWORDS = {w.strip().lower() for w in os.environ.get("TFGRPO_BM25_STOPWORDS", "").split(",") if w.strip()}


def tokenize(text: str) -> list[str]:
    # GSM8K is English; keep simple and deterministic.
    words = _WORD_RE.findall(text.lower())
    return [w for w in words if len(w) >= 3 and w not in _STOPWORDS]


@dataclasses.dataclass(frozen=True)
class BM25Index:
    docs: list[list[str]]
    doc_term_freqs: list[Counter[str]]
    doc_len: list[int]
    df: dict[str, int]
    idf: dict[str, float]
    avgdl: float
    k1: float = 1.2
    b: float = 0.75

    @classmethod
    def from_texts(cls, texts: list[str], *, k1: float = 1.2, b: float = 0.75) -> "BM25Index":
        docs = [tokenize(t) for t in texts]
        doc_term_freqs = [Counter(d) for d in docs]
        doc_len = [len(d) for d in docs]
        avgdl = (sum(doc_len) / len(doc_len)) if doc_len else 0.0

        df: dict[str, int] = {}
        for tf in doc_term_freqs:
            for term in tf.keys():
                df[term] = df.get(term, 0) + 1

        n_docs = len(docs)
        idf: dict[str, float] = {}
        for term, freq in df.items():
            # BM25+ style idf with +1 to avoid negative idf for very common terms.
            idf[term] = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        return cls(
            docs=docs,
            doc_term_freqs=doc_term_freqs,
            doc_len=doc_len,
            df=df,
            idf=idf,
            avgdl=avgdl,
            k1=k1,
            b=b,
        )

    def score(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.docs:
            return [0.0 for _ in self.docs]

        scores: list[float] = [0.0 for _ in self.docs]
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for i, tf in enumerate(self.doc_term_freqs):
            dl = self.doc_len[i] if self.doc_len[i] > 0 else 1
            norm = self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            s = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                f = float(tf[t])
                idf = self.idf.get(t, 0.0)
                s += idf * (f * (self.k1 + 1.0)) / (f + norm)
            scores[i] = s
        return scores

    def topk(self, query: str, k: int) -> list[int]:
        if k <= 0:
            return []
        scores = self.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return ranked[:k]

    def topk_mmr_from_scores(self, scores: list[float], k: int, *, lambda_mult: float = 0.7) -> list[int]:
        """Select diverse top-k via Maximal Marginal Relevance (MMR).

        MMR greedily trades off query relevance (BM25 score) vs redundancy with already-selected docs
        (measured by Jaccard similarity over token sets).
        """
        if k <= 0 or not scores:
            return []
        lambda_mult = float(lambda_mult)
        if not (0.0 <= lambda_mult <= 1.0):
            raise ValueError(f"lambda_mult must be in [0,1], got {lambda_mult}")

        doc_sets = [set(d) for d in self.docs]

        def _jaccard(a: set[str], b: set[str]) -> float:
            if not a and not b:
                return 0.0
            union = a | b
            if not union:
                return 0.0
            return len(a & b) / len(union)

        candidates = sorted(range(len(scores)), key=lambda i: (scores[i], -i), reverse=True)
        selected: list[int] = []
        while candidates and len(selected) < k:
            best_i = None
            best_score = None
            for i in candidates:
                redundancy = 0.0
                if selected:
                    s_i = doc_sets[i]
                    redundancy = max(_jaccard(s_i, doc_sets[j]) for j in selected)
                mmr = lambda_mult * float(scores[i]) - (1.0 - lambda_mult) * redundancy
                if best_i is None or mmr > float(best_score):
                    best_i = i
                    best_score = mmr
            assert best_i is not None
            selected.append(best_i)
            candidates.remove(best_i)
        return selected
