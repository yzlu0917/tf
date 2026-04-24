from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class EmbeddingIndex:
    model_path: str
    device: str = "cuda"
    batch_size: int = 32
    query_prompt_name: str | None = "query"
    query_prompt: str | None = None

    def __post_init__(self) -> None:
        # Lazy-loaded SentenceTransformer to keep import optional for non-embedding use cases.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_path, device=self.device)
        self._doc_emb = None

    @classmethod
    def from_texts(
        cls,
        model_path: str,
        texts: list[str],
        *,
        device: str = "cuda",
        batch_size: int = 32,
        query_prompt_name: str | None = "query",
        query_prompt: str | None = None,
    ) -> "EmbeddingIndex":
        idx = cls(
            model_path=model_path,
            device=device,
            batch_size=batch_size,
            query_prompt_name=query_prompt_name,
            query_prompt=query_prompt,
        )
        idx._encode_docs(texts)
        return idx

    def _encode_docs(self, texts: list[str]) -> None:
        import torch

        emb = self._model.encode(
            texts,
            batch_size=int(self.batch_size),
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        self._doc_emb = torch.as_tensor(emb, device=self.device, dtype=torch.float32)

    def _encode_queries(self, queries: list[str]):
        if not queries:
            return None
        import torch

        encode_kwargs = {"normalize_embeddings": True, "show_progress_bar": False, "batch_size": int(self.batch_size)}
        if self.query_prompt:
            try:
                q = self._model.encode(list(queries), prompt=str(self.query_prompt), **encode_kwargs)
            except TypeError:
                q = self._model.encode(list(queries), **encode_kwargs)
        elif self.query_prompt_name:
            try:
                q = self._model.encode(list(queries), prompt_name=str(self.query_prompt_name), **encode_kwargs)
            except (TypeError, ValueError):
                q = self._model.encode(list(queries), **encode_kwargs)
        else:
            q = self._model.encode(list(queries), **encode_kwargs)
        return torch.as_tensor(q, device=self._doc_emb.device if self._doc_emb is not None else self.device, dtype=torch.float32)

    def score(self, query: str) -> list[float]:
        if self._doc_emb is None or self._doc_emb.numel() == 0:
            return []
        import torch

        # Some embedding models (e.g., Qwen3-Embedding) provide optional query prompts/instructions
        # that improve retrieval quality. Fall back gracefully if the backend doesn't support it.
        encode_kwargs = {"normalize_embeddings": True, "show_progress_bar": False}
        if self.query_prompt:
            try:
                q = self._model.encode([query], prompt=str(self.query_prompt), **encode_kwargs)
            except TypeError:
                q = self._model.encode([query], **encode_kwargs)
        elif self.query_prompt_name:
            try:
                q = self._model.encode([query], prompt_name=str(self.query_prompt_name), **encode_kwargs)
            except (TypeError, ValueError):
                q = self._model.encode([query], **encode_kwargs)
        else:
            q = self._model.encode([query], **encode_kwargs)
        q_t = torch.as_tensor(q, device=self._doc_emb.device, dtype=torch.float32)
        scores = torch.matmul(q_t, self._doc_emb.T).squeeze(0)
        return scores.detach().float().cpu().tolist()

    def score_many(self, queries: list[str]) -> list[list[float]]:
        """Score many queries at once (batch-encode queries for speed)."""
        if self._doc_emb is None or self._doc_emb.numel() == 0 or not queries:
            return []
        import torch

        q_t = self._encode_queries(list(queries))
        if q_t is None:
            return []
        scores = torch.matmul(q_t, self._doc_emb.T)
        return scores.detach().float().cpu().tolist()

    def topk_mmr_from_scores(self, scores: list[float], k: int, *, lambda_mult: float = 0.7) -> list[int]:
        """Select diverse top-k via Maximal Marginal Relevance (MMR) using embedding cosine similarity."""
        if k <= 0 or not scores or self._doc_emb is None or self._doc_emb.numel() == 0:
            return []
        lambda_mult = float(lambda_mult)
        if not (0.0 <= lambda_mult <= 1.0):
            raise ValueError(f"lambda_mult must be in [0,1], got {lambda_mult}")

        import torch

        score_t = torch.as_tensor(scores, dtype=torch.float32, device="cpu")
        candidates = sorted(range(len(scores)), key=lambda i: (float(scores[i]), -i), reverse=True)
        selected: list[int] = []
        doc = self._doc_emb.detach()
        while candidates and len(selected) < k:
            best_i = None
            best_score = None
            for i in candidates:
                redundancy = 0.0
                if selected:
                    # embeddings are normalized: cosine similarity == dot product
                    sims = torch.matmul(doc[i : i + 1], doc[selected].T).squeeze(0)
                    redundancy = float(sims.max().item()) if sims.numel() else 0.0
                mmr = lambda_mult * float(score_t[i].item()) - (1.0 - lambda_mult) * redundancy
                if best_i is None or mmr > float(best_score):
                    best_i = i
                    best_score = mmr
            assert best_i is not None
            selected.append(best_i)
            candidates.remove(best_i)
        return selected
