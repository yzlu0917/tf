from __future__ import annotations

import dataclasses
from typing import Iterable


def _chunks(items: list[str], batch_size: int) -> Iterable[list[str]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be >0, got {batch_size}")
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _format_instruction(instruction: str | None, query: str, doc: str) -> str:
    if not instruction:
        instruction = "Given a web search query, retrieve relevant passages that answer the query"
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


def _score_pairs(
    *,
    tokenizer,
    model,
    token_true_id: int,
    token_false_id: int,
    prefix_tokens: list[int],
    suffix_tokens: list[int],
    max_pair_length: int,
    pairs: list[str],
    device: str,
    batch_size: int,
) -> list[float]:
    if not pairs:
        return []
    import torch

    scores: list[float] = []
    for batch_pairs in _chunks(pairs, int(batch_size)):
        inputs = tokenizer(
            batch_pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=int(max_pair_length),
        )
        for i, ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = prefix_tokens + ids + suffix_tokens
        batch = tokenizer.pad(inputs, padding=True, return_tensors="pt")
        batch = {k: v.to(model.device) for k, v in batch.items()}

        with torch.no_grad():
            logits = model(**batch).logits[:, -1, :]
        true = logits[:, int(token_true_id)]
        false = logits[:, int(token_false_id)]
        probs = torch.softmax(torch.stack([false, true], dim=1), dim=1)[:, 1]
        scores.extend(probs.detach().float().cpu().tolist())
    return scores


@dataclasses.dataclass
class Qwen3RerankerIndex:
    model_path: str
    texts: list[str]
    device: str = "cuda"
    batch_size: int = 16
    max_length: int = 2048
    instruction: str | None = None

    def __post_init__(self) -> None:
        from research_tfgrpo.retrieval import tokenize

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, padding_side="left")
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        torch_dtype = torch.float16 if str(self.device).startswith("cuda") else None
        self._model = AutoModelForCausalLM.from_pretrained(self.model_path, torch_dtype=torch_dtype).to(self.device).eval()

        self._token_false_id = int(self._tokenizer.convert_tokens_to_ids("no"))
        self._token_true_id = int(self._tokenizer.convert_tokens_to_ids("yes"))

        prefix = (
            '<|im_start|>system\n'
            'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n"
            "<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self._prefix_tokens = self._tokenizer.encode(prefix, add_special_tokens=False)
        self._suffix_tokens = self._tokenizer.encode(suffix, add_special_tokens=False)

        self._max_pair_length = int(self.max_length) - len(self._prefix_tokens) - len(self._suffix_tokens)
        if self._max_pair_length <= 0:
            raise ValueError("max_length is too small for reranker prompt prefix/suffix")

        self._doc_token_sets = [set(tokenize(t)) for t in self.texts]

    @classmethod
    def from_texts(
        cls,
        model_path: str,
        texts: list[str],
        *,
        device: str = "cuda",
        batch_size: int = 16,
        max_length: int = 2048,
        instruction: str | None = None,
    ) -> "Qwen3RerankerIndex":
        return cls(
            model_path=model_path,
            texts=list(texts),
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            instruction=instruction,
        )

    def score(self, query: str) -> list[float]:
        if not self.texts:
            return []

        pairs = [_format_instruction(self.instruction, query, doc) for doc in self.texts]
        return _score_pairs(
            tokenizer=self._tokenizer,
            model=self._model,
            token_true_id=self._token_true_id,
            token_false_id=self._token_false_id,
            prefix_tokens=self._prefix_tokens,
            suffix_tokens=self._suffix_tokens,
            max_pair_length=self._max_pair_length,
            pairs=pairs,
            device=str(self.device),
            batch_size=int(self.batch_size),
        )

    def score_subset(self, query: str, indices: list[int]) -> list[float]:
        """Score only a subset of documents (aligned with `indices`)."""
        if not indices:
            return []
        pairs = [_format_instruction(self.instruction, query, self.texts[i]) for i in indices]
        return _score_pairs(
            tokenizer=self._tokenizer,
            model=self._model,
            token_true_id=self._token_true_id,
            token_false_id=self._token_false_id,
            prefix_tokens=self._prefix_tokens,
            suffix_tokens=self._suffix_tokens,
            max_pair_length=self._max_pair_length,
            pairs=pairs,
            device=str(self.device),
            batch_size=int(self.batch_size),
        )

    def topk_mmr_from_scores(self, scores: list[float], k: int, *, lambda_mult: float = 0.7) -> list[int]:
        """Select diverse top-k via Maximal Marginal Relevance (MMR).

        Uses Jaccard similarity over token sets as a cheap redundancy measure.
        """
        if k <= 0 or not scores:
            return []
        lambda_mult = float(lambda_mult)
        if not (0.0 <= lambda_mult <= 1.0):
            raise ValueError(f"lambda_mult must be in [0,1], got {lambda_mult}")

        def _jaccard(a: set[str], b: set[str]) -> float:
            if not a and not b:
                return 0.0
            union = a | b
            if not union:
                return 0.0
            return len(a & b) / len(union)

        candidates = sorted(range(len(scores)), key=lambda i: (float(scores[i]), -i), reverse=True)
        selected: list[int] = []
        while candidates and len(selected) < k:
            best_i = None
            best_score = None
            for i in candidates:
                redundancy = 0.0
                if selected:
                    s_i = self._doc_token_sets[i]
                    redundancy = max(_jaccard(s_i, self._doc_token_sets[j]) for j in selected)
                mmr = lambda_mult * float(scores[i]) - (1.0 - lambda_mult) * redundancy
                if best_i is None or mmr > float(best_score):
                    best_i = i
                    best_score = mmr
            assert best_i is not None
            selected.append(best_i)
            candidates.remove(best_i)
        return selected
