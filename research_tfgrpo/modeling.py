from __future__ import annotations

import dataclasses
import os
from typing import Iterable

import torch
from collections.abc import Mapping

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CompileConfig,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.utils import logging as hf_logging


class StopAfterToken(StoppingCriteria):
    def __init__(self, token_id: int, after: int):
        self.token_id = token_id
        self.after = after
        self._seen = False
        self._count_after = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[0] != 1:
            return False
        last_token = int(input_ids[0, -1].item())
        if not self._seen:
            if last_token == self.token_id:
                self._seen = True
                self._count_after = 0
            return False
        self._count_after += 1
        return self._count_after >= self.after


class ForceCloseThinkProcessor(LogitsProcessor):
    def __init__(self, *, think_token_id: int, end_think_token_id: int, max_think_tokens: int, bias: float = 8.0):
        self.think_token_id = int(think_token_id)
        self.end_think_token_id = int(end_think_token_id)
        self.max_think_tokens = int(max_think_tokens)
        self.bias = float(bias)
        self._prompt_len: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.max_think_tokens <= 0 or self.bias <= 0:
            return scores
        if input_ids.shape[0] != 1:
            return scores
        if self._prompt_len is None:
            # First call happens before generating new tokens; record prompt length so we can
            # ignore <think> / </think> mentions in the prompt text itself.
            self._prompt_len = int(input_ids.shape[1])
        ids = input_ids[0, self._prompt_len :]
        think_pos = (ids == self.think_token_id).nonzero(as_tuple=False)
        if think_pos.numel() == 0:
            return scores
        last_think = int(think_pos[-1].item())

        end_pos = (ids == self.end_think_token_id).nonzero(as_tuple=False)
        last_end = int(end_pos[-1].item()) if end_pos.numel() else -1
        if last_think <= last_end:
            return scores

        tokens_since_think = int(ids.shape[0] - 1 - last_think)
        if tokens_since_think < self.max_think_tokens:
            return scores
        scores[0, self.end_think_token_id] += self.bias
        return scores


class DigitsOnlyAfterThinkProcessor(LogitsProcessor):
    def __init__(self, *, end_think_token_id: int, allowed_token_ids: list[int], mask_value: float = -1e10):
        self.end_think_token_id = int(end_think_token_id)
        self.allowed_token_ids = [int(t) for t in allowed_token_ids]
        self.mask_value = float(mask_value)
        self._prompt_len: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[0] != 1:
            return scores
        if self._prompt_len is None:
            # First call happens before generating new tokens; record prompt length so we can
            # ignore `</think>` mentions in the prompt text itself.
            self._prompt_len = int(input_ids.shape[1])
        # Only activate once the model has generated `</think>` (not when the prompt merely mentions it).
        if (input_ids[0, self._prompt_len :] == self.end_think_token_id).any().item():
            allowed_scores = scores[0, self.allowed_token_ids].clone()
            scores[0, :] = self.mask_value
            scores[0, self.allowed_token_ids] = allowed_scores
        return scores


def digits_only_allowed_token_ids(tokenizer: AutoTokenizer) -> list[int]:
    """Compute a tokenizer-agnostic allowlist for numeric-only decoding after </think>.

    We allow any token whose *decoded* string is:
      - whitespace-only, or
      - a sign ('+'/'-'), or
      - digits-only (including multi-digit pieces).

    This is more robust than inspecting `tokenizer.get_vocab()` token strings directly, because many
    tokenizers use non-whitespace prefix markers (e.g. 'Ġ', '▁') to represent leading spaces.
    """

    vocab_size = getattr(tokenizer, "vocab_size", None)
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        vocab_size = len(tokenizer.get_vocab())

    allowed: list[int] = []
    for tid in range(int(vocab_size)):
        try:
            s = tokenizer.decode([int(tid)], skip_special_tokens=False)
        except Exception:
            continue
        stripped = str(s).strip()
        if stripped == "" or stripped in {"+", "-"} or stripped.isdigit():
            allowed.append(int(tid))
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        allowed.append(int(eos))
    return sorted(set(int(t) for t in allowed))


@dataclasses.dataclass(frozen=True)
class LoadedModel:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer


def load_model(model_path: str, *, torch_dtype: torch.dtype = torch.float16) -> LoadedModel:
    try:
        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass
    try:
        import torch._dynamo as dynamo

        dynamo.config.recompile_limit = int(os.environ.get("TFGRPO_DYNAMO_RECOMPILE_LIMIT", "128"))
        dynamo.config.cache_size_limit = int(os.environ.get("TFGRPO_DYNAMO_CACHE_SIZE_LIMIT", "128"))
    except Exception:
        pass
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        # Some chat/instruct models (e.g. Llama variants) do not define a pad token.
        # For generation/scoring we can safely reuse EOS as padding.
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = model.to("cuda")
    model.eval()
    return LoadedModel(model=model, tokenizer=tokenizer)


def apply_chat_template(
    tokenizer: AutoTokenizer, messages: list[dict[str, str]], *, enable_thinking: bool | None = None
) -> dict[str, torch.Tensor]:
    # Some chat templates (e.g. Qwen3) support `enable_thinking`. Keep this helper minimal and
    # best-effort: callers can request disabling thinking to get cleaner, non-<think> outputs.
    base_kwargs = {"add_generation_prompt": True, "return_tensors": "pt"}
    if enable_thinking is None:
        try:
            enc = tokenizer.apply_chat_template(messages, tokenize=True, **base_kwargs)
        except TypeError:
            enc = tokenizer.apply_chat_template(messages, **base_kwargs)
    else:
        try:
            enc = tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=bool(enable_thinking), **base_kwargs)
        except TypeError:
            try:
                enc = tokenizer.apply_chat_template(messages, enable_thinking=bool(enable_thinking), **base_kwargs)
            except TypeError:
                enc = tokenizer.apply_chat_template(messages, **base_kwargs)

    # HF can return:
    # - a tensor (older behavior)
    # - a BatchEncoding/dict with "input_ids" (newer behavior)
    # - a string (format-only behavior); in that case, tokenize the rendered prompt.
    if isinstance(enc, torch.Tensor):
        input_ids = enc
        attention_mask = input_ids.ne(tokenizer.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask}
    if isinstance(enc, str):
        tok = tokenizer(enc, return_tensors="pt")
        input_ids = tok["input_ids"]
        attention_mask = tok.get("attention_mask")
        if not isinstance(attention_mask, torch.Tensor):
            attention_mask = input_ids.ne(tokenizer.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask}
    if (isinstance(enc, Mapping) or hasattr(enc, "__getitem__")) and "input_ids" in enc:
        input_ids = enc["input_ids"]  # type: ignore[index]
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids, dtype=torch.long)
        attention_mask = enc.get("attention_mask") if hasattr(enc, "get") else None  # type: ignore[attr-defined]
        if not isinstance(attention_mask, torch.Tensor):
            attention_mask = input_ids.ne(tokenizer.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    # Last resort: assume it's a sequence of ids.
    input_ids = torch.as_tensor(enc, dtype=torch.long)
    attention_mask = input_ids.ne(tokenizer.pad_token_id)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def generate(
    loaded: LoadedModel,
    *,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float | None = None,
    top_p: float | None = None,
    logits_processor: list | None = None,
    bad_words_ids: list[list[int]] | None = None,
    stop_after_token_id: int | None = None,
    stop_after_token_count: int = 0,
    enable_thinking: bool | None = None,
) -> list[int]:
    inputs = apply_chat_template(loaded.tokenizer, messages, enable_thinking=enable_thinking)
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": loaded.tokenizer.pad_token_id,
        "eos_token_id": loaded.tokenizer.eos_token_id,
    }
    cache_impl = os.environ.get("TFGRPO_CACHE_IMPLEMENTATION", "dynamic").strip().lower()
    if cache_impl in {"static", "dynamic"}:
        gen_kwargs["cache_implementation"] = cache_impl
    if os.environ.get("TFGRPO_ENABLE_COMPILE") in {"1", "true", "TRUE"}:
        gen_kwargs["compile_config"] = CompileConfig(dynamic=True)
    if do_sample:
        if temperature is not None:
            gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p

    if logits_processor:
        gen_kwargs["logits_processor"] = LogitsProcessorList(logits_processor)

    if bad_words_ids:
        gen_kwargs["bad_words_ids"] = bad_words_ids

    if stop_after_token_id is not None and stop_after_token_count > 0:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopAfterToken(token_id=stop_after_token_id, after=stop_after_token_count)]
        )

    with torch.no_grad():
        if os.environ.get("TFGRPO_ENABLE_COMPILE") in {"1", "true", "TRUE"}:
            out = loaded.model.generate(**inputs, **gen_kwargs)
        else:
            try:
                import torch._dynamo as dynamo

                # Some PyTorch builds set `torch._dynamo.config.raise_on_ctx_manager_usage=True`,
                # which disallows using Dynamo context managers. Use decorator form instead.
                out = dynamo.disable(loaded.model.generate)(**inputs, **gen_kwargs)
            except Exception:
                out = loaded.model.generate(**inputs, **gen_kwargs)

    new_ids = out[0][inputs["input_ids"].shape[1] :].tolist()
    return new_ids


def generate_with_logprobs(
    loaded: LoadedModel,
    *,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float | None = None,
    top_p: float | None = None,
    logits_processor: list | None = None,
    bad_words_ids: list[list[int]] | None = None,
    stop_after_token_id: int | None = None,
    stop_after_token_count: int = 0,
    enable_thinking: bool | None = None,
) -> tuple[list[int], list[float]]:
    """Greedy generation with per-token log-probabilities.

    Note: this helper currently supports `do_sample=False` only (used in evaluation scripts).
    """
    if do_sample:
        raise ValueError("generate_with_logprobs currently supports do_sample=False only")
    if temperature is not None or top_p is not None:
        raise ValueError("temperature/top_p are not supported when do_sample=False")
    if bad_words_ids:
        raise ValueError("bad_words_ids is not supported in generate_with_logprobs")

    # Fast path: generate, then score the generated tokens with a single teacher-forced forward pass
    # under the model's *raw* distribution.
    #
    # This is much faster than step-by-step decoding, especially for long generations.
    # Note: if `logits_processor` is provided, it affects generation, but we still score under the raw
    # model distribution (i.e., we do not re-apply processors during scoring). This is desirable for
    # our confidence signal, which should reflect the base model's uncertainty.
    inputs = apply_chat_template(loaded.tokenizer, messages, enable_thinking=enable_thinking)
    prompt_ids = inputs["input_ids"].to("cuda")
    if prompt_ids.shape[0] != 1:
        raise ValueError("generate_with_logprobs currently supports batch_size=1 only")

    pad_token_id = loaded.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = loaded.tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0

    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": pad_token_id,
        "eos_token_id": loaded.tokenizer.eos_token_id,
    }
    cache_impl = os.environ.get("TFGRPO_CACHE_IMPLEMENTATION", "dynamic").strip().lower()
    if cache_impl in {"static", "dynamic"}:
        gen_kwargs["cache_implementation"] = cache_impl
    if os.environ.get("TFGRPO_ENABLE_COMPILE") in {"1", "true", "TRUE"}:
        gen_kwargs["compile_config"] = CompileConfig(dynamic=True)

    if logits_processor:
        gen_kwargs["logits_processor"] = LogitsProcessorList(logits_processor)

    if stop_after_token_id is not None and stop_after_token_count > 0:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopAfterToken(token_id=stop_after_token_id, after=stop_after_token_count)]
        )

    prompt_inputs = {"input_ids": prompt_ids}
    prompt_len = int(prompt_ids.shape[1])

    with torch.no_grad():
        if os.environ.get("TFGRPO_ENABLE_COMPILE") in {"1", "true", "TRUE"}:
            full_ids = loaded.model.generate(**prompt_inputs, **gen_kwargs)
        else:
            try:
                import torch._dynamo as dynamo

                full_ids = dynamo.disable(loaded.model.generate)(**prompt_inputs, **gen_kwargs)
            except Exception:
                full_ids = loaded.model.generate(**prompt_inputs, **gen_kwargs)

        # Score under the model's raw distribution (teacher forcing on generated tokens).
        attention_mask = full_ids.ne(int(pad_token_id))
        out = loaded.model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)

    gen_len = int(full_ids.shape[1] - prompt_len)
    if gen_len <= 0:
        return [], []
    new_ids = full_ids[0, prompt_len:].tolist()

    logits = out.logits[0]
    # logits[t] predicts token at t+1.
    logits_next = logits[prompt_len - 1 : prompt_len - 1 + gen_len, :]
    target = full_ids[0, prompt_len : prompt_len + gen_len]
    lp = torch.log_softmax(logits_next, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
    return new_ids, lp.detach().float().cpu().tolist()


def decode(tokenizer: AutoTokenizer, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
    return tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)
