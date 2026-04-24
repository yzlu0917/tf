from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml


@dataclass(frozen=True)
class RemoteLLMConfig:
    base_url: str
    model: str
    api_key: str
    # Optional requests-per-minute cap (best-effort).
    limit_rpm: int | None = None
    timeout_s: float = 120.0
    max_retries: int = 2


def load_remote_llm_config(path: str | Path, profile: str) -> RemoteLLMConfig:
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping at {cfg_path}")
    if profile not in data or not isinstance(data.get(profile), dict):
        raise ValueError(f"missing profile={profile!r} in {cfg_path}")
    p = dict(data[profile])

    base_url = str(p.get("base_url") or "").strip()
    if not base_url:
        raise ValueError(f"profile={profile!r} is missing base_url")

    model = str(p.get("endpoint") or p.get("model") or "").strip()
    if not model:
        raise ValueError(f"profile={profile!r} is missing endpoint/model")

    api_key = str(p.get("api_key") or "").strip()
    if not api_key:
        raise ValueError(f"profile={profile!r} is missing api_key")

    limit = p.get("limit")
    limit_rpm = int(limit) if isinstance(limit, (int, float)) and int(limit) > 0 else None

    timeout_s = float(p.get("timeout_s") or 120.0)
    max_retries = int(p.get("max_retries") or 2)

    return RemoteLLMConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        limit_rpm=limit_rpm,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )


class RemoteChatLLM:
    """OpenAI-compatible Chat Completions client (best-effort).

    Tested against ByteDance/Volcengine Ark-style `/api/v3/chat/completions` endpoints.
    """

    def __init__(self, cfg: RemoteLLMConfig):
        self.cfg = dataclasses.replace(cfg)
        self._last_call_s: float | None = None

    def chat(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        self._maybe_sleep_for_ratelimit()
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            # Different OpenAI-compatible providers accept one or both of these.
            "Authorization": f"Bearer {self.cfg.api_key}",
            "X-Api-Key": self.cfg.api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": False,
        }
        if extra_body:
            body.update(dict(extra_body))

        last_err: Exception | None = None
        for attempt in range(int(self.cfg.max_retries) + 1):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=float(self.cfg.timeout_s))
                if resp.status_code >= 400:
                    # Avoid echoing secrets: do not include headers/body in the error.
                    raise RuntimeError(f"remote LLM HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                content = _extract_chat_content(data)
                if content is None:
                    raise RuntimeError(f"remote LLM: missing content field in response keys={sorted(data.keys())}")
                self._last_call_s = time.time()
                return str(content)
            except Exception as e:
                last_err = e
                if attempt >= int(self.cfg.max_retries):
                    break
                time.sleep(min(2.0 ** attempt, 8.0))
        raise last_err or RuntimeError("remote LLM call failed")

    def _maybe_sleep_for_ratelimit(self) -> None:
        if not self.cfg.limit_rpm or self.cfg.limit_rpm <= 0:
            return
        min_interval = 60.0 / float(self.cfg.limit_rpm)
        if self._last_call_s is None:
            return
        elapsed = time.time() - float(self._last_call_s)
        if elapsed < min_interval:
            time.sleep(float(min_interval - elapsed))


def _extract_chat_content(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    msg = first.get("message")
    if isinstance(msg, dict) and "content" in msg:
        return msg.get("content")
    # Some providers return `text` directly.
    if "text" in first:
        return first.get("text")
    return None

