"""OpenAI-compatible LLM client with retries, timing and response caching."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import CACHE_DIR, get_settings
from src.rag.citations import strip_code_fence


class LLMNotConfigured(RuntimeError):
    pass


class LLMCallError(RuntimeError):
    pass


@dataclass
class LLMResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    model: str = ""
    attempts: int = 1


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM answer."""
    s = strip_code_fence(text)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = s.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(s[start:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise ValueError("模型输出不是合法 JSON 对象")


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
    ):
        s = get_settings()
        self.api_key = api_key if api_key is not None else s.api_key
        self.base_url = base_url or s.base_url
        self.model = model or s.model
        self.temperature = s.temperature if temperature is None else temperature
        self.max_tokens = s.max_tokens if max_tokens is None else max_tokens
        self.timeout = s.request_timeout if timeout is None else timeout
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR / "llm"
        self._client = None

    def is_configured(self) -> bool:
        return bool(self.api_key.strip())

    def _ensure_client(self):
        if not self.is_configured():
            raise LLMNotConfigured(
                "未配置 LLM_API_KEY。请在项目根目录的 .env 中填写 DeepSeek API Key "
                "（参考 .env.example），或设置环境变量 LLM_API_KEY。"
            )
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._client

    def _cache_key(self, messages: list[dict[str, str]], temperature: float, max_tokens: int, cache_extra: str) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra": cache_extra,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        cache_extra: str = "",
        use_cache: bool | None = None,
    ) -> LLMResult:
        temperature = self.temperature if temperature is None else temperature
        max_tokens = self.max_tokens if max_tokens is None else max_tokens
        use_cache = self.use_cache if use_cache is None else use_cache
        key = self._cache_key(messages, temperature, max_tokens, cache_extra)
        cache_path = self.cache_dir / f"{key}.json"
        if use_cache and cache_path.exists():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                return LLMResult(
                    content=data["content"],
                    prompt_tokens=int(data.get("prompt_tokens", 0)),
                    completion_tokens=int(data.get("completion_tokens", 0)),
                    latency_ms=0.0,
                    cached=True,
                    model=self.model,
                    attempts=1,
                )
            except Exception:
                pass

        client = self._ensure_client()
        last_error: Exception | None = None
        attempts = 0
        started = time.perf_counter()
        for attempt in range(1, 4):
            attempts = attempt
            try:
                completion = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = (completion.choices[0].message.content or "").strip()
                usage = getattr(completion, "usage", None)
                result = LLMResult(
                    content=content,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    cached=False,
                    model=self.model,
                    attempts=attempts,
                )
                if use_cache:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps(
                            {
                                "content": content,
                                "prompt_tokens": result.prompt_tokens,
                                "completion_tokens": result.completion_tokens,
                                "model": self.model,
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                return result
            except Exception as exc:  # network / rate limit / auth
                last_error = exc
                if attempt < 3:
                    time.sleep(1.2 * attempt)
        raise LLMCallError(f"调用大模型失败（model={self.model}）：{last_error!r}")
