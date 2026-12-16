"""Teacher LLM generation backends: offline vLLM, stdlib HTTP APIs, and deterministic mock."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from optimal_c.data import strip_c_comments
from optimal_c.teacher.types import TeacherBackend

_OPENAI_COMPAT_DEFAULTS: dict[str, tuple[str, tuple[str, ...], str | None]] = {
    "vllm_server": ("http://127.0.0.1:8000/v1", ("VLLM_API_KEY",), "EMPTY"),
    "openai_compat": ("http://127.0.0.1:8000/v1", ("OPENAI_API_KEY", "VLLM_API_KEY"), "EMPTY"),
    "openrouter": ("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",), None),
    "deepinfra": ("https://api.deepinfra.com/v1/openai", ("DEEPINFRA_API_KEY",), None),
    "openai": ("https://api.openai.com/v1", ("OPENAI_API_KEY",), None),
}

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_FENCE_RE = re.compile(r"```[ \t]*[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)
_IF_BOOL_ASSIGN_RE = re.compile(
    r"if\s*\(([^;{}]+)\)\s*\{?\s*([A-Za-z_]\w*)\s*=\s*1\s*;\s*\}?\s*"
    r"else\s*\{?\s*\2\s*=\s*0\s*;\s*\}?\s*return\s+\2\s*;",
    re.DOTALL,
)
_IF_BOOL_RETURN_RE = re.compile(
    r"if\s*\(([^;{}]+)\)\s*\{?\s*return\s+1\s*;\s*\}?\s*"
    r"else\s*\{?\s*return\s+0\s*;\s*\}?",
    re.DOTALL,
)


def _sanitize_url(url: str) -> str:
    """Strip query string and fragment from a URL before logging or raising errors."""
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _post_json_with_retry(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    max_retries: int = 5,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """POST JSON using stdlib urllib with exponential backoff on 429/5xx/URLError."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    safe_url = _sanitize_url(url)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                msg = f"Expected JSON object from {safe_url}, got {type(parsed).__name__}"
                raise RuntimeError(msg)  # noqa: TRY004
            if parsed.get("error"):
                raise RuntimeError(f"API error from {safe_url}: {parsed['error']}")
            return parsed
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in _RETRYABLE_STATUS_CODES or attempt + 1 >= max_retries:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:500]
                except OSError:
                    detail = str(exc)
                raise RuntimeError(f"HTTP {exc.code} from {safe_url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                raise RuntimeError(f"Network error calling {safe_url}: {exc}") from exc

        time.sleep(min(30.0, 1.0 * (2**attempt)))

    raise RuntimeError(f"Failed calling {safe_url} after {max_retries} attempts: {last_exc}")


def _extract_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


class EmptyModelResponse(RuntimeError):
    """A valid provider response contained no generated text."""


class OfflineVLLMBackend:
    """Offline vLLM batch inference backend (zero external API spend on Colab A100/H100)."""

    def __init__(
        self,
        model: str,
        *,
        max_model_len: int = 4096,
        tensor_parallel_size: int = 1,
        quantization: str | None = None,
        dtype: str = "auto",
    ) -> None:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "The 'vllm' package is required for provider='vllm'. "
                "Install it with 'pip install vllm' or use an HTTP/mock provider."
            ) from exc

        self._sampling_params_cls = SamplingParams
        kwargs: dict[str, Any] = {
            "model": model,
            "max_model_len": max_model_len,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": dtype,
        }
        if quantization is not None:
            kwargs["quantization"] = quantization
        self._llm = LLM(**kwargs)

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        tokenizer = self._llm.get_tokenizer()
        if hasattr(tokenizer, "apply_chat_template"):
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return (
            "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages)
            + "\n\nASSISTANT:\n"
        )

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}.")
        if not messages_batch:
            return []

        prompts = [self._format_prompt(messages) for messages in messages_batch]
        eff_temp = 0.0 if (num_candidates == 1 and temperature <= 0) else temperature
        sampling_params = self._sampling_params_cls(
            n=num_candidates,
            temperature=eff_temp,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )
        outputs = self._llm.generate(prompts, sampling_params)

        results: list[list[str]] = []
        for req_out in outputs:
            texts = [str(out.text) for out in req_out.outputs[:num_candidates]]
            if len(texts) < num_candidates:
                raise RuntimeError(
                    f"vLLM returned {len(texts)} outputs for requested num_candidates={num_candidates}."
                )
            results.append(texts)
        return results


class OpenAICompatBackend:
    """Stdlib HTTP client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        api_base: str | None = None,
    ) -> None:
        default_base, env_vars, default_key = _OPENAI_COMPAT_DEFAULTS[provider]
        base = (api_base or default_base).rstrip("/")
        self._url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self._provider = provider
        self._model = model
        self._env_vars = env_vars
        self._default_key = default_key

    def _resolve_api_key(self) -> str:
        for env_name in self._env_vars:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        if self._default_key is not None:
            return self._default_key
        joined = " or ".join(self._env_vars)
        raise RuntimeError(
            f"Missing API key for provider={self._provider!r}. Set {joined} in the environment."
        )

    def _generate_for_prompt(
        self,
        messages: list[dict[str, str]],
        headers: dict[str, str],
        *,
        num_candidates: int,
        eff_temp: float,
        top_p: float,
        max_new_tokens: int,
    ) -> list[str]:
        safe_url = _sanitize_url(self._url)
        completions: list[str] = []
        while len(completions) < num_candidates:
            remaining = num_candidates - len(completions)
            payload: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
                "n": remaining,
                "temperature": eff_temp,
                "top_p": top_p,
                "max_tokens": max_new_tokens,
            }
            resp = _post_json_with_retry(self._url, payload, headers)
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                raise RuntimeError(f"Empty or missing 'choices' in response from {safe_url}.")
            for choice in choices:
                if len(completions) >= num_candidates:
                    break
                msg = choice.get("message", {}) if isinstance(choice, dict) else {}
                text = _extract_message_content(msg.get("content", ""))
                if not text.strip():
                    empty = (
                        isinstance(msg.get("content"), (str, list))
                        or msg.get("refusal")
                        or ("content" in msg and msg["content"] is None)
                        or (isinstance(choice, dict)
                            and choice.get("finish_reason") in ("content_filter", "length"))
                    )
                    error = EmptyModelResponse if empty else RuntimeError
                    raise error(f"Empty message content in response from {safe_url}.")
                completions.append(text)
        return completions[:num_candidates]

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}.")
        if not messages_batch:
            return []

        api_key = self._resolve_api_key()
        headers = {"Authorization": f"Bearer {api_key}"}
        eff_temp = 0.0 if (num_candidates == 1 and temperature <= 0) else temperature

        return [
            self._generate_for_prompt(
                messages,
                headers,
                num_candidates=num_candidates,
                eff_temp=eff_temp,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )
            for messages in messages_batch
        ]


class AnthropicBackend:
    """Stdlib HTTP client for Anthropic Messages API (/v1/messages)."""

    def __init__(self, model: str, *, api_base: str | None = None) -> None:
        base = (api_base or "https://api.anthropic.com").rstrip("/")
        self._url = base if base.endswith("/messages") else f"{base}/v1/messages"
        self._model = model

    def _resolve_api_key(self) -> str:
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "Missing API key for provider='anthropic'. Set ANTHROPIC_API_KEY in the environment."
            )
        return key

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}.")
        if not messages_batch:
            return []

        api_key = self._resolve_api_key()
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        eff_temp = 0.0 if (num_candidates == 1 and temperature <= 0) else temperature
        safe_url = _sanitize_url(self._url)

        results: list[list[str]] = []
        for messages in messages_batch:
            system_parts = [m["content"] for m in messages if m.get("role") == "system"]
            conv_msgs = [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m.get("role") != "system"
            ]
            completions: list[str] = []
            for _ in range(num_candidates):
                payload: dict[str, Any] = {
                    "model": self._model,
                    "messages": conv_msgs,
                    "max_tokens": max_new_tokens,
                    "temperature": eff_temp,
                    "top_p": top_p,
                }
                if system_parts:
                    payload["system"] = "\n\n".join(system_parts)
                resp = _post_json_with_retry(self._url, payload, headers)
                text = _extract_message_content(resp.get("content", []))
                if not text.strip():
                    empty = isinstance(resp.get("content"), (str, list))
                    error = EmptyModelResponse if empty else RuntimeError
                    raise error(f"Empty or missing 'content' in response from {safe_url}.")
                completions.append(text)
            results.append(completions)
        return results


class GeminiBackend:
    """Stdlib HTTP client for Google Gemini generateContent API."""

    def __init__(self, model: str, *, api_base: str | None = None) -> None:
        self._base = (api_base or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self._model = model

    def _resolve_api_key(self) -> str:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "Missing API key for provider='gemini'. Set GEMINI_API_KEY in the environment."
            )
        return key

    @staticmethod
    def _build_payload(
        messages: list[dict[str, str]],
        *,
        candidate_count: int,
        eff_temp: float,
        top_p: float,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": eff_temp,
                "topP": top_p,
                "maxOutputTokens": max_new_tokens,
                "candidateCount": candidate_count,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    def _generate_for_prompt(
        self,
        url: str,
        headers: dict[str, str],
        messages: list[dict[str, str]],
        *,
        num_candidates: int,
        eff_temp: float,
        top_p: float,
        max_new_tokens: int,
    ) -> list[str]:
        safe_url = _sanitize_url(url)
        completions: list[str] = []
        while len(completions) < num_candidates:
            remaining = num_candidates - len(completions)
            payload = self._build_payload(
                messages,
                candidate_count=remaining,
                eff_temp=eff_temp,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )
            resp = _post_json_with_retry(url, payload, headers=headers)
            candidates = resp.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise RuntimeError(f"Empty or missing 'candidates' in response from {safe_url}.")
            for cand in candidates:
                if len(completions) >= num_candidates:
                    break
                content = cand.get("content", {}) if isinstance(cand, dict) else {}
                parts = content.get("parts", []) if isinstance(content, dict) else []
                text = _extract_message_content(parts)
                if not text.strip():
                    empty = isinstance(cand, dict) and (
                        (isinstance(content, dict) and isinstance(content.get("parts"), list))
                        or cand.get("finishReason") in ("SAFETY", "MAX_TOKENS", "RECITATION")
                    )
                    error = EmptyModelResponse if empty else RuntimeError
                    raise error(f"Empty candidate text in response from {safe_url}.")
                completions.append(text)
        return completions[:num_candidates]

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}.")
        if not messages_batch:
            return []

        api_key = self._resolve_api_key()
        model_path = self._model if self._model.startswith("models/") else f"models/{self._model}"
        url = f"{self._base}/{model_path}:generateContent"
        headers = {"x-goog-api-key": api_key}
        eff_temp = 0.0 if (num_candidates == 1 and temperature <= 0) else temperature

        return [
            self._generate_for_prompt(
                url,
                headers,
                messages,
                num_candidates=num_candidates,
                eff_temp=eff_temp,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )
            for messages in messages_batch
        ]


class MockTeacherBackend:
    """Deterministic offline backend for testing without network or GPU."""

    def __init__(self, model: str = "mock-teacher") -> None:
        self._model = model

    @staticmethod
    def _extract_user_c(messages: list[dict[str, str]]) -> str:
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        fences = _FENCE_RE.findall(user_text)
        if fences:
            return fences[-1].strip()
        return user_text.strip()

    @staticmethod
    def _clean_lines(code: str) -> str:
        lines = [line.rstrip(" \t") for line in code.replace("\r\n", "\n").split("\n")]
        collapsed: list[str] = []
        prev_blank = False
        for line in lines:
            is_blank = not line.strip()
            if is_blank and prev_blank:
                continue
            collapsed.append(line)
            prev_blank = is_blank
        return "\n".join(collapsed).strip()

    def _rewrite_variant(self, code: str, variant_idx: int) -> str:
        no_comments = self._clean_lines(strip_c_comments(code))
        if variant_idx == 0:
            rewritten = _IF_BOOL_ASSIGN_RE.sub(
                lambda m: f"return ({m.group(1).strip()}) != 0;",
                no_comments,
            )
            rewritten = _IF_BOOL_RETURN_RE.sub(
                lambda m: f"return ({m.group(1).strip()}) != 0;",
                rewritten,
            )
            return f"```c\n{self._clean_lines(rewritten)}\n```"
        if variant_idx == 1:
            return f"```c\n{no_comments}\n```"
        rewritten = _IF_BOOL_ASSIGN_RE.sub(
            lambda m: f"return ({m.group(1).strip()}) ? 1 : 0;",
            no_comments,
        )
        return f"```c\n{self._clean_lines(rewritten)}\n```"

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        if num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}.")
        _ = (temperature, top_p, max_new_tokens)

        results: list[list[str]] = []
        for messages in messages_batch:
            source = self._extract_user_c(messages)
            results.append([self._rewrite_variant(source, idx) for idx in range(num_candidates)])
        return results


def create_teacher_backend(
    provider: str,
    model: str,
    *,
    api_base: str | None = None,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
    quantization: str | None = None,
    dtype: str = "auto",
) -> TeacherBackend:
    """Instantiate a teacher backend by provider name."""
    norm_provider = provider.strip().lower()
    if norm_provider == "vllm":
        return OfflineVLLMBackend(
            model=model,
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            quantization=quantization,
            dtype=dtype,
        )
    if norm_provider in _OPENAI_COMPAT_DEFAULTS:
        return OpenAICompatBackend(provider=norm_provider, model=model, api_base=api_base)
    if norm_provider == "anthropic":
        return AnthropicBackend(model=model, api_base=api_base)
    if norm_provider == "gemini":
        return GeminiBackend(model=model, api_base=api_base)
    if norm_provider == "mock":
        return MockTeacherBackend(model=model)
    raise ValueError(f"Unsupported teacher provider: {provider!r}")
