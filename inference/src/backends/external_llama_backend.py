"""External llama-server HTTP backend for exam, dialogue, and word explainer APIs.

Calls a llama-server instance running natively on the Mac host (Metal-accelerated)
via HTTP. Uses standard library urllib for zero external dependencies and maximum portability.

Set via environment variable:
  EXTERNAL_LLM_URL → base URL of the llama-server (e.g. http://192.168.2.1:9090)
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Iterable

try:
    from ..config import EXTERNAL_LLM_URL
except (ImportError, AttributeError):
    EXTERNAL_LLM_URL = os.getenv("EXTERNAL_LLM_URL", "http://192.168.2.1:9090")

logger = logging.getLogger("lang_learn.backends.external_llama")


def _get_base_url() -> str:
    return os.getenv("EXTERNAL_LLM_URL", EXTERNAL_LLM_URL).rstrip("/")


def health_check() -> bool:
    """Check if the external llama-server is reachable."""
    try:
        url = f"{_get_base_url()}/health"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok"
    except Exception as e:
        logger.warning("External LLM health check failed: %s", e)
        return False


def _format_prompt(prompt: str) -> tuple[str, str]:
    """Wrap prompt in Gemma's turn format with anti-rambling prefixing."""
    if "JSON array" in prompt or "[\n  {" in prompt:
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n[", "["
    if (
        "JSON object" in prompt
        or "{\n" in prompt
        or "Return ONLY a valid JSON" in prompt
        or "Respond with ONLY a JSON object" in prompt
    ):
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{{", "{"
    if prompt.strip().endswith("Person A:"):
        base_prompt = prompt.rstrip()[:-len("Person A:")].rstrip()
        return f"<start_of_turn>user\n{base_prompt}<end_of_turn>\n<start_of_turn>model\nPerson A:\n", "Person A:\n"
    return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n", ""


def _build_payload(formatted_prompt: str, max_tokens: int, temperature: float, stream: bool) -> dict:
    """Build /completion request payload with KV prompt caching enabled."""
    return {
        "prompt": formatted_prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "top_k": 40,
        "repeat_penalty": 1.1,
        "cache_prompt": True,
        "stream": stream,
        "stop": ["<end_of_turn>", "</s>"],
    }


def generate_external(
    prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> str:
    """Generate text using the external llama-server.

    Uses Gemma's turn template with prompt prefixing to ensure instant, valid output.
    """
    formatted_prompt, prefix = _format_prompt(prompt)
    payload = _build_payload(formatted_prompt, max_tokens=max_tokens, temperature=temperature, stream=False)

    url = f"{_get_base_url()}/completion"
    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={"Content-Type": "application/json"}
    )

    logger.info("Calling external LLM at %s (max_tokens=%d)", url, max_tokens)
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    content = prefix + (data.get("content") or "").strip()
    tokens_used = data.get("tokens_predicted", len(content.split()))
    logger.info("External LLM response: %d chars, ~%d tokens", len(content), tokens_used)
    return content


def generate_external_stream(
    prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> Iterable[str]:
    """Stream tokens from the external llama-server via SSE."""
    formatted_prompt, initial_token = _format_prompt(prompt)
    payload = _build_payload(formatted_prompt, max_tokens=max_tokens, temperature=temperature, stream=True)

    if initial_token:
        yield initial_token

    url = f"{_get_base_url()}/completion"
    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if not data_str or data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                token = chunk.get("content", "")
                if token:
                    yield token
                if chunk.get("stop", False):
                    break
            except (ValueError, KeyError, IndexError):
                continue
