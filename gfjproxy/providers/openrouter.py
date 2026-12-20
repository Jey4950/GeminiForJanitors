from typing import Any

import httpx2

from .._globals import PROCESS_TIMEOUT, PROXY_NAME, PROXY_URL
from ..http_client import http_client
from ..logging import xlog
from ..models import JaiMessage, JaiResult, JaiResultMetadata, JaiResultTokenUsage
from ..statistics import track_stats
from ..xuiduser import XUID


def openrouter_generate_content(
    user: XUID,
    api_key: str,
    model: str,
    messages: list[JaiMessage],
    settings: dict[str, Any] | None = None,
) -> JaiResult:
    """Wrapper around OpenRouter's Chat Completions API."""
    openrouter_request: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"content": message.content, "role": message.role}
            for message in messages
        ],
    }

    for key, value in (settings or {}).items():
        if key in ("temperature", "max_tokens", "top_k", "top_p", "frequency_penalty"):
            openrouter_request[key] = value
        elif key == "repetition_penalty":
            openrouter_request["presence_penalty"] = value

    # Gemini 4 reasoning control
    base = model.split(":", 1)[0].removeprefix("openrouter/")
    if base in {
        "google/gemini-4-neon",
        "google/gemini-4-carbon",
        "google/gemini-4-argon",
        "google/gemini-4-hydrogen",
        "google/gemini-4-helium",
    }:
        effort = (settings or {}).get("reasoning_effort")
        if effort not in ("low", "medium", "high"):
            effort = "low"
        openrouter_request["reasoning"] = {"effort": effort}
        xlog(user, f"OpenRouter reasoning effort: {effort}")

    if (settings or {}).get("search"):
        openrouter_request["tools"] = [
            {"type": "openrouter:web_search", "parameters": {"engine": "native"}}
        ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": PROXY_URL,
        "X-Title": PROXY_NAME,
    }

    try:
        openrouter_response = http_client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            json=openrouter_request,
            headers=headers,
            timeout=PROCESS_TIMEOUT,
        )
        openrouter_response.raise_for_status()
        openrouter_result = openrouter_response.json()
    except httpx2.TimeoutException:
        track_stats("openrouter.time_out")
        return JaiResult(504, "Gateway Timeout")
    except httpx2.HTTPStatusError as e:
        message = "Error from OpenRouter"
        extras = ""
        try:
            body = e.response.json()
        except ValueError:
            body = {}
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            if error_code := error.get("code"):
                message += f" ({error_code})"
            if error_message := error.get("message"):
                message += f": {error_message}"
            if error_metadata := error.get("metadata"):
                if isinstance(error_metadata, dict):
                    extras = str(error_metadata.get("raw", ""))
                else:
                    extras = str(error_metadata)

        if e.response.is_client_error:
            track_stats("openrouter.failed.client")
        elif e.response.is_server_error:
            track_stats("openrouter.failed.server")
        else:
            track_stats("openrouter.failed.unknown")
        return JaiResult(e.response.status_code, message, extras=extras)
    except Exception as e:  # noqa: BLE001
        xlog(user, f"OpenRouter exception: {type(e).__name__}")
        track_stats("openrouter.failed.exception")
        return JaiResult(502, "Unhandled exception from OpenRouter.")

    if not isinstance(openrouter_result, dict):
        track_stats("openrouter.failed.anomalous")
        return JaiResult(502, "Invalid response from OpenRouter.")

    if isinstance(error := openrouter_result.get("error"), dict) and error:
        message = "Error from OpenRouter"
        if error_code := error.get("code"):
            message += f" ({error_code})"
        if error_message := error.get("message"):
            message += f": {error_message}"
        track_stats("openrouter.failed.anomalous")
        return JaiResult(502, message)

    try:
        text = str(openrouter_result["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        text = ""

    metadata = JaiResultMetadata()
    usage = openrouter_result.get("usage")
    if isinstance(usage, dict) and usage:
        completion_details = usage.get("completion_tokens_details")
        prompt_details = usage.get("prompt_tokens_details")
        reasoning_tokens = (
            completion_details.get("reasoning_tokens")
            if isinstance(completion_details, dict) else None
        )
        cached_tokens = (
            prompt_details.get("cached_tokens")
            if isinstance(prompt_details, dict) else None
        )
        prompt_tokens = usage.get("prompt_tokens")
        metadata.token_usage = JaiResultTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=reasoning_tokens,
            total_tokens=usage.get("total_tokens"),
        )
        xlog(user, f"Cached tokens: {cached_tokens}")
        xlog(user, f"OpenRouter cost (USD): {usage.get('cost')}")
        if isinstance(prompt_tokens, int) and prompt_tokens > 0 and isinstance(cached_tokens, int):
            xlog(user, f"Cache hit rate: {cached_tokens / prompt_tokens:.2%}")

    if not text:
        xlog(user, "No result text from OpenRouter")
        track_stats("openrouter.rejected")
        return JaiResult(502, "Response blocked/empty.", metadata=metadata)

    track_stats("openrouter.succeeded")
    return JaiResult(200, text, metadata=metadata)
