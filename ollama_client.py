"""Ollama local HTTP API client for offline model inference."""

import requests

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT = 300  # seconds — large models can be slow on first run


class OllamaError(Exception):
    """Raised when Ollama is unreachable or a request fails."""


def is_ollama_running() -> bool:
    """Return True if the Ollama server responds to a health check."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return response.status_code == 200
    except requests.RequestException:
        return False


def list_installed_models() -> list[str]:
    """Return names of models currently available in Ollama."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
        data = response.json()
        return [model["name"] for model in data.get("models", [])]
    except requests.ConnectionError:
        raise OllamaError(
            "Ollama is not running. Start it with: ollama serve"
        ) from None
    except requests.RequestException as exc:
        raise OllamaError(f"Failed to list models: {exc}") from exc


def generate(model: str, prompt: str) -> dict:
    """
    Run a non-streaming generation request against Ollama.

    Returns a dict with:
        response, total_time_sec, prompt_eval_sec, generation_eval_sec,
        output_tokens, tokens_per_second
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=DEFAULT_TIMEOUT,
        )
    except requests.ConnectionError:
        raise OllamaError(
            "Ollama is not running. Start it with: ollama serve"
        ) from None
    except requests.Timeout:
        raise OllamaError(
            f"Request timed out after {DEFAULT_TIMEOUT}s for model '{model}'."
        ) from None
    except requests.RequestException as exc:
        raise OllamaError(f"Request failed: {exc}") from exc

    if response.status_code == 404:
        raise OllamaError(
            f"Model '{model}' is not installed. Run: ollama pull {model}"
        )

    if not response.ok:
        detail = response.text.strip() or response.reason
        raise OllamaError(f"Ollama error ({response.status_code}): {detail}")

    data = response.json()

    total_ns = data.get("total_duration", 0)
    prompt_eval_ns = data.get("prompt_eval_duration", 0)
    eval_ns = data.get("eval_duration", 0)
    output_tokens = data.get("eval_count", 0)

    total_time_sec = total_ns / 1e9
    prompt_eval_sec = prompt_eval_ns / 1e9
    generation_eval_sec = eval_ns / 1e9

    tokens_per_second = None
    if eval_ns > 0 and output_tokens > 0:
        tokens_per_second = output_tokens / (eval_ns / 1e9)

    return {
        "response": data.get("response", ""),
        "total_time_sec": round(total_time_sec, 3),
        "prompt_eval_sec": round(prompt_eval_sec, 3),
        "generation_eval_sec": round(generation_eval_sec, 3),
        "output_tokens": output_tokens,
        "tokens_per_second": (
            round(tokens_per_second, 2) if tokens_per_second else None
        ),
    }
