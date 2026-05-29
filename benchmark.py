"""Benchmark runners: single model and full comparison suite."""

from ollama_client import OllamaError, generate
from utils import estimate_tokens, get_ram_usage_mb


def _empty_result(model: str, prompt: str, error: str) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "response": "",
        "total_time_sec": 0.0,
        "prompt_eval_sec": 0.0,
        "generation_eval_sec": 0.0,
        "tokens_per_second": None,
        "output_tokens": 0,
        "response_length": 0,
        "ram_usage_mb": get_ram_usage_mb(),
        "quality_score": 0,
        "error": error,
    }


def run_single_benchmark(model: str, prompt: str) -> dict:
    """
    Run one model against one prompt and collect timing and resource metrics.
    """
    ram_before = get_ram_usage_mb()

    try:
        data = generate(model, prompt)
    except OllamaError as exc:
        result = _empty_result(model, prompt, str(exc))
        result["ram_usage_mb"] = ram_before
        return result

    ram_after = get_ram_usage_mb()
    response_text = data["response"]
    output_tokens = data["output_tokens"]

    if output_tokens == 0 and response_text:
        output_tokens = estimate_tokens(response_text)

    return {
        "model": model,
        "prompt": prompt,
        "response": response_text,
        "total_time_sec": data["total_time_sec"],
        "prompt_eval_sec": data["prompt_eval_sec"],
        "generation_eval_sec": data["generation_eval_sec"],
        "tokens_per_second": data["tokens_per_second"],
        "output_tokens": output_tokens,
        "response_length": len(response_text),
        "ram_usage_mb": round((ram_before + ram_after) / 2, 1),
        "quality_score": 0,
        "error": None,
    }


def run_benchmark_suite(models: list[str], prompt: str) -> list[dict]:
    """
    Run the same prompt against each model sequentially.

    Sequential runs avoid RAM contention and give fair per-model readings.
    """
    results = []
    for model in models:
        results.append(run_single_benchmark(model, prompt))
    return results
