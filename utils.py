"""Shared helpers: presets, RAM, exports, and recommendations."""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import psutil

DEFAULT_MODELS = [
    "llama3.2:3b",
    "mistral:7b",
    "gemma2:2b",
    "qwen2.5:3b",
    "phi3:mini",
]

PRESET_PROMPTS = {
    "coding": (
        "Write a Python function that checks whether a string is a valid "
        "palindrome, ignoring spaces and punctuation. Include a short docstring "
        "and one example usage."
    ),
    "summarization": (
        "Summarize the following in 3 bullet points:\n\n"
        "Remote work has shifted how teams collaborate. Companies now balance "
        "flexibility with the need for in-person connection. Hybrid schedules "
        "and async communication tools have become standard."
    ),
    "reasoning": (
        "A farmer has 17 sheep. All but 9 die. How many sheep are left? "
        "Explain your reasoning step by step."
    ),
    "customer_support": (
        "A customer says their order arrived damaged and they need a refund "
        "within 48 hours. Write a professional, empathetic reply that explains "
        "next steps."
    ),
    "creative_writing": (
        "Write a 4-sentence micro-story about a lighthouse keeper who discovers "
        "a message in a bottle that changes their routine."
    ),
}

RESULTS_DIR = Path(__file__).parent / "results"


def get_ram_usage_mb() -> float:
    """Return current system RAM usage in megabytes."""
    used_bytes = psutil.virtual_memory().used
    return round(used_bytes / (1024 ** 2), 1)


def estimate_tokens(text: str) -> int:
    """Rough token estimate when Ollama does not return eval_count."""
    if not text.strip():
        return 0
    return max(1, int(len(text.split()) * 1.3))


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """Convert benchmark result dicts to a display-friendly DataFrame."""
    rows = []
    for r in results:
        if r.get("error"):
            continue
        rows.append(
            {
                "Model": r["model"],
                "Total Time (s)": r["total_time_sec"],
                "Prompt Eval (s)": r["prompt_eval_sec"],
                "Generation Eval (s)": r["generation_eval_sec"],
                "Tokens/sec": r.get("tokens_per_second") or "N/A",
                "Output Tokens": r["output_tokens"],
                "Response Length": r["response_length"],
                "RAM (MB)": r["ram_usage_mb"],
                "Quality Score": r.get("quality_score") or "—",
            }
        )
    return pd.DataFrame(rows)


def export_csv(df: pd.DataFrame, path: Path) -> None:
    """Write benchmark table to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def export_json(records: list[dict], path: Path) -> None:
    """Write full benchmark records (including responses) to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def timestamped_filename(extension: str) -> Path:
    """Build a timestamped path under results/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RESULTS_DIR / f"benchmark_{stamp}.{extension}"


def compute_recommendations(results: list[dict]) -> dict:
    """
    Identify fastest, most verbose, best quality, and best balanced models.

    Only successful runs (no error) are considered.
    """
    successful = [r for r in results if not r.get("error")]
    if not successful:
        return {}

    fastest = min(successful, key=lambda r: r["total_time_sec"])
    most_verbose = max(successful, key=lambda r: r["response_length"])

    scored = [r for r in successful if r.get("quality_score", 0) > 0]
    best_quality = None
    if scored:
        best_quality = max(scored, key=lambda r: r["quality_score"])

    # Balanced score: normalized speed (inverse time) + quality (1–5 or default 3)
    times = [r["total_time_sec"] for r in successful]
    min_t, max_t = min(times), max(times)

    def speed_norm(t: float) -> float:
        if max_t == min_t:
            return 1.0
        return 1.0 - (t - min_t) / (max_t - min_t)

    def quality_value(r: dict) -> float:
        q = r.get("quality_score", 0)
        return float(q) if q > 0 else 3.0

    qualities = [quality_value(r) for r in successful]
    min_q, max_q = min(qualities), max(qualities)

    def quality_norm(q: float) -> float:
        if max_q == min_q:
            return 1.0
        return (q - min_q) / (max_q - min_q)

    best_balanced = max(
        successful,
        key=lambda r: 0.5 * speed_norm(r["total_time_sec"])
        + 0.5 * quality_norm(quality_value(r)),
    )

    rec = {
        "fastest": fastest["model"],
        "fastest_time": fastest["total_time_sec"],
        "most_verbose": most_verbose["model"],
        "most_verbose_length": most_verbose["response_length"],
        "best_balanced": best_balanced["model"],
    }

    if best_quality:
        rec["best_quality"] = best_quality["model"]
        rec["best_quality_score"] = best_quality["quality_score"]

    return rec


def merge_model_options(installed: list[str]) -> list[str]:
    """Union of default models and installed models, preserving order."""
    seen = set()
    merged = []
    for name in DEFAULT_MODELS + installed:
        if name not in seen:
            seen.add(name)
            merged.append(name)
    return merged
