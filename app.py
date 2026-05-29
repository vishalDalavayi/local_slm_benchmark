"""Local SLM Benchmark — Streamlit UI for offline Ollama model comparison."""

import streamlit as st
import plotly.express as px
import pandas as pd

from benchmark import run_benchmark_suite
from ollama_client import is_ollama_running, list_installed_models, OllamaError
from utils import (
    PRESET_PROMPTS,
    compute_recommendations,
    export_csv,
    export_json,
    merge_model_options,
    results_to_dataframe,
    timestamped_filename,
)

st.set_page_config(
    page_title="Local SLM Benchmark",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Session state ---
if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = []
if "quality_scores" not in st.session_state:
    st.session_state.quality_scores = {}


def apply_quality_scores(results: list[dict]) -> list[dict]:
    """Merge user quality ratings into result dicts."""
    updated = []
    for r in results:
        copy = dict(r)
        model = copy["model"]
        if model in st.session_state.quality_scores:
            copy["quality_score"] = st.session_state.quality_scores[model]
        updated.append(copy)
    return updated


def render_sidebar():
    st.sidebar.title("Local SLM Benchmark")
    st.sidebar.caption("Compare small language models offline with Ollama.")

    running = is_ollama_running()
    if running:
        st.sidebar.success("Ollama is running")
        try:
            installed = list_installed_models()
            if installed:
                st.sidebar.markdown("**Installed models**")
                for name in installed:
                    st.sidebar.text(f"• {name}")
            else:
                st.sidebar.warning("No models installed yet.")
        except OllamaError as exc:
            st.sidebar.error(str(exc))
    else:
        st.sidebar.error("Ollama is not running")
        st.sidebar.markdown(
            "Start Ollama, then pull models:\n\n"
            "```bash\nollama serve\nollama pull llama3.2:3b\n```"
        )

    with st.sidebar.expander("Why local SLMs?"):
        st.markdown(
            """
            **Privacy** — prompts and responses never leave your machine.

            **Latency** — no network round-trip; speed depends on your CPU/GPU.

            **Cost** — no per-token API fees after hardware is in place.

            **Hardware** — larger models need more RAM and a capable GPU for speed.
            """
        )


def render_model_selection(model_options: list[str]) -> list[str]:
    st.subheader("1. Select models to compare")
    defaults = ["llama3.2:3b", "mistral:7b", "gemma2:2b"]
    cols = st.columns(3)
    selected = []
    for i, col in enumerate(cols):
        with col:
            default_idx = 0
            if defaults[i] in model_options:
                default_idx = model_options.index(defaults[i])
            choice = st.selectbox(
                f"Model {i + 1}",
                model_options,
                index=default_idx,
                key=f"model_select_{i}",
            )
            selected.append(choice)
    return selected


def render_prompt_input() -> str:
    st.subheader("2. Benchmark prompt")
    categories = ["Custom"] + list(PRESET_PROMPTS.keys())
    category = st.selectbox("Preset category", categories, key="preset_category")

    if "last_preset_category" not in st.session_state:
        st.session_state.last_preset_category = category
    if category != st.session_state.last_preset_category:
        if category != "Custom":
            st.session_state.prompt_input = PRESET_PROMPTS[category]
        st.session_state.last_preset_category = category

    prompt = st.text_area(
        "Prompt",
        height=140,
        placeholder="Enter a prompt to run against all three models...",
        key="prompt_input",
    )
    return prompt.strip()


def render_side_by_side(results: list[dict]):
    st.subheader("3. Model outputs")
    cols = st.columns(3)
    for col, result in zip(cols, results):
        with col:
            st.markdown(f"### {result['model']}")
            if result.get("error"):
                st.error(result["error"])
            else:
                st.text_area(
                    "Response",
                    value=result["response"],
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"response_{result['model']}",
                )
                st.caption(
                    f"⏱ {result['total_time_sec']}s total · "
                    f"📊 {result.get('tokens_per_second') or 'N/A'} tok/s · "
                    f"📝 {result['response_length']} chars · "
                    f"💾 {result['ram_usage_mb']} MB RAM"
                )


def render_quality_scoring(results: list[dict]):
    st.subheader("4. Quality scoring (1–5)")
    st.caption("Rate each response manually. Scores feed into recommendations.")
    cols = st.columns(3)
    for col, result in zip(cols, results):
        if result.get("error"):
            continue
        with col:
            model = result["model"]
            current = st.session_state.quality_scores.get(model, 3)
            score = st.slider(
                f"Score: {model}",
                min_value=1,
                max_value=5,
                value=current,
                key=f"quality_{model}",
            )
            st.session_state.quality_scores[model] = score


def render_charts(results: list[dict]):
    successful = [r for r in results if not r.get("error")]
    if not successful:
        return

    st.subheader("6. Comparison charts")
    df = pd.DataFrame(
        {
            "Model": [r["model"] for r in successful],
            "Total Time (s)": [r["total_time_sec"] for r in successful],
            "Tokens/sec": [
                r.get("tokens_per_second") or 0 for r in successful
            ],
            "Response Length": [r["response_length"] for r in successful],
        }
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.bar(
            df,
            x="Model",
            y="Total Time (s)",
            title="Latency by model",
            color="Model",
        )
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(
            df,
            x="Model",
            y="Tokens/sec",
            title="Tokens per second",
            color="Model",
        )
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        fig = px.bar(
            df,
            x="Model",
            y="Response Length",
            title="Response length (chars)",
            color="Model",
        )
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)


def render_recommendations(rec: dict):
    if not rec:
        return
    st.subheader("7. Recommendations")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Fastest",
            rec["fastest"],
            f"{rec['fastest_time']}s",
        )
    with c2:
        st.metric(
            "Most verbose",
            rec["most_verbose"],
            f"{rec['most_verbose_length']} chars",
        )
    with c3:
        if "best_quality" in rec:
            st.metric(
                "Best quality",
                rec["best_quality"],
                f"Score {rec['best_quality_score']}/5",
            )
        else:
            st.metric("Best quality", "—", "Add scores above")
    with c4:
        st.metric("Best balanced", rec["best_balanced"], "Speed + quality")


def render_export(results: list[dict], df: pd.DataFrame):
    st.subheader("8. Export results")
    if not results:
        st.info("Run a benchmark first to enable export.")
        return

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Export CSV", use_container_width=True):
            path = timestamped_filename("csv")
            export_csv(df, path)
            st.success(f"Saved to `{path}`")
            st.download_button(
                "Download CSV",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
            )
    with col2:
        if st.button("Export JSON", use_container_width=True):
            path = timestamped_filename("json")
            export_json(results, path)
            st.success(f"Saved to `{path}`")
            st.download_button(
                "Download JSON",
                data=path.read_bytes(),
                file_name=path.name,
                mime="application/json",
            )


def main():
    render_sidebar()

    st.title("Local SLM Benchmark")
    st.markdown(
        "Compare **three local language models** on the same hardware. "
        "All inference runs through **Ollama** — fully offline, no cloud APIs."
    )

    installed: list[str] = []
    if is_ollama_running():
        try:
            installed = list_installed_models()
        except OllamaError:
            pass

    model_options = merge_model_options(installed)
    selected_models = render_model_selection(model_options)
    prompt = render_prompt_input()

    run_clicked = st.button("Run Benchmark", type="primary", use_container_width=False)

    if run_clicked:
        if not prompt:
            st.warning("Please enter a prompt before running.")
        elif len(set(selected_models)) < len(selected_models):
            st.warning("Please select three different models.")
        elif not is_ollama_running():
            st.error("Ollama is not running. Start it with: `ollama serve`")
        else:
            with st.spinner("Running benchmark across all models…"):
                results = run_benchmark_suite(selected_models, prompt)
                st.session_state.benchmark_results = results

    results = apply_quality_scores(st.session_state.benchmark_results)

    if results:
        render_side_by_side(results)
        render_quality_scoring(results)
        # Re-apply scores after sliders may have changed
        results = apply_quality_scores(st.session_state.benchmark_results)

        st.subheader("5. Benchmark table")
        df = results_to_dataframe(results)
        st.dataframe(df, use_container_width=True, hide_index=True)

        render_charts(results)
        render_recommendations(compute_recommendations(results))
        render_export(results, df)


if __name__ == "__main__":
    main()
