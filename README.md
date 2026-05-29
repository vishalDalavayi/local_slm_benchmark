# Local SLM Benchmark

Compare **three small language models (SLMs)** on your own hardware using [Ollama](https://ollama.com)—fully offline, with no cloud APIs. This Streamlit app runs the same prompt against each model, measures speed and resource usage, lets you score response quality, and exports results to CSV or JSON.

> **Important:** This is a **local desktop application**, not a hosted web service. Each user installs Ollama and downloads models on their own machine. Pushing this repository does not deploy a public website.

---

## Quick start

```bash
# 1. Clone the repository
git clone https://github.com/vishalDalavayi/local_slm_benchmark.git
cd local_slm_benchmark

# 2. Install Python dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Install and start Ollama (https://ollama.com)
ollama serve                       # skip if Ollama is already running

# 4. Pull at least three chat models (required before benchmarking)
ollama pull llama3.2:3b
ollama pull gemma2:2b
ollama pull qwen2.5:3b

# 5. Run the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Confirm the sidebar shows **Ollama is running** and lists your installed models before clicking **Run Benchmark**.

---

## What this project does

| Capability | Description |
|------------|-------------|
| Model comparison | Run one prompt against three Ollama models sequentially on the same machine |
| Preset prompts | Coding, summarization, reasoning, customer support, creative writing |
| Performance metrics | Latency, tokens/sec, eval durations, response length, RAM usage |
| Quality scoring | Manual 1–5 ratings with recommendations (fastest, most verbose, best balanced) |
| Export | Save benchmark runs to `results/` as CSV or JSON |

**Tech stack:** Python · Streamlit · Ollama HTTP API · pandas · Plotly · psutil · requests

---

## What is included in this repository

| Included | Not included (user must install locally) |
|----------|---------------------------------------------|
| Application source code | Ollama runtime |
| `requirements.txt` | Downloaded model weights (GB-sized) |
| Preset prompts and UI | GPU drivers / hardware |
| Export folder structure (`results/`) | Cloud API keys (not used) |

Models are **not** bundled in git. Users run `ollama pull <model>` for each model they want to benchmark.

---

## Prerequisites

Before running the app, ensure you have:

- [ ] **Python 3.10+** (`python3 --version`)
- [ ] **[Ollama](https://ollama.com)** installed
- [ ] Ollama server running (`ollama serve` or the desktop app)
- [ ] At least **three chat models** pulled (see below—not embedding-only models)
- [ ] Sufficient disk space (~2–5 GB per model) and RAM (8 GB+ recommended for 3B models)

Verify Ollama is reachable:

```bash
curl http://localhost:11434/api/tags
```

List installed models:

```bash
ollama list
```

---

## Install Ollama

1. Download and install from [https://ollama.com](https://ollama.com) (macOS, Windows, or Linux).
2. Start the server if it is not already running:

   ```bash
   ollama serve
   ```

3. Confirm the API responds (see `curl` command above).

---

## Pull models

The app defaults to these models (you may choose any three installed in Ollama):

```bash
ollama pull llama3.2:3b
ollama pull mistral:7b
ollama pull gemma2:2b
ollama pull qwen2.5:3b
ollama pull phi3:mini
```

**Guidance:**

- **2B–3B models** — lower RAM use, faster on CPU; good for first runs.
- **7B models** (e.g. `mistral:7b`) — higher quality potential, slower and more memory-intensive.
- **Embedding models** (e.g. `nomic-embed-text`) — not supported for text generation in this app; pull chat models instead.

Run each `ollama pull` command separately and wait for `success` before starting the next.

---

## Run the application

From the project root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The terminal prints a local URL (typically `http://localhost:8501`). Use that URL in your browser.

To stop the app: press `Ctrl+C` in the terminal.

---

## How to use the UI

1. **Sidebar** — Check that **Ollama is running** and that your target models appear under **Installed models**.
2. **Select models** — Choose three different models in the dropdowns (only installed models will succeed).
3. **Enter a prompt** — Pick a preset category or select **Custom** and write your own prompt.
4. **Run Benchmark** — Models run one at a time; the first run after a pull may take longer.
5. **Review outputs** — Compare responses side by side with timing and throughput under each column.
6. **Score quality** — Rate each response 1–5; recommendations update based on your scores.
7. **Analyze** — Use the benchmark table, charts, and recommendation cards.
8. **Export** — Save CSV (summary) or JSON (full responses) via the export buttons; files are written to `results/`.

---

## Metrics measured

| Metric | Source |
|--------|--------|
| Total response time | Ollama `total_duration` (converted from nanoseconds to seconds) |
| Prompt eval duration | `prompt_eval_duration` |
| Generation eval duration | `eval_duration` |
| Tokens per second | `eval_count / eval_duration` when Ollama provides both |
| Output tokens | `eval_count`, or a word-based estimate if unavailable |
| Response length | Character count of the model output |
| RAM usage | System memory via `psutil` (MB), sampled around each run |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Sidebar: **Ollama is not running** | Run `ollama serve` or open the Ollama desktop app |
| **Model is not installed** | Run `ollama pull <model-name>` exactly as shown in the error |
| Only embedding models in sidebar | Pull chat models (`llama3.2:3b`, `gemma2:2b`, etc.) |
| Benchmark very slow | Use smaller 3B models; 7B on CPU can take several minutes per model |
| Empty table or charts | Ensure at least one model completed without error |
| `pip install` permission errors | Use a virtual environment: `python3 -m venv .venv` then activate it |

---

## Project structure

```
local-slm-benchmark/
├── app.py              # Streamlit UI
├── benchmark.py        # Sequential benchmark runner
├── ollama_client.py    # Ollama HTTP API client (localhost:11434)
├── utils.py            # Presets, exports, recommendations
├── requirements.txt    # Python dependencies
├── results/            # Exported runs (CSV/JSON gitignored)
├── README.md
└── .gitignore
```

---

## Why local SLMs matter

| Dimension | Local SLMs | Cloud APIs |
|-----------|------------|------------|
| **Privacy** | Data stays on your device | Prompts sent to third-party servers |
| **Latency** | No network hop; bounded by CPU/GPU | Network, queues, and provider load |
| **Cost** | Hardware cost only; no per-token fees | Ongoing usage charges at scale |
| **Hardware** | You control model size vs. RAM/VRAM | Provider manages infrastructure |

This project makes those tradeoffs concrete: same prompt, same machine, measurable speed and resource differences.

---

## Limitations

- Models run **sequentially** to avoid RAM contention and unfair comparisons.
- Results are **hardware-specific** and do not transfer across machines.
- Quality evaluation is **manual** (no automated rubric or LLM-as-judge).
- Token counts may be **approximate** when Ollama omits `eval_count`.
- Requires a working **local Ollama** installation; no cloud LLM fallback.

---

## Future improvements

- Benchmark history dashboard from saved JSON exports
- Optional parallel runs with RAM warnings
- Automated checks for coding prompts (e.g. syntax validation)
- In-app guidance to pull missing models

---

## Portfolio summary

Offline benchmarking application that compares three Ollama-hosted SLMs on latency, throughput, memory usage, and subjective quality—with visualization and export for reproducible, privacy-preserving evaluation on local hardware.

### Resume bullets

- Developed an offline SLM benchmarking application using Python, Streamlit, and Ollama to compare three local models on latency, throughput, and resource usage, with CSV/JSON export for reproducible evaluation.
- Designed a privacy-first workflow demonstrating tradeoffs between model size, hardware constraints, and response quality through manual scoring and data-driven recommendations (fastest, most verbose, best balanced).

---

## License

MIT — use freely for learning, research, and portfolio projects.
