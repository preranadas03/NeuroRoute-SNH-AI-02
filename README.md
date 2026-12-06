# NeuroRoute (SNH-AI-02) — Self-Optimizing AI Inference Architecture

Adaptive AI inference engine that dynamically synthesizes a custom computational DAG for every query across **Complexity Estimation**, **Multimodal Analysis (Vision & Audio)**, **Hybrid BM25+TF-IDF RAG**, **Symbolic Math Tools (SymPy)**, **Tiered Models (`1.5B` / `8B` / `70B`)**, **Cross-Model Verification**, and **Confidence-Gated Automatic Escalation**.

## Architecture Pipeline

```
Input (Text / Image / Audio / Budget Caps)
  │
  ▼
Complexity & Risk Estimator (<10 ms)
  │  Scores reasoning depth, knowledge need, tool need, risk, ambiguity, modality
  ▼
Dynamic Model/Tool DAG Generator (NetworkX)
  │  Synthesizes custom graph + allocates latency/cost/step budget
  ▼
Parallel Execution Engine
  ├── Vision Analyzer (OpenCV / Pillow)
  ├── Audio Spectral Analyzer (WAV / NumPy FFT)
  ├── Hybrid BM25 + TF-IDF RAG Retriever
  ├── Symbolic Tool Sandbox (SymPy Solver / Calculus / Stats / Units)
  └── Tiered Models: NanoRoute-1.5B | CoreMind-8B | UltraReason-70B
  │
  ▼
Cross-Model Verifier Critic (for high-risk / escalated outputs)
  │
  ▼
Confidence Gate ──(Pass)──▶ Early-Exit / Final Output
       │
   (Fail & within budget)
       ▼
Automatic Escalation (mutates DAG to higher tier + RAG + Verifier)
```

## Example Pathways

| Query Type | Synthesized Pathway | Typical Latency | Escalation |
|---|---|---|---|
| **Easy** (`"What is the capital of France?"`) | `Small(1.5B)` | ~115 ms | Early Exit |
| **Moderate RAG** (`"Explain Basel III CET1 and LCR"`) | `RAG -> Medium(8B)` | ~540 ms | Early Exit |
| **Tool-Augmented** (`"Solve x^2 - 5*x + 6 = 0"`) | `SymPy-Tool -> Medium(8B)` | ~500 ms | Early Exit |
| **Ambiguous / Escalation** (`"Why did it fail in production?"`) | `Small(1.5B)` &rarr; Gate Fail &rarr; `Medium(8B)` | ~600 ms | Auto-Escalated |
| **High-Risk** (`"Warfarin + ibuprofen safety?"`) | `RAG -> Large(70B) -> Verifier` | ~2.2 sec | Critic Verified |

## Quick Start

### 1. Run the Interactive Web Control Plane
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser to explore:
- **Inference & DAG Studio**: Run preset or custom queries, attach PNG/JPG images or WAV audio, inspect the live SVG DAG, and see automatic escalation in action.
- **Benchmark vs Fixed Pipelines**: Run the 20-query comparative evaluation against Fixed Small (`1.5B`), Fixed RAG+Medium (`8B`), and Fixed Large (`70B + Verifier`).
- **Knowledge Base & Components**: Inspect registered component cost/latency profiles and ingest custom documents into the live RAG index.

### 2. Run via CLI
```bash
python cli.py query "Explain Basel III CET1 and LCR requirements"
python cli.py benchmark
```

### 3. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

## Optional Live LLM Backends
By default, NeuroRoute runs out-of-the-box in **Hybrid Local Engine** mode with zero external API keys required. You can optionally switch the UI backend selector (or `llm_mode`) to:
- `ollama` (connects to `http://127.0.0.1:11434`, configurable via `NEUROROUTE_OLLAMA_SMALL/MEDIUM/LARGE`)
- `openai` (connects to `OPENAI_API_KEY` / `OPENAI_BASE_URL`)

