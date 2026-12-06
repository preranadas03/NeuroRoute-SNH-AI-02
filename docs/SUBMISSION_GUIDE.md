# SpectoV National Hackathon (SNH) — Submission Guide (`SNH-AI-02`)

Use this guide to fill out every field of the **SNH Project Submission Form** cleanly and record a sharp `< 5 min` demo video.

---

## 1. Copy-Paste Answers for the Submission Form

### Project ID *
```text
SNH-AI-02
```

### Problem Statement *
```text
Modern AI systems predominantly rely on static, one-size-fits-all inference pipelines (Input -> Fixed Model -> Output). Consequently, trivial queries waste expensive large-model compute and latency, while complex, knowledge-dependent, mathematical, multimodal, or high-risk queries suffer hallucinations or failures when served by lightweight models. Current routing approaches typically select only a model tier rather than dynamically synthesizing an end-to-end computational pathway involving retrieval, deterministic tools, multimodal preprocessors, cross-model verification, and budget-aware escalation.
```

### Proposed Solution *
```text
NeuroRoute is a self-optimizing AI inference architecture implementing a 6-stage adaptive pipeline: Input -> Complexity Estimator -> Model/Tool Graph Generation -> Execution -> Confidence Check -> Escalation/Termination.

For each incoming request (text, optional image/audio, and optional latency/cost caps), a lightweight (<10ms) Complexity & Risk Estimator scores reasoning depth, domain knowledge need, symbolic tool need, risk sensitivity, prompt ambiguity, and modality cues. Using NetworkX, the Dynamic Graph Generator synthesizes and validates a tailored Directed Acyclic Graph (DAG) across 9 registered components: NanoRoute-1.5B (Small), CoreMind-8B (Medium), UltraReason-70B (Large), Cross-Model Verifier Critic, Hybrid BM25+TF-IDF RAG Retriever, SymPy Symbolic Tool Sandbox, OpenCV/Pillow Vision Preprocessor, and NumPy FFT Audio Analyzer.

After execution, a multi-signal Confidence Gate evaluates calibrated confidence against risk-adjusted thresholds (0.74 standard, 0.86 high-risk). Confident outputs exit early to save latency and cost; low-confidence or critic-flagged outputs automatically mutate the DAG to escalate upward within computational budget. On a 20-query stratified benchmark, NeuroRoute achieved 100.0% accuracy while cutting average latency by 71.9% (599 ms vs 2133 ms), cost by 82.6%, and compute FLOPs by 79.6% compared to a Fixed Large pipeline, and +57.9 percentage points accuracy over a Fixed Small pipeline.
```

### Technologies Used *
```text
Python 3.10, Flask, NetworkX (DAG Synthesis), NumPy & SciPy (Hybrid BM25 + TF-IDF Vector RAG & FFT Audio Analysis), SymPy (Symbolic Math, Calculus & Unit Sandbox), OpenCV & Pillow (Vision Feature Extraction), Matplotlib & ReportLab (Analytics/Deck), Vanilla ES6/SVG Control Plane UI, Unittest, Optional Ollama & OpenAI-Compatible LLM Adapters
```

---

## 2. Presentation Deck (`PPT (Drive Link) *`)

A 7-slide widescreen presentation following the official **SNH AI Track format** (including the required AI Track Checklist on Slide 7) has been generated at:
- `docs/NeuroRoute_SNH-AI-02_Presentation.pdf`

Before uploading it to Google Drive:
1. Regenerate Slide 1 with your real **Full Name** and **Registration ID**:
   ```bash
   python scripts/generate_deck.py --name "Your Full Name" --reg-id "YOUR_REG_ID"
   ```
2. Upload `docs/NeuroRoute_SNH-AI-02_Presentation.pdf` to Google Drive.
3. Set sharing permission to **"Anyone with the link can view"** and paste the link into `PPT (Drive Link)`.

---

## 3. GitHub Repository Setup (`GitHub / Source Code Repository Link *`)

Run these commands in `SpectoV` to push cleanly (`.gitignore` is already configured):
```bash
git init
git add .
git commit -m "NeuroRoute SNH-AI-02: Self-Optimizing AI Inference Architecture"
git branch -M main
git remote add origin https://github.com/<your-username>/NeuroRoute-SNH-AI-02.git
git push -u origin main
```

---

## 4. `< 5 Minute` Demo Video Script (Target: ~3 min 45 sec)

Start the web server first: `python app.py`, open `http://127.0.0.1:5000`, and start screen recording:

- **0:00 – 0:30 | Intro & Problem**: Show the NeuroRoute Control Plane header. Explain why static pipelines waste compute on easy queries and fail on complex/high-risk ones, and outline the 6-stage NeuroRoute architecture.
- **0:30 – 1:00 | Easy Route (`~155 ms`)**: Click **Easy (~120ms)**. Point out the single-model SVG DAG (`Estimator -> NanoRoute-1.5B -> Confidence Gate`), `92.8%` latency savings, and `99.7%` cost savings vs 70B.
- **1:00 – 1:35 | Moderate RAG & SymPy Tool**:
  - Click **Moderate RAG (~550ms)** — show `RAG -> CoreMind-8B` retrieving Basel III citations (`kb-fin-01`).
  - Click **SymPy Math Tool** — show `SymPy-Tool` computing exact roots `[2, 3]` deterministically.
- **1:35 – 2:15 | Automatic Escalation (Key Highlight!)**: Click **Auto-Escalation** (`"Why did it fail in production?"`). Point out the amber escalated node in the SVG DAG (`Small(1.5B) -> Medium(8B)`), the `Confidence Gate History` showing Check #1 failing `< 74%` and Check #2 passing after escalation.
- **2:15 – 2:55 | High-Risk & Multimodal**:
  - Click **High-Risk Verified (~2.2s)** (`warfarin + ibuprofen`) — show `RAG -> UltraReason-70B -> Verifier Critic` and `86%` high-risk confidence threshold.
  - Click **Vision + Image** or **Audio + FFT** to show real OpenCV edge/contour and NumPy FFT frequency telemetry.
- **2:55 – 3:45 | Comparative Benchmark & Closing**: Switch to **Benchmark vs Fixed Pipelines**, click **Run 20-Query Benchmark**, highlight the headline improvements (`71.9%` latency saved, `82.6%` cost saved, `100%` accuracy, `10%` auto-escalation), and show `9/9` passing tests in terminal (`python -m unittest discover -s tests -v`).

