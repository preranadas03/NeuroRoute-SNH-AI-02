"""Flask Control Plane & REST API for NeuroRoute (SNH-AI-02)."""

import os
from dataclasses import asdict
from flask import Flask, jsonify, render_template, request

from neuroroute.benchmark import run_benchmark
from neuroroute.config import COMPONENT_PROFILES, DEFAULT_POLICY
from neuroroute.engine import NeuroRouteEngine
from neuroroute.multimodal import generate_sample_audio_b64, generate_sample_image_b64
from neuroroute.schemas import InferenceRequest

app = Flask(__name__)
engine = NeuroRouteEngine()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "service": "NeuroRoute SNH-AI-02",
            "kb_documents": len(engine.rag.documents),
            "components": {k: asdict(v) for k, v in COMPONENT_PROFILES.items()},
            "policy": asdict(DEFAULT_POLICY),
        }
    )


@app.route("/api/route", methods=["POST"])
def route_inference():
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    max_latency_ms = payload.get("max_latency_ms")
    max_budget_usd = payload.get("max_budget_usd")
    simulate_latency = payload.get("simulate_latency", True)

    req = InferenceRequest(
        query=query,
        image_b64=payload.get("image_b64") or None,
        image_name=payload.get("image_name") or None,
        audio_b64=payload.get("audio_b64") or None,
        audio_name=payload.get("audio_name") or None,
        max_latency_ms=float(max_latency_ms) if max_latency_ms not in (None, "", 0, "0") else None,
        max_budget_usd=float(max_budget_usd) if max_budget_usd not in (None, "", 0, "0") else None,
        force_mode=payload.get("force_mode", "adaptive"),
        llm_mode=payload.get("llm_mode", "hybrid_local"),
    )
    result = engine.run(req, simulate_latency=bool(simulate_latency))
    return jsonify(result.to_dict())


@app.route("/api/benchmark", methods=["POST", "GET"])
def benchmark():
    report = run_benchmark(engine)
    return jsonify(report)


@app.route("/api/kb", methods=["GET"])
def list_kb():
    return jsonify({"documents": engine.rag.documents})


@app.route("/api/kb", methods=["POST"])
def add_kb_doc():
    payload = request.get_json(silent=True) or {}
    title = (payload.get("title") or "").strip()
    content = (payload.get("content") or "").strip()
    domain = (payload.get("domain") or "custom").strip()
    keywords_raw = payload.get("keywords") or ""
    if not title or not content:
        return jsonify({"error": "Both title and content are required."}), 400

    if isinstance(keywords_raw, str):
        keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
    else:
        keywords = list(keywords_raw)

    doc = engine.rag.add_document(title=title, content=content, domain=domain, keywords=keywords)
    return jsonify({"status": "added", "document": doc, "total_documents": len(engine.rag.documents)})


@app.route("/api/samples", methods=["GET"])
def get_samples():
    kind = request.args.get("kind", "all")
    resp = {}
    if kind in ("all", "image"):
        resp["image_b64"] = generate_sample_image_b64()
        resp["image_name"] = "sample_latency_chart.png"
    if kind in ("all", "audio"):
        resp["audio_b64"] = generate_sample_audio_b64()
        resp["audio_name"] = "sample_tone_440hz.wav"
    return jsonify(resp)


@app.route("/api/history", methods=["GET"])
def history():
    return jsonify({"history": list(reversed(engine.execution_history))})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)

