/* NeuroRoute Control Plane Frontend */

const state = {
  imageB64: null,
  imageName: null,
  audioB64: null,
  audioName: null,
  lastResult: null,
};

const PRESETS = {
  easy: {
    query: "What is the capital of France?",
    clearMedia: true,
  },
  moderate: {
    query: "Explain Basel III CET1 and LCR requirements",
    clearMedia: true,
  },
  tool: {
    query: "Solve x^2 - 5*x + 6 = 0",
    clearMedia: true,
  },
  escalation: {
    query: "Why did it fail in production?",
    clearMedia: true,
  },
  high_risk: {
    query: "Is it safe to combine warfarin with ibuprofen for a patient?",
    clearMedia: true,
  },
  vision: {
    query: "Analyze the visual structure and trend in this latency chart image",
    loadSample: "image",
  },
  audio: {
    query: "Inspect the dominant frequency and speech band energy in this audio recording",
    loadSample: "audio",
  },
};

function qs(sel) {
  return document.querySelector(sel);
}

function qsa(sel) {
  return Array.from(document.querySelectorAll(sel));
}

/* Tab Switching */
qsa(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    qsa(".tab-btn").forEach((b) => b.classList.remove("active"));
    qsa(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    qs(`#tab-${btn.dataset.tab}`).classList.add("active");
  });
});

/* Attachment Handling */
function updateAttachmentUI() {
  const parts = [];
  if (state.imageB64) parts.push(`Image: ${state.imageName || "attached"}`);
  if (state.audioB64) parts.push(`Audio: ${state.audioName || "attached"}`);
  qs("#attachment-status").textContent = parts.length ? parts.join(" | ") : "No media attached";
}

function clearMedia() {
  state.imageB64 = null;
  state.imageName = null;
  state.audioB64 = null;
  state.audioName = null;
  qs("#image-file").value = "";
  qs("#audio-file").value = "";
  updateAttachmentUI();
}

qs("#clear-attachments").addEventListener("click", clearMedia);

qs("#image-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    state.imageB64 = reader.result;
    state.imageName = file.name;
    updateAttachmentUI();
  };
  reader.readAsDataURL(file);
});

qs("#audio-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    state.audioB64 = reader.result;
    state.audioName = file.name;
    updateAttachmentUI();
  };
  reader.readAsDataURL(file);
});

/* Presets */
qsa(".chip").forEach((chip) => {
  chip.addEventListener("click", async () => {
    const preset = PRESETS[chip.dataset.preset];
    if (!preset) return;
    qs("#query-input").value = preset.query;
    qs("#mode-select").value = "adaptive";
    if (preset.clearMedia) {
      clearMedia();
    } else if (preset.loadSample) {
      clearMedia();
      const resp = await fetch(`/api/samples?kind=${preset.loadSample}`);
      const data = await resp.json();
      if (data.image_b64) {
        state.imageB64 = data.image_b64;
        state.imageName = data.image_name;
      }
      if (data.audio_b64) {
        state.audioB64 = data.audio_b64;
        state.audioName = data.audio_name;
      }
      updateAttachmentUI();
    }
    executeRoute();
  });
});

/* Execute Inference */
async function executeRoute() {
  const btn = qs("#run-btn");
  const query = qs("#query-input").value.trim();
  if (!query) return;

  btn.disabled = true;
  btn.textContent = "Routing & Executing...";

  try {
    const body = {
      query,
      image_b64: state.imageB64,
      image_name: state.imageName,
      audio_b64: state.audioB64,
      audio_name: state.audioName,
      force_mode: qs("#mode-select").value,
      max_latency_ms: qs("#budget-ms").value || null,
      max_budget_usd: qs("#budget-usd").value || null,
      llm_mode: qs("#llm-mode").value,
      simulate_latency: qs("#sim-latency").checked,
    };

    const resp = await fetch("/api/route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) {
      alert(data.error || "Routing error");
      return;
    }
    state.lastResult = data;
    renderExecution(data);
    refreshHistory();
  } catch (err) {
    alert("Request failed: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Execute Adaptive Route \u2192";
  }
}

qs("#run-btn").addEventListener("click", executeRoute);

/* Render Result */
function renderExecution(res) {
  // KPIs
  qs("#kpi-pathway").textContent = res.final_graph.pathway_summary;
  qs("#kpi-model").textContent = `Final Model: ${res.final_model}`;

  qs("#kpi-latency").textContent = `${res.total_latency_ms.toFixed(1)} ms`;
  const latSaved = res.baseline_comparison.latency_savings_pct;
  qs("#kpi-lat-saved").textContent = `vs Fixed 70B: ${latSaved >= 0 ? "-" : "+"}${Math.abs(latSaved).toFixed(1)}%`;
  qs("#kpi-lat-saved").className = `kpi-sub ${latSaved >= 0 ? "positive" : ""}`;

  qs("#kpi-cost").textContent = `$${res.total_cost_usd.toFixed(6)}`;
  const costSaved = res.baseline_comparison.cost_savings_pct;
  qs("#kpi-cost-saved").textContent = `vs Fixed 70B: ${costSaved >= 0 ? "-" : "+"}${Math.abs(costSaved).toFixed(1)}%`;
  qs("#kpi-cost-saved").className = `kpi-sub ${costSaved >= 0 ? "positive" : ""}`;

  const lastConf = res.confidence_history[res.confidence_history.length - 1];
  qs("#kpi-confidence").textContent = `${(lastConf.score * 100).toFixed(1)}%`;
  const escBadge = res.escalated
    ? `Auto-Escalated (${res.escalation_count}x)`
    : `Thresh ${(lastConf.threshold * 100).toFixed(0)}% (${lastConf.passed ? "PASS" : "CAP"})`;
  qs("#kpi-escalation").textContent = escBadge;
  qs("#kpi-escalation").style.color = res.escalated ? "var(--amber)" : "var(--green)";

  // Complexity Profile Bars
  const c = res.complexity;
  const tierBadge = qs("#tier-badge");
  tierBadge.textContent = `${c.tier_label.toUpperCase()} (${c.overall_score})`;
  tierBadge.className = "badge " + (
    c.tier_label === "easy" ? "badge-green" :
    c.tier_label === "moderate" ? "badge-accent" :
    c.tier_label === "high_risk" ? "badge-rose" : "badge-amber"
  );

  const dims = [
    { label: "Overall Complexity", val: c.overall_score, color: "#38bdf8" },
    { label: "Reasoning Depth", val: c.reasoning_depth, color: "#818cf8" },
    { label: "Knowledge / RAG Need", val: c.knowledge_need, color: "#34d399" },
    { label: "Symbolic Tool Need", val: c.tool_need, color: "#a78bfa" },
    { label: "Risk / Safety Sensitivity", val: c.risk_score, color: "#fb7185" },
    { label: "Prompt Ambiguity", val: c.ambiguity_score, color: "#fbbf24" },
  ];

  qs("#complexity-bars").innerHTML = dims
    .map(
      (d) => `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${d.label}</span>
          <span style="font-family:var(--font-mono)">${(d.val * 100).toFixed(0)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${Math.round(d.val * 100)}%; background:${d.color}"></div>
        </div>
      </div>`
    )
    .join("");

  const sigTags = [
    `Domain: ${c.detected_domain}`,
    `Budget: ${c.allocated_budget_ms}ms / $${c.allocated_budget_usd}`,
    `Max Steps: ${c.max_reasoning_steps}`,
    ...c.signals,
  ];
  qs("#estimator-signals").innerHTML = sigTags.map((s) => `<span class="signal-tag">${escapeHtml(s)}</span>`).join("");

  // Render Dynamic SVG DAG
  renderDAG(res.final_graph, res.node_records);

  // Answer & Evidence
  const termBadge = qs("#termination-badge");
  termBadge.textContent = res.escalated ? `Escalated ${res.escalation_count}x` : "Direct / Verified";
  termBadge.className = `badge ${res.escalated ? "badge-amber" : "badge-green"}`;
  qs("#answer-box").innerHTML = formatAnswer(res.answer) +
    `<div class="muted" style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px;">Termination Policy: ${escapeHtml(res.termination_reason)}</div>`;

  // Evidence Cards
  const evCards = [];
  if (res.rag_citations && res.rag_citations.length) {
    evCards.push(`
      <div class="evidence-card">
        <h4>RAG Evidence (${res.rag_citations.length} passages)</h4>
        ${res.rag_citations
          .map((d) => `<div style="margin-bottom:6px;"><strong>[${escapeHtml(d.id)}] ${escapeHtml(d.title)}</strong> <span class="badge">${d.score}</span><div class="muted">${escapeHtml(d.content.slice(0, 120))}...</div></div>`)
          .join("")}
      </div>
    `);
  }
  if (res.tool_outputs && res.tool_outputs.invoked) {
    evCards.push(`
      <div class="evidence-card">
        <h4>Symbolic Tool Execution</h4>
        <div><strong>Tool:</strong> ${escapeHtml(res.tool_outputs.tool_name)}</div>
        <div><strong>Input:</strong> ${escapeHtml(String(res.tool_outputs.input))}</div>
        <div class="positive"><strong>Result:</strong> ${escapeHtml(res.tool_outputs.formatted)}</div>
      </div>
    `);
  }
  if (res.multimodal_findings && (res.multimodal_findings.vision || res.multimodal_findings.audio)) {
    const v = res.multimodal_findings.vision;
    const a = res.multimodal_findings.audio;
    evCards.push(`
      <div class="evidence-card">
        <h4>Multimodal Telemetry</h4>
        ${v ? `<div><strong>Vision:</strong> ${escapeHtml(v.summary)}</div>` : ""}
        ${a ? `<div><strong>Audio:</strong> ${escapeHtml(a.summary)}</div>` : ""}
      </div>
    `);
  }
  if (res.confidence_history && res.confidence_history.length) {
    evCards.push(`
      <div class="evidence-card">
        <h4>Confidence Gate History</h4>
        ${res.confidence_history
          .map(
            (ch, idx) =>
              `<div style="margin-bottom:4px;">Check #${idx + 1}: <strong>${(ch.score * 100).toFixed(1)}%</strong> vs ${(ch.threshold * 100).toFixed(0)}% &rarr; <span class="${ch.passed ? "positive" : ""}">${ch.decision.toUpperCase()}</span></div>`
          )
          .join("")}
      </div>
    `);
  }
  qs("#evidence-panels").innerHTML = evCards.join("");

  // Execution Trace Table
  qs("#trace-totals").textContent = `${res.node_records.length} nodes | ${res.total_tokens} tokens | ${res.total_flops_giga.toFixed(1)} GFLOPs`;
  qs("#trace-tbody").innerHTML = res.node_records
    .map(
      (r) => `
      <tr class="${r.was_escalation ? "row-escalated" : ""}">
        <td><strong>${escapeHtml(r.component_name)}</strong>${r.was_escalation ? ' <span class="badge badge-amber">ESC</span>' : ""}</td>
        <td>${escapeHtml(r.kind)}</td>
        <td style="font-family:var(--font-mono)">${r.latency_ms.toFixed(1)} ms</td>
        <td style="font-family:var(--font-mono)">$${r.cost_usd.toFixed(6)}</td>
        <td style="font-family:var(--font-mono)">${r.tokens_used}</td>
        <td style="font-family:var(--font-mono)">${r.compute_flops_giga}</td>
        <td style="font-family:var(--font-mono)">${(r.confidence * 100).toFixed(0)}%</td>
        <td class="muted">${escapeHtml(r.output_preview.slice(0, 95))}</td>
      </tr>`
    )
    .join("");
}

/* Interactive SVG DAG Renderer */
function renderDAG(graph, records) {
  const svg = qs("#dag-svg");
  const recMap = {};
  records.forEach((r) => {
    recMap[r.node_id] = r;
  });

  // Group nodes by stage
  const stagesMap = {};
  graph.nodes.forEach((n) => {
    if (!stagesMap[n.stage]) stagesMap[n.stage] = [];
    stagesMap[n.stage].push(n);
  });
  const stageKeys = Object.keys(stagesMap).map(Number).sort((a, b) => a - b);

  const width = Math.max(820, stageKeys.length * 185);
  const maxRows = Math.max(...stageKeys.map((k) => stagesMap[k].length));
  const height = Math.max(220, maxRows * 88 + 40);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const pos = {};
  stageKeys.forEach((st, sIdx) => {
    const colNodes = stagesMap[st];
    const x = 95 + sIdx * ((width - 190) / Math.max(1, stageKeys.length - 1));
    const spacing = height / (colNodes.length + 1);
    colNodes.forEach((n, rIdx) => {
      pos[n.id] = { x, y: spacing * (rIdx + 1) };
    });
  });

  let html = `
    <defs>
      <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0,0 L8,4 L0,8 z" fill="#475569" />
      </marker>
      <marker id="arrow-esc" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0,0 L8,4 L0,8 z" fill="#fbbf24" />
      </marker>
    </defs>
  `;

  // Draw edges
  graph.edges.forEach((e) => {
    const p1 = pos[e.source];
    const p2 = pos[e.target];
    if (!p1 || !p2) return;
    const isEsc = e.condition.includes("escalation");
    const x1 = p1.x + 68;
    const y1 = p1.y;
    const x2 = p2.x - 68;
    const y2 = p2.y;
    const cx = (x1 + x2) / 2;
    html += `<path d="M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}" fill="none" stroke="${isEsc ? "#fbbf24" : "#475569"}" stroke-width="${isEsc ? 2.2 : 1.6}" ${isEsc ? 'stroke-dasharray="5,3"' : ""} marker-end="url(#${isEsc ? "arrow-esc" : "arrow"})" />`;
  });

  // Draw nodes
  graph.nodes.forEach((n) => {
    const p = pos[n.id];
    const rec = recMap[n.id];
    const isEsc = n.id.includes("esc_") || (rec && rec.was_escalation);
    const isGate = n.kind === "gate";
    const stroke = isEsc ? "#fbbf24" : isGate ? "#34d399" : "#38bdf8";
    const fill = isEsc ? "#271f0e" : isGate ? "#0b241d" : "#111c33";
    const shortLabel = n.label.replace("[Escalated] ", "").slice(0, 21);
    const subText = rec ? `${rec.latency_ms.toFixed(0)}ms | $${rec.cost_usd.toFixed(4)}` : n.kind;

    html += `
      <g class="dag-node" data-node-id="${n.id}" style="cursor:pointer">
        <rect x="${p.x - 66}" y="${p.y - 26}" width="132" height="52" rx="10" fill="${fill}" stroke="${stroke}" stroke-width="1.8" />
        <text x="${p.x}" y="${p.y - 5}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700" font-family="Inter, sans-serif">${escapeHtml(shortLabel)}</text>
        <text x="${p.x}" y="${p.y + 13}" text-anchor="middle" fill="${stroke}" font-size="10" font-family="monospace">${escapeHtml(subText)}</text>
      </g>
    `;
  });

  svg.innerHTML = html;

  svg.querySelectorAll(".dag-node").forEach((el) => {
    el.addEventListener("click", () => {
      const nid = el.getAttribute("data-node-id");
      const node = graph.nodes.find((x) => x.id === nid);
      const rec = recMap[nid];
      if (!node) return;
      qs("#node-inspector").innerHTML = rec
        ? `<strong>${escapeHtml(node.label)}</strong> [${escapeHtml(node.kind)}] &mdash; Latency: ${rec.latency_ms}ms | Cost: $${rec.cost_usd} | Conf: ${(rec.confidence * 100).toFixed(1)}%<br/>Reason: ${escapeHtml(node.reason)}<br/>Output: ${escapeHtml(rec.output_preview)}`
        : `<strong>${escapeHtml(node.label)}</strong> &mdash; ${escapeHtml(node.reason)}`;
    });
  });
}

/* Benchmark Tab */
qs("#run-bench-btn").addEventListener("click", async () => {
  const btn = qs("#run-bench-btn");
  btn.disabled = true;
  btn.textContent = "Running 80 Evaluations...";
  try {
    const resp = await fetch("/api/benchmark", { method: "POST" });
    const data = await resp.json();
    renderBenchmark(data);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 20-Query Benchmark \u2192";
  }
});

function renderBenchmark(data) {
  const imp = data.improvements;
  qs("#bm-lat-save").textContent = `${imp.latency_reduction_vs_large_pct}%`;
  qs("#bm-cost-save").textContent = `${imp.cost_reduction_vs_large_pct}%`;
  qs("#bm-flops-save").textContent = `${imp.compute_reduction_vs_large_pct}%`;
  qs("#bm-acc-gain").textContent = `+${imp.accuracy_gain_vs_small_pct_pts} pts`;

  qs("#bench-summary-tbody").innerHTML = data.pipelines
    .map(
      (p) => `
      <tr class="${p.mode_id === "adaptive" ? "row-highlight" : ""}">
        <td><strong>${escapeHtml(p.label)}</strong></td>
        <td style="font-family:var(--font-mono)">${p.accuracy_pct}%</td>
        <td style="font-family:var(--font-mono)">${p.avg_latency_ms} ms</td>
        <td style="font-family:var(--font-mono)">${p.p95_latency_ms} ms</td>
        <td style="font-family:var(--font-mono)">$${p.total_cost_usd.toFixed(5)}</td>
        <td style="font-family:var(--font-mono)">${p.avg_flops_giga} GFLOPs</td>
        <td style="font-family:var(--font-mono)">${p.escalation_rate_pct}%</td>
      </tr>`
    )
    .join("");

  // Simple CSS bar charts
  const charts = [
    { title: "Task Accuracy (%)", key: "accuracy_pct", fmt: (v) => `${v}%`, color: "#34d399" },
    { title: "Avg Latency (ms)", key: "avg_latency_ms", fmt: (v) => `${v}ms`, color: "#38bdf8" },
    { title: "Total Cost ($ for 20 queries)", key: "total_cost_usd", fmt: (v) => `$${v.toFixed(4)}`, color: "#fb7185" },
  ];

  qs("#bench-charts").innerHTML = charts
    .map((ch) => {
      const maxVal = Math.max(...data.pipelines.map((p) => p[ch.key]), 0.0001);
      const bars = data.pipelines
        .map((p) => {
          const pct = Math.max(4, Math.round((p[ch.key] / maxVal) * 100));
          return `
            <div class="bar-row" style="margin-bottom:8px;">
              <div class="bar-meta">
                <span>${escapeHtml(p.label.replace("Fixed ", ""))}</span>
                <span style="font-family:var(--font-mono)">${ch.fmt(p[ch.key])}</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill" style="width:${pct}%;background:${p.mode_id === "adaptive" ? "#38bdf8" : ch.color}"></div>
              </div>
            </div>`;
        })
        .join("");
      return `<div class="chart-card"><h3>${ch.title}</h3>${bars}</div>`;
    })
    .join("");

  qs("#bench-cases-tbody").innerHTML = data.adaptive_cases
    .map(
      (c) => `
      <tr class="${c.escalated ? "row-escalated" : ""}">
        <td style="font-family:var(--font-mono)">${escapeHtml(c.id)}</td>
        <td><span class="badge">${escapeHtml(c.category)}</span></td>
        <td>${escapeHtml(c.query)}</td>
        <td style="font-family:var(--font-mono)">${escapeHtml(c.pathway)}</td>
        <td>${c.escalated ? '<span class="badge badge-amber">YES</span>' : "No"}</td>
        <td style="font-family:var(--font-mono)">${(c.confidence * 100).toFixed(0)}%</td>
        <td style="font-family:var(--font-mono)">${c.latency_ms} ms</td>
        <td style="font-family:var(--font-mono)">$${c.cost_usd.toFixed(5)}</td>
        <td style="font-family:var(--font-mono)">${(c.accuracy * 100).toFixed(0)}%</td>
      </tr>`
    )
    .join("");
}

/* KB & Components */
async function loadHealthAndKB() {
  const [hResp, kbResp] = await Promise.all([fetch("/api/health"), fetch("/api/kb")]);
  const health = await hResp.json();
  const kb = await kbResp.json();

  qs("#health-text").textContent = `Ready (${health.kb_documents} KB docs)`;
  qs("#kb-count-badge").textContent = `${kb.documents.length} docs`;

  qs("#components-list").innerHTML = Object.values(health.components)
    .map(
      (c) => `
      <div class="comp-item">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
          <strong>${escapeHtml(c.name)}</strong>
          <span class="badge">${escapeHtml(c.kind)}</span>
        </div>
        <div class="muted">${escapeHtml(c.capability_summary)}</div>
        <div style="font-family:var(--font-mono);margin-top:6px;color:var(--accent)">
          ~${c.base_latency_ms}ms | ${c.compute_flops_giga} GFLOPs | $${c.fixed_invocation_cost_usd}
        </div>
      </div>`
    )
    .join("");

  qs("#kb-list").innerHTML = kb.documents
    .map(
      (d) => `
      <div class="kb-doc">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
          <strong>${escapeHtml(d.title)}</strong>
          <span class="badge">${escapeHtml(d.domain)}</span>
        </div>
        <div class="muted">${escapeHtml(d.content)}</div>
      </div>`
    )
    .join("");
}

qs("#kb-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = {
    title: qs("#kb-title").value,
    domain: qs("#kb-domain").value,
    keywords: qs("#kb-keywords").value,
    content: qs("#kb-content").value,
  };
  const resp = await fetch("/api/kb", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (resp.ok) {
    qs("#kb-feedback").textContent = `Added "${data.document.title}" (${data.total_documents} total docs).`;
    qs("#kb-form").reset();
    loadHealthAndKB();
  }
});

async function refreshHistory() {
  const resp = await fetch("/api/history");
  const data = await resp.json();
  if (!data.history.length) return;
  qs("#history-list").innerHTML = data.history
    .slice(0, 8)
    .map(
      (h) => `
      <div class="history-item">
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <strong>${escapeHtml(h.pathway)}</strong>
          <span class="badge ${h.escalated ? "badge-amber" : "badge-green"}">${h.latency_ms}ms</span>
        </div>
        <div class="muted">${escapeHtml(h.query)}</div>
      </div>`
    )
    .join("");
}

function formatAnswer(text) {
  return escapeHtml(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

loadHealthAndKB();

