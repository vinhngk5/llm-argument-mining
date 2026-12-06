const ROLE_STYLES = {
  "Lead": { bg: "#e0f2fe", border: "#0284c7", dot: "#0284c7", vi: "Mở dẫn" },
  "Position": { bg: "#ede9fe", border: "#7c3aed", dot: "#7c3aed", vi: "Lập trường" },
  "Claim": { bg: "#dbeafe", border: "#2563eb", dot: "#2563eb", vi: "Luận điểm" },
  "Counterclaim": { bg: "#ffedd5", border: "#ea580c", dot: "#ea580c", vi: "Phản đề" },
  "Rebuttal": { bg: "#fce7f3", border: "#db2777", dot: "#db2777", vi: "Phản bác" },
  "Evidence": { bg: "#dcfce7", border: "#16a34a", dot: "#16a34a", vi: "Bằng chứng" },
  "Concluding Statement": { bg: "#fef9c3", border: "#ca8a04", dot: "#ca8a04", vi: "Kết luận" },
};

const state = {
  mode: "in_domain",
  prompts: [],
  promptsByName: {},
  samplesData: { asap_samples_by_prompt: {}, custom_examples: {} },
  activeHumanScore: null,
  activeRoleFilter: null,
  lastResult: null,
  lastEssayText: "",
  timerHandle: null,
};

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function countWords(text) {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function updateWordCounter() {
  const wc = countWords(document.getElementById("essay-input").value);
  document.getElementById("word-counter").textContent = `${wc} từ`;
}

function setHumanRefBadge(score, splitLabel) {
  const el = document.getElementById("human-ref-badge");
  state.activeHumanScore = score;
  if (score === null || score === undefined) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = `Điểm thật: ${score}/6 (${splitLabel === "official_public_val" ? "Public Val" : "Train"})`;
  el.classList.remove("hidden");
}

function switchInputMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  document.querySelectorAll(".mode-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === `pane-${mode}`);
  });
  if (mode !== "in_domain") {
    setHumanRefBadge(null, null);
    document.querySelectorAll(".btn-sample").forEach((b) => b.classList.remove("active"));
  }
}

function renderAsapPromptDetails(promptName) {
  const p = state.promptsByName[promptName];
  if (!p) return;
  document.getElementById("asap-src-wc").textContent = String(p.word_count);
  document.getElementById("asap-assignment-text").textContent = p.assignment;
  document.getElementById("asap-source-text").textContent = p.source_text;

  const btnBox = document.getElementById("asap-sample-buttons");
  btnBox.innerHTML = "";
  const items = state.samplesData.asap_samples_by_prompt[promptName] || [];
  items.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-sample";
    btn.textContent = `${item.tier_label} (${item.human_score}đ)`;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".btn-sample").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("essay-input").value = item.essay_text;
      updateWordCounter();
      setHumanRefBadge(item.human_score, item.split);
    });
    btnBox.appendChild(btn);
  });
}

async function initData() {
  try {
    const [hRes, pRes, sRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/prompts"),
      fetch("/api/samples"),
    ]);
    const health = await hRes.json();
    const promptsJson = await pRes.json();
    const samplesJson = await sRes.json();

    const pill = document.getElementById("health-pill");
    pill.textContent = `Sẵn sàng · ${health.device.toUpperCase()} · ${health.available_folds.length} fold`;
    pill.className = "pill pill-green";

    state.prompts = promptsJson.prompts || [];
    state.promptsByName = {};
    const sel = document.getElementById("asap-prompt-select");
    sel.innerHTML = "";
    state.prompts.forEach((p) => {
      state.promptsByName[p.prompt_name] = p;
      const opt = document.createElement("option");
      opt.value = p.prompt_name;
      opt.textContent = `${p.prompt_name} (Lớp ${p.grade_level})`;
      sel.appendChild(opt);
    });

    state.samplesData = samplesJson;
    if (state.prompts.length > 0) {
      renderAsapPromptDetails(state.prompts[0].prompt_name);
    }
  } catch (err) {
    const pill = document.getElementById("health-pill");
    pill.textContent = "Lỗi kết nối API";
    pill.className = "pill pill-neutral";
    console.error(err);
  }
}

function renderThresholdRuler(rawScore, thresholds) {
  const ruler = document.getElementById("threshold-ruler");
  const labels = document.getElementById("threshold-labels");
  const minV = 0.5;
  const maxV = 6.5;
  const span = maxV - minV;
  const pts = [minV, ...thresholds, maxV];
  const colors = ["#fca5a5", "#fdba74", "#fde047", "#bef264", "#6ee7b7", "#34d399"];

  ruler.innerHTML = "";
  for (let i = 0; i < 6; i++) {
    const wPct = Math.max(2, ((pts[i + 1] - pts[i]) / span) * 100);
    const seg = document.createElement("div");
    seg.className = "ruler-seg";
    seg.style.width = `${wPct}%`;
    seg.style.background = colors[i];
    seg.title = `Vùng điểm ${i + 1}`;
    ruler.appendChild(seg);
  }
  const clamped = Math.min(maxV, Math.max(minV, rawScore));
  const marker = document.createElement("div");
  marker.className = "ruler-marker";
  marker.style.left = `${((clamped - minV) / span) * 100}%`;
  marker.title = `Raw score: ${rawScore.toFixed(4)}`;
  ruler.appendChild(marker);

  labels.innerHTML = `<span>1</span>` + thresholds.map((t, i) => `<span>t${i + 1}=${t.toFixed(2)}</span>`).join("") + `<span>6</span>`;
}

function renderArgumentMap(essayText, res) {
  const summary = res.role_summary;
  const pE = Math.round(summary.overall_p_effective * 100);
  const pA = Math.round(summary.overall_p_adequate * 100);
  const pI = Math.max(0, 100 - pE - pA);
  document.getElementById("eff-ratio-text").textContent = `Effective ${pE}% · Adequate ${pA}% · Ineffective ${pI}%`;
  document.getElementById("eff-stacked-bar").innerHTML =
    `<div class="eff-seg-e" style="width:${pE}%"></div>` +
    `<div class="eff-seg-a" style="width:${pA}%"></div>` +
    `<div class="eff-seg-i" style="width:${pI}%"></div>`;

  const ccPill = document.getElementById("cc-reb-pill");
  if (summary.has_counterclaim_rebuttal) {
    ccPill.textContent = "Có cặp Phản đề & Phản bác ✓";
    ccPill.className = "pill pill-green";
  } else {
    ccPill.textContent = "Chưa phát hiện cặp Phản đề–Phản bác";
    ccPill.className = "pill pill-neutral";
  }

  const legend = document.getElementById("role-legend");
  legend.innerHTML = "";
  const allChip = document.createElement("button");
  allChip.type = "button";
  allChip.className = `role-chip ${state.activeRoleFilter === null ? "" : "dimmed"}`;
  allChip.textContent = `Tất cả (${summary.total_spans})`;
  allChip.addEventListener("click", () => {
    state.activeRoleFilter = null;
    renderArgumentMap(essayText, res);
  });
  legend.appendChild(allChip);

  (summary.roles || []).forEach((r) => {
    const st = ROLE_STYLES[r.role] || { bg: "#f1f5f9", border: "#64748b", dot: "#64748b", vi: r.role };
    const chip = document.createElement("button");
    chip.type = "button";
    const isActive = state.activeRoleFilter === null || state.activeRoleFilter === r.role;
    chip.className = `role-chip ${isActive ? "" : "dimmed"}`;
    chip.style.borderColor = st.border;
    chip.innerHTML = `<span class="role-dot" style="background:${st.dot}"></span>${escapeHtml(st.vi)} (${r.span_count})`;
    chip.addEventListener("click", () => {
      state.activeRoleFilter = state.activeRoleFilter === r.role ? null : r.role;
      renderArgumentMap(essayText, res);
    });
    legend.appendChild(chip);
  });

  const canvas = document.getElementById("argument-essay-canvas");
  const spans = [...(res.argument_spans || [])].sort((a, b) => a.char_start - b.char_start);
  if (spans.length === 0) {
    canvas.textContent = essayText;
    return;
  }

  let html = "";
  let cursor = 0;
  spans.forEach((sp, idx) => {
    const start = Math.max(cursor, sp.char_start);
    const end = Math.max(start, sp.char_end);
    if (start > cursor) {
      html += escapeHtml(essayText.slice(cursor, start));
    }
    const segText = essayText.slice(start, end);
    if (segText) {
      const st = ROLE_STYLES[sp.role] || { bg: "#f1f5f9", border: "#64748b", vi: sp.role };
      const muted = state.activeRoleFilter && state.activeRoleFilter !== sp.role ? " muted" : "";
      html +=
        `<span class="arg-span${muted}" data-span-idx="${idx}" ` +
        `style="background:${st.bg};border-bottom-color:${st.border}">` +
        `${escapeHtml(segText)}` +
        `<span class="eff-tag eff-${escapeHtml(sp.effectiveness)}">${escapeHtml(st.vi)} · ${escapeHtml(sp.effectiveness)}</span>` +
        `</span>`;
    }
    cursor = end;
  });
  if (cursor < essayText.length) {
    html += escapeHtml(essayText.slice(cursor));
  }
  canvas.innerHTML = html;

  const tooltip = document.getElementById("span-tooltip");
  canvas.querySelectorAll(".arg-span").forEach((el) => {
    const sp = spans[Number(el.dataset.spanIdx)];
    el.addEventListener("mouseenter", (e) => {
      const st = ROLE_STYLES[sp.role] || { vi: sp.role };
      tooltip.innerHTML =
        `<strong>${escapeHtml(sp.role)} (${escapeHtml(st.vi)})</strong><br>` +
        `Mức độ: <strong>${escapeHtml(sp.effectiveness)}</strong><br>` +
        `Effective: ${(sp.p_effective * 100).toFixed(1)}% · Adequate: ${(sp.p_adequate * 100).toFixed(1)}% · Ineffective: ${(sp.p_ineffective * 100).toFixed(1)}%`;
      tooltip.classList.remove("hidden");
      tooltip.style.left = `${Math.min(window.innerWidth - 290, e.clientX + 12)}px`;
      tooltip.style.top = `${Math.max(10, e.clientY + 14)}px`;
    });
    el.addEventListener("mousemove", (e) => {
      tooltip.style.left = `${Math.min(window.innerWidth - 290, e.clientX + 12)}px`;
      tooltip.style.top = `${Math.max(10, e.clientY + 14)}px`;
    });
    el.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
  });
}

function renderSourceAnalysis(essayText, res) {
  const noData = document.getElementById("source-no-data");
  const wrap = document.getElementById("source-data-wrap");
  if (res.mode === "independent_no_source") {
    noData.classList.remove("hidden");
    wrap.classList.add("hidden");
    return;
  }
  noData.classList.add("hidden");
  wrap.classList.remove("hidden");

  const src = res.source_analysis || {};
  const m = src.metrics || {};
  document.getElementById("src-kpi-noncopy").textContent = `${Math.round(m.non_copied_word_count || 0)} / ${res.word_count} từ`;
  document.getElementById("src-kpi-copy6").textContent = `${((m.copy6_ratio || 0) * 100).toFixed(1)}%`;
  document.getElementById("src-kpi-cov").textContent = `${src.n_paragraphs_covered || 0}/${src.n_paragraphs_total || 0} đoạn`;
  document.getElementById("src-kpi-para").textContent = `Cov ${(m.paraphrase_source_vocab_cov * 100 || 0).toFixed(1)}% · Cues ${Math.round(m.citation_cue_count || 0)}`;

  const copyCanvas = document.getElementById("copy-essay-canvas");
  const cSpans = [...(src.verbatim_copy_spans || [])].sort((a, b) => a.char_start - b.char_start);
  if (cSpans.length === 0) {
    copyCanvas.textContent = essayText;
  } else {
    let html = "";
    let cursor = 0;
    cSpans.forEach((sp) => {
      const start = Math.max(cursor, sp.char_start);
      const end = Math.max(start, sp.char_end);
      if (start > cursor) html += escapeHtml(essayText.slice(cursor, start));
      html += `<mark class="copy-mark" title="Chép ${sp.n_tokens} từ liên tiếp từ nguồn">${escapeHtml(essayText.slice(start, end))}</mark>`;
      cursor = end;
    });
    if (cursor < essayText.length) html += escapeHtml(essayText.slice(cursor));
    copyCanvas.innerHTML = html;
  }

  const paraList = document.getElementById("para-coverage-list");
  paraList.innerHTML = "";
  (src.paragraph_coverage || []).forEach((p) => {
    const pct = Math.min(100, Math.round((p.max_similarity || 0) * 100));
    const item = document.createElement("div");
    item.className = "para-item";
    item.innerHTML =
      `<div class="para-head"><span>Đoạn nguồn #${p.para_idx + 1}</span><span>${(p.max_similarity || 0).toFixed(2)} ${p.covered ? "✓ Phủ" : ""}</span></div>` +
      `<div class="para-bar-bg"><div class="para-bar-fill" style="width:${pct}%;background:${p.covered ? "#10b981" : "#94a3b8"}"></div></div>` +
      `<div class="para-snippet">${escapeHtml(p.snippet || "")}...</div>`;
    paraList.appendChild(item);
  });
}

function renderShapChart(res) {
  const chart = document.getElementById("shap-chart");
  chart.innerHTML = "";
  const items = res.top_explanations || [];
  const maxAbs = Math.max(0.05, ...items.map((x) => Math.abs(x.contribution || 0)));

  items.forEach((item) => {
    const val = Number(item.contribution || 0);
    const widthPct = Math.min(48, (Math.abs(val) / maxAbs) * 48);
    const cls = val >= 0 ? "pos" : "neg";
    const row = document.createElement("div");
    row.className = "shap-row";
    row.innerHTML =
      `<div><div class="shap-label">${escapeHtml(item.label_vi)}</div><div class="shap-sub">${escapeHtml(item.feature)} = ${Number(item.value).toFixed(3)}</div></div>` +
      `<div class="shap-track"><div class="shap-mid"></div><div class="shap-bar ${cls}" style="width:${widthPct}%"></div></div>` +
      `<div class="shap-val ${cls}">${val >= 0 ? "+" : ""}${val.toFixed(4)}</div>`;
    chart.appendChild(row);
  });

  const compWrap = document.getElementById("component-scores-wrap");
  const compGrid = document.getElementById("component-scores-grid");
  const entries = Object.entries(res.component_scores || {});
  if (entries.length > 1) {
    compWrap.classList.remove("hidden");
    compGrid.innerHTML = entries
      .map(([k, v]) => `<div class="comp-card"><span>${escapeHtml(k)}</span><strong>${Number(v).toFixed(3)}</strong></div>`)
      .join("");
  } else {
    compWrap.classList.add("hidden");
  }
}

function renderResult(essayText, res) {
  state.lastResult = res;
  state.lastEssayText = essayText;
  state.activeRoleFilter = null;

  document.getElementById("empty-state").classList.add("hidden");
  document.getElementById("result-view").classList.remove("hidden");

  document.getElementById("res-holistic-score").textContent = String(res.holistic_score);
  document.getElementById("res-scorer-badge").textContent = res.active_scorer;
  document.getElementById("res-miner-badge").textContent = res.miner_mode === "ensemble_5fold" ? "5-Fold Ensemble" : "1-Fold Fast (F1)";
  document.getElementById("res-timing-badge").textContent = `${(res.timing_ms.total_ms / 1000).toFixed(2)}s (Miner ${(res.timing_ms.miner_ms / 1000).toFixed(2)}s)`;

  const hBadge = document.getElementById("res-human-compare");
  if (state.activeHumanScore !== null) {
    const diff = res.holistic_score - state.activeHumanScore;
    hBadge.textContent = `Human: ${state.activeHumanScore} (${diff === 0 ? "Khớp 100%" : `lệch ${diff > 0 ? "+" : ""}${diff}`})`;
    hBadge.classList.remove("hidden");
  } else {
    hBadge.classList.add("hidden");
  }

  document.getElementById("res-raw-score").textContent = `${res.raw_score.toFixed(4)} / 6.0`;
  document.getElementById("res-confidence").textContent = `${res.confidence.level} (±${res.confidence.margin_to_boundary.toFixed(2)})`;
  document.getElementById("res-word-count").textContent = `${res.word_count} từ`;

  renderThresholdRuler(res.raw_score, res.thresholds || [1.5, 2.5, 3.5, 4.5, 5.5]);

  const rub = res.rubric_summary || {};
  document.getElementById("res-rubric-text").textContent = rub.holistic_level_text || "";
  document.getElementById("res-facets-grid").innerHTML = (rub.facets || [])
    .map(
      (f) =>
        `<div class="facet-item">` +
        `<div class="facet-title">${escapeHtml(f.label_vi)}</div>` +
        `<div class="facet-ind">${escapeHtml(f.indicator)}</div>` +
        `<div class="facet-desc">${escapeHtml(f.summary_vi)}</div>` +
        `</div>`
    )
    .join("");
  document.getElementById("res-rubric-note").textContent = rub.note_vi || "";

  renderArgumentMap(essayText, res);
  renderSourceAnalysis(essayText, res);
  renderShapChart(res);
}

async function runScore() {
  const errBox = document.getElementById("error-banner");
  errBox.classList.add("hidden");

  const essayText = document.getElementById("essay-input").value;
  if (!essayText.trim()) {
    errBox.textContent = "Vui lòng nhập hoặc nạp một bài luận mẫu trước khi chấm điểm.";
    errBox.classList.remove("hidden");
    return;
  }

  const minerMode = document.querySelector('input[name="miner_mode"]:checked').value;
  const payload = {
    essay_text: essayText,
    mode: state.mode,
    miner_mode: minerMode,
    calibration_mode: "MeanPreserving",
    top_k_explanations: 8,
  };

  if (state.mode === "in_domain") {
    payload.prompt_name = document.getElementById("asap-prompt-select").value;
  } else if (state.mode === "zero_shot_new_prompt") {
    const srcText = document.getElementById("zs-source-text").value;
    if (!srcText.trim()) {
      errBox.textContent = "Chế độ Đề & Nguồn mới yêu cầu dán văn bản nguồn.";
      errBox.classList.remove("hidden");
      return;
    }
    payload.prompt_name = document.getElementById("zs-prompt-name").value || "Custom Prompt";
    payload.assignment = document.getElementById("zs-assignment").value || "";
    payload.source_text = srcText;
  } else {
    payload.prompt_name = document.getElementById("ind-prompt-name").value || "Independent Prompt";
  }

  const btn = document.getElementById("btn-score");
  const lbl = document.getElementById("btn-score-label");
  const timerEl = document.getElementById("live-timer");
  const startTs = performance.now();
  btn.disabled = true;
  lbl.textContent = "Đang suy luận...";
  timerEl.classList.remove("hidden");
  state.timerHandle = setInterval(() => {
    timerEl.textContent = `${((performance.now() - startTs) / 1000).toFixed(1)}s`;
  }, 100);

  try {
    const resp = await fetch("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    renderResult(essayText, data);
  } catch (err) {
    errBox.textContent = `Lỗi chấm điểm: ${err.message}`;
    errBox.classList.remove("hidden");
  } finally {
    clearInterval(state.timerHandle);
    btn.disabled = false;
    lbl.textContent = "Chấm điểm & Phân tích";
    timerEl.classList.add("hidden");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initData();

  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchInputMode(btn.dataset.mode));
  });

  document.querySelectorAll(".viz-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".viz-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".viz-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`viz-${btn.dataset.viz}`).classList.add("active");
    });
  });

  document.getElementById("asap-prompt-select").addEventListener("change", (e) => {
    setHumanRefBadge(null, null);
    renderAsapPromptDetails(e.target.value);
  });

  document.getElementById("essay-input").addEventListener("input", () => {
    updateWordCounter();
    setHumanRefBadge(null, null);
  });

  document.getElementById("btn-clear-essay").addEventListener("click", () => {
    document.getElementById("essay-input").value = "";
    updateWordCounter();
    setHumanRefBadge(null, null);
    document.querySelectorAll(".btn-sample").forEach((b) => b.classList.remove("active"));
  });

  document.getElementById("btn-load-zs-example").addEventListener("click", () => {
    const ex = state.samplesData.custom_examples?.zero_shot_new_prompt;
    if (!ex) return;
    document.getElementById("zs-prompt-name").value = ex.prompt_name || "";
    document.getElementById("zs-assignment").value = ex.assignment || "";
    document.getElementById("zs-source-text").value = ex.source_text || "";
    document.getElementById("essay-input").value = ex.essay_text || "";
    updateWordCounter();
  });

  document.getElementById("btn-load-ind-example").addEventListener("click", () => {
    const ex = state.samplesData.custom_examples?.independent_no_source;
    if (!ex) return;
    document.getElementById("ind-prompt-name").value = ex.prompt_name || "";
    document.getElementById("essay-input").value = ex.essay_text || "";
    updateWordCounter();
  });

  document.getElementById("btn-score").addEventListener("click", runScore);
});
