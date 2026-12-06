const ROLE_STYLES = {
  "Lead": { bg: "#e6f5f3", border: "#0f766e", dot: "#0f766e", vi: "Mở dẫn" },
  "Position": { bg: "#efeafd", border: "#6d28d9", dot: "#6d28d9", vi: "Lập trường" },
  "Claim": { bg: "#e8effe", border: "#1d4ed8", dot: "#1d4ed8", vi: "Luận điểm" },
  "Counterclaim": { bg: "#ffede2", border: "#c2410c", dot: "#c2410c", vi: "Phản đề" },
  "Rebuttal": { bg: "#fce7f0", border: "#be185d", dot: "#be185d", vi: "Phản bác" },
  "Evidence": { bg: "#e6f6ec", border: "#15803d", dot: "#15803d", vi: "Bằng chứng" },
  "Concluding Statement": { bg: "#fef5db", border: "#a16207", dot: "#a16207", vi: "Kết luận" },
};

const EFF_STYLES = {
  "Effective": {
    bg: "#e6f6ee",
    border: "#066a42",
    pillClass: "status-green",
    vi: "Thuyết phục (Effective)",
  },
  "Adequate": {
    bg: "#fef3dc",
    border: "#8a4b08",
    pillClass: "status-gold",
    vi: "Đạt yêu cầu (Adequate)",
  },
  "Ineffective": {
    bg: "#fdecec",
    border: "#a62626",
    pillClass: "status-red",
    vi: "Cần củng cố (Ineffective)",
  },
};

const SCORE_TIERS = {
  1: { title: "Mức 1 · Rất hạn chế", desc: "Chưa hình thành lập trường rõ ràng hoặc thiếu bằng chứng và mạch lạc cơ bản.", cls: "tier-low" },
  2: { title: "Mức 2 · Hạn chế", desc: "Quan điểm còn mờ nhạt, bằng chứng từ nguồn ít hoặc tổ chức lập luận rời rạc.", cls: "tier-low" },
  3: { title: "Mức 3 · Đang phát triển", desc: "Có lập trường và dẫn chứng cơ bản nhưng chất lượng lập luận chưa đồng đều.", cls: "tier-mid" },
  4: { title: "Mức 4 · Đạt mức chuẩn", desc: "Lập trường rõ, có dẫn chứng nguồn phù hợp và mạch lạc tương đối ổn định.", cls: "tier-mid" },
  5: { title: "Mức 5 · Thành thạo ổn định", desc: "Phát triển quan điểm thuyết phục, khai thác và diễn giải nguồn hiệu quả.", cls: "tier-high" },
  6: { title: "Mức 6 · Thành thạo xuất sắc", desc: "Tư duy phản biện sâu sắc, dẫn chứng chọn lọc, mạch lạc và ngôn ngữ linh hoạt.", cls: "tier-high" },
};

const MODE_LABELS = {
  in_domain: "Đề ASAP 2.0",
  zero_shot_new_prompt: "Đề & Nguồn mới (Zero-Shot)",
  independent_no_source: "Nghị luận tự do (Không nguồn)",
};

const COMPONENT_MODEL_NOTES = {
  "S0-Source-LGBM": "Bề mặt văn bản & độ bám nguồn",
  "NS-Pure": "Thuần lập luận + nguồn (tính TreeSHAP)",
  "NS-Hybrid-LGBM": "Lập luận + ngữ nghĩa TF-IDF SVD",
  "NS-Hybrid-Ordinal": "Phân tầng thứ tự đa ngưỡng",
  "NS-Ridge": "Hồi quy tuyến tính chuẩn hóa",
  "NS-PromptAgnostic": "Tổng quát hóa đề mới (0 TF-IDF)",
  "NS-NoSource-Agnostic": "Chấm bài tự do không nguồn",
};

const AUDIT_STORAGE_KEY = "aes_demo_audit_mode";
const VI_DIACRITIC_RE = /[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/gi;

const state = {
  mode: "in_domain",
  activeViz: "arguments",
  auditMode: false,
  lens: "roles",
  essayExpanded: false,
  activeRoleFilter: null,
  selectedSpanIdx: null,
  isInitialized: false,
  isScoring: false,
  health: null,
  prompts: [],
  promptsByName: {},
  samplesData: { asap_samples_by_prompt: {}, custom_examples: {} },
  activeHumanScore: null,
  activeHumanSplit: null,
  loadedSamplePrompt: null,
  loadedSampleEssay: null,
  lastScoredSignature: null,
  lastScoredMeta: null,
  lastResult: null,
  lastEssayText: "",
  lastSourceParagraphs: [],
  previousResultEntry: null,
  history: [],
  activeHistoryIdx: -1,
  activeController: null,
  undoBuffer: null,
  undoTimer: null,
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

function splitParagraphs(text) {
  return String(text || "")
    .trim()
    .split(/\n\s*\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function roundPercentagesTo100(ratios) {
  const scaled = ratios.map((r) => Math.max(0, Number(r || 0) * 100));
  const total = scaled.reduce((a, b) => a + b, 0);
  if (total <= 0) {
    return ratios.map((_, idx) => (idx === 0 ? 100 : 0));
  }
  const normalized = scaled.map((v) => (v / total) * 100);
  const floors = normalized.map((v) => Math.floor(v));
  let remainder = 100 - floors.reduce((a, b) => a + b, 0);
  const order = normalized
    .map((v, idx) => ({ idx, frac: v - floors[idx] }))
    .sort((a, b) => b.frac - a.frac);
  for (let i = 0; i < order.length && remainder > 0; i++) {
    floors[order[i].idx] += 1;
    remainder -= 1;
  }
  return floors;
}

function announce(message) {
  const el = document.getElementById("sr-status");
  if (!el) return;
  el.textContent = "";
  setTimeout(() => {
    el.textContent = message;
  }, 20);
}

function getSelectedMinerMode() {
  const checked = document.querySelector('input[name="miner_mode"]:checked');
  return checked ? checked.value : "fast_1fold";
}

function getCurrentSignature() {
  const essay = document.getElementById("essay-input").value;
  const minerMode = getSelectedMinerMode();
  if (state.mode === "in_domain") {
    const promptName = document.getElementById("asap-prompt-select").value;
    return JSON.stringify([state.mode, promptName, "", "", essay, minerMode]);
  }
  if (state.mode === "zero_shot_new_prompt") {
    return JSON.stringify([
      state.mode,
      document.getElementById("zs-prompt-name").value,
      document.getElementById("zs-assignment").value,
      document.getElementById("zs-source-text").value,
      essay,
      minerMode,
    ]);
  }
  return JSON.stringify([
    state.mode,
    document.getElementById("ind-prompt-name").value,
    document.getElementById("ind-assignment").value,
    "",
    essay,
    minerMode,
  ]);
}

function syncStaleState() {
  const staleBanner = document.getElementById("stale-banner");
  const resultContent = document.getElementById("result-content");
  if (!state.lastScoredSignature || !state.lastResult) {
    staleBanner.classList.add("hidden");
    resultContent.classList.remove("is-stale");
    return;
  }
  const isStale = getCurrentSignature() !== state.lastScoredSignature;
  staleBanner.classList.toggle("hidden", !isStale);
  resultContent.classList.toggle("is-stale", isStale);
}

function clearSampleSelection() {
  document.querySelectorAll(".btn-sample").forEach((btn) => {
    btn.setAttribute("aria-pressed", "false");
  });
}

function setHumanRefBadge(score, splitLabel) {
  const el = document.getElementById("human-ref-badge");
  state.activeHumanScore = score;
  state.activeHumanSplit = splitLabel || null;
  if (score === null || score === undefined) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  const splitText = splitLabel === "official_public_val" ? "Public Val" : "Train";
  el.textContent = `Điểm giám khảo: ${score}/6 (${splitText})`;
  el.classList.remove("hidden");
}

function clearInlineErrors() {
  ["err-essay", "err-zs-source"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      el.textContent = "";
      el.classList.add("hidden");
    }
  });
  ["essay-input", "zs-source-text"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.removeAttribute("aria-invalid");
  });
  const errBox = document.getElementById("error-banner");
  errBox.textContent = "";
  errBox.classList.add("hidden");
}

function showInlineFieldError(fieldId, errId, message) {
  const field = document.getElementById(fieldId);
  const errEl = document.getElementById(errId);
  if (field) {
    field.setAttribute("aria-invalid", "true");
    field.scrollIntoView({ behavior: "smooth", block: "center" });
    field.focus();
  }
  if (errEl) {
    errEl.textContent = message;
    errEl.classList.remove("hidden");
  }
}

function updateSourceMeta() {
  const txt = document.getElementById("zs-source-text").value;
  const paras = splitParagraphs(txt);
  const wc = countWords(txt);
  const chars = txt.length;
  const metaEl = document.getElementById("zs-source-meta");
  let label = `${paras.length} đoạn nguồn · ${wc} từ`;
  if (chars >= 36000) {
    label += ` (${chars.toLocaleString("vi-VN")}/40.000 ký tự)`;
  }
  metaEl.textContent = label;
}

function updateEssayGuardrails() {
  const text = document.getElementById("essay-input").value;
  const wc = countWords(text);
  const chars = text.length;
  const counterEl = document.getElementById("word-counter");
  counterEl.textContent = chars >= 22000 ? `${wc} từ · ${chars.toLocaleString("vi-VN")}/25.000 ký tự` : `${wc} từ`;

  const list = document.getElementById("essay-guardrails");
  const warnings = [];
  if (wc > 0 && wc < 50) {
    warnings.push("Bài viết đang ngắn hơn 50 từ — kết quả chấm và phân tích lập luận có thể kém ổn định.");
  }
  const viMatches = text.match(VI_DIACRITIC_RE) || [];
  if (viMatches.length >= 4) {
    warnings.push("Phát hiện nhiều ký tự tiếng Việt có dấu: mô hình DeBERTa-v3 hiện hỗ trợ đánh giá bài luận tiếng Anh.");
  }
  if (chars > 25000) {
    warnings.push("Bài luận đã vượt giới hạn 25.000 ký tự của API — vui lòng rút gọn trước khi chấm.");
  } else if (chars >= 22000) {
    warnings.push(`Bài luận sắp chạm giới hạn 25.000 ký tự (hiện tại ${chars.toLocaleString("vi-VN")} ký tự).`);
  }

  if (warnings.length === 0) {
    list.innerHTML = "";
    list.classList.add("hidden");
  } else {
    list.innerHTML = warnings.map((w) => `<div class="guardrail-item">${escapeHtml(w)}</div>`).join("");
    list.classList.remove("hidden");
  }
}

function setAuditMode(enabled) {
  state.auditMode = Boolean(enabled);
  document.body.dataset.auditMode = state.auditMode ? "true" : "false";
  const btn = document.getElementById("btn-audit-toggle");
  btn.setAttribute("aria-checked", state.auditMode ? "true" : "false");
  try {
    localStorage.setItem(AUDIT_STORAGE_KEY, state.auditMode ? "1" : "0");
  } catch {
    // Ignore storage restriction
  }
  if (state.auditMode && state.lastResult) {
    renderThresholdRuler(state.lastResult.raw_score, state.lastResult.thresholds || [1.5, 2.5, 3.5, 4.5, 5.5]);
  }
  announce(state.auditMode ? "Đã bật chế độ Kiểm chứng Hội đồng." : "Đã chuyển về chế độ Giáo viên và Người học.");
}

function setupAriaTablist(containerSelector, tabSelector, onActivate) {
  const container = document.querySelector(containerSelector);
  if (!container) return;
  const tabs = Array.from(container.querySelectorAll(tabSelector));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => {
      if (!tab.disabled) onActivate(tab);
    });
    tab.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx === null) return;
      e.preventDefault();
      let probe = nextIdx;
      for (let step = 0; step < tabs.length; step++) {
        if (!tabs[probe].disabled) break;
        probe = e.key === "ArrowLeft" ? (probe - 1 + tabs.length) % tabs.length : (probe + 1) % tabs.length;
      }
      if (!tabs[probe].disabled) {
        tabs[probe].focus();
        onActivate(tabs[probe]);
      }
    });
  });
}

function activateTabButton(tabGroupSelector, activeBtn, paneSelector, activePaneId) {
  document.querySelectorAll(tabGroupSelector).forEach((btn) => {
    const isSel = btn === activeBtn;
    btn.classList.toggle("active", isSel);
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
    btn.setAttribute("tabindex", isSel ? "0" : "-1");
  });
  document.querySelectorAll(paneSelector).forEach((pane) => {
    const show = pane.id === activePaneId;
    pane.classList.toggle("active", show);
    pane.hidden = !show;
  });
}

function switchInputMode(mode) {
  state.mode = mode;
  const btn = document.getElementById(`mode-tab-${mode}`);
  if (btn) {
    activateTabButton(".mode-tab", btn, ".mode-pane", `pane-${mode}`);
  }
  if (mode !== "in_domain") {
    setHumanRefBadge(null, null);
    clearSampleSelection();
    document.getElementById("prompt-mismatch-notice").classList.add("hidden");
  }
  clearInlineErrors();
  syncStaleState();
}

function switchVizTab(viz) {
  const btn = document.getElementById(`viz-tab-${viz}`);
  if (!btn || btn.disabled) return;
  state.activeViz = viz;
  activateTabButton(".viz-tab", btn, ".viz-pane", `viz-${viz}`);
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
    btn.setAttribute("aria-pressed", "false");
    btn.textContent = `${item.tier_label} (${item.human_score}/6)`;
    btn.addEventListener("click", () => {
      clearSampleSelection();
      btn.setAttribute("aria-pressed", "true");
      document.getElementById("essay-input").value = item.essay_text;
      document.getElementById("prompt-mismatch-notice").classList.add("hidden");
      document.getElementById("undo-clear-bar").classList.add("hidden");
      state.loadedSamplePrompt = promptName;
      state.loadedSampleEssay = item.essay_text;
      setHumanRefBadge(item.human_score, item.split);
      updateEssayGuardrails();
      clearInlineErrors();
      syncStaleState();
    });
    btnBox.appendChild(btn);
  });
}

function updateMinerSubtitles(health) {
  const fastQwk = health?.benchmarks?.public_val?.fast_1fold_qwk;
  const fastSub = document.getElementById("miner-fast-sub");
  const ensSub = document.getElementById("miner-ens-sub");
  const isCpu = String(health?.device || "cpu").toLowerCase() === "cpu";
  const qwkStr = typeof fastQwk === "number" ? `Public Val ${fastQwk.toFixed(4)} QWK` : "Public Val 0.8110 QWK";
  fastSub.textContent = isCpu ? `${qwkStr} · ~1.2–2.2s trên CPU` : `${qwkStr} · ~5× nhanh hơn`;
  ensSub.textContent = isCpu
    ? "Hợp nhất 5 fold · Độ chính xác cao (~10–20s CPU)"
    : "Hợp nhất 5 fold · Độ chính xác cao nhất";
}

function renderBenchmarksDialog(health) {
  const box = document.getElementById("benchmarks-body");
  const b = health?.benchmarks;
  if (!b) {
    box.innerHTML = `<p class="hint-text">Chưa có dữ liệu benchmark từ máy chủ.</p>`;
    return;
  }
  const pv = b.public_val || {};
  const lp = b.lopo_unseen_5prompts || {};
  const pt = b.private_test || {};
  const fmt = (v) => (typeof v === "number" ? v.toFixed(4) : "N/A");
  const folds = (health.available_folds || []).length;

  box.innerHTML =
    `<p class="hint-text">Số liệu đối chứng kiểm toán được phục vụ trực tiếp từ <code>GET /api/health</code> ` +
    `(Thiết bị: <strong>${escapeHtml(String(health.device || "cpu").toUpperCase())}</strong> · ` +
    `Số fold khả dụng: <strong>${folds}</strong> · Bundle: <code>${escapeHtml(health.bundle_version || "")}</code>).</p>` +
    `<div class="bench-table-wrap"><table class="bench-table">` +
    `<thead><tr><th>Tập đánh giá</th><th>Mô hình / Chế độ</th><th>Chỉ số chính</th><th>Ghi chú khoa học</th></tr></thead>` +
    `<tbody>` +
    `<tr><td>Official Private Test (n=${pt.n || 5164})</td><td><code>NS-PromptAgnostic</code></td><td class="num">${fmt(pt.ns_prompt_agnostic_qwk)} QWK</td><td>Không dùng ID đề &amp; TF-IDF; 1-shot đóng băng</td></tr>` +
    `<tr><td>Official Private Test (n=${pt.n || 5164})</td><td><code>NS-Pure</code></td><td class="num">${fmt(pt.ns_pure_qwk)} QWK</td><td>Mô hình diễn giải thuần (nguồn tính TreeSHAP ở Chế độ 1)</td></tr>` +
    `<tr><td>Official Private Test (n=${pt.n || 5164})</td><td><code>NS-Blend</code> (Chế độ 1)</td><td class="num">${fmt(pt.ns_blend_qwk)} QWK</td><td>Tổ hợp 5 mô hình cho 7 đề ASAP 2.0</td></tr>` +
    `<tr><td>Official Private Test (n=${pt.n || 5164})</td><td><code>NS-NoSource-Agnostic</code> (Chế độ 3)</td><td class="num">${fmt(pt.ns_nosource_qwk)} QWK</td><td>Chấm bài nghị luận tự do không văn bản nguồn</td></tr>` +
    `<tr><td>Official Private Test (n=${pt.n || 5164})</td><td>Mốc đối chứng <code>B0b-LGBM</code></td><td class="num">${fmt(pt.b0b_lgbm_qwk)} QWK</td><td>Baseline học máy truyền thống</td></tr>` +
    `<tr><td>Public Validation (n=${pv.n || 2257})</td><td><code>NS-Blend</code> vs <code>1-Fold Fast</code></td><td class="num">${fmt(pv.ns_blend_qwk)} / ${fmt(pv.fast_1fold_qwk)} QWK</td><td><code>fast_1fold</code> dùng Fold 1 giúp tăng tốc ~5× trên CPU</td></tr>` +
    `<tr><td>Cross-Prompt LOPO (5 đề mới)</td><td><code>NS-PromptAgnostic</code></td><td class="num">${fmt(lp.ns_prompt_agnostic_macro_qwk)} Macro (${fmt(lp.ns_prompt_agnostic_pooled_qwk)} Pooled)</td><td>Vượt mốc <code>S0-Source</code> (${fmt(lp.s0_source_macro_qwk)} Macro QWK)</td></tr>` +
    `</tbody></table></div>` +
    `<p class="hint-text">Cam kết: Không sử dụng cột nhân khẩu học; bảo toàn nguyên văn chính tả bài viết học sinh; các bài mẫu đối chiếu không chứa dữ liệu Official Private Test.</p>`;
}

async function initData() {
  const pill = document.getElementById("health-pill");
  const retryBtn = document.getElementById("btn-retry-init");
  const scoreBtn = document.getElementById("btn-score");
  pill.textContent = "Đang kết nối hệ thống...";
  pill.className = "status-pill status-neutral";
  retryBtn.classList.add("hidden");
  scoreBtn.disabled = true;

  try {
    const [hRes, pRes, sRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/prompts"),
      fetch("/api/samples"),
    ]);
    if (!hRes.ok || !pRes.ok || !sRes.ok) {
      throw new Error(`HTTP ${hRes.status}/${pRes.status}/${sRes.status}`);
    }
    const health = await hRes.json();
    const promptsJson = await pRes.json();
    const samplesJson = await sRes.json();

    state.health = health;
    state.isInitialized = true;
    const dev = String(health.device || "cpu").toUpperCase();
    const nFolds = (health.available_folds || []).length;
    pill.textContent = `Sẵn sàng · ${dev} · ${nFolds} fold`;
    pill.className = "status-pill status-green";

    updateMinerSubtitles(health);
    renderBenchmarksDialog(health);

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

    state.samplesData = samplesJson || { asap_samples_by_prompt: {}, custom_examples: {} };
    if (state.prompts.length > 0) {
      renderAsapPromptDetails(state.prompts[0].prompt_name);
    }
    scoreBtn.disabled = false;
    announce("Hệ thống chấm điểm đã sẵn sàng.");
  } catch (err) {
    state.isInitialized = false;
    pill.textContent = "Lỗi kết nối API";
    pill.className = "status-pill status-red";
    retryBtn.classList.remove("hidden");
    scoreBtn.disabled = true;
    announce("Không thể kết nối tới máy chủ API.");
    console.error(err);
  }
}

function renderThresholdRuler(rawScore, thresholds) {
  const ruler = document.getElementById("threshold-ruler");
  const labels = document.getElementById("threshold-labels");
  const caption = document.getElementById("threshold-caption");
  const minV = 0.5;
  const maxV = 6.5;
  const span = maxV - minV;
  const pts = [minV, ...thresholds, maxV];
  const colors = ["#f8d7da", "#fde2c4", "#fef3c7", "#ecfccb", "#d1fae5", "#a7f3d0"];

  ruler.innerHTML = "";
  for (let i = 0; i < 6; i++) {
    const wPct = Math.max(2, ((pts[i + 1] - pts[i]) / span) * 100);
    const seg = document.createElement("div");
    seg.className = "ruler-seg";
    seg.style.width = `${wPct}%`;
    seg.style.background = colors[i];
    seg.textContent = String(i + 1);
    seg.title = `Vùng điểm ${i + 1}`;
    ruler.appendChild(seg);
  }

  const clamped = Math.min(maxV, Math.max(minV, Number(rawScore || 0)));
  const marker = document.createElement("div");
  marker.className = "ruler-marker";
  marker.style.left = `${((clamped - minV) / span) * 100}%`;
  marker.title = `Điểm liên tục: ${Number(rawScore).toFixed(4)}`;
  ruler.appendChild(marker);

  const ticks = thresholds.map((t, idx) => ({
    pct: ((t - minV) / span) * 100,
    text: `t${idx + 1}=${t.toFixed(2)}`,
    staggered: idx % 2 === 1,
  }));
  labels.innerHTML = ticks
    .map(
      (tk) =>
        `<span class="threshold-tick${tk.staggered ? " is-staggered" : ""}" style="left:${tk.pct.toFixed(2)}%">${escapeHtml(tk.text)}</span>`
    )
    .join("");

  caption.textContent = `Raw = ${Number(rawScore).toFixed(4)} trên [0.5, 6.5]`;
  ruler.setAttribute(
    "aria-label",
    `Điểm liên tục ${Number(rawScore).toFixed(2)} trên thước 1 đến 6 với các ngưỡng cắt ${thresholds
      .map((t, i) => `t${i + 1} bằng ${t.toFixed(2)}`)
      .join(", ")}`
  );
}

function renderSpanInspector(spans) {
  const emptyEl = document.getElementById("inspector-empty");
  const detailEl = document.getElementById("inspector-detail");
  if (state.selectedSpanIdx === null || !spans[state.selectedSpanIdx]) {
    emptyEl.classList.remove("hidden");
    detailEl.classList.add("hidden");
    return;
  }

  const idx = state.selectedSpanIdx;
  const sp = spans[idx];
  const rStyle = ROLE_STYLES[sp.role] || { bg: "#efece5", border: "#4b5565", dot: "#4b5565", vi: sp.role };
  const eStyle = EFF_STYLES[sp.effectiveness] || EFF_STYLES.Adequate;

  const roleBadge = document.getElementById("insp-role-badge");
  roleBadge.style.background = rStyle.bg;
  roleBadge.style.borderColor = rStyle.border;
  roleBadge.innerHTML = `<span class="role-dot" style="background:${rStyle.dot}"></span>${escapeHtml(rStyle.vi)} (${escapeHtml(sp.role)})`;

  const effBadge = document.getElementById("insp-eff-badge");
  effBadge.className = `status-pill ${eStyle.pillClass}`;
  effBadge.textContent = eStyle.vi;

  const spanWc = countWords(sp.text || "");
  document.getElementById("insp-pos-meta").textContent = `Đoạn ${idx + 1}/${spans.length} · ${spanWc} từ`;

  const [pctE, pctA, pctI] = roundPercentagesTo100([sp.p_effective, sp.p_adequate, sp.p_ineffective]);
  const rows = [
    { label: "Effective", pct: pctE, color: "#066a42" },
    { label: "Adequate", pct: pctA, color: "#8a4b08" },
    { label: "Ineffective", pct: pctI, color: "#a62626" },
  ];
  document.getElementById("insp-probs").innerHTML = rows
    .map(
      (r) =>
        `<div class="prob-cell">` +
        `<div class="prob-cell-head"><span>${r.label}</span><span class="tabular">${r.pct}%</span></div>` +
        `<div class="prob-track"><div class="prob-fill" style="width:${r.pct}%;background:${r.color}"></div></div>` +
        `</div>`
    )
    .join("");

  document.getElementById("btn-insp-prev").disabled = idx <= 0;
  document.getElementById("btn-insp-next").disabled = idx >= spans.length - 1;
  emptyEl.classList.add("hidden");
  detailEl.classList.remove("hidden");
}

function renderCopySpansHtml(essayText, copySpans) {
  const cSpans = [...(copySpans || [])].sort((a, b) => a.char_start - b.char_start);
  if (cSpans.length === 0) return escapeHtml(essayText);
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
  return html;
}

function renderArgumentMap(essayText, res) {
  const summary = res.role_summary || {};
  const [pE, pA, pI] = roundPercentagesTo100([
    summary.overall_p_effective,
    summary.overall_p_adequate,
    summary.overall_p_ineffective,
  ]);
  document.getElementById("eff-ratio-text").textContent = `Effective ${pE}% · Adequate ${pA}% · Ineffective ${pI}%`;
  const effBar = document.getElementById("eff-stacked-bar");
  effBar.innerHTML =
    `<div class="eff-seg-e" style="width:${pE}%"></div>` +
    `<div class="eff-seg-a" style="width:${pA}%"></div>` +
    `<div class="eff-seg-i" style="width:${pI}%"></div>`;
  effBar.setAttribute(
    "aria-label",
    `Chất lượng lập luận toàn bài: Thuyết phục ${pE} phần trăm, Đạt yêu cầu ${pA} phần trăm, Cần củng cố ${pI} phần trăm`
  );

  const ccPill = document.getElementById("cc-reb-pill");
  if (summary.has_counterclaim_rebuttal) {
    ccPill.textContent = "Có cặp Phản đề & Phản bác";
    ccPill.className = "status-pill status-green";
  } else {
    ccPill.textContent = "Chưa có cặp Phản đề–Phản bác";
    ccPill.className = "status-pill status-neutral";
  }

  const copyLensBtn = document.getElementById("lens-btn-copy");
  const noSource = res.mode === "independent_no_source";
  copyLensBtn.classList.toggle("hidden", noSource);
  if (noSource && state.lens === "copy") {
    state.lens = "roles";
  }

  document.querySelectorAll(".lens-btn").forEach((btn) => {
    const active = btn.dataset.lens === state.lens;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });

  const filterSection = document.getElementById("role-filter-section");
  const inspector = document.getElementById("span-inspector");
  const instructionEl = document.getElementById("canvas-instruction");
  const canvas = document.getElementById("argument-essay-canvas");
  const spans = [...(res.argument_spans || [])].sort((a, b) => a.char_start - b.char_start);

  if (state.lens === "copy") {
    filterSection.classList.add("hidden");
    inspector.classList.add("hidden");
    instructionEl.textContent = "Bản thảo giữ nguyên chính tả gốc · Đoạn chép nguyên văn (≥6 từ liên tiếp) được tô đỏ";
    canvas.innerHTML = renderCopySpansHtml(essayText, res.source_analysis?.verbatim_copy_spans || []);
    return;
  }

  filterSection.classList.toggle("hidden", state.lens !== "roles");
  inspector.classList.remove("hidden");
  instructionEl.textContent =
    state.lens === "roles"
      ? "Bản thảo giữ nguyên chính tả gốc · Nhấn hoặc dùng phím Enter/Space lên đoạn tô màu để kiểm tra chi tiết"
      : "Góc nhìn Mức thuyết phục (xanh: Effective · hổ phách: Adequate · đỏ: Ineffective) · Nhấn đoạn để xem xác suất";

  if (state.lens === "roles") {
    const legend = document.getElementById("role-legend");
    legend.innerHTML = "";
    const rolesData = summary.roles || [];
    const presentRoles = rolesData.filter((r) => Number(r.span_count || 0) > 0);
    const missingRoles = rolesData.filter((r) => Number(r.span_count || 0) === 0);

    const allChip = document.createElement("button");
    allChip.type = "button";
    const allSelected = state.activeRoleFilter === null;
    allChip.className = `role-chip ${allSelected ? "is-selected" : "is-inactive"}`;
    allChip.setAttribute("aria-pressed", allSelected ? "true" : "false");
    allChip.textContent = `Tất cả (${summary.total_spans || spans.length})`;
    allChip.addEventListener("click", () => {
      state.activeRoleFilter = null;
      renderArgumentMap(essayText, res);
    });
    legend.appendChild(allChip);

    presentRoles.forEach((r) => {
      const st = ROLE_STYLES[r.role] || { border: "#4b5565", dot: "#4b5565", vi: r.role };
      const isSelected = state.activeRoleFilter === r.role;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `role-chip ${isSelected ? "is-selected" : state.activeRoleFilter ? "is-inactive" : ""}`;
      chip.setAttribute("aria-pressed", isSelected ? "true" : "false");
      if (isSelected) chip.style.borderColor = st.border;
      chip.innerHTML = `<span class="role-dot" style="background:${st.dot}"></span>${escapeHtml(st.vi)} (${r.span_count})`;
      chip.addEventListener("click", () => {
        state.activeRoleFilter = isSelected ? null : r.role;
        renderArgumentMap(essayText, res);
      });
      legend.appendChild(chip);
    });

    const missingBar = document.getElementById("missing-roles-bar");
    if (missingRoles.length > 0) {
      const names = missingRoles.map((r) => (ROLE_STYLES[r.role] ? ROLE_STYLES[r.role].vi : r.role));
      missingBar.textContent = `Vai trò chưa xuất hiện trong bài: ${names.join(", ")}.`;
      missingBar.classList.remove("hidden");
    } else {
      missingBar.classList.add("hidden");
    }
  }

  if (spans.length === 0) {
    canvas.textContent = essayText;
    state.selectedSpanIdx = null;
    renderSpanInspector(spans);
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
      const rStyle = ROLE_STYLES[sp.role] || { bg: "#efece5", border: "#4b5565", vi: sp.role };
      const eStyle = EFF_STYLES[sp.effectiveness] || EFF_STYLES.Adequate;
      const bg = state.lens === "roles" ? rStyle.bg : eStyle.bg;
      const border = state.lens === "roles" ? rStyle.border : eStyle.border;
      const filteredOut = state.lens === "roles" && state.activeRoleFilter && state.activeRoleFilter !== sp.role;
      const selected = state.selectedSpanIdx === idx;
      const cls = `arg-span${filteredOut ? " is-filtered-out" : ""}${selected ? " is-selected" : ""}`;
      html +=
        `<span class="${cls}" data-span-idx="${idx}" tabindex="0" role="button" ` +
        `title="${escapeHtml(rStyle.vi)} (${escapeHtml(sp.role)}) · ${escapeHtml(sp.effectiveness)}" ` +
        `aria-description="${escapeHtml(rStyle.vi)} (${escapeHtml(sp.role)}), mức ${escapeHtml(sp.effectiveness)}" ` +
        `style="background:${bg};border-bottom-color:${border}">` +
        `${escapeHtml(segText)}` +
        `</span>`;
    }
    cursor = end;
  });
  if (cursor < essayText.length) {
    html += escapeHtml(essayText.slice(cursor));
  }
  canvas.innerHTML = html;

  const selectSpan = (idx, shouldFocus) => {
    state.selectedSpanIdx = idx;
    canvas.querySelectorAll(".arg-span").forEach((node) => {
      const match = Number(node.dataset.spanIdx) === idx;
      node.classList.toggle("is-selected", match);
      if (match && shouldFocus) {
        node.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    renderSpanInspector(spans);
  };

  canvas.querySelectorAll(".arg-span").forEach((el) => {
    const idx = Number(el.dataset.spanIdx);
    el.addEventListener("click", () => selectSpan(idx, false));
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectSpan(idx, false);
      }
    });
  });

  renderSpanInspector(spans);
}

function renderSourceAnalysis(essayText, res, sourceParagraphs) {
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
  document.getElementById("src-kpi-para").textContent =
    `Từ vựng nguồn ${((m.paraphrase_source_vocab_cov || 0) * 100).toFixed(1)}% · ${Math.round(m.citation_cue_count || 0)} cụm dẫn`;

  const copyCanvas = document.getElementById("copy-essay-canvas");
  copyCanvas.innerHTML = renderCopySpansHtml(essayText, src.verbatim_copy_spans || []);

  const paraList = document.getElementById("para-coverage-list");
  paraList.innerHTML = "";
  const fullParas =
    (sourceParagraphs && sourceParagraphs.length > 0
      ? sourceParagraphs
      : state.promptsByName[res.prompt_name]?.paragraphs) || [];

  (src.paragraph_coverage || []).forEach((p) => {
    const sim = Number(p.max_similarity || 0);
    const pct = Math.min(100, Math.round(sim * 100));
    const fullText = fullParas[p.para_idx] || p.snippet || "";
    const rawSnippet = p.snippet || "";
    const isTruncated = fullText.length > rawSnippet.length + 3;
    const previewText = isTruncated ? `${rawSnippet}...` : fullText;

    const item = document.createElement("button");
    item.type = "button";
    item.className = "para-item";
    item.setAttribute("aria-expanded", "false");
    item.setAttribute("lang", "en");

    const statusHtml = p.covered
      ? `<span class="para-status-covered">Độ tương đồng ${sim.toFixed(2)} (Đã khai thác)</span>`
      : `<span>Độ tương đồng ${sim.toFixed(2)}</span>`;

    item.innerHTML =
      `<div class="para-head"><span>Đoạn nguồn #${p.para_idx + 1}</span>${statusHtml}</div>` +
      `<div class="para-bar-bg" role="img" aria-label="Độ phủ đoạn nguồn ${p.para_idx + 1}: ${pct}%">` +
      `<div class="para-bar-fill" style="width:${pct}%;background:${p.covered ? "#066a42" : "#7c8798"}"></div></div>` +
      `<div class="para-snippet">${escapeHtml(previewText)}</div>` +
      (isTruncated ? `<span class="para-toggle-hint">Nhấn để đọc toàn đoạn</span>` : "");

    if (isTruncated) {
      item.addEventListener("click", () => {
        const expanded = item.getAttribute("aria-expanded") === "true";
        item.setAttribute("aria-expanded", expanded ? "false" : "true");
        item.querySelector(".para-snippet").textContent = expanded ? previewText : fullText;
        item.querySelector(".para-toggle-hint").textContent = expanded ? "Nhấn để đọc toàn đoạn" : "Thu gọn đoạn";
      });
    }
    paraList.appendChild(item);
  });
}

function getJumpTargetForFeature(featureName, mode) {
  if (!featureName) return null;
  if (
    mode !== "independent_no_source" &&
    (featureName.startsWith("copy") ||
      featureName.startsWith("src_") ||
      featureName.startsWith("paraphrase") ||
      featureName.startsWith("citation") ||
      featureName.startsWith("quote") ||
      featureName.includes("copied") ||
      featureName === "sent_copy6_frac" ||
      featureName === "longest_copy_tokens" ||
      featureName === "longest_copy_ratio")
  ) {
    return { viz: "source", label: "Xem ở Đối chiếu Nguồn" };
  }
  if (featureName.startsWith("role_") || featureName.startsWith("eff_")) {
    return { viz: "arguments", label: "Xem ở Bản đồ Lập luận" };
  }
  return null;
}

function renderShapChart(res) {
  const scopeEl = document.getElementById("shap-scope-note");
  if (res.mode === "in_domain") {
    scopeEl.innerHTML =
      `Phạm vi giải thích: <strong>TreeSHAP được tính trên mô hình diễn giải thuần <code>NS-Pure</code></strong> ` +
      `(thành phần cốt lõi trong tổ hợp <code>${escapeHtml(res.active_scorer)}</code>) để minh bạch đóng góp của từng đặc trưng lập luận và nguồn.`;
  } else {
    scopeEl.innerHTML =
      `Phạm vi giải thích: <strong>TreeSHAP được tính trực tiếp trên mô hình <code>${escapeHtml(res.active_scorer)}</code></strong>.`;
  }

  const posBox = document.getElementById("shap-pos-list");
  const negBox = document.getElementById("shap-neg-list");
  posBox.innerHTML = "";
  negBox.innerHTML = "";

  const items = res.top_explanations || [];
  const maxAbs = Math.max(0.05, ...items.map((x) => Math.abs(Number(x.contribution || 0))));
  const posItems = items.filter((x) => Number(x.contribution || 0) >= 0);
  const negItems = items.filter((x) => Number(x.contribution || 0) < 0);

  const buildRows = (container, list, emptyMsg) => {
    if (list.length === 0) {
      container.innerHTML = `<p class="hint-text">${escapeHtml(emptyMsg)}</p>`;
      return;
    }
    list.forEach((item) => {
      const val = Number(item.contribution || 0);
      const widthPct = Math.min(48, (Math.abs(val) / maxAbs) * 48);
      const cls = val >= 0 ? "pos" : "neg";
      const jump = getJumpTargetForFeature(item.feature, res.mode);

      const row = document.createElement("div");
      row.className = "shap-row";
      row.innerHTML =
        `<div class="shap-info">` +
        `<div class="shap-label">${escapeHtml(item.label_vi)}</div>` +
        `<div class="shap-sub audit-only">${escapeHtml(item.feature)} = ${Number(item.value).toFixed(3)}</div>` +
        (jump ? `<button type="button" class="shap-jump" data-jump="${jump.viz}">${escapeHtml(jump.label)}</button>` : "") +
        `</div>` +
        `<div class="shap-track" role="img" aria-label="${escapeHtml(item.label_vi)}: đóng góp ${val >= 0 ? "+" : ""}${val.toFixed(4)}">` +
        `<div class="shap-mid"></div><div class="shap-bar ${cls}" style="width:${widthPct}%"></div>` +
        `</div>` +
        `<div class="shap-val ${cls}">${val >= 0 ? "+" : ""}${val.toFixed(4)}</div>`;

      const jumpBtn = row.querySelector(".shap-jump");
      if (jumpBtn) {
        jumpBtn.addEventListener("click", () => switchVizTab(jumpBtn.dataset.jump));
      }
      container.appendChild(row);
    });
  };

  buildRows(posBox, posItems, "Không có yếu tố kéo điểm lên nổi bật trong top đặc trưng.");
  buildRows(negBox, negItems, "Không có yếu tố kéo điểm xuống nổi bật trong top đặc trưng.");

  const compWrap = document.getElementById("component-scores-wrap");
  const compTitle = document.getElementById("component-scores-title");
  const compGrid = document.getElementById("component-scores-grid");
  const entries = Object.entries(res.component_scores || {});
  if (entries.length > 0) {
    compWrap.classList.remove("hidden");
    compTitle.textContent = `Điểm thô từng mô hình thành phần (${res.active_scorer})`;
    compGrid.innerHTML = entries
      .map(
        ([k, v]) =>
          `<div class="comp-card">` +
          `<span class="comp-name">${escapeHtml(k)}</span>` +
          `<strong class="comp-score">${Number(v).toFixed(3)}</strong>` +
          `<span class="comp-note">${escapeHtml(COMPONENT_MODEL_NOTES[k] || "Thành phần chấm điểm")}</span>` +
          `</div>`
      )
      .join("");
  } else {
    compWrap.classList.add("hidden");
  }
}

function renderDeltaBar(currentRes) {
  const bar = document.getElementById("delta-bar");
  const prev = state.previousResultEntry;
  if (!prev || prev.res.mode !== currentRes.mode || prev.res.prompt_name !== currentRes.prompt_name) {
    bar.classList.add("hidden");
    bar.innerHTML = "";
    return;
  }

  const dRaw = currentRes.raw_score - prev.res.raw_score;
  const curEff = (currentRes.role_summary?.overall_p_effective || 0) * 100;
  const prevEff = (prev.res.role_summary?.overall_p_effective || 0) * 100;
  const dEff = curEff - prevEff;

  const pillHtml = (label, diff, unit, invertGood) => {
    const abs = Math.abs(diff);
    let cls = "delta-flat";
    if (abs >= 0.005) {
      const isGood = invertGood ? diff < 0 : diff > 0;
      cls = isGood ? "delta-pos" : "delta-neg";
    }
    const sign = diff > 0 ? "+" : "";
    return `<span class="delta-pill ${cls}">${escapeHtml(label)}: ${sign}${diff.toFixed(unit === "%" ? 1 : 2)}${unit}</span>`;
  };

  let copyHtml = "";
  if (currentRes.mode !== "independent_no_source") {
    const curCopy = (currentRes.source_analysis?.metrics?.copy6_ratio || 0) * 100;
    const prevCopy = (prev.res.source_analysis?.metrics?.copy6_ratio || 0) * 100;
    copyHtml = pillHtml("Chép nguồn", curCopy - prevCopy, "%", true);
  }

  bar.innerHTML =
    `<span class="delta-label">So với lượt trước (${prev.res.raw_score.toFixed(2)} → ${currentRes.raw_score.toFixed(2)}):</span>` +
    pillHtml("Điểm liên tục", dRaw, "", false) +
    pillHtml("Tỷ lệ Effective", dEff, "%", false) +
    copyHtml;
  bar.classList.remove("hidden");
}

function renderQuickTakeaways(res) {
  const box = document.getElementById("quick-takeaways");
  const sum = res.role_summary || {};
  const [pE] = roundPercentagesTo100([
    sum.overall_p_effective,
    sum.overall_p_adequate,
    sum.overall_p_ineffective,
  ]);
  const argText = `${pE}% Effective · ${sum.has_counterclaim_rebuttal ? "Có phản đề–phản bác" : "Thiếu phản đề–phản bác"}`;

  let srcText = "Chế độ tự do (không đối chiếu nguồn)";
  if (res.mode !== "independent_no_source") {
    const m = res.source_analysis?.metrics || {};
    const copyPct = ((m.copy6_ratio || 0) * 100).toFixed(1);
    const covN = res.source_analysis?.n_paragraphs_covered || 0;
    const covTotal = res.source_analysis?.n_paragraphs_total || 0;
    srcText = `Chép ${copyPct}% · Khai thác ${covN}/${covTotal} đoạn nguồn`;
  }

  const topDriver = (res.top_explanations || [])[0];
  const driverText = topDriver
    ? `${topDriver.label_vi} (${topDriver.contribution >= 0 ? "+" : ""}${Number(topDriver.contribution).toFixed(2)})`
    : "Chưa có dữ liệu đặc trưng";

  box.innerHTML =
    `<div class="takeaway-item"><span class="takeaway-k">Lập luận</span><span class="takeaway-v">${escapeHtml(argText)}</span></div>` +
    `<div class="takeaway-item"><span class="takeaway-k">Nguồn &amp; Tự viết</span><span class="takeaway-v">${escapeHtml(srcText)}</span></div>` +
    `<div class="takeaway-item"><span class="takeaway-k">Tác động mạnh nhất</span><span class="takeaway-v">${escapeHtml(driverText)}</span></div>`;
}

function updateHistoryDropdown() {
  const wrap = document.getElementById("history-wrap");
  const sel = document.getElementById("history-select");
  if (state.history.length < 2) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  sel.innerHTML = state.history
    .map(
      (entry, idx) =>
        `<option value="${idx}" ${idx === state.activeHistoryIdx ? "selected" : ""}>` +
        `Lượt #${state.history.length - idx} (${entry.timestampLabel}) · ${entry.res.holistic_score}/6 (${entry.res.raw_score.toFixed(2)})` +
        `</option>`
    )
    .join("");
}

function renderResult(essayText, res, opts = {}) {
  state.lastResult = res;
  state.lastEssayText = essayText;
  state.activeRoleFilter = null;
  state.selectedSpanIdx = null;
  if (opts.sourceParagraphs) {
    state.lastSourceParagraphs = opts.sourceParagraphs;
  }

  document.getElementById("empty-state").classList.add("hidden");
  document.getElementById("result-view").classList.remove("hidden");

  const score = Number(res.holistic_score || 1);
  const tier = SCORE_TIERS[score] || SCORE_TIERS[3];
  const badge = document.getElementById("res-score-badge");
  badge.className = `score-badge ${tier.cls}`;
  document.getElementById("res-holistic-score").textContent = String(score);
  document.getElementById("res-score-tier").textContent = tier.title;
  document.getElementById("res-tier-desc").textContent = tier.desc;

  const hBadge = document.getElementById("res-human-compare");
  const refScore = opts.humanScore !== undefined ? opts.humanScore : state.activeHumanScore;
  if (refScore !== null && refScore !== undefined) {
    const diff = score - refScore;
    const diffLabel = diff === 0 ? "Khớp 100%" : `Lệch ${diff > 0 ? "+" : ""}${diff}`;
    hBadge.textContent = `Điểm giám khảo: ${refScore}/6 (${diffLabel})`;
    hBadge.classList.remove("hidden");
  } else {
    hBadge.classList.add("hidden");
  }

  const dev = String(state.health?.device || "cpu").toUpperCase();
  document.getElementById("res-timing-short").textContent = `${(res.timing_ms.total_ms / 1000).toFixed(2)}s · ${dev}`;
  document.getElementById("res-word-count").textContent = `${res.word_count} từ`;
  document.getElementById("res-mode-short").textContent = MODE_LABELS[res.mode] || res.mode;

  // Audit fields
  document.getElementById("res-scorer-badge").textContent = `${res.active_scorer} (${res.miner_mode === "ensemble_5fold" ? "5-Fold" : "Fold 1"})`;
  document.getElementById("res-raw-score").textContent = `${res.raw_score.toFixed(4)} / 6.0`;
  document.getElementById("res-confidence").textContent =
    `${res.confidence.level} (±${res.confidence.margin_to_boundary.toFixed(2)} quanh ngưỡng ${Number(res.confidence.nearest_boundary || 0).toFixed(2)})`;
  document.getElementById("res-timing-detail").textContent =
    `Miner ${(res.timing_ms.miner_ms / 1000).toFixed(2)}s · Feat ${Math.round(res.timing_ms.features_ms)}ms · Scorer ${Math.round(res.timing_ms.scorer_ms)}ms · ${res.bundle_version}`;

  renderThresholdRuler(res.raw_score, res.thresholds || [1.5, 2.5, 3.5, 4.5, 5.5]);
  renderDeltaBar(res);
  renderQuickTakeaways(res);

  const rub = res.rubric_summary || {};
  document.getElementById("res-rubric-text").textContent = rub.holistic_level_text || "";
  document.getElementById("res-facets-grid").innerHTML = (rub.facets || [])
    .map(
      (f) =>
        `<div class="facet-row">` +
        `<div><div class="facet-title">${escapeHtml(f.label_vi)}</div><div class="facet-ind">${escapeHtml(f.indicator)}</div></div>` +
        `<div class="facet-desc">${escapeHtml(f.summary_vi)}</div>` +
        `</div>`
    )
    .join("");
  document.getElementById("res-rubric-note").textContent = rub.note_vi || "";

  // Mode 3 Source tab state
  const srcTabBtn = document.getElementById("viz-tab-source");
  if (res.mode === "independent_no_source") {
    srcTabBtn.disabled = true;
    srcTabBtn.textContent = "Đối chiếu Nguồn (Không áp dụng)";
    if (state.activeViz === "source") {
      switchVizTab("arguments");
    }
  } else {
    srcTabBtn.disabled = false;
    srcTabBtn.textContent = "Đối chiếu Văn bản Nguồn";
  }

  renderArgumentMap(essayText, res);
  renderSourceAnalysis(essayText, res, state.lastSourceParagraphs);
  renderShapChart(res);
  syncStaleState();
}

function parseApiError(data, status) {
  if (!data) return { field: "general", message: `Lỗi máy chủ (HTTP ${status}).` };
  if (typeof data.detail === "string") {
    return { field: "general", message: data.detail };
  }
  if (Array.isArray(data.detail) && data.detail.length > 0) {
    const first = data.detail[0];
    const loc = Array.isArray(first.loc) ? first.loc.join(".") : "";
    const msg = String(first.msg || "");
    if (loc.includes("essay_text")) {
      if (first.type === "string_too_long" || msg.includes("25000")) {
        return { field: "essay", message: "Bài luận vượt giới hạn tối đa 25.000 ký tự — vui lòng rút gọn trước khi chấm." };
      }
      return { field: "essay", message: `Lỗi dữ liệu bài luận: ${msg}` };
    }
    if (loc.includes("source_text")) {
      if (first.type === "string_too_long" || msg.includes("40000")) {
        return { field: "zs_source", message: "Văn bản nguồn vượt giới hạn tối đa 40.000 ký tự — vui lòng rút gọn." };
      }
      return { field: "zs_source", message: `Lỗi văn bản nguồn: ${msg}` };
    }
    return {
      field: "general",
      message: data.detail.map((d) => d.msg || JSON.stringify(d)).join("; "),
    };
  }
  return { field: "general", message: `Lỗi chấm điểm (HTTP ${status}).` };
}

async function runScore() {
  if (!state.isInitialized || state.isScoring) return;
  clearInlineErrors();

  const essayText = document.getElementById("essay-input").value;
  if (!essayText.trim()) {
    showInlineFieldError("essay-input", "err-essay", "Vui lòng nhập hoặc nạp một bài luận tiếng Anh trước khi chấm điểm.");
    return;
  }
  if (essayText.length > 25000) {
    showInlineFieldError("essay-input", "err-essay", "Bài luận vượt giới hạn 25.000 ký tự — vui lòng rút gọn.");
    return;
  }

  const minerMode = getSelectedMinerMode();
  const payload = {
    essay_text: essayText,
    mode: state.mode,
    miner_mode: minerMode,
    calibration_mode: "MeanPreserving",
    top_k_explanations: 8,
  };

  let sourceParagraphs = [];
  if (state.mode === "in_domain") {
    payload.prompt_name = document.getElementById("asap-prompt-select").value;
    sourceParagraphs = state.promptsByName[payload.prompt_name]?.paragraphs || [];
  } else if (state.mode === "zero_shot_new_prompt") {
    const srcText = document.getElementById("zs-source-text").value;
    if (!srcText.trim()) {
      showInlineFieldError("zs-source-text", "err-zs-source", "Chế độ Đề & Nguồn mới bắt buộc phải có văn bản nguồn.");
      return;
    }
    if (srcText.length > 40000) {
      showInlineFieldError("zs-source-text", "err-zs-source", "Văn bản nguồn vượt giới hạn 40.000 ký tự — vui lòng rút gọn.");
      return;
    }
    payload.prompt_name = document.getElementById("zs-prompt-name").value.trim() || "Custom Prompt";
    payload.assignment = document.getElementById("zs-assignment").value.trim() || "";
    payload.source_text = srcText;
    sourceParagraphs = splitParagraphs(srcText);
  } else {
    payload.prompt_name = document.getElementById("ind-prompt-name").value.trim() || "Independent Prompt";
    payload.assignment = document.getElementById("ind-assignment").value.trim() || "";
  }

  const btn = document.getElementById("btn-score");
  const lbl = document.getElementById("btn-score-label");
  const timerEl = document.getElementById("live-timer");
  const cancelBtn = document.getElementById("btn-cancel-score");
  const loadingBanner = document.getElementById("loading-banner");
  const loadingDetail = document.getElementById("loading-detail");
  const resultContent = document.getElementById("result-content");

  const controller = new AbortController();
  state.activeController = controller;
  state.isScoring = true;
  const startTs = performance.now();

  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  lbl.textContent = "Đang suy luận...";
  timerEl.textContent = "0.0s";
  timerEl.classList.remove("hidden");
  cancelBtn.classList.remove("hidden");

  loadingDetail.textContent =
    minerMode === "ensemble_5fold"
      ? "Đang chạy Ensemble 5 Fold (trên CPU thường mất khoảng 10–20 giây)."
      : "Đang chạy Fold 1 tốc độ nhanh (trên CPU thường mất khoảng 1.2–2.2 giây).";
  loadingBanner.classList.remove("hidden");
  resultContent.classList.add("is-loading");
  announce("Đang chấm điểm và phân tích lập luận.");

  state.timerHandle = setInterval(() => {
    timerEl.textContent = `${((performance.now() - startTs) / 1000).toFixed(1)}s`;
  }, 100);

  const signature = getCurrentSignature();
  try {
    const resp = await fetch("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const data = await resp.json();
    if (!resp.ok) {
      const parsed = parseApiError(data, resp.status);
      if (parsed.field === "essay") {
        showInlineFieldError("essay-input", "err-essay", parsed.message);
      } else if (parsed.field === "zs_source") {
        showInlineFieldError("zs-source-text", "err-zs-source", parsed.message);
      } else {
        const errBox = document.getElementById("error-banner");
        errBox.textContent = `Lỗi chấm điểm: ${parsed.message}`;
        errBox.classList.remove("hidden");
      }
      announce(`Chấm điểm thất bại: ${parsed.message}`);
      return;
    }

    if (state.history.length > 0) {
      state.previousResultEntry = state.history[0];
    }
    const now = new Date();
    const timestampLabel = now.toTimeString().slice(0, 8);
    const entry = {
      timestampLabel,
      essayText,
      res: data,
      humanScore: state.activeHumanScore,
      sourceParagraphs,
      signature,
    };
    state.history.unshift(entry);
    if (state.history.length > 5) state.history.pop();
    state.activeHistoryIdx = 0;
    state.lastScoredSignature = signature;

    updateHistoryDropdown();
    renderResult(essayText, data, { humanScore: state.activeHumanScore, sourceParagraphs });
    announce(`Hoàn tất chấm điểm: đạt ${data.holistic_score} trên 6.`);
  } catch (err) {
    if (err.name === "AbortError") {
      announce("Đã hủy lượt chấm điểm.");
    } else {
      const errBox = document.getElementById("error-banner");
      errBox.textContent = `Lỗi kết nối khi chấm điểm: ${err.message}`;
      errBox.classList.remove("hidden");
      announce("Lỗi kết nối khi chấm điểm.");
    }
  } finally {
    clearInterval(state.timerHandle);
    state.timerHandle = null;
    state.activeController = null;
    state.isScoring = false;
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    lbl.textContent = "Chấm điểm & Phân tích";
    timerEl.classList.add("hidden");
    cancelBtn.classList.add("hidden");
    loadingBanner.classList.add("hidden");
    resultContent.classList.remove("is-loading");
  }
}

function buildTextSummary(res) {
  const tier = SCORE_TIERS[res.holistic_score] || SCORE_TIERS[3];
  const sum = res.role_summary || {};
  const [pE, pA, pI] = roundPercentagesTo100([
    sum.overall_p_effective,
    sum.overall_p_adequate,
    sum.overall_p_ineffective,
  ]);
  const lines = [
    `KẾT QUẢ CHẤM BÀI LUẬN (${MODE_LABELS[res.mode] || res.mode})`,
    `Đề bài: ${res.prompt_name}`,
    `Điểm tổng thể (Holistic 1–6): ${res.holistic_score}/6 (${tier.title}) · Điểm liên tục: ${res.raw_score.toFixed(4)}`,
    `Độ dài: ${res.word_count} từ · Lập luận: Effective ${pE}%, Adequate ${pA}%, Ineffective ${pI}%`,
    `Phản đề & Phản bác: ${sum.has_counterclaim_rebuttal ? "Có" : "Chưa phát hiện"}`,
  ];
  if (res.mode !== "independent_no_source") {
    const m = res.source_analysis?.metrics || {};
    lines.push(
      `Đối chiếu nguồn: Chép nguyên văn ${((m.copy6_ratio || 0) * 100).toFixed(1)}% · Khai thác ${res.source_analysis?.n_paragraphs_covered || 0}/${res.source_analysis?.n_paragraphs_total || 0} đoạn nguồn`
    );
  }
  const top = (res.top_explanations || []).slice(0, 4);
  if (top.length > 0) {
    lines.push("Các yếu tố ảnh hưởng chính (TreeSHAP):");
    top.forEach((t) => {
      lines.push(`- ${t.label_vi}: ${t.contribution >= 0 ? "+" : ""}${Number(t.contribution).toFixed(4)}`);
    });
  }
  return lines.join("\n");
}

async function copySummaryToClipboard() {
  if (!state.lastResult) return;
  const btn = document.getElementById("btn-copy-summary");
  const text = buildTextSummary(state.lastResult);
  try {
    await navigator.clipboard.writeText(text);
    const orig = btn.textContent;
    btn.textContent = "Đã sao chép";
    announce("Đã sao chép tóm tắt nhận xét vào clipboard.");
    setTimeout(() => {
      btn.textContent = orig;
    }, 1800);
  } catch {
    announce("Trình duyệt không cho phép sao chép tự động.");
  }
}

function downloadResultJson() {
  if (!state.lastResult) return;
  const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const safePrompt = String(state.lastResult.prompt_name || "essay")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  a.href = url;
  a.download = `aes-result-${safePrompt || "essay"}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

document.addEventListener("DOMContentLoaded", () => {
  try {
    setAuditMode(localStorage.getItem(AUDIT_STORAGE_KEY) === "1");
  } catch {
    setAuditMode(false);
  }

  initData();

  setupAriaTablist(".mode-tabs", ".mode-tab", (btn) => switchInputMode(btn.dataset.mode));
  setupAriaTablist(".viz-tabs", ".viz-tab", (btn) => switchVizTab(btn.dataset.viz));
  setupAriaTablist(".ref-tabs", ".ref-tab", (btn) => {
    activateTabButton(".ref-tab", btn, ".ref-pane", `ref-pane-${btn.dataset.ref}`);
  });

  document.getElementById("btn-audit-toggle").addEventListener("click", () => {
    setAuditMode(!state.auditMode);
  });

  document.getElementById("btn-retry-init").addEventListener("click", initData);

  const dialog = document.getElementById("reference-dialog");
  document.getElementById("btn-open-reference").addEventListener("click", () => {
    if (typeof dialog.showModal === "function") dialog.showModal();
  });
  document.getElementById("btn-close-reference").addEventListener("click", () => {
    dialog.close();
  });
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });

  document.getElementById("asap-prompt-select").addEventListener("change", (e) => {
    const newPrompt = e.target.value;
    const essayEl = document.getElementById("essay-input");
    const currentText = essayEl.value;
    const isUnmodifiedSample =
      state.loadedSamplePrompt &&
      state.loadedSamplePrompt !== newPrompt &&
      currentText === state.loadedSampleEssay;

    if (isUnmodifiedSample) {
      essayEl.value = "";
      state.loadedSamplePrompt = null;
      state.loadedSampleEssay = null;
      setHumanRefBadge(null, null);
      clearSampleSelection();
      updateEssayGuardrails();
    } else if (currentText.trim()) {
      setHumanRefBadge(null, null);
      clearSampleSelection();
      document.getElementById("prompt-mismatch-notice").classList.remove("hidden");
    }
    renderAsapPromptDetails(newPrompt);
    syncStaleState();
  });

  document.getElementById("btn-clear-mismatch").addEventListener("click", () => {
    document.getElementById("essay-input").value = "";
    document.getElementById("prompt-mismatch-notice").classList.add("hidden");
    setHumanRefBadge(null, null);
    clearSampleSelection();
    updateEssayGuardrails();
    syncStaleState();
  });

  document.getElementById("essay-input").addEventListener("input", () => {
    updateEssayGuardrails();
    setHumanRefBadge(null, null);
    clearSampleSelection();
    document.getElementById("prompt-mismatch-notice").classList.add("hidden");
    document.getElementById("undo-clear-bar").classList.add("hidden");
    clearInlineErrors();
    syncStaleState();
  });

  ["zs-prompt-name", "zs-assignment", "zs-source-text", "ind-prompt-name", "ind-assignment"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      if (id === "zs-source-text") updateSourceMeta();
      clearInlineErrors();
      syncStaleState();
    });
  });

  document.querySelectorAll('input[name="miner_mode"]').forEach((radio) => {
    radio.addEventListener("change", syncStaleState);
  });

  document.getElementById("btn-clear-essay").addEventListener("click", () => {
    const essayEl = document.getElementById("essay-input");
    if (!essayEl.value) return;
    state.undoBuffer = {
      text: essayEl.value,
      humanScore: state.activeHumanScore,
      humanSplit: state.activeHumanSplit,
    };
    essayEl.value = "";
    setHumanRefBadge(null, null);
    clearSampleSelection();
    document.getElementById("prompt-mismatch-notice").classList.add("hidden");
    updateEssayGuardrails();
    clearInlineErrors();
    syncStaleState();

    const undoBar = document.getElementById("undo-clear-bar");
    undoBar.classList.remove("hidden");
    clearTimeout(state.undoTimer);
    state.undoTimer = setTimeout(() => {
      undoBar.classList.add("hidden");
      state.undoBuffer = null;
    }, 10000);
  });

  document.getElementById("btn-undo-clear").addEventListener("click", () => {
    if (!state.undoBuffer) return;
    document.getElementById("essay-input").value = state.undoBuffer.text;
    setHumanRefBadge(state.undoBuffer.humanScore, state.undoBuffer.humanSplit);
    state.undoBuffer = null;
    clearTimeout(state.undoTimer);
    document.getElementById("undo-clear-bar").classList.add("hidden");
    updateEssayGuardrails();
    syncStaleState();
  });

  document.getElementById("btn-load-zs-example").addEventListener("click", () => {
    const ex = state.samplesData.custom_examples?.zero_shot_new_prompt;
    if (!ex) return;
    document.getElementById("zs-prompt-name").value = ex.prompt_name || "";
    document.getElementById("zs-assignment").value = ex.assignment || "";
    document.getElementById("zs-source-text").value = ex.source_text || "";
    document.getElementById("essay-input").value = ex.essay_text || "";
    updateSourceMeta();
    updateEssayGuardrails();
    clearInlineErrors();
    syncStaleState();
  });

  document.getElementById("btn-load-ind-example").addEventListener("click", () => {
    const ex = state.samplesData.custom_examples?.independent_no_source;
    if (!ex) return;
    document.getElementById("ind-prompt-name").value = ex.prompt_name || "";
    document.getElementById("ind-assignment").value = ex.assignment || "";
    document.getElementById("essay-input").value = ex.essay_text || "";
    updateEssayGuardrails();
    clearInlineErrors();
    syncStaleState();
  });

  document.getElementById("btn-quickstart").addEventListener("click", () => {
    if (!state.isInitialized) return;
    switchInputMode("in_domain");
    const targetPrompt = state.promptsByName["Driverless cars"]
      ? "Driverless cars"
      : (state.prompts[0]?.prompt_name || "");
    if (!targetPrompt) return;
    document.getElementById("asap-prompt-select").value = targetPrompt;
    renderAsapPromptDetails(targetPrompt);
    const samples = state.samplesData.asap_samples_by_prompt[targetPrompt] || [];
    const pickIdx = samples.findIndex((s) => s.tier === "high");
    const chosenIdx = pickIdx >= 0 ? pickIdx : samples.length - 1;
    const buttons = document.querySelectorAll("#asap-sample-buttons .btn-sample");
    if (buttons[chosenIdx]) {
      buttons[chosenIdx].click();
      runScore();
    }
  });

  document.getElementById("btn-score").addEventListener("click", runScore);
  document.getElementById("btn-rescore-stale").addEventListener("click", runScore);
  document.getElementById("btn-cancel-score").addEventListener("click", () => {
    if (state.activeController) state.activeController.abort();
  });

  ["essay-input", "zs-source-text"].forEach((id) => {
    document.getElementById(id).addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runScore();
      }
    });
  });

  document.querySelectorAll(".lens-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lens = btn.dataset.lens;
      if (state.lastResult) renderArgumentMap(state.lastEssayText, state.lastResult);
    });
  });

  document.getElementById("btn-expand-essay").addEventListener("click", (e) => {
    state.essayExpanded = !state.essayExpanded;
    const btn = e.currentTarget;
    btn.setAttribute("aria-pressed", state.essayExpanded ? "true" : "false");
    btn.textContent = state.essayExpanded ? "Thu gọn khung bài" : "Mở rộng toàn bài";
    document.getElementById("argument-essay-canvas").classList.toggle("is-expanded", state.essayExpanded);
    document.getElementById("copy-essay-canvas").classList.toggle("is-expanded", state.essayExpanded);
  });

  const navigateSpan = (delta) => {
    const spans = [...(state.lastResult?.argument_spans || [])].sort((a, b) => a.char_start - b.char_start);
    if (spans.length === 0 || state.selectedSpanIdx === null) return;
    const next = Math.max(0, Math.min(spans.length - 1, state.selectedSpanIdx + delta));
    state.selectedSpanIdx = next;
    renderArgumentMap(state.lastEssayText, state.lastResult);
    const targetNode = document.querySelector(`#argument-essay-canvas .arg-span[data-span-idx="${next}"]`);
    if (targetNode) targetNode.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  document.getElementById("btn-insp-prev").addEventListener("click", () => navigateSpan(-1));
  document.getElementById("btn-insp-next").addEventListener("click", () => navigateSpan(1));
  document.getElementById("btn-insp-clear").addEventListener("click", () => {
    state.selectedSpanIdx = null;
    if (state.lastResult) renderArgumentMap(state.lastEssayText, state.lastResult);
  });

  document.getElementById("history-select").addEventListener("change", (e) => {
    const idx = Number(e.target.value);
    const entry = state.history[idx];
    if (!entry) return;
    state.activeHistoryIdx = idx;
    state.previousResultEntry = state.history[idx + 1] || null;
    renderResult(entry.essayText, entry.res, {
      humanScore: entry.humanScore,
      sourceParagraphs: entry.sourceParagraphs,
    });
  });

  document.getElementById("btn-copy-summary").addEventListener("click", copySummaryToClipboard);
  document.getElementById("btn-download-json").addEventListener("click", downloadResultJson);
});
