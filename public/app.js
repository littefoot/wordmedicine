/**
 * public/app.js
 * =============
 * Static Firebase Hosting Frontend Controller for World Medicine Atlas.
 * Combines:
 * - Self-hosted offline World Map (`/data/world-land.json`)
 * - 100% browser-native BM25 RAG (`BrowserRagEngine` in `/rag-browser.js`)
 * - Multi-turn follow-up chat with safe Markdown rendering
 * - Private On-Device WebGPU Models direct from Hugging Face (`LocalWebGpuManager`)
 * - Bring-Your-Own-Key (BYOK) Cloud Providers (Gemini, Claude, OpenAI, DeepSeek)
 */

import { BrowserRagEngine } from "/rag-browser.js?v=5";
import {
  LOCAL_BROWSER_MODELS,
  LocalWebGpuManager,
  checkWebGpuSupport,
  clearAllKeys,
  getSavedKey,
  saveKey,
  synthesizeWithCloud,
} from "/llm-providers.js?v=5";

const SVG_NS = "http://www.w3.org/2000/svg";
const MAP_W = 1000;
const MAP_H = 500;

const rag = new BrowserRagEngine();
const localGpu = new LocalWebGpuManager();

const state = {
  works: [],
  worksById: {},
  regions: [],
  activeRegion: null,
  selectedWorkIds: new Set(),
  citedWorkIds: new Set(),
  chatHistory: [], // In-RAM multi-turn history: [{ role: 'user'|'assistant', content: string }]
  drawerWorkId: null,
  drawerOffset: 0,
  drawerTotal: 0,
  drawerLimit: 20,
};

/** Escapes HTML special characters before applying safe Markdown formatting. */
function escapeHtml(str) {
  return (str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Formats inline Markdown (**bold**, *italic*, `code`, [1] citations). */
function formatInline(escapedText) {
  return escapedText
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
    .replace(/\[(\d{1,2})\]/g, '<span class="cite-pill">[$1]</span>');
}

/**
 * Zero-dependency, XSS-safe Markdown-to-HTML renderer for LLM replies.
 * Handles headings (##/###/####), unordered lists (* / -), ordered lists (1.),
 * paragraphs, bold, italic, inline code, and [n] citation pills.
 */
function renderSafeMarkdown(mdText) {
  const lines = escapeHtml(mdText).replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { out.push("</ul>"); inUl = false; }
    if (inOl) { out.push("</ol>"); inOl = false; }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeLists();
      continue;
    }

    // Headings
    const hMatch = line.match(/^(#{2,4})\s+(.+)$/);
    if (hMatch) {
      closeLists();
      const level = hMatch[1].length;
      out.push(`<h${level}>${formatInline(hMatch[2])}</h${level}>`);
      continue;
    }

    // Unordered list items (* or -)
    const ulMatch = line.match(/^[\*\-]\s+(.+)$/);
    if (ulMatch) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${formatInline(ulMatch[1])}</li>`);
      continue;
    }

    // Ordered list items (1. )
    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push(`<li>${formatInline(olMatch[1])}</li>`);
      continue;
    }

    closeLists();
    out.push(`<p>${formatInline(line)}</p>`);
  }

  closeLists();
  return out.join("");
}

function project(lng, lat) {
  const x = ((lng + 180) / 360) * MAP_W;
  const maxLat = 84;
  const minLat = -58;
  const clamped = Math.max(minLat, Math.min(maxLat, lat));
  const y = ((maxLat - clamped) / (maxLat - minLat)) * MAP_H;
  return [x, y];
}

function geometryToPath(geometry) {
  const rings = [];
  if (geometry.type === "Polygon") rings.push(...geometry.coordinates);
  else if (geometry.type === "MultiPolygon") {
    for (const poly of geometry.coordinates) rings.push(...poly);
  }
  return rings
    .map(
      (ring) =>
        ring
          .map(([lng, lat], idx) => {
            const [x, y] = project(lng, lat);
            return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ") + " Z"
    )
    .join(" ");
}

async function renderWorldLand() {
  const resp = await fetch("/data/world-land.json");
  const geo = await resp.json();
  const landLayer = document.getElementById("land-layer");
  landLayer.innerHTML = "";
  for (const feat of geo.features) {
    const pathEl = document.createElementNS(SVG_NS, "path");
    pathEl.setAttribute("d", geometryToPath(feat.geometry));
    pathEl.setAttribute("class", "country-path");
    landLayer.appendChild(pathEl);
  }
}

function getScopedWorkIds() {
  if (state.selectedWorkIds.size > 0) return Array.from(state.selectedWorkIds);
  if (state.activeRegion) {
    return state.works.filter((w) => w.region === state.activeRegion).map((w) => w.id);
  }
  return null;
}

function renderPins() {
  const pinLayer = document.getElementById("pin-layer");
  const tooltip = document.getElementById("map-tooltip");
  const viewport = document.getElementById("map-viewport");
  pinLayer.innerHTML = "";
  const scoped = getScopedWorkIds();

  for (const work of state.works) {
    const [x, y] = project(work.lng, work.lat);
    const isSelected = state.selectedWorkIds.has(work.id);
    const isCited = state.citedWorkIds.has(work.id);
    const isDimmed = scoped !== null && !scoped.includes(work.id) && !isCited;

    const g = document.createElementNS(SVG_NS, "g");
    g.setAttribute("class", `pin-group${isSelected ? " selected" : ""}${isDimmed ? " dimmed" : ""}`);

    if (isCited) {
      const pulse = document.createElementNS(SVG_NS, "circle");
      pulse.setAttribute("cx", x.toFixed(1));
      pulse.setAttribute("cy", y.toFixed(1));
      pulse.setAttribute("r", "7");
      pulse.setAttribute("class", "pin-pulse");
      pulse.setAttribute("stroke", work.color);
      g.appendChild(pulse);
    }

    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("cx", x.toFixed(1));
    dot.setAttribute("cy", y.toFixed(1));
    dot.setAttribute("r", isCited || isSelected ? "7.5" : "6");
    dot.setAttribute("fill", work.color);
    dot.setAttribute("class", "pin-dot");
    g.appendChild(dot);

    g.addEventListener("mouseenter", (evt) => {
      const rect = viewport.getBoundingClientRect();
      tooltip.innerHTML = `
        <strong>${work.short_title}</strong>
        <div>${work.tradition} · ${work.era}</div>
        <div>${work.city} (${work.passage_count.toLocaleString()} passages)</div>
      `;
      tooltip.classList.remove("hidden");
      tooltip.style.left = `${Math.min(evt.clientX - rect.left + 12, rect.width - 250)}px`;
      tooltip.style.top = `${Math.max(8, evt.clientY - rect.top - 58)}px`;
    });

    g.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
    g.addEventListener("click", () => {
      if (state.selectedWorkIds.has(work.id)) state.selectedWorkIds.delete(work.id);
      else state.selectedWorkIds.add(work.id);
      refreshSelectionUI();
    });

    pinLayer.appendChild(g);
  }
}

function renderRegionBar() {
  const bar = document.getElementById("region-bar");
  bar.innerHTML = "";

  const allChip = document.createElement("button");
  allChip.type = "button";
  allChip.className = `region-chip${!state.activeRegion ? " active" : ""}`;
  allChip.textContent = `All Regions (${state.works.length})`;
  allChip.addEventListener("click", () => {
    state.activeRegion = null;
    state.selectedWorkIds.clear();
    refreshSelectionUI();
  });
  bar.appendChild(allChip);

  for (const region of state.regions) {
    const count = state.works.filter((w) => w.region === region).length;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `region-chip${state.activeRegion === region ? " active" : ""}`;
    chip.textContent = `${region} (${count})`;
    chip.addEventListener("click", () => {
      state.activeRegion = state.activeRegion === region ? null : region;
      state.selectedWorkIds.clear();
      refreshSelectionUI();
    });
    bar.appendChild(chip);
  }
}

function renderWorksStrip() {
  const strip = document.getElementById("works-strip");
  strip.innerHTML = "";
  const visible = state.activeRegion
    ? state.works.filter((w) => w.region === state.activeRegion)
    : state.works;

  for (const work of visible) {
    const isSelected = state.selectedWorkIds.has(work.id);
    const isCited = state.citedWorkIds.has(work.id);
    const card = document.createElement("div");
    card.className = `work-card${isSelected ? " selected" : ""}${isCited ? " cited" : ""}`;
    card.innerHTML = `
      <div class="work-card-top">
        <span class="color-dot" style="background:${work.color}"></span>
        <h3>${work.short_title}</h3>
      </div>
      <div class="work-card-meta">${work.tradition} · ${work.era}</div>
      <div class="work-card-actions">
        <button type="button" class="mini-btn filter-btn">${isSelected ? "Focused" : "Filter"}</button>
        <button type="button" class="mini-btn read-btn">Read (${work.passage_count.toLocaleString()})</button>
      </div>
    `;
    card.querySelector(".filter-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.selectedWorkIds.has(work.id)) state.selectedWorkIds.delete(work.id);
      else state.selectedWorkIds.add(work.id);
      refreshSelectionUI();
    });
    card.querySelector(".read-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      openReader(work.id, 0);
    });
    strip.appendChild(card);
  }
}

function refreshSelectionUI() {
  const scopeTag = document.getElementById("active-scope");
  if (state.selectedWorkIds.size > 0) scopeTag.textContent = `${state.selectedWorkIds.size} Selected Work(s)`;
  else if (state.activeRegion) scopeTag.textContent = `Region: ${state.activeRegion}`;
  else scopeTag.textContent = `All ${state.works.length} Works Active`;
  renderRegionBar();
  renderPins();
  renderWorksStrip();
}

/** Builds the collapsible (or expanded) primary-source passage cards for a chat turn. */
function buildSourcesBlock(hits, openByDefault) {
  if (!hits.length) return null;
  const uniqueRegions = [...new Set(hits.map((h) => h.region))];
  const details = document.createElement("details");
  details.className = "sources-details";
  if (openByDefault) details.open = true;

  const summary = document.createElement("summary");
  summary.textContent = `Primary Sources (${hits.length} passages across ${uniqueRegions.length} regions)`;
  details.appendChild(summary);

  const grid = document.createElement("div");
  grid.className = "sources-grid";

  hits.forEach((hit, idx) => {
    const work = state.worksById[hit.work_id] || { color: "#0a0a0a" };
    const card = document.createElement("article");
    card.className = "hit-card";
    card.innerHTML = `
      <div class="hit-header">
        <span class="hit-badge"><span class="color-dot" style="background:${work.color}"></span>[${idx + 1}] ${escapeHtml(hit.work_title)} · ${escapeHtml(hit.tradition)}</span>
        <span class="hit-era">${escapeHtml(hit.era)}</span>
      </div>
      <div class="hit-heading">${escapeHtml(hit.heading)}</div>
      <p class="hit-text"></p>
    `;
    card.querySelector(".hit-text").textContent = hit.text;
    grid.appendChild(card);
  });

  details.appendChild(grid);
  return details;
}

function updateTurnBadge() {
  const turns = Math.floor(state.chatHistory.length / 2);
  const badge = document.getElementById("chat-turn-badge");
  badge.textContent =
    turns > 0
      ? `Conversation active (${turns} turn${turns === 1 ? "" : "s"} in RAM) · Reply below to follow up`
      : "Ready · Ask a question or reply to follow up";
}

/** Locks or unlocks the bottom Ask bar + prompt chips with a crisp spinner while generating. */
function setGeneratingState(isBusy, label = "Generating...") {
  const inputEl = document.getElementById("query-input");
  const submitBtn = document.getElementById("submit-btn");
  const engineVal = document.getElementById("engine-select").value;
  inputEl.disabled = isBusy;
  submitBtn.disabled = isBusy;
  document.querySelectorAll(".prompt-chip").forEach((b) => { b.disabled = isBusy; });
  if (isBusy) {
    submitBtn.innerHTML = `<span class="spinner spinner-light"></span><span>${escapeHtml(label)}</span>`;
  } else {
    submitBtn.textContent = engineVal === "search" ? "Search" : "Ask";
  }
}

/** Builds a visible light-mode generating status banner inside an assistant card. */
function buildGeneratingBanner(message) {
  const div = document.createElement("div");
  div.className = "generating-banner";
  div.innerHTML = `<span class="spinner"></span><span>${escapeHtml(message)}</span>`;
  return div;
}

/**
 * Renders an inline agreement + download CTA directly inside the chat card
 * when the user picks a local WebGPU model that hasn't been loaded yet.
 * Once loaded, automatically synthesizes and renders the answer in-place.
 */
function renderInlineModelLoader({ assistantCard, modelId, question, hits, elapsedMs, termsUsed }) {
  const spec = LOCAL_BROWSER_MODELS[modelId];
  const isR2Gated = spec && spec.runtime === "litert-r2";
  const label = spec ? spec.label : modelId;
  const sizeLabel = spec ? spec.sizeLabel : "";

  const box = document.createElement("div");
  box.className = "inline-cta-box";

  const title = document.createElement("p");
  title.className = "inline-cta-title";
  title.innerHTML = `<strong>${escapeHtml(label)}</strong> (${escapeHtml(sizeLabel)}) runs 100% privately in your browser. Load it once to answer your question:`;
  box.appendChild(title);

  let checkInput = null;
  if (isR2Gated) {
    const checkLabel = document.createElement("label");
    checkLabel.className = "hai-def-check";
    checkLabel.innerHTML = `
      <input type="checkbox" class="inline-hai-check" />
      <span>
        I accept Google's
        <a href="https://developers.google.com/health-ai-developer-foundations/terms" target="_blank" rel="noopener noreferrer">Gemma / HAI-DEF Terms of Use</a>
        &amp; acknowledge the <a href="/assets/HAI-DEF-NOTICE.txt" target="_blank" rel="noopener noreferrer">NOTICE</a> (historical research only, not clinical care).
      </span>
    `;
    checkInput = checkLabel.querySelector("input");
    box.appendChild(checkLabel);
  }

  const actions = document.createElement("div");
  actions.className = "inline-cta-actions";

  const loadBtn = document.createElement("button");
  loadBtn.type = "button";
  loadBtn.className = "btn-primary";
  if (isR2Gated) {
    loadBtn.disabled = true;
    loadBtn.innerHTML = `<span>Agree &amp; Load ${escapeHtml(sizeLabel)} Model</span>`;
    checkInput.addEventListener("change", () => {
      loadBtn.disabled = !checkInput.checked;
    });
  } else {
    loadBtn.innerHTML = `<img src="/assets/hf-logo.svg" alt="Hugging Face" class="hf-icon" /><span>Load from Hugging Face &amp; Answer</span>`;
  }
  actions.appendChild(loadBtn);
  box.appendChild(actions);

  const progWrap = document.createElement("div");
  progWrap.className = "progress-wrap hidden";
  progWrap.innerHTML = `<div class="progress-bar"><div class="progress-fill"></div></div><div class="progress-text"></div>`;
  const progFill = progWrap.querySelector(".progress-fill");
  const progText = progWrap.querySelector(".progress-text");
  box.appendChild(progWrap);

  loadBtn.addEventListener("click", async () => {
    loadBtn.disabled = true;
    progWrap.classList.remove("hidden");
    setGeneratingState(true, "Loading...");
    try {
      await localGpu.loadModel(
        modelId,
        (pct, msg) => {
          progFill.style.width = `${pct}%`;
          progText.textContent = msg;
        },
        { haiDefAccepted: isR2Gated ? Boolean(checkInput && checkInput.checked) : true }
      );
      // Keep the modal checkbox in sync if the user accepted inline
      if (isR2Gated) {
        const modalCheck = document.getElementById("hai-def-accept");
        if (modalCheck) {
          modalCheck.checked = true;
          document.querySelectorAll(".btn-r2-gated").forEach((b) => { b.disabled = false; });
        }
      }
      setGeneratingState(true, "Generating...");
      assistantCard.innerHTML = "";
      const liveBody = document.createElement("div");
      liveBody.className = "md-body";
      liveBody.appendChild(buildGeneratingBanner(`Generating answer locally with ${label}...`));
      assistantCard.appendChild(liveBody);

      const res = await localGpu.synthesize(question, hits, state.chatHistory, (partialText) => {
        liveBody.innerHTML = renderSafeMarkdown(partialText);
      });

      assistantCard.innerHTML = "";
      const mdBody = document.createElement("div");
      mdBody.className = "md-body";
      mdBody.innerHTML = renderSafeMarkdown(res.answer);
      assistantCard.appendChild(mdBody);

      const srcBlock = buildSourcesBlock(hits, false);
      if (srcBlock) assistantCard.appendChild(srcBlock);

      const footer = document.createElement("div");
      footer.className = "assistant-footer";
      footer.innerHTML = `<span>${escapeHtml(`Private Local WebGPU · ${res.modelLabel} (${res.elapsedS}s)`)}</span><span>${escapeHtml(`Terms: ${termsUsed.slice(0, 6).join(", ")}`)}</span>`;
      assistantCard.appendChild(footer);

      state.chatHistory.push({ role: "user", content: question });
      state.chatHistory.push({ role: "assistant", content: res.answer });
      updateTurnBadge();
    } catch (err) {
      progFill.style.width = "0%";
      progText.textContent = `Error: ${err.message}`;
      loadBtn.disabled = isR2Gated ? !(checkInput && checkInput.checked) : false;
    } finally {
      setGeneratingState(false);
    }
  });

  return box;
}

/**
 * Renders an inline API key input right inside the chat card when a Cloud BYOK
 * provider is selected without a saved key, then immediately answers in-place.
 */
function renderInlineCloudKeyPrompt({ assistantCard, provider, question, hits, termsUsed }) {
  const labels = { gemini: "Google Gemini", claude: "Anthropic Claude", openai: "OpenAI (ChatGPT)", deepseek: "DeepSeek" };
  const placeholders = { gemini: "AIza...", claude: "sk-ant-...", openai: "sk-...", deepseek: "sk-..." };
  const label = labels[provider] || provider;

  const box = document.createElement("div");
  box.className = "inline-cta-box";
  box.innerHTML = `
    <p class="inline-cta-title"><strong>${escapeHtml(label)} API Key</strong> required (stored only in your browser's <code>localStorage</code>):</p>
    <div class="inline-key-row">
      <input type="password" class="inline-key-input" placeholder="${placeholders[provider] || "API key..."}" autocomplete="off" />
      <button type="button" class="btn-primary inline-key-btn">Save &amp; Answer</button>
    </div>
    <div class="progress-text inline-key-err hidden"></div>
  `;

  const input = box.querySelector(".inline-key-input");
  const btn = box.querySelector(".inline-key-btn");
  const errEl = box.querySelector(".inline-key-err");

  btn.addEventListener("click", async () => {
    const val = input.value.trim();
    if (!val) return;
    saveKey(provider, val);
    hydrateKeyInputs();
    btn.disabled = true;
    setGeneratingState(true, "Generating...");
    errEl.classList.add("hidden");
    try {
      assistantCard.innerHTML = "";
      assistantCard.appendChild(buildGeneratingBanner(`Generating answer with ${label}...`));
      const res = await synthesizeWithCloud(provider, question, hits, state.chatHistory);
      assistantCard.innerHTML = "";
      const mdBody = document.createElement("div");
      mdBody.className = "md-body";
      mdBody.innerHTML = renderSafeMarkdown(res.answer);
      assistantCard.appendChild(mdBody);
      const srcBlock = buildSourcesBlock(hits, false);
      if (srcBlock) assistantCard.appendChild(srcBlock);
      const footer = document.createElement("div");
      footer.className = "assistant-footer";
      footer.innerHTML = `<span>${escapeHtml(`${res.modelLabel} (${res.elapsedS}s)`)}</span><span>${escapeHtml(`Terms: ${termsUsed.slice(0, 6).join(", ")}`)}</span>`;
      assistantCard.appendChild(footer);
      state.chatHistory.push({ role: "user", content: question });
      state.chatHistory.push({ role: "assistant", content: res.answer });
      updateTurnBadge();
    } catch (err) {
      errEl.textContent = `Error: ${err.message}`;
      errEl.classList.remove("hidden");
      btn.disabled = false;
      btn.textContent = "Save & Answer";
    } finally {
      setGeneratingState(false);
    }
  });

  return box;
}

/** Appends a multi-turn user + assistant exchange with formatted Markdown and map-synced citations. */
async function runQuery(question) {
  const inputEl = document.getElementById("query-input");
  const submitBtn = document.getElementById("submit-btn");
  const engineVal = document.getElementById("engine-select").value;
  const threadEl = document.getElementById("chat-thread");

  // Clear initial empty state on first turn
  const empty = threadEl.querySelector(".empty-state");
  if (empty) empty.remove();

  // Append user message bubble immediately
  const turnEl = document.createElement("div");
  turnEl.className = "chat-turn";

  const userBubble = document.createElement("div");
  userBubble.className = "user-bubble";
  userBubble.textContent = question;
  turnEl.appendChild(userBubble);

  const assistantCard = document.createElement("div");
  assistantCard.className = "assistant-card";
  assistantCard.appendChild(
    buildGeneratingBanner(
      engineVal === "search" ? "Searching 15 primary texts..." : "Searching texts & generating response..."
    )
  );
  turnEl.appendChild(assistantCard);

  threadEl.appendChild(turnEl);
  inputEl.value = "";
  turnEl.scrollIntoView({ behavior: "smooth", block: "end" });

  setGeneratingState(true, engineVal === "search" ? "Searching..." : "Generating...");

  try {
    // Combine current follow-up question with previous user topic for better RAG recall on short follow-ups
    const prevUserMsg = [...state.chatHistory].reverse().find((m) => m.role === "user");
    const searchQuery =
      question.split(/\s+/).length <= 8 && prevUserMsg
        ? `${question} ${prevUserMsg.content}`
        : question;

    const { hits, termsUsed, elapsedMs } = await rag.search(searchQuery, {
      activeRegion: state.activeRegion,
      selectedWorkIds: state.selectedWorkIds,
      topK: 8,
      maxPerWork: 2,
    });

    // Light up cited civilizations on the World Map
    state.citedWorkIds = new Set(hits.map((h) => h.work_id));
    renderPins();
    renderWorksStrip();

    assistantCard.innerHTML = "";
    const mdBody = document.createElement("div");
    mdBody.className = "md-body";

    let assistantReplyForHistory = "";
    let footerLeft = `Retrieved ${hits.length} passages in ${elapsedMs}ms`;
    let footerRight = `Terms: ${termsUsed.slice(0, 6).join(", ")}`;

    if (engineVal.startsWith("local:")) {
      const modelId = engineVal.split(":")[1];
      if (localGpu.loadedModelId !== modelId) {
        // Show inline Agree & Download CTA right inside chat — no trip to Models & Keys needed
        assistantCard.appendChild(
          renderInlineModelLoader({ assistantCard, modelId, question, hits, elapsedMs, termsUsed })
        );
        const srcBlock = buildSourcesBlock(hits, false);
        if (srcBlock) assistantCard.appendChild(srcBlock);
        const footer = document.createElement("div");
        footer.className = "assistant-footer";
        footer.innerHTML = `<span>${escapeHtml(footerLeft)}</span><span>${escapeHtml(footerRight)}</span>`;
        assistantCard.appendChild(footer);
        return;
      } else {
        assistantCard.appendChild(mdBody);
        mdBody.appendChild(buildGeneratingBanner("Generating response locally..."));
        const res = await localGpu.synthesize(question, hits, state.chatHistory, (partialText) => {
          mdBody.innerHTML = renderSafeMarkdown(partialText);
        });
        assistantReplyForHistory = res.answer;
        mdBody.innerHTML = renderSafeMarkdown(res.answer);
        footerLeft = `Private Local WebGPU · ${res.modelLabel} (${res.elapsedS}s)`;
      }
      const srcBlock = buildSourcesBlock(hits, false);
      if (srcBlock) assistantCard.appendChild(srcBlock);
    } else if (engineVal.startsWith("ollama:")) {
      const ollamaModel = engineVal.slice("ollama:".length);
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          regions: state.activeRegion && state.selectedWorkIds.size === 0 ? [state.activeRegion] : null,
          work_ids: state.selectedWorkIds.size > 0 ? Array.from(state.selectedWorkIds) : null,
          top_k: 8,
          max_per_work: 2,
          model: ollamaModel,
          history: state.chatHistory,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || `Ollama HTTP ${resp.status}`);
      }
      const data = await resp.json();
      assistantReplyForHistory = data.answer || "";
      mdBody.innerHTML = renderSafeMarkdown(assistantReplyForHistory);
      footerLeft = `Local Ollama · ${data.model} (${data.llm_elapsed_s}s)`;
      assistantCard.appendChild(mdBody);
      const srcBlock = buildSourcesBlock(hits, false);
      if (srcBlock) assistantCard.appendChild(srcBlock);
    } else if (engineVal.startsWith("cloud:")) {
      const provider = engineVal.split(":")[1];
      if (!getSavedKey(provider)) {
        assistantCard.appendChild(
          renderInlineCloudKeyPrompt({ assistantCard, provider, question, hits, termsUsed })
        );
        const srcBlock = buildSourcesBlock(hits, false);
        if (srcBlock) assistantCard.appendChild(srcBlock);
        const footer = document.createElement("div");
        footer.className = "assistant-footer";
        footer.innerHTML = `<span>${escapeHtml(footerLeft)}</span><span>${escapeHtml(footerRight)}</span>`;
        assistantCard.appendChild(footer);
        return;
      }
      const res = await synthesizeWithCloud(provider, question, hits, state.chatHistory);
      assistantReplyForHistory = res.answer;
      mdBody.innerHTML = renderSafeMarkdown(res.answer);
      footerLeft = `${res.modelLabel} (${res.elapsedS}s)`;
      assistantCard.appendChild(mdBody);
      const srcBlock = buildSourcesBlock(hits, false);
      if (srcBlock) assistantCard.appendChild(srcBlock);
    } else {
      // Instant Search Mode (no LLM) — show expanded primary-source excerpts directly
      assistantReplyForHistory = hits.map((h) => `${h.work_title}: ${h.heading}`).join("; ");
      mdBody.innerHTML = renderSafeMarkdown(
        hits.length
          ? `Found **${hits.length} primary-source passages** matching your query. Select a **Local WebGPU** or **Cloud** model in the top bar for plain-English synthesis and follow-up Q&A.`
          : "No matching passages found under the current map filters. Try resetting the map or using broader terms."
      );
      assistantCard.appendChild(mdBody);
      const srcBlock = buildSourcesBlock(hits, true);
      if (srcBlock) assistantCard.appendChild(srcBlock);
    }

    const footer = document.createElement("div");
    footer.className = "assistant-footer";
    footer.innerHTML = `<span>${escapeHtml(footerLeft)}</span><span>${escapeHtml(footerRight)}</span>`;
    assistantCard.appendChild(footer);

    // Save turn in RAM for natural follow-up questions
    state.chatHistory.push({ role: "user", content: question });
    state.chatHistory.push({ role: "assistant", content: assistantReplyForHistory });
    updateTurnBadge();
  } catch (err) {
    assistantCard.innerHTML = `<div class="md-body"><p><strong>Notice:</strong> ${escapeHtml(err.message)}</p></div>`;
  } finally {
    setGeneratingState(false);
    inputEl.focus();
  }
}

async function openReader(workId, offset = 0) {
  const work = state.worksById[workId];
  if (!work) return;
  state.drawerWorkId = workId;
  state.drawerOffset = offset;

  const drawer = document.getElementById("reader-drawer");
  const bodyEl = document.getElementById("drawer-body");
  document.getElementById("drawer-title").textContent = work.title;
  document.getElementById("drawer-meta").textContent = `${work.author} · ${work.tradition} · ${work.era} · ${work.city}`;
  bodyEl.innerHTML = "<p>Loading passages...</p>";
  drawer.classList.remove("hidden");
  drawer.setAttribute("aria-hidden", "false");

  const passages = await rag.loadWorkPassages(workId);
  state.drawerTotal = passages.length;
  const slice = passages.slice(offset, offset + state.drawerLimit);

  bodyEl.innerHTML = "";
  for (const [heading, text] of slice) {
    const block = document.createElement("div");
    block.className = "passage-block";
    const h4 = document.createElement("h4");
    h4.textContent = heading;
    const p = document.createElement("p");
    p.textContent = text;
    block.appendChild(h4);
    block.appendChild(p);
    bodyEl.appendChild(block);
  }

  const endNum = Math.min(offset + slice.length, passages.length);
  document.getElementById("drawer-page-info").textContent = `Passages ${offset + 1}–${endNum} of ${passages.length.toLocaleString()}`;
  document.getElementById("drawer-prev-btn").disabled = offset <= 0;
  document.getElementById("drawer-next-btn").disabled = endNum >= passages.length;
  bodyEl.scrollTop = 0;
}

function hydrateKeyInputs() {
  document.getElementById("key-r2-gemma3-url").value = getSavedKey("r2_gemma3_1b_url");
  document.getElementById("key-r2-url").value = getSavedKey("r2_medgemma_url");
  document.getElementById("key-gemini").value = getSavedKey("gemini");
  document.getElementById("key-claude").value = getSavedKey("claude");
  document.getElementById("key-openai").value = getSavedKey("openai");
  document.getElementById("key-deepseek").value = getSavedKey("deepseek");
}

async function init() {
  await renderWorldLand();

  const manifestResp = await fetch("/data/manifest.json");
  const manifest = await manifestResp.json();
  state.works = manifest.works;
  state.regions = manifest.regions;
  for (const w of state.works) state.worksById[w.id] = w;

  await rag.init(state.works);

  document.getElementById("corpus-stats").textContent =
    `${manifest.total_works} Primary Texts · ${manifest.total_passages.toLocaleString()} Indexed Passages`;

  const gpu = await checkWebGpuSupport();
  document.getElementById("webgpu-badge").textContent = gpu.supported ? "WebGPU Available" : "WebGPU Unavailable";

  // Auto-detect local FastAPI/Ollama backend if running via start_atlas.cmd (silently skipped on Firebase Hosting)
  try {
    const mResp = await fetch("/api/models");
    if (mResp.ok && (mResp.headers.get("content-type") || "").includes("application/json")) {
      const mData = await mResp.json();
      if (mData.ollama_models && mData.ollama_models.length > 0) {
        const sel = document.getElementById("engine-select");
        const grp = document.createElement("optgroup");
        grp.label = "Local Ollama (This Machine)";
        for (const m of mData.ollama_models) {
          const opt = document.createElement("option");
          opt.value = `ollama:${m}`;
          opt.textContent = `Ollama: ${m}`;
          grp.appendChild(opt);
        }
        sel.insertBefore(grp, sel.children[1]);
      }
    }
  } catch {
    // Static Firebase Hosting mode — no local backend, skip silently
  }

  hydrateKeyInputs();

  document.getElementById("engine-select").addEventListener("change", (e) => {
    document.getElementById("submit-btn").textContent = e.target.value === "search" ? "Search" : "Ask";
  });

  document.getElementById("query-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = document.getElementById("query-input").value.trim();
    if (q) runQuery(q);
  });

  document.querySelectorAll(".prompt-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-q");
      runQuery(q);
    });
  });

  document.getElementById("new-chat-btn").addEventListener("click", () => {
    state.chatHistory = [];
    state.citedWorkIds.clear();
    document.getElementById("chat-thread").innerHTML = `
      <div class="empty-state">
        <h3>New Conversation Started</h3>
        <p>Ask any question across all 15 primary medical texts, then reply to explore remedies in plain English.</p>
      </div>
    `;
    updateTurnBadge();
    refreshSelectionUI();
  });

  document.getElementById("clear-filters-btn").addEventListener("click", () => {
    state.activeRegion = null;
    state.selectedWorkIds.clear();
    state.citedWorkIds.clear();
    refreshSelectionUI();
  });

  document.getElementById("close-drawer-btn").addEventListener("click", () => {
    document.getElementById("reader-drawer").classList.add("hidden");
  });
  document.getElementById("drawer-prev-btn").addEventListener("click", () => {
    if (state.drawerWorkId && state.drawerOffset > 0) {
      openReader(state.drawerWorkId, Math.max(0, state.drawerOffset - state.drawerLimit));
    }
  });
  document.getElementById("drawer-next-btn").addEventListener("click", () => {
    if (state.drawerWorkId && state.drawerOffset + state.drawerLimit < state.drawerTotal) {
      openReader(state.drawerWorkId, state.drawerOffset + state.drawerLimit);
    }
  });

  const modal = document.getElementById("ai-modal-backdrop");
  document.getElementById("open-ai-settings-btn").addEventListener("click", () => {
    hydrateKeyInputs();
    modal.classList.remove("hidden");
    modal.setAttribute("aria-hidden", "false");
  });
  document.getElementById("close-ai-modal-btn").addEventListener("click", () => {
    modal.classList.add("hidden");
    modal.setAttribute("aria-hidden", "true");
  });

  document.getElementById("save-keys-btn").addEventListener("click", () => {
    saveKey("r2_gemma3_1b_url", document.getElementById("key-r2-gemma3-url").value);
    saveKey("r2_medgemma_url", document.getElementById("key-r2-url").value);
    saveKey("gemini", document.getElementById("key-gemini").value);
    saveKey("claude", document.getElementById("key-claude").value);
    saveKey("openai", document.getElementById("key-openai").value);
    saveKey("deepseek", document.getElementById("key-deepseek").value);
    const msg = document.getElementById("keys-saved-msg");
    msg.classList.remove("hidden");
    setTimeout(() => msg.classList.add("hidden"), 2500);
  });

  document.getElementById("clear-keys-btn").addEventListener("click", () => {
    clearAllKeys();
    hydrateKeyInputs();
  });

  // Unlock R2 Google model download buttons only when Terms checkbox is checked
  const haiCheck = document.getElementById("hai-def-accept");
  const r2Buttons = document.querySelectorAll(".btn-r2-gated");
  haiCheck.addEventListener("change", () => {
    r2Buttons.forEach((b) => { b.disabled = !haiCheck.checked; });
  });

  document.querySelectorAll(".btn-hf-load").forEach((btn) => {
    btn.addEventListener("click", async () => {
      saveKey("r2_gemma3_1b_url", document.getElementById("key-r2-gemma3-url").value);
      saveKey("r2_medgemma_url", document.getElementById("key-r2-url").value);
      const modelId = btn.getAttribute("data-model");
      const wrap = document.getElementById("hf-progress-wrap");
      const fill = document.getElementById("hf-progress-fill");
      const text = document.getElementById("hf-progress-text");
      wrap.classList.remove("hidden");
      btn.disabled = true;

      try {
        await localGpu.loadModel(
          modelId,
          (pct, msg) => {
            fill.style.width = `${pct}%`;
            text.textContent = msg;
          },
          { haiDefAccepted: haiCheck.checked }
        );
        document.getElementById("engine-select").value = `local:${modelId}`;
        document.getElementById("submit-btn").textContent = "Ask";
      } catch (err) {
        fill.style.width = "0%";
        text.textContent = `Error: ${err.message}`;
      } finally {
        btn.disabled = btn.classList.contains("btn-r2-gated") ? !haiCheck.checked : false;
      }
    });
  });

  refreshSelectionUI();
}

init();
