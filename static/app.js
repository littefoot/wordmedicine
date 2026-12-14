/**
 * static/app.js
 * =============
 * Interactive Frontend Controller for World Medicine Atlas.
 *
 * Core Mechanics:
 * 1. Loads `/static/world-land.json` (self-hosted Natural Earth 110m GeoJSON)
 *    and projects (longitude, latitude) directly onto a 1000x500 SVG canvas
 *    using a clean equirectangular projection (zero external map libraries).
 * 2. Loads `/api/manifest` to render region filter chips, interactive map pins,
 *    and the work directory strip.
 * 3. Loads `/api/models` to populate local Ollama models (if running).
 * 4. Runs `/api/ask` (Instant BM25 Search or Local Ollama RAG) and immediately
 *    highlights every cited civilization's pin on the World Map with pulse rings.
 * 5. Opens any work inside the paginated Primary Text Reader Drawer.
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const MAP_W = 1000;
const MAP_H = 500;

// Application state
const state = {
  works: [],
  worksById: {},
  regions: [],
  activeRegion: null,      // Single region filter or null for all
  selectedWorkIds: new Set(), // Optional specific work pins toggled by user
  citedWorkIds: new Set(),    // Works cited in the latest RAG / search response
  drawerWorkId: null,
  drawerOffset: 0,
  drawerTotal: 0,
  drawerLimit: 20,
};

/**
 * Projects geographic coordinates (lng, lat) to SVG (x, y).
 * Crops extreme southern Antarctica space by mapping lat [84, -58] -> [0, MAP_H]
 * so Eurasia, Africa, the Americas, and Oceania fill the frame cleanly.
 */
function project(lng, lat) {
  const x = ((lng + 180) / 360) * MAP_W;
  const maxLat = 84;
  const minLat = -58;
  const clamped = Math.max(minLat, Math.min(maxLat, lat));
  const y = ((maxLat - clamped) / (maxLat - minLat)) * MAP_H;
  return [x, y];
}

/** Converts a GeoJSON Polygon or MultiPolygon into an SVG `d` path string. */
function geometryToPath(geometry) {
  const rings = [];
  if (geometry.type === "Polygon") {
    rings.push(...geometry.coordinates);
  } else if (geometry.type === "MultiPolygon") {
    for (const poly of geometry.coordinates) {
      rings.push(...poly);
    }
  }
  return rings
    .map((ring) => {
      return (
        ring
          .map(([lng, lat], idx) => {
            const [x, y] = project(lng, lat);
            return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ") + " Z"
      );
    })
    .join(" ");
}

/** Renders the offline world map land layer from `/static/world-land.json`. */
async function renderWorldLand() {
  const resp = await fetch("/static/world-land.json");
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

/** Returns the list of works currently in scope based on active region/work filters. */
function getScopedWorkIds() {
  if (state.selectedWorkIds.size > 0) {
    return Array.from(state.selectedWorkIds);
  }
  if (state.activeRegion) {
    return state.works
      .filter((w) => w.region === state.activeRegion)
      .map((w) => w.id);
  }
  return null; // null means search all works globally
}

/** Renders all 15 origin pins on the SVG map with hover tooltips and citation pulse rings. */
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
    g.setAttribute(
      "class",
      `pin-group${isSelected ? " selected" : ""}${isDimmed ? " dimmed" : ""}`
    );

    // Animated pulse ring when this civilization is cited in the active search/RAG answer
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
      const left = Math.min(evt.clientX - rect.left + 12, rect.width - 250);
      const top = Math.max(8, evt.clientY - rect.top - 58);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    });

    g.addEventListener("mouseleave", () => {
      tooltip.classList.add("hidden");
    });

    // Clicking a map pin toggles it as a focused filter (shift/double-click opens reader)
    g.addEventListener("click", () => {
      if (state.selectedWorkIds.has(work.id)) {
        state.selectedWorkIds.delete(work.id);
      } else {
        state.selectedWorkIds.add(work.id);
      }
      refreshSelectionUI();
    });

    pinLayer.appendChild(g);
  }
}

/** Renders the horizontal Region Filter Bar. */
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

/** Renders the compact work cards directly below the map. */
function renderWorksStrip() {
  const strip = document.getElementById("works-strip");
  strip.innerHTML = "";

  const visibleWorks = state.activeRegion
    ? state.works.filter((w) => w.region === state.activeRegion)
    : state.works;

  for (const work of visibleWorks) {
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
      if (state.selectedWorkIds.has(work.id)) {
        state.selectedWorkIds.delete(work.id);
      } else {
        state.selectedWorkIds.add(work.id);
      }
      refreshSelectionUI();
    });

    card.querySelector(".read-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      openReader(work.id, 0);
    });

    strip.appendChild(card);
  }
}

/** Synchronizes scope tag, region bar, map pins, and work cards. */
function refreshSelectionUI() {
  const scopeTag = document.getElementById("active-scope");
  if (state.selectedWorkIds.size > 0) {
    scopeTag.textContent = `${state.selectedWorkIds.size} Selected Work(s)`;
  } else if (state.activeRegion) {
    scopeTag.textContent = `Region: ${state.activeRegion}`;
  } else {
    scopeTag.textContent = `All ${state.works.length} Works Active`;
  }
  renderRegionBar();
  renderPins();
  renderWorksStrip();
}

/** Executes `/api/ask` (Instant BM25 Search or Local Ollama RAG) and updates citations + map. */
async function runQuery(question) {
  const submitBtn = document.getElementById("submit-btn");
  const modelSelect = document.getElementById("model-select");
  const metaEl = document.getElementById("results-meta");
  const llmEl = document.getElementById("llm-answer");
  const listEl = document.getElementById("results-list");

  const chosenModel = modelSelect.value || null;
  submitBtn.disabled = true;
  submitBtn.textContent = chosenModel ? "Synthesizing..." : "Searching...";

  try {
    const payload = {
      question,
      regions: state.activeRegion && state.selectedWorkIds.size === 0 ? [state.activeRegion] : null,
      work_ids: state.selectedWorkIds.size > 0 ? Array.from(state.selectedWorkIds) : null,
      top_k: 8,
      max_per_work: 2,
      use_synonyms: true,
      model: chosenModel,
    };

    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || "Query failed");
    }

    const data = await resp.json();

    // Light up every cited civilization on the World Map
    state.citedWorkIds = new Set(data.hits.map((h) => h.work_id));
    renderPins();
    renderWorksStrip();

    // Update metadata line
    const uniqueRegions = [...new Set(data.hits.map((h) => h.region))];
    metaEl.classList.remove("hidden");
    metaEl.textContent =
      `Found ${data.hits.length} passage(s) across ${uniqueRegions.length} region(s) ` +
      `in ${data.search_ms}ms · Terms: ${data.terms_used.slice(0, 8).join(", ")}`;

    // Render optional local LLM answer
    if (data.answer) {
      llmEl.classList.remove("hidden");
      llmEl.textContent = `${data.answer}\n\n— Synthesized locally via ${data.model} (${data.llm_elapsed_s}s)`;
    } else {
      llmEl.classList.add("hidden");
      llmEl.textContent = "";
    }

    // Render grounded primary-source passage cards
    listEl.innerHTML = "";
    if (!data.hits.length) {
      listEl.innerHTML = `
        <div class="empty-state">
          <h3>No matching passages</h3>
          <p>Try resetting map filters or using broader clinical/botanical keywords.</p>
        </div>
      `;
      return;
    }

    data.hits.forEach((hit, idx) => {
      const work = state.worksById[hit.work_id] || { color: "#0a0a0a" };
      const card = document.createElement("article");
      card.className = "hit-card";
      card.innerHTML = `
        <div class="hit-header">
          <span class="hit-badge">
            <span class="color-dot" style="background:${work.color}"></span>
            [${idx + 1}] ${hit.work_title} · ${hit.tradition}
          </span>
          <span class="hit-era">${hit.era}</span>
        </div>
        <div class="hit-heading">${hit.heading}</div>
        <p class="hit-text"></p>
      `;
      card.querySelector(".hit-text").textContent = hit.text;
      listEl.appendChild(card);
    });
  } catch (err) {
    metaEl.classList.remove("hidden");
    metaEl.textContent = `Error: ${err.message}`;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = chosenModel ? "Ask" : "Search";
  }
}

/** Opens the Primary Text Reader Drawer for any work on the map. */
async function openReader(workId, offset = 0) {
  const work = state.worksById[workId];
  if (!work) return;

  state.drawerWorkId = workId;
  state.drawerOffset = offset;

  const drawer = document.getElementById("reader-drawer");
  const titleEl = document.getElementById("drawer-title");
  const metaEl = document.getElementById("drawer-meta");
  const bodyEl = document.getElementById("drawer-body");
  const pageInfo = document.getElementById("drawer-page-info");

  titleEl.textContent = work.title;
  metaEl.textContent = `${work.author} · ${work.tradition} · ${work.era} · ${work.city}`;
  bodyEl.innerHTML = "<p>Loading passages...</p>";
  drawer.classList.remove("hidden");
  drawer.setAttribute("aria-hidden", "false");

  const resp = await fetch(
    `/api/work/${encodeURIComponent(workId)}/passages?limit=${state.drawerLimit}&offset=${offset}`
  );
  const data = await resp.json();
  state.drawerTotal = data.total;

  bodyEl.innerHTML = "";
  for (const p of data.passages) {
    const block = document.createElement("div");
    block.className = "passage-block";
    const h4 = document.createElement("h4");
    h4.textContent = p.heading;
    const para = document.createElement("p");
    para.textContent = p.text;
    block.appendChild(h4);
    block.appendChild(para);
    bodyEl.appendChild(block);
  }

  const startNum = offset + 1;
  const endNum = Math.min(offset + data.passages.length, data.total);
  pageInfo.textContent = `Passages ${startNum}–${endNum} of ${data.total.toLocaleString()}`;
  document.getElementById("drawer-prev-btn").disabled = offset <= 0;
  document.getElementById("drawer-next-btn").disabled = endNum >= data.total;
  bodyEl.scrollTop = 0;
}

/** Boots the application: loads map geometry, manifest, and local Ollama models. */
async function init() {
  await renderWorldLand();

  const [manifestResp, modelsResp] = await Promise.all([
    fetch("/api/manifest"),
    fetch("/api/models"),
  ]);

  const manifest = await manifestResp.json();
  state.works = manifest.works;
  state.regions = manifest.regions;
  for (const w of state.works) {
    state.worksById[w.id] = w;
  }

  document.getElementById("corpus-stats").textContent =
    `${manifest.total_works} Primary Texts · ${manifest.total_passages.toLocaleString()} Indexed Passages`;

  const modelsData = await modelsResp.json();
  const selectEl = document.getElementById("model-select");
  for (const m of modelsData.ollama_models || []) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = `Ollama: ${m}`;
    selectEl.appendChild(opt);
  }

  selectEl.addEventListener("change", () => {
    document.getElementById("submit-btn").textContent = selectEl.value ? "Ask" : "Search";
  });

  document.getElementById("query-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = document.getElementById("query-input").value.trim();
    if (q) runQuery(q);
  });

  document.querySelectorAll(".prompt-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-q");
      document.getElementById("query-input").value = q;
      runQuery(q);
    });
  });

  document.getElementById("clear-filters-btn").addEventListener("click", () => {
    state.activeRegion = null;
    state.selectedWorkIds.clear();
    state.citedWorkIds.clear();
    refreshSelectionUI();
  });

  document.getElementById("close-drawer-btn").addEventListener("click", () => {
    const drawer = document.getElementById("reader-drawer");
    drawer.classList.add("hidden");
    drawer.setAttribute("aria-hidden", "true");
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

  refreshSelectionUI();
}

init();
