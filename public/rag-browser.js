/**
 * public/rag-browser.js
 * =====================
 * 100% Client-Side Browser BM25 RAG Engine (Zero Backend Required).
 *
 * Mechanics:
 * 1. Fetches `/data/search_index.json` once (~3.9 MB raw / ~700 KB gzipped on
 *    Firebase Hosting) containing IDF weights and top diverse postings per term.
 * 2. Expands modern medical terms into historical/classical synonyms (e.g.,
 *    "cold" -> "coryza", "catarrh", "phlegm", "ginger") in <1ms.
 * 3. Scores matching passages across all 15 works with optional Region or
 *    Work-ID filters from the World Map, enforcing cross-tradition diversity.
 * 4. Lazy-loads only the matched `/data/works/<work_id>.json` files (cached in
 *    RAM) to hydrate the full heading + passage text for display and LLM grounding.
 */

const STOPWORDS = new Set([
  "a", "about", "an", "and", "are", "as", "at", "be", "best", "but", "by",
  "can", "compare", "could", "different", "do", "does", "for", "from", "has",
  "have", "help", "how", "i", "in", "is", "it", "its", "me", "my", "of",
  "on", "one", "or", "say", "says", "should", "some", "take", "that", "the",
  "their", "them", "there", "these", "they", "things", "this", "to", "traditions",
  "treat", "treatment", "us", "was", "we", "what", "when", "where", "which",
  "who", "why", "will", "with", "you", "your",
]);

const HISTORICAL_SYNONYMS = {
  cold: ["coryza", "catarrh", "phlegm", "cough", "ginger"],
  fever: ["febrile", "ague", "jwara", "heat", "chills", "sweating"],
  headache: ["migraine", "hemicrania", "cephalalgia", "vertigo"],
  wound: ["ulcer", "incision", "fracture", "poultice", "styptic", "bandage"],
  wounds: ["ulcer", "incision", "fracture", "poultice", "styptic", "bandage"],
  infection: ["putrefaction", "suppuration", "abscess", "pus", "ulcer"],
  stomach: ["digestion", "gastric", "colic", "nausea", "bowels", "appetite"],
  pain: ["ache", "analgesic", "soothe", "spasm", "colic", "sciatica"],
  eye: ["ocular", "ophthalmic", "blindness", "cataract", "collyrium", "kohl"],
  eyes: ["ocular", "ophthalmic", "blindness", "cataract", "collyrium", "kohl"],
  diabetes: ["thirst", "prameha", "madhumeha", "urine"],
  swelling: ["edema", "dropsy", "tumor", "inflammation", "abscess"],
  poison: ["venom", "antidote", "bite", "scorpion", "snake", "toxic"],
  sleep: ["insomnia", "soporific", "rest", "narcotic", "poppy"],
  cough: ["asthma", "phlegm", "chest", "lungs", "expectorant"],
  skin: ["eczema", "leprosy", "itch", "pustule", "ointment", "salve"],
};

export class BrowserRagEngine {
  constructor() {
    this.index = null;         // { idf: {...}, p: {...} }
    this.works = [];           // Ordered array matching work_idx
    this.workCache = new Map(); // work_id -> [[heading, text], ...]
  }

  /** Initializes works metadata and downloads the compact inverted search index. */
  async init(works) {
    this.works = works;
    if (!this.index) {
      const resp = await fetch("/data/search_index.json");
      if (!resp.ok) throw new Error("Failed to load /data/search_index.json");
      this.index = await resp.json();
    }
  }

  /** Lazy-loads and caches a single work's full passage array on demand. */
  async loadWorkPassages(workId) {
    if (this.workCache.has(workId)) {
      return this.workCache.get(workId);
    }
    const resp = await fetch(`/data/works/${encodeURIComponent(workId)}.json`);
    if (!resp.ok) throw new Error(`Failed to load work '${workId}'`);
    const passages = await resp.json();
    this.workCache.set(workId, passages);
    return passages;
  }

  /** Tokenizes a query and expands modern terms into classical medical synonyms. */
  expandTerms(question) {
    const raw = (question.toLowerCase().match(/[a-z]{3,24}/g) || []);
    const core = raw.filter((t) => !STOPWORDS.has(t));
    const base = core.length ? core : raw.slice(0, 4);

    const seen = new Set(base);
    const extra = [];
    for (const term of base) {
      const syns = HISTORICAL_SYNONYMS[term] || [];
      for (const s of syns) {
        if (!seen.has(s)) {
          extra.push(s);
          seen.add(s);
        }
      }
    }
    return { core: base, all: [...base, ...extra.slice(0, 8)] };
  }

  /**
   * Executes an in-browser BM25 search across all 15 works in <15ms.
   * Respects active region or specific work-pin filters from the World Map.
   */
  async search(question, { activeRegion = null, selectedWorkIds = null, topK = 8, maxPerWork = 2 } = {}) {
    const t0 = performance.now();
    if (!this.index) throw new Error("Search index not initialized");

    const { core, all } = this.expandTerms(question);
    if (!all.length) {
      return { hits: [], termsUsed: [], elapsedMs: 0 };
    }

    // Build set of allowed work indices based on active map filters
    const allowedIdx = new Set();
    this.works.forEach((w, idx) => {
      if (selectedWorkIds && selectedWorkIds.size > 0) {
        if (selectedWorkIds.has(w.id)) allowedIdx.add(idx);
      } else if (activeRegion) {
        if (w.region === activeRegion) allowedIdx.add(idx);
      } else {
        allowedIdx.add(idx);
      }
    });

    // Accumulate BM25-like scores per (work_idx, passage_idx)
    const scores = new Map();
    const coreSet = new Set(core);

    for (const term of all) {
      const postings = this.index.p[term];
      const idf = this.index.idf[term];
      if (!postings || !idf) continue;

      // Give user's direct query terms 1.6x weight over auto-expanded synonyms
      const termBoost = coreSet.has(term) ? 1.6 : 0.85;

      for (const [wIdx, pIdx, tf] of postings) {
        if (!allowedIdx.has(wIdx)) continue;
        const key = `${wIdx}:${pIdx}`;
        const tfNorm = (tf * 2.2) / (tf + 1.2);
        scores.set(key, (scores.get(key) || 0) + idf * tfNorm * termBoost);
      }
    }

    // Sort candidate passages by score descending and enforce cross-tradition diversity
    const ranked = Array.from(scores.entries()).sort((a, b) => b[1] - a[1]);
    const picked = [];
    const perWorkCount = new Map();

    for (const [key, score] of ranked) {
      const [wIdxStr, pIdxStr] = key.split(":");
      const wIdx = Number(wIdxStr);
      const pIdx = Number(pIdxStr);
      const used = perWorkCount.get(wIdx) || 0;
      if (used >= maxPerWork) continue;

      perWorkCount.set(wIdx, used + 1);
      picked.push({ wIdx, pIdx, score });
      if (picked.length >= topK) break;
    }

    // Lazy-load only the distinct works needed to hydrate the winning passages
    const neededWorkIds = [...new Set(picked.map((p) => this.works[p.wIdx].id))];
    await Promise.all(neededWorkIds.map((id) => this.loadWorkPassages(id)));

    const hits = picked.map((p) => {
      const work = this.works[p.wIdx];
      const passages = this.workCache.get(work.id) || [];
      const [heading, text] = passages[p.pIdx] || ["Passage", ""];
      return {
        work_id: work.id,
        work_title: work.short_title,
        region: work.region,
        tradition: work.tradition,
        era: work.era,
        heading,
        text,
        score: Number(p.score.toFixed(2)),
      };
    });

    return {
      hits,
      termsUsed: all,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
    };
  }
}
