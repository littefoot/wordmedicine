"""
src/rag_engine.py
=================

High-Level Intent:
------------------
Provides fast, cross-tradition SQLite FTS5 BM25 retrieval over `data/atlas.db`
plus optional local LLM synthesis via Ollama (`127.0.0.1:11434`) or MedGemma 2
(`litert_lm` when installed).

Key Design Decisions:
---------------------
1. Historical Terminology Expansion (Zero-Latency Fallback):
   Ancient and traditional texts use historical terms (e.g., "coryza" or
   "catarrh" for common cold; "ague" or "jwara" for fever; "dropsy" for edema).
   A compact built-in synonym map enriches queries instantaneously even in
   Search-Only mode (0ms LLM overhead).
2. Cross-Tradition Diversity:
   Caps results to `max_per_work` passages per book so a single large volume
   (like Charaka Samhita or Culpeper) never crowds out smaller traditions
   (like Ojibwe Ethnobotany or the Edwin Smith Papyrus).
3. README De-Prioritization:
   Applies a small ranking penalty to `README.md` index files so retrieval
   surfaces authentic primary-source text passages first.
"""

import json
import os
import re
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from src.indexer import DB_PATH, build_index, load_manifest

# Common English stopwords stripped before building FTS5 OR/AND queries
STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "best", "but", "by",
    "can", "compare", "could", "different", "do", "does", "for", "from", "has",
    "have", "help", "how", "i", "in", "is", "it", "its", "me", "my", "of",
    "on", "one", "or", "say", "says", "should", "some", "take", "that", "the",
    "their", "them", "there", "these", "they", "things", "this", "to", "traditions",
    "treat", "treatment", "us", "was", "we", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your",
}

# Built-in historical & cross-cultural medical synonym bridge (zero-latency)
HISTORICAL_SYNONYMS: Dict[str, List[str]] = {
    "cold": ["coryza", "catarrh", "phlegm", "cough", "rhinorrhea", "ginger"],
    "fever": ["febrile", "ague", "jwara", "heat", "chills", "sweating"],
    "headache": ["migraine", "hemicrania", "cephalalgia", "vertigo"],
    "wound": ["ulcer", "incision", "fracture", "poultice", "styptic", "bandage"],
    "wounds": ["ulcer", "incision", "fracture", "poultice", "styptic", "bandage"],
    "infection": ["putrefaction", "suppuration", "abscess", "pus", "ulcer"],
    "stomach": ["digestion", "gastric", "colic", "nausea", "bowels", "appetite"],
    "pain": ["ache", "analgesic", "soothe", "spasm", "colic", "sciatica"],
    "eye": ["ocular", "ophthalmic", "blindness", "cataract", "collyrium", "kohl"],
    "eyes": ["ocular", "ophthalmic", "blindness", "cataract", "collyrium", "kohl"],
    "diabetes": ["thirst", "prameha", "madhumeha", "urine"],
    "swelling": ["edema", "dropsy", "tumor", "inflammation", "abscess"],
    "poison": ["venom", "antidote", "bite", "scorpion", "snake", "toxic"],
    "sleep": ["insomnia", "soporific", "rest", "narcotic", "poppy"],
    "cough": ["asthma", "phlegm", "chest", "lungs", "expectorant"],
    "skin": ["eczema", "leprosy", "itch", "pustule", "ointment", "salve"],
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9]{2,}")


def ensure_db_ready() -> None:
    """Guarantees `data/atlas.db` exists before any query runs."""
    if not DB_PATH.exists():
        build_index(force=True)


def get_work_chunk_counts() -> Dict[str, int]:
    """Returns a dictionary mapping `work_id` -> total indexed passages."""
    ensure_db_ready()
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute("SELECT work_id, COUNT(*) FROM chunks GROUP BY work_id;")
    counts = {row[0]: row[1] for row in cur.fetchall()}
    conn.close()
    return counts


def build_fts_query(question: str, use_synonyms: bool = True) -> tuple[str, List[str]]:
    """
    Converts a natural-language question into a safe SQLite FTS5 query string
    plus a list of expanded search terms for UI transparency.
    """
    raw_tokens = [t.lower() for t in TOKEN_RE.findall(question)]
    core_terms = [t for t in raw_tokens if t not in STOPWORDS]
    if not core_terms:
        core_terms = raw_tokens[:4]

    expanded: List[str] = []
    seen = set(core_terms)
    if use_synonyms:
        for term in core_terms:
            for syn in HISTORICAL_SYNONYMS.get(term, []):
                if syn not in seen:
                    expanded.append(syn)
                    seen.add(syn)

    all_terms = core_terms + expanded[:8]
    if not all_terms:
        return "", []

    # Quote every term so FTS5 never misinterprets punctuation or reserved operators
    fts_expr = " OR ".join(f'"{t}"' for t in all_terms)
    return fts_expr, all_terms


def search_atlas(
    question: str,
    regions: Optional[List[str]] = None,
    work_ids: Optional[List[str]] = None,
    top_k: int = 8,
    max_per_work: int = 2,
    use_synonyms: bool = True,
) -> Dict:
    """
    Runs a BM25-ranked SQLite FTS5 query with optional region/work filters and
    cross-tradition diversity capping (`max_per_work`).
    """
    ensure_db_ready()
    t0 = time.perf_counter()
    fts_expr, terms_used = build_fts_query(question, use_synonyms=use_synonyms)
    if not fts_expr:
        return {"hits": [], "terms_used": [], "elapsed_ms": 0.0}

    where_clauses = ["chunks_fts MATCH ?"]
    params: List = [fts_expr]

    if regions:
        placeholders = ",".join("?" for _ in regions)
        where_clauses.append(f"c.region IN ({placeholders})")
        params.extend(regions)

    if work_ids:
        placeholders = ",".join("?" for _ in work_ids)
        where_clauses.append(f"c.work_id IN ({placeholders})")
        params.extend(work_ids)

    # Fetch an oversized candidate pool so we can apply per-work diversity cleanly
    candidate_limit = max(top_k * 12, 80)
    params.append(candidate_limit)

    sql = f"""
        SELECT
            c.id,
            c.work_id,
            c.work_title,
            c.region,
            c.tradition,
            c.era,
            c.source_rel,
            c.heading,
            c.is_readme,
            c.text,
            bm25(chunks_fts, 3.0, 1.0, 1.5, 1.5) AS rank_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE {' AND '.join(where_clauses)}
        ORDER BY (rank_score + (c.is_readme * 2.5)) ASC
        LIMIT ?;
    """

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    rows = cur.execute(sql, params).fetchall()
    conn.close()

    # Enforce cross-tradition diversity: at most `max_per_work` passages per work
    selected: List[Dict] = []
    per_work_seen: Dict[str, int] = {}

    for row in rows:
        wid = row["work_id"]
        if per_work_seen.get(wid, 0) >= max_per_work:
            continue
        per_work_seen[wid] = per_work_seen.get(wid, 0) + 1
        selected.append(
            {
                "id": row["id"],
                "work_id": wid,
                "work_title": row["work_title"],
                "region": row["region"],
                "tradition": row["tradition"],
                "era": row["era"],
                "source_rel": row["source_rel"],
                "heading": row["heading"],
                "text": row["text"],
                "score": round(abs(float(row["rank_score"])), 3),
            }
        )
        if len(selected) >= top_k:
            break

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "hits": selected,
        "terms_used": terms_used,
        "elapsed_ms": elapsed_ms,
    }


def list_work_passages(work_id: str, limit: int = 30, offset: int = 0) -> Dict:
    """Fetches sequential passages for a specific work so users can browse it in the Reader Drawer."""
    ensure_db_ready()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    total = cur.execute("SELECT COUNT(*) FROM chunks WHERE work_id = ?;", (work_id,)).fetchone()[0]
    rows = cur.execute(
        """
        SELECT id, work_id, work_title, region, tradition, era, source_rel, heading, text
        FROM chunks
        WHERE work_id = ?
        ORDER BY id ASC
        LIMIT ? OFFSET ?;
        """,
        (work_id, limit, offset),
    ).fetchall()
    conn.close()
    return {
        "work_id": work_id,
        "total": total,
        "offset": offset,
        "limit": limit,
        "passages": [dict(r) for r in rows],
    }


def detect_ollama_models() -> List[str]:
    """
    Probes local Ollama (`127.0.0.1:11434/api/tags`) with a fast 1.5s timeout.
    Filters out embedding-only models (e.g., `nomic-embed-text`, `all-minilm`)
    so only chat-capable LLMs appear in the UI dropdown.
    """
    EMBED_KEYWORDS = ("embed", "minilm", "bge-", "mxbai", "rerank")
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = []
        for m in payload.get("models", []):
            name = m.get("name", "")
            if not name:
                continue
            if any(k in name.lower() for k in EMBED_KEYWORDS):
                continue
            models.append(name)
        return models
    except Exception:
        return []


def synthesize_with_ollama(
    model: str,
    question: str,
    hits: List[Dict],
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict:
    """
    Calls local Ollama `/api/chat` (100% offline on localhost) to synthesize a
    clear, plain-English cross-tradition answer grounded strictly in the
    retrieved primary passages, with multi-turn follow-up history support.
    Uses a 360s timeout so large 26B–35B MoE models can cold-load cleanly.
    """
    t0 = time.perf_counter()
    if not hits and not history:
        return {
            "answer": "No matching primary passages were found for this query under the current map filters. Try clearing region filters or broadening your search terms.",
            "model": model,
            "elapsed_s": 0.0,
        }

    context_blocks = []
    for idx, h in enumerate(hits, start=1):
        context_blocks.append(
            f"[{idx}] {h['work_title']} ({h['tradition']}, {h['era']}) — {h['heading']}\n{h['text']}"
        )

    sys_prompt = (
        "You are an objective, crystal-clear comparative historian of world medicine.\n"
        "Follow these formatting and clarity rules strictly:\n"
        "1. PLAIN MODERN ENGLISH: Never list cryptic archaic terms, truncated names, or OCR typos unexplained "
        "(e.g., fix 'puflfballs' to 'puffball mushrooms', explain 'mouse-ear' as mouse-ear hawkweed, "
        "'hound's-tongue' as Cynoglossum officinale, 'burnt black leather' as charred leather ash).\n"
        "2. EXPLAIN HOW TO PREPARE & USE: Whenever you mention an herb, mineral, or remedy, state briefly what "
        "it is AND how the text says to prepare/apply it (boiled as tea, crushed into a poultice, dusted dry, etc.).\n"
        "3. SEPARATE PRACTICAL VS. ARCHAIC FOLKLORE: Keep practical botanical, dietary, and surgical methods "
        "clearly separated from archaic/superstitious/animal folklore.\n"
        "4. CLEAN MARKDOWN STRUCTURE: Use short '###' headings and concise bullet points with bold lead-ins. "
        "Cite sources inline as [1], [2], etc.\n"
        "5. End with a single brief sentence noting that historical medical texts are for research and not clinical care."
    )

    history_block = ""
    if history:
        recent = history[-4:]
        lines = [
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content', ''))[:900]}"
            for m in recent
        ]
        history_block = "=== RECENT CONVERSATION ===\n" + "\n\n".join(lines) + "\n\n"

    sources_text = (
        "\n\n---\n\n".join(context_blocks)
        if context_blocks
        else "(No new passages matched; answer using the recent conversation context.)"
    )
    user_prompt = (
        f"{history_block}"
        f"=== PRIMARY SOURCE EXCERPTS ===\n{sources_text}\n\n"
        f"=== CURRENT QUESTION ===\n{question}"
    )

    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "keep_alive": "2m",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=360) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    answer_text = data.get("message", {}).get("content", "").strip()
    return {
        "answer": answer_text,
        "model": model,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
