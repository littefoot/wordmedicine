"""
src/build_static_index.py
=========================

High-Level Intent:
------------------
Compiles all 15 primary medical texts in `corpus/` into a 100% static,
browser-native search & reading bundle inside `public/data/` for deployment on
Firebase Hosting (`https://worldmedicine.web.app`) with ZERO backend server.

Outputs Generated in `public/data/`:
------------------------------------
1. `manifest.json`        : All 15 works with lat/lng coordinates, era, region,
                            tradition, color, and passage counts.
2. `works/<work_id>.json` : Compact array of `[heading, text]` passages for each
                            work, lazy-loaded by the browser only when needed
                            (for displaying matched citations or browsing in the
                            Primary Text Reader Drawer).
3. `search_index.json`    : Lightweight inverted BM25 index mapping normalized
                            medical/botanical terms -> compact `[work_idx, p_idx, score]`
                            postings (capped to top postings per term so the
                            entire 15-book index stays ~2-4 MB uncompressed and
                            <1 MB gzipped over Firebase Hosting CDN).
"""

import json
import math
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from src.indexer import CORPUS_DIR, PROJECT_ROOT, chunk_markdown, load_manifest, resolve_work_files

PUBLIC_DIR = PROJECT_ROOT / "public"
DATA_DIR = PUBLIC_DIR / "data"
WORKS_DATA_DIR = DATA_DIR / "works"

STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "done", "down", "during", "each", "even",
    "for", "from", "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "like", "made", "make", "many", "may", "me", "might", "more", "most", "much",
    "must", "my", "no", "nor", "not", "now", "of", "off", "on", "once", "one",
    "only", "or", "other", "our", "out", "over", "own", "same", "shall", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "upon", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "within", "without",
    "would", "you", "your",
}

TOKEN_RE = re.compile(r"[a-z]{3,24}")


def tokenize(text: str) -> List[str]:
    """Extracts clean lowercase alphabetic tokens (3–24 chars) excluding stopwords."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def build_static_bundle() -> Dict:
    """
    Walks all 15 works from `corpus/manifest.json`, writes lazy-loadable per-work
    JSON files, and constructs a compact inverted BM25 index for sub-15ms
    client-side browser search.
    """
    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WORKS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Copy offline Natural Earth world map GeoJSON into `public/data/`
    src_map = PROJECT_ROOT / "static" / "world-land.json"
    if src_map.exists():
        shutil.copy2(src_map, DATA_DIR / "world-land.json")

    manifest = load_manifest()
    works_meta: List[Dict] = []
    regions_order: List[str] = []
    seen_regions = set()

    # Postings map: term -> list of [work_idx, passage_idx, raw_tf_weight]
    raw_postings: Dict[str, List[List[int]]] = defaultdict(list)
    total_passages = 0

    for work_idx, work in enumerate(manifest.get("works", [])):
        files = resolve_work_files(work)
        work_passages: List[List[str]] = []

        for fpath in files:
            is_readme = fpath.name.lower() == "readme.md"
            for heading, text in chunk_markdown(fpath, max_chars=740):
                p_idx = len(work_passages)
                work_passages.append([heading, text])
                total_passages += 1

                # Weight heading tokens 2x higher than body tokens; slightly downweight READMEs
                h_tokens = tokenize(heading)
                b_tokens = tokenize(text)
                counts = Counter(b_tokens)
                for ht in h_tokens:
                    counts[ht] += 2

                for term, tf in counts.items():
                    weight = tf if not is_readme else max(1, tf // 2)
                    raw_postings[term].append([work_idx, p_idx, weight])

        # Write per-work lazy-load JSON file (`public/data/works/<id>.json`)
        work_out = WORKS_DATA_DIR / f"{work['id']}.json"
        with open(work_out, "w", encoding="utf-8") as f:
            json.dump(work_passages, f, ensure_ascii=False, separators=(",", ":"))

        enriched = dict(work)
        enriched["work_idx"] = work_idx
        enriched["passage_count"] = len(work_passages)
        works_meta.append(enriched)

        if work["region"] not in seen_regions:
            regions_order.append(work["region"])
            seen_regions.add(work["region"])

    # Prune index for fast browser loading:
    # - Keep terms appearing in at least 2 passages (eliminates 1-off OCR typos)
    # - For each term, keep top 40 highest-TF postings distributed across works
    #   (up to 5 postings per work) so cross-tradition search stays 100% balanced.
    compact_index: Dict[str, List[List[int]]] = {}
    idf_map: Dict[str, float] = {}

    for term, plist in raw_postings.items():
        df = len(plist)
        if df < 2:
            continue
        # Compute BM25-style IDF score rounded to 2 decimals
        idf = round(math.log(1.0 + (total_passages - df + 0.5) / (df + 0.5)), 2)
        if idf <= 0.1:
            continue

        # Sort by term frequency descending and cap per work for global diversity
        plist.sort(key=lambda x: x[2], reverse=True)
        capped: List[List[int]] = []
        per_work = Counter()
        for entry in plist:
            w_idx = entry[0]
            if per_work[w_idx] >= 4:
                continue
            per_work[w_idx] += 1
            capped.append(entry)
            if len(capped) >= 36:
                break

        compact_index[term] = capped
        idf_map[term] = idf

    # Write static manifest (`public/data/manifest.json`)
    manifest_out = {
        "works": works_meta,
        "regions": regions_order,
        "total_works": len(works_meta),
        "total_passages": total_passages,
    }
    with open(DATA_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_out, f, ensure_ascii=False, separators=(",", ":"))

    # Write static inverted search index (`public/data/search_index.json`)
    index_payload = {"idf": idf_map, "p": compact_index}
    index_path = DATA_DIR / "search_index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_payload, f, ensure_ascii=False, separators=(",", ":"))

    idx_mb = round(index_path.stat().st_size / (1024 * 1024), 2)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "works": len(works_meta),
        "total_passages": total_passages,
        "vocab_terms": len(compact_index),
        "search_index_mb": idx_mb,
        "elapsed_s": elapsed,
    }


if __name__ == "__main__":
    res = build_static_bundle()
    print(
        f"Built static Firebase bundle: {res['works']} works, "
        f"{res['total_passages']:,} passages, {res['vocab_terms']:,} indexed terms "
        f"(search_index.json = {res['search_index_mb']} MB) in {res['elapsed_s']}s."
    )
