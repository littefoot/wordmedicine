# World Medicine Atlas

A standalone, 100% offline comparative medical library, SQLite FTS5 RAG engine, and interactive World Map UI spanning **15 primary medical texts across 8 world regions**.

## Features
- **100% Offline World Map**: Self-hosted Natural Earth 110m GeoJSON (`static/world-land.json`), zero external CDNs or API keys.
- **Persistent SQLite FTS5 BM25 RAG (`data/atlas.db`)**: Sub-20ms cross-tradition retrieval with built-in historical synonym expansion and per-work diversity caps so no single volume crowds out others.
- **Map-Synced Citations**: Every search or local LLM synthesis highlights cited civilizations directly on the world map with live pulse rings.
- **Pluggable Local AI**: Works immediately in Instant Search mode (0 LLM latency) and auto-detects any locally running **Ollama** model (`127.0.0.1:11434`) for grounded comparative synthesis.
- **Primary Text Reader Drawer**: Click any work card to browse its full indexed passages sequentially.

## Quickstart

```powershell
cd C:\Projects\world-medicine-atlas

# 1. Build (or rebuild) the SQLite FTS5 index
python -m src.indexer

# 2. Launch the web server (http://127.0.0.1:8088)
python -m uvicorn src.server:app --host 127.0.0.1 --port 8088
```

Or double-click **`start_atlas.cmd`**.

## Adding New Texts
1. Drop your Markdown files into `corpus/<new-folder>/`.
2. Add an entry with `lat`, `lng`, `region`, `tradition`, and `path` to `corpus/manifest.json`.
3. Run `python -m src.indexer` (or `POST /api/reindex`).
