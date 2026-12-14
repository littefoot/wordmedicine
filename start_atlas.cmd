@echo off
REM start_atlas.cmd — 1-click launcher for World Medicine Atlas (100% offline)
cd /d "%~dp0"

if not exist "data\atlas.db" (
    echo Building SQLite FTS5 corpus index for the first time...
    python -m src.indexer
)

echo Starting World Medicine Atlas at http://127.0.0.1:8088 ...
python -m uvicorn src.server:app --host 127.0.0.1 --port 8088
