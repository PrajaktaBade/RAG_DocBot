# ═══════════════════════════════════════════════════════════════════════════════
# pipeline_watcher.py — Week 2, Day 2 Upgrade
# ═══════════════════════════════════════════════════════════════════════════════
#
# WHAT CHANGED FROM DAY 1:
#
#   CHANGE 1 — Shared collection name
#     BEFORE: COLLECTION = "docbot_pipeline"
#     AFTER:  COLLECTION = "docbot"
#     WHY:    App and pipeline now read/write the same ChromaDB collection
#
#   CHANGE 2 — Registry cleanup for deleted files
#     BEFORE: registry grew forever even for deleted files
#     AFTER:  cleanup_registry() removes entries for deleted files
#     WHY:    Registry stays accurate and reflects real state of docs/ folder
#
#   CHANGE 3 — Run summary at end of every pipeline run
#     BEFORE: only raw logs, hard to see what happened
#     AFTER:  clean summary: processed / skipped / failed count
#     WHY:    Observability — at a glance you know if the run did anything
#
# ═══════════════════════════════════════════════════════════════════════════════

import os
import json
import time
import logging
import hashlib
import schedule
from datetime import datetime
from pypdf import PdfReader
from rag_engine import build_vectorstore

# ── LOGGING ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pipeline.log")
    ]
)
log = logging.getLogger(__name__)

# ── CONFIG ────────────────────────────────────────────────────────────────────
WATCH_FOLDER  = "docs"
REGISTRY_FILE = "processed_docs.json"
SCHEDULE_MINS = 1
COLLECTION    = "docbot"     # CHANGE 1: matches app.py's collection name


# ── REGISTRY ──────────────────────────────────────────────────────────────────
def load_registry() -> dict:
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    return {}


def save_registry(registry: dict):
    with open(REGISTRY_FILE, "w") as f:
        json.dump(registry, f, indent=2)


def get_file_hash(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def is_new_or_changed(filename: str, filepath: str, registry: dict) -> bool:
    current_hash = get_file_hash(filepath)
    if filename not in registry:
        log.info(f"🆕 New file: {filename}")
        return True
    if registry[filename]["hash"] != current_hash:
        log.info(f"🔄 Changed file: {filename}")
        return True
    return False


# ── CHANGE 2: CLEANUP DELETED FILES FROM REGISTRY ────────────────────────────
# WHY: Without this, the registry keeps growing even when files are deleted.
#      It becomes stale — claiming files exist that don't.
#
# DATA ENGINEERING PARALLEL:
#      In a data warehouse this is called "hard delete sync" or
#      "full reconciliation" — periodically check if source records
#      still exist, remove what doesn't. Same concept here.

def cleanup_registry(registry: dict) -> dict:
    """
    Removes registry entries for files no longer in docs/ folder.
    Keeps registry in sync with actual folder state.
    """
    if not os.path.exists(WATCH_FOLDER):
        return registry

    current_files = set(f for f in os.listdir(WATCH_FOLDER) if f.endswith(".pdf"))
    deleted_files = [f for f in registry if f not in current_files]

    for filename in deleted_files:
        log.info(f"🗑️  Cleaned from registry (deleted): {filename}")
        del registry[filename]

    return registry


# ── TEXT EXTRACTION ───────────────────────────────────────────────────────────
def extract_text_from_file(filepath: str) -> str:
    reader = PdfReader(filepath)
    text = ""
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += f"\n[Page {i+1}]\n{page_text}"
    return text


# ── CORE PIPELINE ─────────────────────────────────────────────────────────────
def run_pipeline():
    log.info("=" * 55)
    log.info("🚀 Pipeline run started")
    log.info("=" * 55)

    # CHANGE 3: Track stats for run summary
    stats = {"processed": 0, "skipped": 0, "failed": 0}

    if not os.path.exists(WATCH_FOLDER):
        os.makedirs(WATCH_FOLDER)
        log.info("📁 Created docs/ folder — drop PDFs here")
        return

    all_files = [f for f in os.listdir(WATCH_FOLDER) if f.endswith(".pdf")]

    if not all_files:
        log.info("📭 No PDFs in docs/ — waiting...")
        return

    log.info(f"📂 Found {len(all_files)} PDF(s)")

    registry = load_registry()

    # CHANGE 2: Clean registry before processing
    registry = cleanup_registry(registry)

    new_docs    = []
    files_added = []

    for filename in all_files:
        filepath = os.path.join(WATCH_FOLDER, filename)

        if not is_new_or_changed(filename, filepath, registry):
            stats["skipped"] += 1
            continue

        try:
            text = extract_text_from_file(filepath)
            if not text.strip():
                log.warning(f"⚠️  No readable text: {filename}")
                stats["failed"] += 1
                continue

            log.info(f"📄 {filename} — {len(text.split()):,} words")
            new_docs.append({
                "text":        text,
                "source":      filename,
                "ingested_at": datetime.now().strftime("%Y-%m-%d")
            })
            files_added.append(filename)

        except Exception as e:
            log.error(f"❌ Failed: {filename} — {e}")
            stats["failed"] += 1

    if new_docs:
        log.info(f"⚙️  Embedding {len(new_docs)} new doc(s)...")
        try:
            # CHANGE 1: Uses "docbot" — same collection app.py reads from
            vectorstore, chunk_count = build_vectorstore(
                new_docs,
                collection_name=COLLECTION
            )
            log.info(f"✅ {chunk_count} chunks stored in ChromaDB collection: {COLLECTION}")

            for filename in files_added:
                filepath = os.path.join(WATCH_FOLDER, filename)
                registry[filename] = {
                    "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "hash":         get_file_hash(filepath),
                    "chunks":       chunk_count // len(files_added)
                }
                stats["processed"] += 1

            save_registry(registry)

        except Exception as e:
            log.error(f"❌ Vector DB failed: {e}")
            stats["failed"] += len(new_docs)

    # CHANGE 3: Run summary — same as a pipeline run report in Airflow/dbt
    log.info("─" * 55)
    log.info("📊 Run Summary:")
    log.info(f"   ✅ Processed : {stats['processed']}")
    log.info(f"   ⏭️  Skipped   : {stats['skipped']}")
    log.info(f"   ❌ Failed    : {stats['failed']}")
    log.info(f"   📋 Registry  : {len(registry)} file(s) tracked")
    log.info("=" * 55)


# ── SCHEDULER ─────────────────────────────────────────────────────────────────
def start_pipeline():
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║      DocBot Pipeline — Day 2 Connected Mode          ║")
    log.info("╠══════════════════════════════════════════════════════╣")
    log.info("║  Terminal 1 : python pipeline_watcher.py             ║")
    log.info("║  Terminal 2 : streamlit run app.py                   ║")
    log.info("║  Collection : docbot  (shared with app.py)           ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    run_pipeline()
    schedule.every(SCHEDULE_MINS).minutes.do(run_pipeline)

    try:
        while True:
            schedule.run_pending()
            time.sleep(10)
    except KeyboardInterrupt:
        log.info("🛑 Pipeline stopped")


if __name__ == "__main__":
    start_pipeline()
