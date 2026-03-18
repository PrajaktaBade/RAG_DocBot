# ═══════════════════════════════════════════════════════════════════════════════
# run.py — Start everything with one command
# ═══════════════════════════════════════════════════════════════════════════════
#
# WHAT THIS DOES:
#   Starts pipeline_watcher.py and streamlit app.py together.
#   One command. One terminal.
#
# HOW TO RUN:
#   python run.py
#
# WHAT HAPPENS:
#   Thread 1 (background) — pipeline_watcher.py runs on schedule
#   Thread 2 (main)       — streamlit app opens in browser
#
# HOW TO STOP:
#   Ctrl+C — stops both
#
# ═══════════════════════════════════════════════════════════════════════════════

import threading
import subprocess
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s"
)
log = logging.getLogger(__name__)


def run_pipeline():
    """
    Runs pipeline_watcher.py in a background thread.
    WHY THREAD: Pipeline needs to keep running while app is open.
                Threading lets both run simultaneously in one process.
                Same concept as a background worker in a data platform.
    """
    log.info("🚀 Starting pipeline watcher in background...")
    import pipeline_watcher
    pipeline_watcher.start_pipeline()


def run_app():
    """
    Runs Streamlit app as a subprocess.
    WHY SUBPROCESS: Streamlit has its own process — can't be imported.
                    subprocess.run() spawns it as a child process.
    """
    log.info("🌐 Starting Streamlit app...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])


if __name__ == "__main__":
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║              DocBot — Starting Everything            ║")
    log.info("╠══════════════════════════════════════════════════════╣")
    log.info("║  Pipeline  : running in background thread            ║")
    log.info("║  App       : opening at http://localhost:8501        ║")
    log.info("║  Stop      : Ctrl+C                                  ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    # Start pipeline in background thread
    # daemon=True means it stops automatically when main process stops
    pipeline_thread = threading.Thread(target=run_pipeline, daemon=True)
    pipeline_thread.start()

    # Start Streamlit in main process
    # When you Ctrl+C — this stops, daemon thread stops with it
    try:
        run_app()
    except KeyboardInterrupt:
        log.info("🛑 DocBot stopped")
