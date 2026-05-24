import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.gradio_demo import create_preview_app


if __name__ == "__main__":
    log_path = PROJECT_ROOT / ".gradio_preview_runtime.log"
    try:
        with log_path.open("a", encoding="utf-8") as log:
            log.write("starting preview\n")
        create_preview_app().launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            prevent_thread_lock=True,
        )
        while True:
            time.sleep(3600)
    except Exception as exc:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"{type(exc).__name__}: {exc}\n")
        raise
