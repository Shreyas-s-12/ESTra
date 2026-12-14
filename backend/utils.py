"""Shared logging, QThread background worker, and formatting utilities."""

from __future__ import annotations

import logging
import threading
import traceback
from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal

from config import ERRORS_LOG_PATH, LOGS_DIR, ensure_app_directories


def get_logger(name: str = "ESTra") -> logging.Logger:
    """Return a configured logger writing info logs to logs/estra.log and tracebacks to logs/estra_errors.log."""
    ensure_app_directories()
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(LOGS_DIR / "estra.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

        err_handler = logging.FileHandler(ERRORS_LOG_PATH, encoding="utf-8")
        err_handler.setLevel(logging.ERROR)
        err_handler.setFormatter(fmt)
        logger.addHandler(err_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)
    return logger


class WorkerThread(QThread):
    """Generic reusable QThread worker with progress, log messages, and safe error reporting.

    Never pass the WorkerThread instance itself into pickle/Joblib serialization targets.
    """

    progress_changed = pyqtSignal(int, str)
    log_message = pyqtSignal(str)
    finished_result = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        pass_callbacks: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.pass_callbacks = pass_callbacks
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        """Signal cooperative cancellation to the running task."""
        self.stop_event.set()

    def report_progress(self, pct: int, message: str = "") -> None:
        """Emit progress safely from worker thread to GUI thread via queued Qt signals."""
        clean_pct = max(0, min(100, int(pct)))
        msg_str = str(message)
        self.progress_changed.emit(clean_pct, msg_str)
        if msg_str:
            self.log_message.emit(msg_str)

    def run(self) -> None:
        try:
            if self.pass_callbacks:
                result = self.fn(
                    *self.args,
                    progress_cb=self.report_progress,
                    stop_event=self.stop_event,
                    **self.kwargs,
                )
            else:
                result = self.fn(*self.args, **self.kwargs)
            self.finished_result.emit(result)
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            get_logger("ESTra.Worker").error("Background task failed: %s\n%s", exc, tb)
            concise = str(exc).strip() or f"{type(exc).__name__} (see logs/estra_errors.log for full traceback)"
            self.failed.emit(f"{concise}\n\n{tb}")
