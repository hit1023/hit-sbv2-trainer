"""GPUの使用率とVRAMを集めて、直近の推移をメモリに持つ。

学習APIから取得する。GPUサーバーへの接続を増やしすぎないよう、
画面が見られている間は5秒ごと、学習中は30秒ごと、それ以外は何もしない。
履歴は画面プロセスのメモリだけに持つ（再起動すると消える）。
"""
import logging
import threading
import time
from collections import deque

from app import crud, remote
from app.database import SessionLocal
from app.worker import RUNNING_STATUSES

log_ = logging.getLogger("gpu")

WINDOW_SEC = 15 * 60
VIEW_INTERVAL, BUSY_INTERVAL = 5, 30
_history: deque[dict] = deque(maxlen=WINDOW_SEC // VIEW_INTERVAL)
_state = {"name": "", "ok": None, "viewed": 0.0, "sampled": 0.0, "thread": None}
_lock = threading.Lock()


def _training() -> bool:
    db = SessionLocal()
    try:
        return any(j.status in RUNNING_STATUSES for j in crud.get_jobs(db, limit=100))
    finally:
        db.close()


def _run() -> None:
    while True:
        now = time.time()
        watched = now - _state["viewed"] < 20
        due = now - _state["sampled"] >= (VIEW_INTERVAL if watched else BUSY_INTERVAL)
        try:
            if due and (watched or _training()):
                _state["sampled"] = now
                sample = remote.gpu()
                _state.update(name=sample.pop("name"), ok=True)
                _history.append({"t": int(now), **sample})
        except Exception as e:
            log_.warning("cannot read GPU status: %s", type(e).__name__)
            _state["ok"] = False
        time.sleep(1)


def snapshot() -> dict:
    _state["viewed"] = time.time()
    with _lock:
        if _state["thread"] is None:
            _state["thread"] = threading.Thread(target=_run, name="gpu-status", daemon=True)
            _state["thread"].start()
    since = time.time() - WINDOW_SEC
    return {
        "ok": _state["ok"],            # None = まだ一度も取れていない
        "name": _state["name"],
        "now": int(time.time()),
        "window": WINDOW_SEC,
        "history": [s for s in list(_history) if s["t"] >= since],
    }
