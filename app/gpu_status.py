"""GPUの使用率とVRAMを集めて、直近の推移をメモリに持つ。

SBV2コンテナ内で nvidia-smi を実行する。GPUサーバーへの接続を増やしすぎないよう、
画面が見られている間は5秒ごと、学習中は30秒ごと、それ以外は何もしない。
履歴は画面プロセスのメモリだけに持つ（再起動すると消える）。
"""
import logging
import threading
import time
from collections import deque

from app import crud, remote, trainer
from app.config import settings
from app.database import SessionLocal
from app.worker import RUNNING_STATUSES

log_ = logging.getLogger("gpu")

WINDOW_SEC = 15 * 60
VIEW_INTERVAL, BUSY_INTERVAL = 5, 30
_QUERY = ["nvidia-smi", "--format=csv,noheader,nounits", "--id=0",
          "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"]

_history: deque[dict] = deque(maxlen=WINDOW_SEC // VIEW_INTERVAL)
_state = {"name": "", "ok": None, "viewed": 0.0, "sampled": 0.0, "thread": None}
_lock = threading.Lock()


def parse(line: str) -> tuple[str, dict]:
    name, util, used, total, temp, power = [v.strip() for v in line.split(",")]

    def number(value):
        try:
            return float(value)
        except ValueError:  # "[N/A]" など
            return None

    return name, {"util": number(util), "used": number(used), "total": number(total),
                  "temp": number(temp), "power": number(power)}


def _training() -> bool:
    db = SessionLocal()
    try:
        return any(j.status in RUNNING_STATUSES for j in crud.get_jobs(db, limit=100))
    finally:
        db.close()


def _run() -> None:
    client = None
    while True:
        now = time.time()
        watched = now - _state["viewed"] < 20
        due = now - _state["sampled"] >= (VIEW_INTERVAL if watched else BUSY_INTERVAL)
        try:
            if due and (watched or _training()):
                _state["sampled"] = now
                if settings.TRAIN_API_URL:
                    sample = remote.gpu()
                    name = sample.pop("name")
                else:
                    client = client or trainer.get_client()
                    result = trainer.get_container(client).exec_run(_QUERY)
                    if result.exit_code != 0:
                        raise RuntimeError("nvidia-smi failed")
                    name, sample = parse(result.output.decode().strip().splitlines()[0])
                _state.update(name=name, ok=True)
                _history.append({"t": int(now), **sample})
        except Exception as e:
            log_.warning("cannot read GPU status: %s", type(e).__name__)
            _state["ok"] = False
            client = None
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
