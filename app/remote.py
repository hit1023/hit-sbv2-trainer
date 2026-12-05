"""
学習API(gpu-api/)を HTTP で呼ぶ。TRAIN_API_URL を設定すると、Docker の直接操作の代わりに使う。

app/trainer.py と同じ関数名にしてあるので、画面側は app/backend.py 経由でどちらも呼べる。
"""
import time
import uuid
from pathlib import Path
from typing import Callable, Generator
from urllib.parse import quote

import httpx

from app.config import settings

POLL_SEC = 3
_TIMEOUT = httpx.Timeout(60, connect=5)
_SLOW = httpx.Timeout(900, connect=5)   # WAV の送信や ZIP の作成


class RemoteError(RuntimeError):
    pass


class Busy(RemoteError):
    pass


class NotFound(RemoteError):
    pass


def _client(timeout: httpx.Timeout = _TIMEOUT) -> httpx.Client:
    return httpx.Client(base_url=settings.TRAIN_API_URL.rstrip("/"),
                        headers={"X-API-Key": settings.TRAIN_API_KEY}, timeout=timeout)


def _check(response: httpx.Response) -> None:
    if response.is_success:
        return
    response.read()
    try:
        detail = response.json()["detail"]
    except Exception:
        detail = response.text[:200]
    kind = {404: NotFound, 409: Busy}.get(response.status_code, RemoteError)
    raise kind(f"train API {response.status_code}: {detail}")


def _call(method: str, path: str, timeout: httpx.Timeout = _TIMEOUT, **kwargs):
    with _client(timeout) as client:
        response = client.request(method, path, **kwargs)
        _check(response)
        return response.json()


def _seg(value: str) -> str:
    return quote(value, safe="")


def ping() -> bool:
    try:
        _call("GET", "/runs/current", timeout=httpx.Timeout(5))
        return True
    except Exception:
        return False


def gpu() -> dict:
    return _call("GET", "/gpu", timeout=httpx.Timeout(10))


# ── 学習データ ──────────────────────────────────────────────────────────────

def upload_wavs(job_id: int, model_name: str, wav_paths: list[Path]) -> None:
    for path in wav_paths:
        with path.open("rb") as f:
            _call("POST", f"/datasets/{_seg(model_name)}/files", timeout=_SLOW,
                  files=[("files", (path.name, f, "audio/wav"))])


def read_esd_list(model_name: str) -> str:
    return _call("GET", f"/datasets/{_seg(model_name)}/transcript")["content"]


def write_esd_list(model_name: str, content: str) -> None:
    _call("PUT", f"/datasets/{_seg(model_name)}/transcript", json={"content": content})


# ── 実行 ────────────────────────────────────────────────────────────────────

def new_run_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def current_run() -> str | None:
    return _call("GET", "/runs/current")["id"]


def start_run(spec: dict) -> dict:
    """同じ番号の再送は害がないので、通信の失敗は少し待って送り直す"""
    for attempt in range(3):
        try:
            return _call("POST", "/runs", json=spec)
        except httpx.TransportError:
            if attempt == 2:
                raise
            time.sleep(POLL_SEC)


def follow(run_id: str, offset: int, on_update: Callable[[dict, str, int], None]) -> dict:
    """
    実行が終わるまで状態とログを読み続ける。
    on_update(状態, 新しいログ, 次の位置) を毎回呼ぶ。通信が切れても読み直す。
    """
    lost = False
    while True:
        try:
            run = _call("GET", f"/runs/{run_id}")
            while True:
                log = _call("GET", f"/runs/{run_id}/log", params={"offset": offset})
                advanced = log["next"] > offset
                offset = log["next"]
                on_update(run, log["text"], offset)
                if not advanced:
                    break
            lost = False
            if run["state"] != "running":
                return run
        except NotFound:
            raise
        except (httpx.TransportError, RemoteError) as e:
            if not lost:
                on_update({}, f"\n[接続] 学習APIに接続できません ({type(e).__name__})。接続し直します。\n", offset)
                lost = True
        time.sleep(POLL_SEC)


# ── モデル ──────────────────────────────────────────────────────────────────

def list_safetensors_with_meta() -> list[dict]:
    return _call("GET", "/models")["models"]


def list_safetensors() -> list[str]:
    return sorted(m["path"] for m in list_safetensors_with_meta())


def create_model_zip(dir_name: str) -> str:
    if not any(m["dir"] == dir_name for m in list_safetensors_with_meta()):
        raise NotFound("model not found")
    return dir_name


def stream_zip_file(dir_name: str) -> Generator[bytes, None, None]:
    with _client(_SLOW) as client:
        with client.stream("GET", f"/models/{_seg(dir_name)}/zip") as response:
            _check(response)
            yield from response.iter_bytes()


def delete_model_file(rel_path: str) -> None:
    _call("DELETE", "/models", params={"path": rel_path})


def merge_custom(merge: dict, log: Callable[[str], None]) -> int:
    run_id = new_run_id("merge")
    try:
        start_run({"id": run_id, "kind": "merge", "merge": merge})
        run = follow(run_id, 0, lambda _run, text, _next: text and log(text))
    except (httpx.HTTPError, RemoteError) as e:
        log(f"\n{e}\n")
        return 1
    return 0 if run["state"] == "succeeded" else 1


def restart_container() -> None:
    raise RemoteError("学習APIの方式では、SBV2 の再起動は GPU サーバー側で行います")
