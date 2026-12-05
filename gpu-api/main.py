"""
SBV2 学習API。GPU サーバーで動かし、画面側(trainer)は HTTP と APIキーだけで操作する。

SBV2 のスクリプト名やフォルダ構成は、このサービスの中に閉じ込める。
"""
import hmac
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

import runner

API_KEY = os.environ.get("TRAIN_API_KEY", "")
LOG_CHUNK = 256 * 1024
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_GPU_QUERY = ["nvidia-smi", "--format=csv,noheader,nounits", "--id=0",
              "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"]


def require_key(x_api_key: str = Header("")) -> None:
    if not hmac.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "invalid API key")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if len(API_KEY) < 16:
        raise RuntimeError("TRAIN_API_KEY を16文字以上で設定してください")
    runner.recover()
    yield


app = FastAPI(title="SBV2 Train API", lifespan=lifespan)
api = [Depends(require_key)]


def safe_name(name: str) -> str:
    """モデル名・フォルダ名。パスの区切りや隠しファイル名は認めない"""
    if not name or len(name) > 200 or name.startswith(".") or re.search(r"[/\\\x00-\x1f]", name):
        raise HTTPException(400, "invalid name")
    return name


def safe_model_path(path: str) -> Path:
    """model_assets/ 以下の「フォルダ/ファイル.safetensors」"""
    parts = path.split("/")
    if len(parts) != 2 or not parts[1].endswith(".safetensors"):
        raise HTTPException(400, "invalid model path")
    return runner.SBV2_DIR / "model_assets" / safe_name(parts[0]) / safe_name(parts[1])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/gpu", dependencies=api)
def gpu():
    try:
        out = subprocess.run(_GPU_QUERY, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        raise HTTPException(503, "cannot read the GPU")
    name, *values = [v.strip() for v in out.strip().splitlines()[0].split(",")]

    def number(value):
        try:
            return float(value)
        except ValueError:  # "[N/A]" など
            return None

    keys = ("util", "used", "total", "temp", "power")
    return {"name": name, **dict(zip(keys, map(number, values)))}


# ── 学習データ ──────────────────────────────────────────────────────────────

@app.post("/datasets/{name}/files", dependencies=api)
def upload_files(name: str, files: list[UploadFile] = File(...)):
    dest = runner.SBV2_DIR / "Data" / safe_name(name) / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        filename = safe_name(Path(f.filename or "").name)
        if not filename.lower().endswith(".wav"):
            raise HTTPException(400, f"not a wav file: {filename}")
        with (dest / filename).open("wb") as out:
            shutil.copyfileobj(f.file, out)
    return {"saved": len(files)}


def _transcript(name: str) -> Path:
    return runner.SBV2_DIR / "Data" / safe_name(name) / "esd.list"


@app.get("/datasets/{name}/transcript", dependencies=api)
def read_transcript(name: str):
    path = _transcript(name)
    if not path.is_file():
        raise HTTPException(404, "transcript not found")
    return {"content": path.read_text(encoding="utf-8", errors="replace")}


class Transcript(BaseModel):
    content: str


@app.put("/datasets/{name}/transcript", dependencies=api)
def write_transcript(name: str, body: Transcript):
    path = _transcript(name)
    if not path.parent.is_dir():
        raise HTTPException(404, "dataset not found")
    path.write_text(body.content, encoding="utf-8")
    return {"ok": True}


# ── 実行 ────────────────────────────────────────────────────────────────────

class Merge(BaseModel):
    model_a: str
    model_b: str
    voice_weight: float = 0.2
    pitch_weight: float = 0.0
    style_weight: float = 0.2
    tempo_weight: float = 0.1
    output_name: str
    use_slerp: bool = False


class RunSpec(BaseModel):
    id: str
    kind: Literal["train", "merge"] = "train"
    model_name: str = ""
    from_step: Literal[1, 4, 5] = 1
    epochs: int = Field(300, ge=1, le=10000)
    batch_size: int = Field(2, ge=1, le=64)
    review: bool = False
    merge_base: str | None = None   # 学習後の自動マージに使うベースモデル
    merge: Merge | None = None      # kind="merge" のとき


@app.post("/runs", dependencies=api)
def create_run(spec: RunSpec):
    if not _RUN_ID.match(spec.id):
        raise HTTPException(400, "invalid run id")
    if spec.kind == "train":
        safe_name(spec.model_name)
        if spec.merge_base:
            safe_model_path(spec.merge_base)
    else:
        if spec.merge is None:
            raise HTTPException(400, "merge is required")
        safe_model_path(spec.merge.model_a)
        safe_model_path(spec.merge.model_b)
        safe_name(spec.merge.output_name)
    try:
        return runner.start(spec.id, spec.model_dump())
    except runner.Busy as e:
        raise HTTPException(409, f"busy: {e}")


@app.get("/runs/current", dependencies=api)
def current_run():
    return {"id": runner.active_id()}


def _run_or_404(run_id: str) -> dict:
    run = runner.load(run_id) if _RUN_ID.match(run_id) else None
    if run is None:
        raise HTTPException(404, "run not found")
    return run


@app.get("/runs/{run_id}", dependencies=api)
def get_run(run_id: str):
    return _run_or_404(run_id)


@app.get("/runs/{run_id}/log", dependencies=api)
def get_log(run_id: str, offset: int = 0):
    """offset バイト目以降を返す。next を次の offset にすれば続きが読める"""
    _run_or_404(run_id)
    try:
        with runner.log_path(run_id).open("rb") as f:
            f.seek(max(offset, 0))
            data = f.read(LOG_CHUNK)
    except FileNotFoundError:
        data = b""
    # 末尾が文字の途中なら、次の回に回す
    for cut in range(min(4, len(data))):
        try:
            data[:len(data) - cut].decode("utf-8")
            data = data[:len(data) - cut]
            break
        except UnicodeDecodeError:
            continue
    return {"text": data.decode("utf-8", errors="replace"), "next": max(offset, 0) + len(data)}


@app.post("/runs/{run_id}/cancel", dependencies=api)
def cancel_run(run_id: str):
    _run_or_404(run_id)
    return {"canceled": runner.cancel(run_id)}


# ── モデル ──────────────────────────────────────────────────────────────────

@app.get("/models", dependencies=api)
def list_models():
    base = runner.SBV2_DIR / "model_assets"
    models = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
        for f in sorted(folder.glob("*.safetensors")):
            models.append({"path": f"{folder.name}/{f.name}", "dir": folder.name,
                           "name": f.name, "size": f.stat().st_size})
    return {"models": models}


@app.get("/models/{folder}/zip", dependencies=api)
def download_model(folder: str):
    src = runner.SBV2_DIR / "model_assets" / safe_name(folder)
    if not src.is_dir():
        raise HTTPException(404, "model not found")
    handle, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(handle)
    try:
        # 中身はすでに圧縮が効きにくい形式なので、無圧縮でまとめる
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(src.iterdir()):
                if f.is_file():
                    z.write(f, f.name)
    except Exception:
        os.unlink(tmp)
        raise
    return FileResponse(tmp, media_type="application/zip", filename=f"{folder}.zip",
                        background=BackgroundTask(os.unlink, tmp))


@app.delete("/models", dependencies=api)
def delete_model(path: str):
    target = safe_model_path(path)
    if not target.is_file():
        raise HTTPException(404, "model not found")
    target.unlink()
    return {"ok": True}
