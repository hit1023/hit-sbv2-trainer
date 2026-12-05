import asyncio
import queue
import re
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Form, UploadFile, File, Depends, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app import crud, gpu_status, mq, pipeline, queue_status, ui_settings, i18n
from app.backend import trainer
from app.i18n import tr
from app.config import settings
from app.database import get_db, init_db

# 単発マージタスクのインメモリ管理
_merge_tasks: dict[str, dict] = {}

# YouTubeダウンロードジョブのインメモリ管理
_yt_jobs: dict[str, dict] = {}
_yt_executor = ThreadPoolExecutor(max_workers=2)
_YT_DOWNLOAD_DIR = Path("/tmp/yt_downloads")
_YT_COOKIES_PATH = Path(settings.UPLOAD_DIR).parent / "yt_cookies.txt"

# アプリバージョン: .git/HEAD → ref → hash を Python で直接読む
# (git コマンド不要・safe.directory 制限なし・Dockerfile 変更不要)
def _read_git_hash() -> str:
    try:
        git_dir = Path(__file__).parent.parent / ".git"
        head = (git_dir / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            commit = (git_dir / head[5:]).read_text().strip()
        else:
            commit = head          # detached HEAD
        return commit[:7]
    except Exception:
        return "dev"

APP_VERSION = _read_git_hash()

# DB初期化
init_db()
Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


app = FastAPI(title="SBV2 Trainer")
templates = Jinja2Templates(directory="templates", context_processors=[i18n.context])

# Jinja2 フィルタ: datetime → ISO 8601（サーバーのローカルTZ付き）
# ブラウザ側 JS がこれを toLocaleString() でユーザーのタイムゾーンに変換する
import datetime as _dt_mod
def _ts_iso(dt: _dt_mod.datetime | None) -> str:
    if dt is None:
        return ""
    try:
        return dt.astimezone().isoformat()  # naive → local TZ aware → ISO
    except Exception:
        return ""
templates.env.filters["ts_iso"] = _ts_iso
templates.env.globals["app_version"] = APP_VERSION
# 学習APIの方式では、画面から SBV2 を再起動できない
templates.env.globals["can_restart"] = not settings.TRAIN_API_URL
templates.env.globals["ui_settings"] = ui_settings.load


# ── ジョブ一覧 ─────────────────────────────────────────────────────────────

@app.middleware("http")
async def _language(request: Request, call_next):
    i18n.set_from_cookies(request.cookies)
    return await call_next(request)

@app.get("/", response_class=HTMLResponse)
def index(request: Request, db: Session = Depends(get_db)):
    jobs = crud.get_jobs(db)
    docker_ok = trainer.ping()
    return templates.TemplateResponse("index.html", {
        "request": request,
        "jobs": jobs,
        "docker_ok": docker_ok,
    })


def _enqueue(db: Session, job) -> None:
    """ジョブをキューに積む。失敗してもジョブは残り、worker が後で拾い直す"""
    if not mq.publish_safely(job.id):
        crud.append_log(db, job, "[queue] キューに接続できませんでした。数分後にワーカーが拾い直します。\n")


@app.get("/api/queue")
async def queue_snapshot(db: Session = Depends(get_db)):
    return await queue_status.snapshot(db)


@app.get("/api/gpu")
def gpu_snapshot():
    return gpu_status.snapshot()


# ── 新規ジョブ作成フォーム ────────────────────────────────────────────────
@app.get("/jobs/new", response_class=HTMLResponse)
def new_job_form(request: Request, error: str = ""):
    return templates.TemplateResponse("new_job.html", {
        "request": request,
        "error": error,
        "merge_enabled": bool(settings.MERGE_ENABLED),
    })


@app.post("/jobs/new")
async def create_job(
    request: Request,
    model_name: str = Form(...),
    epochs: int = Form(300),
    batch_size: int = Form(2),
    mode: str = Form("full"),
    do_merge: str | None = Form(None),        # チェックボックス: "1" or None
    gender: str = Form("female"),              # "male" / "female"
    wav_files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    base_name = model_name.strip()
    if not base_name:
        raise HTTPException(status_code=400, detail=tr("Enter a model name", "モデル名を入力してください"))
    if not wav_files or wav_files[0].filename == "":
        raise HTTPException(status_code=400, detail=tr("Select WAV files", "WAVファイルを選択してください"))
    if mode not in ("full", "review"):
        mode = "full"
    g = gender if gender in ("male", "female") else "female"

    # モデル名を自動生成: {MMDD}_{base_name}_{gender}
    from datetime import datetime as _dt
    today = _dt.now().strftime("%m%d")
    full_model_name = f"{today}_{base_name}_{g}"

    # 同名のアクティブジョブが存在する場合は登録拒否（データ混在防止）
    existing = crud.get_active_job_by_model(db, full_model_name)
    if existing:
        return RedirectResponse(
            tr(f"/jobs/new?error={full_model_name} is already being processed by Job+%23{existing.id}. Register it after that finishes.", f"/jobs/new?error={full_model_name} は現在 Job+%23{existing.id} で処理中です。完了後に登録してください。"),
            status_code=303,
        )

    # DBにジョブ作成
    job = crud.create_job(
        db,
        model_name=full_model_name,
        wav_count=len(wav_files),
        epochs=epochs,
        batch_size=batch_size,
        mode=mode,
        do_merge=(do_merge == "1") and settings.MERGE_ENABLED,
        gender=g,
    )

    # WAVを一時保存
    upload_dir = Path(settings.UPLOAD_DIR) / str(job.id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    for wav in wav_files:
        dest = upload_dir / wav.filename
        with dest.open("wb") as f:
            shutil.copyfileobj(wav.file, f)

    # WAVを保存し終えてからキューに積む（接続待ちで画面全体を止めないよう別スレッド）
    await asyncio.to_thread(_enqueue, db, job)

    return RedirectResponse(f"/jobs/{job.id}", status_code=303)


# ── ジョブ詳細 ────────────────────────────────────────────────────────────
@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_detail(job_id: int, request: Request, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return templates.TemplateResponse("job_detail.html", {
        "request": request,
        "job": job,
        "merge_enabled": bool(settings.MERGE_ENABLED),
    })


# ── SSE ログストリーム ─────────────────────────────────────────────────────
@app.get("/jobs/{job_id}/stream")
async def log_stream(job_id: int, db: Session = Depends(get_db)):
    """Server-Sent Events でログをリアルタイム配信"""
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)

    last_len = 0

    async def generate():
        nonlocal last_len
        while True:
            db.refresh(job)
            logs = job.logs or ""
            if len(logs) > last_len:
                new_text = logs[last_len:].replace("\n", "<br>")
                last_len = len(logs)
                yield f"data: {new_text}\n\n"

            if job.status in ("completed", "failed", "cancelled", "waiting_edit"):
                yield "data: __DONE__\n\n"
                break

            await asyncio.sleep(2)

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── ジョブキャンセル ──────────────────────────────────────────────────────
@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    crud.cancel_job(db, job)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


# ── ジョブステータスAPI（ポーリング用） ───────────────────────────────────
@app.get("/api/jobs/{job_id}/status")
def job_status_api(job_id: int, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    return {"status": job.status}


# ── esd.list 読み込みAPI ─────────────────────────────────────────────────
@app.get("/api/jobs/{job_id}/esd")
def get_esd(job_id: int, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    try:
        content = trainer.read_esd_list(job.model_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse({"content": content})


# ── esd.list 書き込みAPI ─────────────────────────────────────────────────
@app.post("/api/jobs/{job_id}/esd")
async def save_esd(job_id: int, request: Request, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    body = await request.json()
    content = body.get("content", "")
    try:
        trainer.write_esd_list(job.model_name, content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse({"ok": True})


# ── 学習再開（waiting_edit → resuming） ──────────────────────────────────
@app.post("/jobs/{job_id}/resume")
def resume_job(job_id: int, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    crud.resume_job(db, job)
    if job.status == "resuming":
        _enqueue(db, job)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


# ── failed ジョブの再実行 ──────────────────────────────────────────────────────
@app.post("/jobs/{job_id}/retry")
def retry_job(
    job_id: int,
    from_step: int = 5,
    db: Session = Depends(get_db),
):
    """failed ジョブを指定ステップから再実行する。
    from_step=5 (default): 学習から再開（チェックポイントがあれば続きから）
    from_step=4           : 前処理から再開
    """
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    if job.status != "failed":
        raise HTTPException(status_code=400, detail=f"Job is not in failed state (status: {job.status})")
    if from_step not in (4, 5):
        raise HTTPException(status_code=400, detail="from_step must be 4 or 5")
    crud.retry_job(db, job, from_step)
    _enqueue(db, job)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


# ── ジョブ削除 ───────────────────────────────────────────────────────────────
@app.post("/jobs/{job_id}/delete")
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    if job.status not in ("completed", "failed", "cancelled", "waiting_edit"):
        raise HTTPException(status_code=400, detail=tr("A running job cannot be deleted", "実行中のジョブは削除できません"))
    crud.delete_job(db, job)
    return RedirectResponse("/", status_code=303)


# ── モデル管理ページ ─────────────────────────────────────────────────────────────
@app.get("/models", response_class=HTMLResponse)
def models_page(request: Request):
    return templates.TemplateResponse("models.html", {"request": request})


@app.get("/api/models/list")
def list_models_with_meta():
    """model_assets/ 内の safetensors 一覧（サイズ付き）"""
    try:
        models = trainer.list_safetensors_with_meta()
        return {"models": models}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/models/download")
def download_model_zip(dir: str):
    """model_assets/{dir}/ を ZIP にしてストリーミングダウンロード"""
    import re
    if not re.match(r'^[A-Za-z0-9._-]+$', dir):
        raise HTTPException(status_code=400, detail="Invalid directory name")
    try:
        zip_path = trainer.create_model_zip(dir)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return StreamingResponse(
        trainer.stream_zip_file(zip_path),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{dir}.zip"'},
    )


@app.delete("/api/models/delete")
async def delete_model_file_api(request: Request):
    """コンテナ内の model_assets/{path} を削除"""
    body = await request.json()
    path = body.get("path", "").strip()
    if ".." in path or path.startswith("/") or not path.endswith(".safetensors"):
        raise HTTPException(status_code=400, detail="Invalid path")
    try:
        trainer.delete_model_file(path)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/models/bulk-delete")
async def bulk_delete_model_files(request: Request):
    """複数の model_assets/{path} を一括削除"""
    body = await request.json()
    paths = body.get("paths", [])
    if not paths:
        raise HTTPException(status_code=400, detail=tr("paths is required", "paths は必須です"))
    errors = []
    deleted = 0
    for path in paths:
        path = path.strip()
        if ".." in path or path.startswith("/") or not path.endswith(".safetensors"):
            errors.append(f"Invalid path: {path}")
            continue
        try:
            trainer.delete_model_file(path)
            deleted += 1
        except Exception as e:
            errors.append(str(e))
    if errors and deleted == 0:
        raise HTTPException(status_code=500, detail="\n".join(errors))
    return {"ok": True, "deleted": deleted, "errors": errors}


# ── 音声変換ページ ────────────────────────────────────────────────────────────
_AUDIO_CONVERT_DIR = Path("/tmp/audio_convert")

_ALLOWED_AUDIO_SUFFIXES = {
    ".mp3", ".m4a", ".ogg", ".flac", ".aac",
    ".opus", ".webm", ".wma", ".mp4", ".mov", ".wav",
}

@app.get("/audio-convert", response_class=HTMLResponse)
def audio_convert_page(request: Request):
    return templates.TemplateResponse("audio_convert.html", {"request": request})


@app.post("/api/audio/convert")
async def convert_audio(
    file: UploadFile = File(...),
    sample_rate: int = Form(44100),
    channels: int = Form(2),
):
    """音声ファイルを WAV に変換して返す（ffmpeg使用）"""
    suffix = Path(file.filename or "input").suffix.lower()
    if suffix not in _ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(status_code=400, detail=tr(f"Unsupported format: {suffix}", f"非対応形式: {suffix}"))
    if sample_rate not in (16000, 44100, 48000):
        sample_rate = 44100
    if channels not in (1, 2):
        channels = 2

    _AUDIO_CONVERT_DIR.mkdir(parents=True, exist_ok=True)
    job_id = str(uuid.uuid4())
    input_path  = _AUDIO_CONVERT_DIR / f"{job_id}{suffix}"
    output_path = _AUDIO_CONVERT_DIR / f"{job_id}.wav"

    with input_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(input_path),
                "-ar", str(sample_rate),
                "-ac", str(channels),
                "-sample_fmt", "s16",
                str(output_path),
            ],
            capture_output=True,
            timeout=600,
        )
        if result.returncode != 0:
            err = result.stderr.decode(errors="replace")
            raise HTTPException(status_code=422, detail=err[-800:])
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail=tr("Conversion timed out (10 min)", "変換タイムアウト（10分）"))
    finally:
        input_path.unlink(missing_ok=True)

    if not output_path.exists():
        raise HTTPException(status_code=500, detail=tr("Converted file not found", "変換後ファイルが見つかりません"))

    stem = Path(file.filename or "output").stem
    from starlette.background import BackgroundTask
    return FileResponse(
        path=str(output_path),
        media_type="audio/wav",
        filename=f"{stem}.wav",
        background=BackgroundTask(lambda p=output_path: p.unlink(missing_ok=True)),
    )


# ── AIVM変換ページ ────────────────────────────────────────────────────────────
@app.get("/convert", response_class=HTMLResponse)
def convert_page(request: Request):
    return templates.TemplateResponse("convert.html", {
        "request": request,
        "aivm_server": bool(settings.AIVM_API_URL),
    })


# 変換APIへの中継。APIキーはサーバー側だけで持ち、使うパスだけを通す
_AIVM_ALLOWED = {
    "GET": re.compile(r"health|api/models|api/download/[^/]+\.aivmx"),
    "POST": re.compile(r"api/convert|api/transcribe"),
}


@app.api_route("/aivm-api/{path:path}", methods=["GET", "POST"])
async def aivm_proxy(path: str, request: Request):
    if not settings.AIVM_API_URL or not _AIVM_ALLOWED[request.method].fullmatch(path):
        raise HTTPException(status_code=404)
    headers = {"X-API-Key": settings.AIVM_API_KEY}
    if "content-type" in request.headers:
        headers["Content-Type"] = request.headers["content-type"]
    # 変換は数分かかることがあるので、応答待ちには時間制限を付けない
    client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))
    try:
        upstream = await client.send(
            client.build_request(
                request.method,
                f"{settings.AIVM_API_URL.rstrip('/')}/{path}",
                params=request.query_params,
                headers=headers,
                content=await request.body(),
            ),
            stream=True,
        )
    except httpx.HTTPError:
        await client.aclose()
        raise HTTPException(status_code=502, detail=tr("Cannot reach the conversion API", "変換APIに接続できません"))

    async def body():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    passed = {k: v for k, v in upstream.headers.items()
              if k.lower() in ("content-type", "content-length", "content-disposition", "content-encoding")}
    return StreamingResponse(body(), status_code=upstream.status_code, headers=passed)


# ── 単発マージページ ─────────────────────────────────────────────────────────────
@app.get("/merge-models", response_class=HTMLResponse)
def merge_models_page(request: Request):
    return templates.TemplateResponse("merge_models.html", {"request": request})


@app.get("/api/merge/models")
def list_merge_models():
    """コンテナ内 model_assets/ の safetensors ファイル一覧を返す。"""
    try:
        return {"models": trainer.list_safetensors()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/merge/run")
async def run_merge(request: Request):
    """単発マージを非同期で開始し task_id を返す"""
    body = await request.json()
    model_a     = body.get("model_a", "").strip()
    model_b     = body.get("model_b", "").strip()
    voice_w     = float(body.get("voice_weight", 0.2))
    pitch_w     = float(body.get("pitch_weight", 0.0))
    style_w     = float(body.get("style_weight", 0.2))
    tempo_w     = float(body.get("tempo_weight", 0.1))
    output_name = body.get("output_name", "").strip()
    use_slerp   = bool(body.get("use_slerp", False))

    if not model_a or not model_b or not output_name:
        raise HTTPException(status_code=400, detail=tr("model_a / model_b / output_name are required", "model_a / model_b / output_name は必須です"))

    task_id = str(uuid.uuid4())
    q: queue.Queue[str | None] = queue.Queue()
    _merge_tasks[task_id] = {"queue": q, "done": False}

    def run():
        def log(text: str) -> None:
            q.put(text)
        pipeline.merge_custom(
            model_a, model_b,
            voice_w, pitch_w, style_w, tempo_w,
            output_name, use_slerp, log,
        )
        q.put(None)
        _merge_tasks[task_id]["done"] = True

    threading.Thread(target=run, daemon=True, name=f"merge-{task_id[:8]}").start()
    return JSONResponse({"task_id": task_id})


@app.get("/api/merge/{task_id}/stream")
async def merge_task_stream(task_id: str):
    """単発マージのログを SSE で配信"""
    task = _merge_tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404)
    q = task["queue"]

    async def generate():
        while True:
            try:
                item = q.get_nowait()
                if item is None:
                    yield "data: __DONE__\n\n"
                    break
                yield f"data: {item.replace(chr(10), '<br>')}\n\n"
            except queue.Empty:
                if task.get("done"):
                    yield "data: __DONE__\n\n"
                    break
                await asyncio.sleep(0.2)

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── YouTubeダウンロードページ ─────────────────────────────────────────────
@app.get("/youtube", response_class=HTMLResponse)
def youtube_page(request: Request):
    return templates.TemplateResponse("youtube.html", {"request": request})


# ── YouTube ジョブ作成 ────────────────────────────────────────────────────
@app.post("/api/youtube/jobs")
async def create_yt_job(request: Request):
    body = await request.json()
    url = body.get("url", "").strip()
    sample_rate = int(body.get("sample_rate", 44100))
    channels = int(body.get("channels", 2))

    if not url:
        raise HTTPException(status_code=400, detail=tr("url is required", "url は必須です"))
    if sample_rate not in (16000, 44100, 48000):
        sample_rate = 44100
    if channels not in (1, 2):
        channels = 2

    job_id = str(uuid.uuid4())
    _YT_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _YT_DOWNLOAD_DIR / f"{job_id}.wav"

    _yt_jobs[job_id] = {"status": "pending", "error": None, "path": out_path}

    # yt-dlp の出力テンプレート: 拡張子はyt-dlpが決定し、WAV変換後に .wav になる
    out_tmpl = str(_YT_DOWNLOAD_DIR / f"{job_id}.%(ext)s")
    out_wav  = _YT_DOWNLOAD_DIR / f"{job_id}.wav"

    def _run():
        _yt_jobs[job_id]["status"] = "running"
        try:
            cmd = [
                "yt-dlp",
                "--no-playlist",
                "--extract-audio",
                "--audio-format", "wav",
                "--audio-quality", "0",
                "--postprocessor-args",
                f"ffmpeg:-ar {sample_rate} -ac {channels}",
                "--output", out_tmpl,
            ]
            # cookies.txt があれば使用（ボット検出回避）
            if _YT_COOKIES_PATH.exists():
                cmd += ["--cookies", str(_YT_COOKIES_PATH)]
            cmd.append(url)
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if result.returncode != 0 or not out_wav.exists():
                raise RuntimeError(result.stderr[-500:] or "WAV conversion failed")
            _yt_jobs[job_id]["path"] = out_wav
            _yt_jobs[job_id]["status"] = "done"
        except subprocess.TimeoutExpired:
            _yt_jobs[job_id]["status"] = "error"
            _yt_jobs[job_id]["error"] = "Timed out (30 min)"
        except Exception as e:
            _yt_jobs[job_id]["status"] = "error"
            _yt_jobs[job_id]["error"] = str(e)

    _yt_executor.submit(_run)
    return JSONResponse({"id": job_id})


# ── YouTube ジョブステータス取得 ──────────────────────────────────────────
@app.get("/api/youtube/jobs/{job_id}")
def get_yt_job(job_id: str):
    job = _yt_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse({
        "id": job_id,
        "status": job["status"],
        "error": job.get("error"),
    })


# ── YouTube cookies.txt アップロード ──────────────────────────────────────
@app.post("/api/youtube/cookies")
async def upload_yt_cookies(file: UploadFile = File(...)):
    """Netscape形式の cookies.txt をアップロードして保存"""
    if not file.filename:
        raise HTTPException(status_code=400, detail=tr("Select a file", "ファイルを選択してください"))
    _YT_COOKIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _YT_COOKIES_PATH.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return JSONResponse({"ok": True, "path": str(_YT_COOKIES_PATH)})


@app.get("/api/youtube/cookies/status")
def yt_cookies_status():
    """cookies.txt の存在を確認"""
    exists = _YT_COOKIES_PATH.exists()
    mtime = None
    if exists:
        import datetime
        mtime = datetime.datetime.fromtimestamp(
            _YT_COOKIES_PATH.stat().st_mtime
        ).strftime("%Y-%m-%d %H:%M")
    return JSONResponse({"exists": exists, "updated_at": mtime})


@app.delete("/api/youtube/cookies")
def delete_yt_cookies():
    """cookies.txt を削除"""
    if _YT_COOKIES_PATH.exists():
        _YT_COOKIES_PATH.unlink()
    return JSONResponse({"ok": True})


# ── YouTube WAV ダウンロード ───────────────────────────────────────────────
@app.get("/api/youtube/jobs/{job_id}/download")
def download_yt_wav(job_id: str):
    job = _yt_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail=tr("Conversion has not finished", "変換が完了していません"))
    path: Path = job["path"]
    if not path.exists():
        raise HTTPException(status_code=404, detail=tr("File not found", "ファイルが見つかりません"))
    return FileResponse(
        path=str(path),
        media_type="audio/wav",
        filename="audio.wav",
    )


# ── SBV2 サーバー手動再起動 ───────────────────────────────────────────────
@app.post("/api/sbv2/restart")
def restart_sbv2():
    """SBV2コンテナを再起動してモデル一覧をリロードする"""
    try:
        trainer.restart_container()
        return JSONResponse({"ok": True})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── ヘルスチェック ────────────────────────────────────────────────────────
@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request, saved: bool = False):
    return templates.TemplateResponse("settings.html", {
        "request": request, "values": ui_settings.load(), "saved": saved, "error": None,
    })


@app.post("/settings", response_class=HTMLResponse)
async def settings_save(request: Request, editor_url: str = Form(""), app_url: str = Form("")):
    values = {"editor_url": editor_url, "app_url": app_url}
    try:
        ui_settings.save(values)
    except ValueError as e:
        return templates.TemplateResponse("settings.html", {
            "request": request, "values": values, "saved": False, "error": str(e),
        }, status_code=400)
    return RedirectResponse("/settings?saved=true", status_code=303)


@app.get("/health")
def health():
    return {"status": "ok", "docker": trainer.ping()}
