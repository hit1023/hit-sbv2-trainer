import asyncio
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Form, UploadFile, File, Depends, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import crud, worker, trainer
from app.config import settings
from app.database import Base, engine, get_db

# DB初期化
Base.metadata.create_all(bind=engine)
Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

# マイグレーション: 既存DBに mode カラムを追加（存在しない場合のみ）
with engine.connect() as _conn:
    try:
        _conn.execute(text("ALTER TABLE jobs ADD COLUMN mode VARCHAR(20) DEFAULT 'full'"))
        _conn.commit()
    except Exception:
        pass  # 既に存在する場合は無視


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker.start()
    yield
    worker.stop()


app = FastAPI(title="SBV2 Trainer", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")


# ── ジョブ一覧 ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index(request: Request, db: Session = Depends(get_db)):
    jobs = crud.get_jobs(db)
    docker_ok = trainer.ping()
    return templates.TemplateResponse("index.html", {
        "request": request,
        "jobs": jobs,
        "docker_ok": docker_ok,
    })


# ── 新規ジョブ作成フォーム ────────────────────────────────────────────────
@app.get("/jobs/new", response_class=HTMLResponse)
def new_job_form(request: Request, error: str = ""):
    return templates.TemplateResponse("new_job.html", {"request": request, "error": error})


@app.post("/jobs/new")
async def create_job(
    request: Request,
    model_name: str = Form(...),
    epochs: int = Form(300),
    batch_size: int = Form(2),
    mode: str = Form("full"),
    wav_files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    if not model_name.strip():
        raise HTTPException(status_code=400, detail="モデル名を入力してください")
    if not wav_files or wav_files[0].filename == "":
        raise HTTPException(status_code=400, detail="WAVファイルを選択してください")
    if mode not in ("full", "review"):
        mode = "full"

    # 同名のアクティブジョブが存在する場合は登録拒否（データ混在防止）
    existing = crud.get_active_job_by_model(db, model_name.strip())
    if existing:
        return RedirectResponse(
            f"/jobs/new?error={model_name.strip()} は現在 Job+%23{existing.id} で処理中です。完了後に登録してください。",
            status_code=303,
        )

    # DBにジョブ作成
    job = crud.create_job(
        db,
        model_name=model_name.strip(),
        wav_count=len(wav_files),
        epochs=epochs,
        batch_size=batch_size,
        mode=mode,
    )

    # WAVを一時保存
    upload_dir = Path(settings.UPLOAD_DIR) / str(job.id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    for wav in wav_files:
        dest = upload_dir / wav.filename
        with dest.open("wb") as f:
            shutil.copyfileobj(wav.file, f)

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
        "merge_enabled": bool(settings.MERGE_API_URL),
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
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


# ── ジョブ削除 ───────────────────────────────────────────────────────────────
@app.post("/jobs/{job_id}/delete")
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404)
    if job.status not in ("completed", "failed", "cancelled", "waiting_edit"):
        raise HTTPException(status_code=400, detail="実行中のジョブは削除できません")
    crud.delete_job(db, job)
    return RedirectResponse("/", status_code=303)


# ── AIVM変換ページ ────────────────────────────────────────────────────────────
@app.get("/convert", response_class=HTMLResponse)
def convert_page(request: Request):
    return templates.TemplateResponse("convert.html", {"request": request})


# ── ヘルスチェック ────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "docker": trainer.ping()}
