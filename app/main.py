import asyncio
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Form, UploadFile, File, Depends, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app import crud, worker, trainer
from app.config import settings
from app.database import Base, engine, get_db

# DB初期化
Base.metadata.create_all(bind=engine)
Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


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
def new_job_form(request: Request):
    return templates.TemplateResponse("new_job.html", {"request": request})


@app.post("/jobs/new")
async def create_job(
    request: Request,
    model_name: str = Form(...),
    epochs: int = Form(300),
    batch_size: int = Form(2),
    wav_files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    if not model_name.strip():
        raise HTTPException(status_code=400, detail="モデル名を入力してください")
    if not wav_files or wav_files[0].filename == "":
        raise HTTPException(status_code=400, detail="WAVファイルを選択してください")

    # DBにジョブ作成
    job = crud.create_job(
        db,
        model_name=model_name.strip(),
        wav_count=len(wav_files),
        epochs=epochs,
        batch_size=batch_size,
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

            if job.status in ("completed", "failed", "cancelled"):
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


# ── AIVM変換ページ ────────────────────────────────────────────────────────────
@app.get("/convert", response_class=HTMLResponse)
def convert_page(request: Request):
    return templates.TemplateResponse("convert.html", {"request": request})


# ── ヘルスチェック ────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "docker": trainer.ping()}
