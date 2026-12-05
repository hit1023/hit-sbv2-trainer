"""学習API を使う場合の、ジョブ1件の進め方。学習そのものは GPU サーバー側が実行する"""
import shutil
import time
import traceback
from pathlib import Path

from app import crud, notifier, remote
from app.config import settings
from app.database import SessionLocal

BUSY_WAIT_SEC = 30


def process(job_id: int, from_step: int) -> None:
    """
    from_step=1: WAV の受け渡しから / 4・5: 再開 / 0: 実行中の処理を見失わないよう追いかけ直す
    """
    db = SessionLocal()
    try:
        job = crud.get_job(db, job_id)
        if job is None:
            return
        if from_step:
            _start(db, job, from_step)
        run = remote.follow(job.run_id, job.run_log_offset or 0,
                            lambda info, text, offset: _record(db, job, info, text, offset))
        _finish(db, job, run)
    except Exception as e:
        err = traceback.format_exc()
        db.rollback()
        job = crud.get_job(db, job_id)
        if job:
            crud.set_error(db, job, err)
            crud.update_status(db, job, "failed")
            notifier.notify_failed(job.id, job.model_name, str(e))
    finally:
        db.close()


def _start(db, job, from_step: int) -> None:
    merging = bool(settings.MERGE_ENABLED and job.do_merge)
    if from_step == 1:
        notifier.notify_started(job.id, job.model_name)
        upload_dir = Path(settings.UPLOAD_DIR) / str(job.id)
        crud.update_status(db, job, "uploading")
        crud.append_log(db, job, "[step 1/%d] WAVファイルをGPUサーバーへ転送中...\n" % (7 if merging else 6))
        wav_paths = list(upload_dir.glob("*.wav")) + list(upload_dir.glob("*.WAV"))
        if not wav_paths:
            raise RuntimeError("WAVファイルが見つかりません")
        remote.upload_wavs(job.id, job.model_name, wav_paths)
        crud.append_log(db, job, f"  → {len(wav_paths)} ファイル転送完了\n")
        shutil.rmtree(upload_dir, ignore_errors=True)
    else:
        crud.update_status(db, job, "preprocessing" if from_step == 4 else "training")

    spec = {
        "id": remote.new_run_id(f"job{job.id}"),
        "model_name": job.model_name,
        "from_step": from_step,
        "epochs": job.epochs,
        "batch_size": job.batch_size,
        "review": job.mode == "review" and from_step == 1,
        "merge_base": None,
    }
    if merging:
        spec["merge_base"] = settings.MERGE_BASE_FEMALE if job.gender == "female" else settings.MERGE_BASE_MALE
    # 先に番号を残す。途中でワーカーが落ちても、同じ実行を追いかけ直せる
    job.run_id, job.run_log_offset = spec["id"], 0
    db.commit()
    while True:
        try:
            remote.start_run(spec)
            return
        except remote.Busy:
            crud.append_log(db, job, "[queue] GPUで別の処理が動いています。空くまで待ちます。\n")
            time.sleep(BUSY_WAIT_SEC)


def _record(db, job, run: dict, text: str, offset: int) -> None:
    """ログと読んだ位置は同時に保存する（再接続で重複しないように）"""
    job.logs = (job.logs or "") + text
    job.run_log_offset = offset
    db.commit()
    if run.get("step") and run["step"] != job.status:
        crud.update_status(db, job, run["step"])


def _finish(db, job, run: dict) -> None:
    if run["state"] == "waiting_edit":
        crud.update_status(db, job, "waiting_edit")
    elif run["state"] == "succeeded":
        if run["mos"] is not None:
            crud.set_mos(db, job, run["mos"])
        crud.update_status(db, job, "completed")
        crud.append_log(db, job, "[info] モデル一覧を反映するには、GPUサーバーでSBV2を再起動してください。\n")
        notifier.notify_completed(job.id, job.model_name, run["mos"])
    elif run["state"] == "canceled":
        crud.update_status(db, job, "cancelled")
    else:
        message = run["error"] or "学習に失敗しました"
        crud.set_error(db, job, message)
        crud.update_status(db, job, "failed")
        notifier.notify_failed(job.id, job.model_name, message)
