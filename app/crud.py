from datetime import datetime
from sqlalchemy.orm import Session

from app.models import Job


def create_job(db: Session, model_name: str, wav_count: int,
               epochs: int = 300, batch_size: int = 2,
               mode: str = "full", do_merge: bool = True,
               pretrained_model: str | None = None,
               gender: str = "female") -> Job:
    job = Job(
        model_name=model_name,
        wav_count=wav_count,
        epochs=epochs,
        batch_size=batch_size,
        mode=mode,
        do_merge=do_merge,
        pretrained_model=pretrained_model or None,
        gender=gender,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_job(db: Session, job_id: int) -> Job | None:
    return db.get(Job, job_id)


def get_jobs(db: Session, limit: int = 100) -> list[Job]:
    return db.query(Job).order_by(Job.created_at.desc()).limit(limit).all()


# 実行中・待機中とみなすステータス（この状態のジョブと同名ジョブは登録不可）
ACTIVE_STATUSES = (
    "pending", "uploading", "slicing", "transcribing",
    "waiting_edit", "resuming", "preprocessing", "training", "evaluating", "merging",
)


def get_active_job_by_model(db: Session, model_name: str) -> Job | None:
    """同名のアクティブジョブが存在するか確認"""
    return (
        db.query(Job)
        .filter(Job.model_name == model_name, Job.status.in_(ACTIVE_STATUSES))
        .first()
    )


def update_status(db: Session, job: Job, status: str) -> Job:
    job.status = status
    if status not in ("pending", "completed", "failed", "cancelled") and job.started_at is None:
        job.started_at = datetime.utcnow()
    if status in ("completed", "failed", "cancelled"):
        job.completed_at = datetime.utcnow()
    db.commit()
    db.refresh(job)
    return job


def append_log(db: Session, job: Job, text: str) -> None:
    job.logs = (job.logs or "") + text
    db.commit()


def set_error(db: Session, job: Job, error: str) -> None:
    job.error = error
    db.commit()


def set_mos(db: Session, job: Job, score: float) -> None:
    job.mos_score = score
    db.commit()


def cancel_job(db: Session, job: Job) -> Job:
    if job.status in ("pending", "waiting_edit"):
        job.status = "cancelled"
        job.completed_at = datetime.utcnow()
        db.commit()
        db.refresh(job)
    return job


def resume_job(db: Session, job: Job) -> Job:
    """waiting_edit → resuming に遷移（Workerが前処理から再開する）"""
    if job.status == "waiting_edit":
        job.status = "resuming"
        job.retry_from_step = 4  # 前処理から再開
        db.commit()
        db.refresh(job)
    return job


def retry_job(db: Session, job: Job, from_step: int) -> Job:
    """failed ジョブを resuming に遷移し、指定ステップから再実行する。
    from_step=4: 前処理から再実行（bert/style生成 + 学習）
    from_step=5: 学習から再実行（チェックポイントがあれば続きから）
    """
    if job.status == "failed":
        job.status = "resuming"
        job.retry_from_step = from_step
        job.error = ""
        job.completed_at = None
        job.mos_score = None
        job.logs = (job.logs or "") + f"\n\n{'─' * 60}\n[再実行] from_step={from_step} で再開します\n{'─' * 60}\n"
        db.commit()
        db.refresh(job)
    return job


def delete_job(db: Session, job: Job) -> None:
    """ジョブをDBから削除（完了・失敗・キャンセル済みのみ）"""
    db.delete(job)
    db.commit()
