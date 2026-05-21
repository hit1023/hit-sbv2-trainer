import httpx

from app.config import settings


def _send(text: str) -> None:
    if not settings.SLACK_WEBHOOK_URL:
        return
    try:
        httpx.post(
            settings.SLACK_WEBHOOK_URL,
            json={"text": text},
            timeout=10,
        )
    except Exception:
        pass  # 通知失敗は無視


def notify_started(job_id: int, model_name: str) -> None:
    _send(f":rocket: *学習開始* | Job #{job_id} `{model_name}`")


def notify_completed(job_id: int, model_name: str, mos: float | None) -> None:
    mos_str = f"{mos:.3f}" if mos is not None else "N/A"
    _send(f":white_check_mark: *学習完了* | Job #{job_id} `{model_name}` | MOS: {mos_str}")


def notify_failed(job_id: int, model_name: str, error: str) -> None:
    _send(f":x: *学習失敗* | Job #{job_id} `{model_name}`\n```{error[:500]}```")
