"""画面のキュー表示用の集計。件数は RabbitMQ の管理API、ジョブの中身はDBから取る。"""
import httpx
from sqlalchemy.orm import Session

from app import crud
from app.config import settings
from app.worker import RUNNING_STATUSES, WAITING_STATUSES


async def _broker() -> dict:
    url = (f"http://{settings.RABBITMQ_HOST}:{settings.RABBITMQ_API_PORT}"
           f"/api/queues/%2F/{settings.RABBITMQ_QUEUE}")
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            res = await client.get(url, auth=(settings.RABBITMQ_USER, settings.RABBITMQ_PASSWORD))
        if res.status_code == 404:  # ワーカーが一度もつないでいない
            data = {}
        else:
            res.raise_for_status()
            data = res.json()
    except (httpx.HTTPError, ValueError):
        return {"online": False, "ready": 0, "unacked": 0, "consumers": 0}
    return {
        "online": True,
        "ready": data.get("messages_ready", 0),
        "unacked": data.get("messages_unacknowledged", 0),
        "consumers": data.get("consumers", 0),
    }


def _jobs(db: Session) -> dict:
    jobs = sorted(crud.get_jobs(db, limit=1000), key=lambda j: j.created_at)

    def pick(statuses):
        return [{"id": j.id, "name": j.model_name, "status": j.status}
                for j in jobs if j.status in statuses]

    done = pick(("completed",))
    return {
        "done": len(done),
        "last_done": done[-1] if done else None,
        "running": pick(RUNNING_STATUSES),
        "waiting": pick(WAITING_STATUSES),
        "editing": pick(("waiting_edit",)),
    }


async def snapshot(db: Session) -> dict:
    return {**await _broker(), **_jobs(db)}
