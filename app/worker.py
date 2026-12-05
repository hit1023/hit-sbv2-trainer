"""
学習ワーカー（RabbitMQ の受信側）。`python -m app.worker` で別コンテナとして動かす。

キューに流れるのはジョブ番号だけで、状態はすべてDBが正。
1件ずつ受け取り（prefetch=1）、処理が終わってから ack する。

ステータス遷移:
  [full mode]
    pending → uploading → slicing → transcribing → preprocessing → training → evaluating → [merging →] completed

  [review mode]
    pending → uploading → slicing → transcribing → waiting_edit
                                                         ↓ (ユーザーがesd.listを編集して再開)
                                                      resuming → preprocessing → training → evaluating → [merging →] completed

  ※ merging は MERGE_ENABLED=True の場合のみ実行

各工程は GPU サーバーの学習APIが実行し、ここは開始して状態とログを追う。

前提: ワーカーは1つだけ。ワーカーが落ちても GPU 側の実行は続くので、起動し直したら
追いかけ直す。実行番号が無いまま「実行中」のジョブは failed にする。
"""
import logging
import threading
import time
from datetime import datetime, timedelta

from pika.exceptions import AMQPError

from app import crud, mq, notifier, remote, remote_job
from app.config import settings
from app.database import SessionLocal, init_db

log_ = logging.getLogger("worker")

WAITING_STATUSES = ("pending", "resuming")
RUNNING_STATUSES = (
    "uploading", "slicing", "transcribing",
    "preprocessing", "training", "evaluating", "merging",
)
# 取りこぼしを拾い直す間隔（秒）と、拾う対象の最低経過時間
RECONCILE_IDLE_SEC = 60
RECONCILE_MIN_AGE = timedelta(seconds=120)
GPU_RECHECK_SEC = 30


def _still_running_remotely(job) -> bool:
    """ワーカーが落ちても GPU 側の実行は続くので、実行番号があれば追いかけ直せる"""
    return bool(job.status in RUNNING_STATUSES and job.run_id)


def recover_interrupted() -> None:
    """前のワーカーが処理中に落ちたジョブを failed にする"""
    db = SessionLocal()
    try:
        for job in crud.get_jobs(db, limit=1000):
            if job.status not in RUNNING_STATUSES or _still_running_remotely(job):
                continue
            step = job.status
            message = f"ワーカーが {step} の途中で停止しました。GPU側の処理が終わっているか確認してから再実行してください。"
            if step in ("uploading", "slicing", "transcribing"):
                message += " 前処理より前で止まったため、ジョブを登録し直してください。"
            crud.append_log(db, job, f"\n[中断] {message}\n")
            crud.set_error(db, job, message)
            crud.update_status(db, job, "failed")
            notifier.notify_failed(job.id, job.model_name, message)
            log_.warning("job %s was interrupted at %s", job.id, step)
    finally:
        db.close()


def republish_waiting(channel) -> None:
    """DBでは待ちなのにキューに無いジョブを積み直す（キューが空の時だけ）。

    万一重複して積んでも、受信側が状態を見て捨てるので害はない。
    """
    if channel.queue_declare(queue=settings.RABBITMQ_QUEUE, passive=True).method.message_count:
        return
    db = SessionLocal()
    try:
        limit = datetime.utcnow() - RECONCILE_MIN_AGE  # WAV保存中の新規ジョブは除く
        jobs = [
            j for j in crud.get_jobs(db, limit=1000)
            if (j.status in WAITING_STATUSES or _still_running_remotely(j)) and j.created_at < limit
        ]
        for job in sorted(jobs, key=lambda j: j.created_at):
            mq.publish(channel, job.id)
            log_.info("republished job %s", job.id)
    finally:
        db.close()


def gpu_busy_reason() -> str | None:
    """GPU側で処理を始められない理由。始められるなら None"""
    try:
        return "GPUで別の処理が動いています" if remote.current_run() else None
    except Exception as e:
        return f"GPUサーバーを確認できません ({type(e).__name__})"


def _job_state(job_id: int) -> tuple[str, int] | None:
    """処理待ちなら (状態, 開始ステップ)。対象外なら None"""
    db = SessionLocal()
    try:
        job = crud.get_job(db, job_id)
        if job is not None and _still_running_remotely(job):
            return job.status, 0  # 0 = 追いかけ直す
        if job is None or job.status not in WAITING_STATUSES:
            return None
        from_step = 1 if job.status == "pending" else (job.retry_from_step or 4)
        return job.status, from_step
    finally:
        db.close()


def _note(job_id: int, text: str) -> None:
    db = SessionLocal()
    try:
        job = crud.get_job(db, job_id)
        if job:
            crud.append_log(db, job, text)
    finally:
        db.close()


def handle_message(connection, job_id: int) -> None:
    """1件分の処理。戻ったら呼び出し側が ack する"""
    last_reason = None
    while True:
        state = _job_state(job_id)  # 待っている間のキャンセルもここで拾う
        if state is None:
            log_.info("skip job %s (not waiting)", job_id)
            return
        reason = None if state[1] == 0 else gpu_busy_reason()
        if reason is None:
            break
        if reason != last_reason:
            log_.info("job %s waits: %s", job_id, reason)
            _note(job_id, f"[queue] {reason}。空くまで待ちます。\n")
            last_reason = reason
        connection.sleep(GPU_RECHECK_SEC)  # 待つ間もハートビートは返る

    # 学習は何時間もかかるので別スレッドで実行し、
    # このスレッドは接続のハートビートに応え続ける（pika はスレッドセーフではない）
    thread = threading.Thread(
        target=remote_job.process, args=(job_id, state[1]), name=f"job-{job_id}", daemon=True
    )
    log_.info("start job %s (from_step=%s)", job_id, state[1])
    thread.start()
    try:
        while thread.is_alive():
            connection.process_data_events(time_limit=1)
    finally:
        # 接続が切れても、実行中のジョブが終わるまでは次を受け取らない
        thread.join()
    log_.info("finished job %s", job_id)


def consume() -> None:
    connection = mq.connect()
    try:
        channel = connection.channel()
        mq.declare(channel)
        channel.confirm_delivery()
        channel.basic_qos(prefetch_count=1)  # 同時に1件だけ受け取る
        recover_interrupted()
        republish_waiting(channel)
        log_.info("waiting for jobs on queue '%s'", settings.RABBITMQ_QUEUE)
        for method, _props, body in channel.consume(
            settings.RABBITMQ_QUEUE, inactivity_timeout=RECONCILE_IDLE_SEC
        ):
            if method is None:  # しばらく何も来ていない
                republish_waiting(channel)
                continue
            try:
                job_id = mq.decode(body)
            except (ValueError, KeyError, TypeError):
                log_.error("drop invalid message: %r", body[:200])
                channel.basic_ack(method.delivery_tag)
                continue
            handle_message(connection, job_id)
            channel.basic_ack(method.delivery_tag)
    finally:
        if connection.is_open:
            connection.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("pika").setLevel(logging.WARNING)
    init_db()
    while True:
        try:
            consume()
        except (AMQPError, OSError) as e:
            log_.warning("queue connection lost: %s. retry in 5s", type(e).__name__)
        except Exception:
            log_.exception("worker error. retry in 5s")
        time.sleep(5)


if __name__ == "__main__":
    main()
