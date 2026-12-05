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

前提: ワーカーは1つだけ。起動時に「実行中」のジョブがあれば、前のワーカーが途中で
落ちたとみなして failed にする（途中からの自動再開はしない）。
"""
import logging
import re
import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

from pika.exceptions import AMQPError

from app import crud, mq, notifier, pipeline, remote, remote_job, trainer
from app.config import settings
from app.database import SessionLocal, init_db

log_ = logging.getLogger("worker")

WAITING_STATUSES = ("pending", "resuming")
RUNNING_STATUSES = (
    "uploading", "slicing", "transcribing",
    "preprocessing", "training", "evaluating", "merging",
)
# GPUコンテナ内で、これらが動いていれば別の処理が実行中とみなす
BUSY_PATTERN = re.compile(
    r"slice\.py|transcribe\.py|preprocess_all\.py|preprocess_text\.py|resample\.py|"
    r"bert_gen\.py|style_gen\.py|train_ms|speech_mos\.py|merge_models_usual"
)
# 取りこぼしを拾い直す間隔（秒）と、拾う対象の最低経過時間
RECONCILE_IDLE_SEC = 60
RECONCILE_MIN_AGE = timedelta(seconds=120)
GPU_RECHECK_SEC = 30


def _process_job(job_id: int, from_step: int = 1) -> None:
    """
    from_step=1 : pending ジョブ（アップロードから全工程実行）
    from_step=4 : resuming ジョブ（前処理から再開）
    """
    if settings.TRAIN_API_URL:
        remote_job.process(job_id, from_step)
        return
    db = SessionLocal()
    try:
        job = crud.get_job(db, job_id)
        if job is None:
            return

        def log(text: str) -> None:
            crud.append_log(db, job, text)

        # ────────────────────────────────────────────────
        # ステップ 1〜3: アップロード・スライス・文字起こし
        # ────────────────────────────────────────────────
        if from_step == 1:
            notifier.notify_started(job.id, job.model_name)
            upload_dir = Path(settings.UPLOAD_DIR) / str(job.id)

            # --- 1. ファイル転送 ---
            crud.update_status(db, job, "uploading")
            log("[step 1/6] WAVファイルをコンテナへ転送中...\n")
            wav_paths = list(upload_dir.glob("*.wav")) + list(upload_dir.glob("*.WAV"))
            if not wav_paths:
                raise RuntimeError("WAVファイルが見つかりません")
            trainer.upload_wavs(job.id, job.model_name, wav_paths)
            log(f"  → {len(wav_paths)} ファイル転送完了\n")

            # --- 2. VADスライス ---
            crud.update_status(db, job, "slicing")
            log("[step 2/6] VADスライス中...\n")
            code = pipeline.slice_audio(job.model_name, log)
            if code != 0:
                raise RuntimeError(f"slice_audio failed (exit {code})")

            # --- 3. Whisper文字起こし ---
            crud.update_status(db, job, "transcribing")
            log("[step 3/6] Whisper文字起こし中...\n")
            code = pipeline.transcribe(job.model_name, log)
            if code != 0:
                raise RuntimeError(f"transcribe failed (exit {code})")

            # review モードの場合: ここで一時停止
            if job.mode == "review":
                crud.update_status(db, job, "waiting_edit")
                log("\n[一時停止] 文字起こしが完了しました。\n")
                log("esd.list を確認・編集してから「学習を再開」ボタンを押してください。\n")
                return  # Workerはここで終了（DBにwating_editが残る）

        # ────────────────────────────────────────────────
        # ステップ 4〜6: 前処理・学習・評価
        # from_step=1: 全工程
        # from_step=4: 前処理から再開（esd.list確認後、または明示的指定）
        # from_step=5: 学習から再開（チェックポイントがあれば続きから）
        # ────────────────────────────────────────────────
        total_steps = 7 if (settings.MERGE_ENABLED and job.do_merge) else 6

        if from_step <= 4:
            if from_step == 4:
                log("\n[再開] esd.list の確認が完了しました。前処理から再開します。\n")

            # --- 4. 前処理 ---
            crud.update_status(db, job, "preprocessing")
            log(f"[step 4/{total_steps}] 前処理中 (epochs={job.epochs}, batch={job.batch_size})...\n")
            # SBV2 は /app/pretrained_jp_extra を参照するためコピーを確保
            pipeline.setup_pretrained_dir(log)
            code = pipeline.preprocess(job.model_name, job.epochs, job.batch_size, log)
            if code != 0:
                raise RuntimeError(f"preprocess failed (exit {code})")

        elif from_step == 5:
            # 前処理をスキップして学習から再開
            # SBV2 の train_ms_jp_extra.py は既存チェックポイントを自動ロードする
            log(f"[再開] 学習ステップから再開します（from_step=5）。\n"
                f"       既存チェックポイントがある場合は自動で続きから学習されます。\n\n")

        # --- 5. 学習 ---
        crud.update_status(db, job, "training")
        log(f"[step 5/{total_steps}] 学習中...\n")
        code = pipeline.train(job.model_name, log)
        if code != 0:
            raise RuntimeError(f"train failed (exit {code})")

        # --- 6. MOS評価 ---
        crud.update_status(db, job, "evaluating")
        log(f"[step 6/{total_steps}] MOS評価中...\n")
        mos = pipeline.evaluate_mos(job.model_name, log)
        if mos is not None:
            crud.set_mos(db, job, mos)
            log(f"  → MOS score: {mos:.4f}\n")

        # --- 7. モデルマージ（MERGE_ENABLED=True かつ job.do_merge=True の場合のみ） ---
        if settings.MERGE_ENABLED and job.do_merge:
            crud.update_status(db, job, "merging")
            log(f"[step 7/{total_steps}] モデルマージ中 ({job.gender})...\n")
            pipeline.merge(job.model_name, log, gender=job.gender)

        # --- 完了 ---
        pipeline.cleanup(job.model_name, log)
        crud.update_status(db, job, "completed")
        log("[done] 学習パイプライン完了\n")
        notifier.notify_completed(job.id, job.model_name, mos)

        # NOTE: SBV2サーバーの再起動は自動では行いません。
        # ナビの「Restart SBV2」ボタンから手動で実行してください。
        log("[info] モデル一覧を反映するには、ナビの「Restart SBV2」ボタンを押してください。\n")

    except Exception as e:
        err = traceback.format_exc()
        db2 = SessionLocal()
        try:
            job2 = crud.get_job(db2, job_id)
            if job2:
                crud.set_error(db2, job2, err)
                crud.update_status(db2, job2, "failed")
                notifier.notify_failed(job2.id, job2.model_name, str(e))
        finally:
            db2.close()
    finally:
        db.close()
        # アップロード一時ファイルを削除（from_step=1 のときのみ）
        if from_step == 1:
            import shutil
            upload_dir = Path(settings.UPLOAD_DIR) / str(job_id)
            if upload_dir.exists():
                shutil.rmtree(upload_dir, ignore_errors=True)


def _still_running_remotely(job) -> bool:
    """学習APIの方式では、ワーカーが落ちても GPU 側の実行は続くので、追いかけ直せる"""
    return bool(settings.TRAIN_API_URL and job.status in RUNNING_STATUSES and job.run_id)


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
    if settings.TRAIN_API_URL:
        try:
            return "GPUで別の処理が動いています" if remote.current_run() else None
        except Exception as e:
            return f"GPUサーバーを確認できません ({type(e).__name__})"
    try:
        client = trainer.get_client()
        top = trainer.get_container(client).top()
    except Exception as e:
        return f"GPUサーバーを確認できません ({type(e).__name__})"
    for row in top.get("Processes") or []:
        found = BUSY_PATTERN.search(" ".join(row))
        if found:
            return f"GPUで別の処理が動いています ({found.group(0)})"
    return None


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
        target=_process_job, args=(job_id, state[1]), name=f"job-{job_id}", daemon=True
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
