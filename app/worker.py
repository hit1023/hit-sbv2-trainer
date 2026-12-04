"""
バックグラウンドWorkerスレッド。
5秒ごとにDBをポーリングし、pending / resuming ジョブを1件ずつ処理する。

ステータス遷移:
  [full mode]
    pending → uploading → slicing → transcribing → preprocessing → training → evaluating → [merging →] completed

  [review mode]
    pending → uploading → slicing → transcribing → waiting_edit
                                                         ↓ (ユーザーがesd.listを編集して再開)
                                                      resuming → preprocessing → training → evaluating → [merging →] completed

  ※ merging は MERGE_ENABLED=True の場合のみ実行
"""
import threading
import time
import traceback
from pathlib import Path

from app import crud, notifier, pipeline, trainer
from app.config import settings
from app.database import SessionLocal

_stop_event = threading.Event()


def _process_job(job_id: int, from_step: int = 1) -> None:
    """
    from_step=1 : pending ジョブ（アップロードから全工程実行）
    from_step=4 : resuming ジョブ（前処理から再開）
    """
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
        hf_offline = False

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

            # --- 4.5. カスタムベースモデルのセットアップ（指定時のみ） ---
            if job.pretrained_model:
                log(f"\n[pretrained] カスタムベースモデルをセットアップ中: {job.pretrained_model}\n")
                code = pipeline.setup_custom_pretrained_g(job.model_name, job.pretrained_model, log)
                if code != 0:
                    raise RuntimeError(f"setup_custom_pretrained_g failed (exit {code})")
                log("[pretrained] セットアップ完了。HF_HUB_OFFLINE=1 で学習を開始します。\n\n")
                hf_offline = True

        elif from_step == 5:
            # 前処理をスキップして学習から再開
            # SBV2 の train_ms_jp_extra.py は既存チェックポイントを自動ロードする
            hf_offline = bool(job.pretrained_model)
            log(f"[再開] 学習ステップから再開します（from_step=5）。\n"
                f"       既存チェックポイントがある場合は自動で続きから学習されます。\n\n")

        # --- 5. 学習 ---
        crud.update_status(db, job, "training")
        log(f"[step 5/{total_steps}] 学習中...\n")
        code = pipeline.train(job.model_name, log, hf_offline=hf_offline)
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


def _worker_loop() -> None:
    while not _stop_event.is_set():
        db = SessionLocal()
        try:
            jobs = crud.get_jobs(db, limit=1000)
            # pending（新規ジョブ）と resuming（esd.list確認後の再開）を対象にする
            candidates = sorted(
                [j for j in jobs if j.status in ("pending", "resuming")],
                key=lambda j: j.created_at,  # 古い順に処理
            )
            if candidates:
                job = candidates[0]
                if job.status == "pending":
                    from_step = 1
                else:
                    # resuming: retry_from_step が設定されていればそれを使用、なければ 4
                    from_step = job.retry_from_step or 4
                _process_job(job.id, from_step=from_step)
        except Exception:
            pass
        finally:
            db.close()
        _stop_event.wait(timeout=5)


def start() -> threading.Thread:
    t = threading.Thread(target=_worker_loop, daemon=True, name="sbv2-worker")
    t.start()
    return t


def stop() -> None:
    _stop_event.set()
