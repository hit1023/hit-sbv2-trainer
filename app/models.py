from datetime import datetime
from sqlalchemy import Integer, String, Text, Float, DateTime, Boolean
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="pending")
    # pending / uploading / slicing / transcribing / preprocessing
    # training / evaluating / completed / failed / cancelled

    logs: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[str] = mapped_column(Text, default="")
    mos_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    wav_count: Mapped[int] = mapped_column(Integer, default=0)
    epochs: Mapped[int] = mapped_column(Integer, default=300)
    batch_size: Mapped[int] = mapped_column(Integer, default=2)
    mode: Mapped[str] = mapped_column(String(20), default="full")
    # mode: "full" = 一気通貫 / "review" = 文字起こし後にesd.listを確認・編集
    do_merge: Mapped[bool] = mapped_column(Boolean, default=True)
    gender: Mapped[str] = mapped_column(String(10), default="female")
    # gender: "male" / "female" — マージ時のベースモデル選択とファイル名に使用

    retry_from_step: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # retry_from_step: resuming 遷移時に Worker がどのステップから再開するかを指定
    # 4=前処理から / 5=学習から（チェックポイントがあれば続きから）

    # 学習APIの実行番号と、読み終えたログの位置
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    run_log_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
