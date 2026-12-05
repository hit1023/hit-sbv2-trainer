import time

from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from app.config import settings

engine = create_engine(
    f"sqlite:///{settings.DB_PATH}",
    # web と worker の2プロセスが同じDBを書くので、ロック待ちを長めにする
    connect_args={"check_same_thread": False, "timeout": 30},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    """テーブル作成と、不足カラムの追加"""
    from app import models  # noqa: F401  (Base にモデルを登録する)

    # 画面とワーカーが同時に初回起動すると、テーブル作成が重なることがある
    for attempt in range(5):
        try:
            Base.metadata.create_all(bind=engine)
            break
        except OperationalError:
            if attempt == 4:
                raise
            time.sleep(1)
    with engine.connect() as conn:
        for sql in [
            "ALTER TABLE jobs ADD COLUMN mode VARCHAR(20) DEFAULT 'full'",
            "ALTER TABLE jobs ADD COLUMN do_merge BOOLEAN DEFAULT 1",
            "ALTER TABLE jobs ADD COLUMN gender VARCHAR(10) DEFAULT 'female'",
            "ALTER TABLE jobs ADD COLUMN retry_from_step INTEGER",
            "ALTER TABLE jobs ADD COLUMN run_id VARCHAR(64)",
            "ALTER TABLE jobs ADD COLUMN run_log_offset INTEGER",
        ]:
            try:
                conn.execute(text(sql))
                conn.commit()
            except Exception:
                pass  # 既に存在する場合は無視


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
