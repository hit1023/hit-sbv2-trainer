from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Docker (m-1 GPU server)
    DOCKER_HOST: str = "tcp://192.168.123.X:2375"
    DOCKER_CONTAINER: str = "mm-sbv2-sbv2-gpu-1"

    # Slack
    SLACK_WEBHOOK_URL: str = ""

    # App
    PORT: int = 19001
    UPLOAD_DIR: str = "/app/data/uploads"
    DB_PATH: str = "/app/data/jobs.db"

    # モデルマージ（任意）
    # True にすると学習後に gradio_tabs/merge.py をコンテナ内で直接実行してマージする
    # 外部サーバー不要。ベースモデルが /app/model_assets/ に存在すること。
    MERGE_ENABLED: bool = False
    MERGE_BASE_MALE: str = (                    # コンテナ内パス（/app/model_assets/ 以下）
        "jvnv-M2-jp/jvnv-M2-jp_e159_s17000.safetensors"
    )
    MERGE_BASE_FEMALE: str = (
        "Anneli/Anneli_e116_s32000.safetensors"
    )

    class Config:
        env_file = ".env"


settings = Settings()
