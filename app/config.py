from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # SBV2 コンテナが動いている Docker (GPU server)
    DOCKER_HOST: str = "ssh://user@gpu-server"
    DOCKER_CONTAINER: str = "mm-sbv2-sbv2-gpu-1"

    # 学習API（gpu-api/、推奨）。設定すると Docker の直接操作は使わず、DOCKER_HOST は不要
    TRAIN_API_URL: str = ""                     # 例: http://gpu-server:18010
    TRAIN_API_KEY: str = ""

    # RabbitMQ（学習ジョブのキュー）
    RABBITMQ_HOST: str = "rabbitmq"
    RABBITMQ_PORT: int = 5672
    RABBITMQ_USER: str = "sbv2"
    RABBITMQ_PASSWORD: str = ""
    RABBITMQ_QUEUE: str = "train_jobs"
    RABBITMQ_API_PORT: int = 15672   # 管理API（コンテナ内のポート）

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

    # AIVM変換API（任意）: https://github.com/hit1023/hit-sbv2-to-aivm-api
    # 設定すると「AIVM」画面はこのアプリ経由で変換APIを呼ぶ（ブラウザ側の設定は不要）
    AIVM_API_URL: str = ""                      # 例: http://gpu-server:8080
    AIVM_API_KEY: str = ""

    class Config:
        env_file = ".env"
        extra = "ignore"  # compose 専用の項目(RABBITMQ_UI_PORT 等)が .env にあってもよい


settings = Settings()
