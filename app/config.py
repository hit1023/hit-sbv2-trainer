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

    # モデルマージ（任意: 未設定の場合はマージステップをスキップ）
    # api_merge_server.py が m-1 上で起動している必要あり
    MERGE_API_URL: str = ""                     # 例: http://192.168.123.45:30011
    MERGE_MODELS_DIR: str = ""                  # m-1 ホスト上の model_assets パス
                                                # 例: /home/hit/docker/mm-sbv2/model_assets
    MERGE_BASE_MALE: str = (                    # 男性ベースモデル（merge API から見た相対 or 絶対パス）
        "model_assets/jvnv-M2-jp/jvnv-M2-jp_e159_s17000.safetensors"
    )
    MERGE_BASE_FEMALE: str = (                  # 女性ベースモデル
        "model_assets/Anneli/Anneli_e116_s32000.safetensors"
    )

    class Config:
        env_file = ".env"


settings = Settings()
