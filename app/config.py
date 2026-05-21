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

    class Config:
        env_file = ".env"


settings = Settings()
