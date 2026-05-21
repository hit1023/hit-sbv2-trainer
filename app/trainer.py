"""
Docker TCP API wrapper for communicating with the mm-sbv2 container on m-1.
"""
import io
import tarfile
from pathlib import Path
from typing import Generator

import docker

from app.config import settings


def get_client() -> docker.DockerClient:
    return docker.DockerClient(base_url=settings.DOCKER_HOST)


def get_container(client: docker.DockerClient):
    return client.containers.get(settings.DOCKER_CONTAINER)


def upload_wavs(job_id: int, model_name: str, wav_paths: list[Path]) -> None:
    """WAVファイルをm-1コンテナの /app/Data/{model}/raw/ へ転送"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for wav_path in wav_paths:
            tar.add(wav_path, arcname=wav_path.name)
    buf.seek(0)

    client = get_client()
    container = get_container(client)
    dest = f"/app/Data/{model_name}/inputs"
    container.exec_run(f"mkdir -p {dest}")
    container.put_archive(dest, buf)


def exec_stream(cmd: list[str]) -> Generator[str, None, int]:
    """
    コンテナ内でコマンドを実行し、出力をストリーミングで yield する。
    最後に exit_code を return する。
    """
    client = get_client()
    container = get_container(client)

    exec_id = client.api.exec_create(
        container.id,
        cmd=cmd,
        stdout=True,
        stderr=True,
        environment=["CUDA_VISIBLE_DEVICES=0"],
        workdir="/app",
    )
    output = client.api.exec_start(exec_id["Id"], stream=True)

    for chunk in output:
        yield chunk.decode(errors="replace")

    inspect = client.api.exec_inspect(exec_id["Id"])
    return inspect.get("ExitCode", -1)


def ping() -> bool:
    """Docker TCP接続確認"""
    try:
        client = get_client()
        client.ping()
        return True
    except Exception:
        return False
