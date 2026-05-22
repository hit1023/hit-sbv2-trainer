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


def read_esd_list(model_name: str) -> str:
    """コンテナから Data/{model_name}/esd.list の内容を読み込む"""
    client = get_client()
    container = get_container(client)
    result = container.exec_run(
        ["cat", f"Data/{model_name}/esd.list"],
        workdir="/app",
    )
    return result.output.decode("utf-8", errors="replace")


def write_esd_list(model_name: str, content: str) -> None:
    """esd.list の内容をコンテナへ書き込む（上書き）"""
    buf = io.BytesIO()
    data = content.encode("utf-8")
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name="esd.list")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    client = get_client()
    container = get_container(client)
    container.put_archive(f"/app/Data/{model_name}", buf.getvalue())


def list_safetensors() -> list[str]:
    """
    コンテナ内 /app/model_assets/ にある .safetensors ファイルを列挙し、
    model_assets/ 以下の相対パスのソート済みリストを返す。
    """
    client = get_client()
    container = get_container(client)
    result = container.exec_run(
        ["find", "model_assets", "-name", "*.safetensors", "-type", "f"],
        workdir="/app",
    )
    output = result.output.decode("utf-8", errors="replace")
    paths = sorted(
        p.strip().removeprefix("model_assets/")
        for p in output.splitlines()
        if p.strip()
    )
    return paths


def restart_container() -> None:
    """
    SBV2 コンテナを再起動する。
    学習完了後に呼び出すことで Gradio のモデル一覧が最新状態に更新される。
    再起動は非同期ではなく同期（完了まで待つ）。
    """
    client = get_client()
    container = get_container(client)
    container.restart()


def ping() -> bool:
    """Docker TCP接続確認"""
    try:
        client = get_client()
        client.ping()
        return True
    except Exception:
        return False
