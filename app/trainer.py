"""
Docker TCP API wrapper for communicating with the mm-sbv2 container on the GPU server.
"""
import io
import tarfile
from pathlib import Path
from typing import Generator

import docker

from app.config import settings


def get_client() -> docker.DockerClient:
    # ssh://user@host の場合は ssh バイナリ経由で接続（TCP 2375 を開けずに済む）
    return docker.DockerClient(
        base_url=settings.DOCKER_HOST,
        use_ssh_client=settings.DOCKER_HOST.startswith("ssh://"),
    )


def get_container(client: docker.DockerClient):
    return client.containers.get(settings.DOCKER_CONTAINER)


def upload_wavs(job_id: int, model_name: str, wav_paths: list[Path]) -> None:
    """WAVファイルをSBV2コンテナの /app/Data/{model}/raw/ へ転送"""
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

    404 Not Found は「コンテナが exec 実行中に再起動された」ことを意味する。
    ストリーミング中の接続切断と exec_inspect の 404 を両方ハンドルする。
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

    try:
        for chunk in output:
            yield chunk.decode(errors="replace")
    except Exception as e:
        # ストリーミング中にコンテナが再起動されると接続が切れる
        yield f"\n[exec_stream] ストリーミング中断: {e}\n"
        return -1

    try:
        inspect = client.api.exec_inspect(exec_id["Id"])
        return inspect.get("ExitCode", -1)
    except docker.errors.NotFound:
        # exec_id が無効 = コンテナがストリーミング後に再起動された
        yield "\n[exec_stream] exec_inspect 404: コンテナが再起動された可能性があります\n"
        return -1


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


def list_safetensors_with_meta() -> list[dict]:
    """
    model_assets/ 内の .safetensors ファイルをサイズ情報付きで返す。
    戻り値: [{"path": "dir/file.safetensors", "dir": "dir", "name": "file.safetensors", "size": 123456}, ...]
    """
    import json as _json
    client = get_client()
    container = get_container(client)
    script = (
        "import os, json\n"
        "base='model_assets'\n"
        "out=[]\n"
        "if os.path.isdir(base):\n"
        " for d in sorted(os.listdir(base)):\n"
        "  dp=os.path.join(base,d)\n"
        "  if not os.path.isdir(dp): continue\n"
        "  for f in sorted(os.listdir(dp)):\n"
        "   if not f.endswith('.safetensors'): continue\n"
        "   fp=os.path.join(dp,f)\n"
        "   try: sz=os.path.getsize(fp)\n"
        "   except: sz=0\n"
        "   out.append({'path':d+'/'+f,'dir':d,'name':f,'size':sz})\n"
        "print(json.dumps(out))\n"
    )
    result = container.exec_run(["python3", "-c", script], workdir="/app")
    return _json.loads(result.output.decode(errors="replace"))


def create_model_zip(dir_name: str) -> str:
    """
    model_assets/{dir_name}/ 内の全ファイルをコンテナ内でZIP化し、
    一時ファイルのパスを返す。呼び出し後は stream_zip_file() でストリーミングする。
    ZIP_STORED（無圧縮）を使用: safetensors/npy はすでにバイナリで圧縮効果が薄く、
    CPU負荷と時間を節約するため。
    """
    client = get_client()
    container = get_container(client)
    zip_path = f"/tmp/mm_dl_{dir_name}.zip"
    script = (
        "import zipfile, os\n"
        f"src = '/app/model_assets/{dir_name}'\n"
        f"out = '{zip_path}'\n"
        "with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:\n"
        "    for f in sorted(os.listdir(src)):\n"
        "        fp = os.path.join(src, f)\n"
        "        if os.path.isfile(fp):\n"
        "            z.write(fp, f)\n"
        "print('zip_done')\n"
    )
    result = container.exec_run(["python3", "-c", script])
    if result.exit_code != 0:
        raise RuntimeError(result.output.decode(errors="replace"))
    return zip_path


def stream_zip_file(zip_path: str):
    """
    コンテナ内の zip_path をストリーミングし、完了後に削除するジェネレータ。
    create_model_zip() の戻り値を渡す。
    """
    client = get_client()
    container = get_container(client)
    try:
        result = container.exec_run(
            ["cat", zip_path],
            stream=True,
            demux=False,
        )
        for chunk in result.output:
            yield chunk
    finally:
        container.exec_run(["rm", "-f", zip_path])


def delete_model_file(rel_path: str) -> None:
    """
    model_assets/{rel_path} をホスト側から削除する。

    mm-sbv2 コンテナは model_assets を :ro でマウントしているため、
    コンテナ内で rm を実行しても overlay whiteout が作られるだけで
    ホストの実ファイルは削除されない（rm は exit_code=0 を返すが消えていない）。
    そのため、同じホストパスを :rw でマウントした Alpine 一時コンテナ経由で削除する。
    マウントが :rw の場合は従来通りコンテナ内で直接削除する。
    """
    client = get_client()
    container = get_container(client)

    # model_assets のホストパスとマウントモードを取得
    host_path: str | None = None
    is_rw = False
    for m in container.attrs.get("Mounts", []):
        if m.get("Destination", "").rstrip("/") == "/app/model_assets":
            host_path = m.get("Source")
            is_rw = bool(m.get("RW", False))
            break

    if is_rw or host_path is None:
        # :rw マウントまたはマウント情報不明 → コンテナ内で直接 rm
        result = container.exec_run(
            ["rm", "-f", f"/app/model_assets/{rel_path}"],
            workdir="/app",
        )
        if result.exit_code != 0:
            raise RuntimeError(result.output.decode(errors="replace"))
    else:
        # :ro マウント → Alpine 一時コンテナで :rw マウントして削除
        # （overlay whiteout を回避してホスト実ファイルを直接削除）
        client.containers.run(
            "alpine",
            command=["rm", "-f", f"/mnt/{rel_path}"],
            volumes={host_path: {"bind": "/mnt", "mode": "rw"}},
            remove=True,
        )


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
