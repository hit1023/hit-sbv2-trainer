"""
学習パイプライン各ステップ。
SBV2の各スクリプトをCLIとして exec_stream() で呼び出す。
"""
from typing import Callable

from app import trainer

LogCallback = Callable[[str], None]


def _run(cmd: list[str], log: LogCallback) -> int:
    """exec_stream を消費してログを流し、exit_code を返す"""
    gen = trainer.exec_stream(cmd)
    try:
        while True:
            log(next(gen))
    except StopIteration as e:
        return e.value if e.value is not None else 0


def slice_audio(model_name: str, log: LogCallback) -> int:
    """Silero VAD でスライス（inputs/ → raw/）"""
    return _run([
        "python", "slice.py",
        "--model_name", model_name,
        "--input_dir", f"/app/Data/{model_name}/inputs",
        "--min_sec", "2",
        "--max_sec", "12",
    ], log)


def transcribe(model_name: str, log: LogCallback) -> int:
    """Whisper で文字起こし（raw/ のファイルを対象）"""
    return _run([
        "python", "transcribe.py",
        "--model_name", model_name,
        "--model", "small",
        "--language", "ja",
        "--device", "cpu",       # exec経由ではCUDAが見えないためCPU使用
        "--compute_type", "int8",
    ], log)


def setup_pretrained_dir(log: LogCallback) -> int:
    """
    SBV2 は /app/pretrained_jp_extra を参照するが、
    docker-compose では model_assets/:ro でマウントされているため、
    /app/pretrained_jp_extra が存在しない場合にコピーする。
    """
    return _run([
        "bash", "-c",
        "[ -d pretrained_jp_extra ] && echo 'pretrained_jp_extra already exists' "
        "|| (cp -r model_assets/pretrained_jp_extra pretrained_jp_extra "
        "&& echo 'pretrained_jp_extra copied OK')",
    ], log)


def preprocess(model_name: str, epochs: int, batch_size: int, log: LogCallback) -> int:
    """前処理＋学習設定ファイル生成（config.json）"""
    return _run([
        "python", "preprocess_all.py",
        "--model_name", model_name,
        "--batch_size", str(batch_size),
        "--epochs", str(epochs),
        "--use_jp_extra",
    ], log)


def train(model_name: str, log: LogCallback) -> int:
    """JP Extra モデルで学習（config は preprocess_all が生成済み）"""
    # -m には Data/{model_name} を渡す（wavs を Data/{model_name}/wavs で探すため）
    return _run([
        "python", "train_ms_jp_extra.py",
        "-m", f"Data/{model_name}",
        "-c", f"Data/{model_name}/config.json",
    ], log)


def evaluate_mos(model_name: str, log: LogCallback) -> float | None:
    """speech_mos.py で MOS スコア評価"""
    scores: list[float] = []

    def log_and_capture(chunk: str) -> None:
        log(chunk)
        for line in chunk.splitlines():
            if "MOS_SCORE=" in line:
                try:
                    scores.append(float(line.split("MOS_SCORE=")[1].strip()))
                except ValueError:
                    pass

    _run([
        "python", "speech_mos.py",
        "--model_name", model_name,
        "--device", "cuda",
    ], log_and_capture)

    return scores[-1] if scores else None


def cleanup(model_name: str, log: LogCallback) -> None:
    """学習に使った inputs/ をクリーンアップ"""
    _run(["rm", "-rf", f"/app/Data/{model_name}/inputs"], log)
    log(f"[cleanup] /app/Data/{model_name}/inputs を削除しました\n")
