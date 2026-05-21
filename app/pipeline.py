"""
学習パイプライン各ステップ。
各ステップは trainer.exec_stream() を呼び、ログをcallbackで返す。
"""
from typing import Callable

from app import trainer


LogCallback = Callable[[str], None]


def slice_audio(model_name: str, log: LogCallback) -> int:
    """Silero VAD でスライス（2〜12秒）"""
    cmd = [
        "python", "-c",
        f"""
import sys
sys.path.insert(0, '/app')
from slice import slice_audio
slice_audio(
    model_name='{model_name}',
    min_sec=2, max_sec=12,
    input_dir='/app/Data/{model_name}/raw',
    output_dir='/app/Data/{model_name}/raw',
)
print('slice done')
"""
    ]
    gen = trainer.exec_stream(cmd)
    exit_code = 0
    try:
        while True:
            chunk = next(gen)
            log(chunk)
    except StopIteration as e:
        exit_code = e.value if e.value is not None else 0
    return exit_code


def transcribe(model_name: str, log: LogCallback) -> int:
    """Whisper で文字起こし"""
    cmd = [
        "python", "-c",
        f"""
import sys
sys.path.insert(0, '/app')
from transcribe import transcribe
transcribe(
    model_name='{model_name}',
    whisper_model='small',
    use_extra_info=False,
)
print('transcribe done')
"""
    ]
    gen = trainer.exec_stream(cmd)
    exit_code = 0
    try:
        while True:
            chunk = next(gen)
            log(chunk)
    except StopIteration as e:
        exit_code = e.value if e.value is not None else 0
    return exit_code


def preprocess(model_name: str, log: LogCallback) -> int:
    """preprocess_all() で前処理（特徴量抽出）"""
    cmd = [
        "python", "-c",
        f"""
import sys
sys.path.insert(0, '/app')
from preprocess import preprocess_all
preprocess_all(
    model_name='{model_name}',
    use_jp_extra=True,
    num_processes=2,
)
print('preprocess done')
"""
    ]
    gen = trainer.exec_stream(cmd)
    exit_code = 0
    try:
        while True:
            chunk = next(gen)
            log(chunk)
    except StopIteration as e:
        exit_code = e.value if e.value is not None else 0
    return exit_code


def train(model_name: str, epochs: int, batch_size: int, log: LogCallback) -> int:
    """JP Extra モデルで学習"""
    cmd = [
        "python", "train_ms_jp_extra.py",
        "--model_name", model_name,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
    ]
    gen = trainer.exec_stream(cmd)
    exit_code = 0
    try:
        while True:
            chunk = next(gen)
            log(chunk)
    except StopIteration as e:
        exit_code = e.value if e.value is not None else 0
    return exit_code


def evaluate_mos(model_name: str, log: LogCallback) -> float | None:
    """speech_mos.py で MOS スコア評価"""
    scores: list[float] = []

    cmd = [
        "python", "-c",
        f"""
import sys
sys.path.insert(0, '/app')
from speech_mos import calc_mos
score = calc_mos(model_name='{model_name}')
print(f'MOS_SCORE={{score:.4f}}')
"""
    ]
    gen = trainer.exec_stream(cmd)
    try:
        while True:
            chunk = next(gen)
            log(chunk)
            for line in chunk.splitlines():
                if line.startswith("MOS_SCORE="):
                    try:
                        scores.append(float(line.split("=")[1]))
                    except ValueError:
                        pass
    except StopIteration:
        pass

    return scores[-1] if scores else None


def cleanup(model_name: str, log: LogCallback) -> None:
    """学習に使った一時データをクリーンアップ"""
    cmd = ["rm", "-rf", f"/app/Data/{model_name}/raw"]
    gen = trainer.exec_stream(cmd)
    try:
        while True:
            log(next(gen))
    except StopIteration:
        pass
    log(f"[cleanup] /app/Data/{model_name}/raw を削除しました\n")
