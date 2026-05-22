"""
学習パイプライン各ステップ。
SBV2の各スクリプトをCLIとして exec_stream() で呼び出す。
"""
import re
from datetime import datetime
from pathlib import Path
from typing import Callable

import httpx

from app import trainer
from app.config import settings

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


# ── マージ設定 ────────────────────────────────────────────────────────────────
# ノートブック (sbv2-bulk.ipynb) と同じ3パターン
_MERGE_PARAM_SETS = [
    {"voice_weight": 0.1, "pitch_weight": 0.0, "style_weight": 0.1, "tempo_weight": 0.0},
    {"voice_weight": 0.2, "pitch_weight": 0.0, "style_weight": 0.1, "tempo_weight": 0.1},
    {"voice_weight": 0.2, "pitch_weight": 0.1, "style_weight": 0.2, "tempo_weight": 0.2},
]


def _find_latest_safetensors_host_path(model_name: str, log: LogCallback) -> str | None:
    """
    コンテナ内の model_assets/{model_name}/ から最新の safetensors を探し、
    m-1 ホスト上の絶対パスに変換して返す。
    """
    client = trainer.get_client()
    container = trainer.get_container(client)
    result = container.exec_run(
        [
            "python3", "-c",
            f"""
import re, os, sys
path = 'model_assets/{model_name}'
if not os.path.isdir(path):
    sys.exit(1)
max_s = -1
best = None
for f in os.listdir(path):
    if f.endswith('.safetensors'):
        m = re.search(r'_e\\d+_s(\\d+)', f)
        if m and int(m.group(1)) > max_s:
            max_s = int(m.group(1))
            best = f
print(best if best else '', end='')
""",
        ],
        workdir="/app",
    )
    filename = result.output.decode(errors="replace").strip()
    if not filename:
        log("  [merge] safetensors ファイルが見つかりませんでした\n")
        return None

    # コンテナ内: model_assets/{model_name}/{filename}
    # ホスト:     {MERGE_MODELS_DIR}/{model_name}/{filename}
    host_path = str(Path(settings.MERGE_MODELS_DIR) / model_name / filename)
    return host_path


def merge(model_name: str, log: LogCallback) -> bool:
    """
    学習済みモデルをベースモデルとマージして3パターン生成する。
    MERGE_API_URL / MERGE_MODELS_DIR が未設定の場合はスキップ。
    """
    if not settings.MERGE_API_URL or not settings.MERGE_MODELS_DIR:
        log("  [merge] MERGE_API_URL / MERGE_MODELS_DIR 未設定のためスキップします\n")
        return True

    model_a = _find_latest_safetensors_host_path(model_name, log)
    if not model_a:
        return True  # safetensors なし → スキップ（学習未完了でも全体を止めない）

    log(f"  [merge] model_a: {model_a}\n")

    # 性別判定（モデル名に female/male が含まれる場合）
    if "female" in model_name.lower():
        gender = "female"
        model_b = settings.MERGE_BASE_FEMALE
    else:
        gender = "male"
        model_b = settings.MERGE_BASE_MALE

    log(f"  [merge] 性別: {gender}  model_b: {model_b}\n")

    # output_name のベース部分を生成（ノートブックと同じロジック）
    today = datetime.now().strftime("%m%d")
    base = re.sub(r"^\d{4}_", "", model_name)          # 先頭の 0822_ などを除去
    base = re.sub(r"[_]?(female|male)", "", base, flags=re.IGNORECASE).strip("_")

    success = 0
    with httpx.Client(timeout=120.0) as client:
        for idx, params in enumerate(_MERGE_PARAM_SETS):
            output_name = f"{today}_mix_{base}_{gender}_{idx + 1}"
            payload = {
                "model_a": model_a,
                "model_b": model_b,
                "output_name": output_name,
                "use_slerp": False,
                **params,
            }
            try:
                log(f"  [merge {idx + 1}/3] {output_name} ...\n")
                res = client.post(f"{settings.MERGE_API_URL}/merge/add_null", json=payload)
                if res.status_code == 200:
                    log(f"    → ✓ 完了: {output_name}\n")
                    success += 1
                else:
                    log(f"    → ✗ HTTP {res.status_code}: {res.text[:300]}\n")
            except Exception as e:
                log(f"    → ✗ エラー: {e}\n")

    log(f"  [merge] {success}/{len(_MERGE_PARAM_SETS)} パターン生成完了\n")
    return True
