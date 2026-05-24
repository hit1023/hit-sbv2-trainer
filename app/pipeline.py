"""
学習パイプライン各ステップ。
SBV2の各スクリプトをCLIとして exec_stream() で呼び出す。
"""
import re
from datetime import datetime
from typing import Callable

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
    """前処理＋学習設定ファイル生成（config.json）

    --yomi_error skip:
      Whisper の文字起こしで辞書にない文字（中国語文字など）が1件含まれていても
      その行だけ読み飛ばして残りで学習を継続する。
      （デフォルトの raise だと1文字のミスでジョブ全体が失敗する）
    """
    error_seen: list[bool] = [False]
    original_log = log

    def log_and_detect(text: str) -> None:
        # preprocess_all が内部エラーをキャッチして exit 0 で終わるケースを検知
        # "preprocessing text failed" = preprocess_text.py が非ゼロ終了した場合のみ
        # （--yomi_error skip の場合は skip メッセージが出るだけでこれは出ない）
        if "preprocessing text failed" in text:
            error_seen[0] = True
        original_log(text)

    code = _run([
        "python", "preprocess_all.py",
        "--model_name", model_name,
        "--batch_size", str(batch_size),
        "--epochs", str(epochs),
        "--use_jp_extra",
        "--yomi_error", "skip",   # 読み辞書にない文字は行をスキップ（raiseしない）
    ], log_and_detect)

    # preprocess_all が exit 0 で終わっても内部エラーがあれば失敗扱い
    if error_seen[0]:
        return 1
    return code


def setup_custom_pretrained_g(model_name: str, pretrained_rel_path: str, log: LogCallback) -> int:
    """
    カスタム事前学習モデルを G_0.safetensors として配置する。

    pretrained_rel_path: model_assets/ 以下の相対パス
      例: "jvnv-M2-jp/jvnv-M2-jp_e159_s17000.safetensors"

    手順:
      1. G_0 = 指定モデルをコピー
      2. D_0 / WD_0 = /app/pretrained_jp_extra からコピー（HF Hub ダウンロード不要にする）
      3. 各ファイルの SHA256 を計算してメタデータを書き込む
         → HF Hub がキャッシュ有効と判断し再ダウンロードをスキップする
    """
    src_g = f"/app/model_assets/{pretrained_rel_path}"
    model_dir = f"/app/Data/{model_name}/models"
    src_pretrained = "/app/pretrained_jp_extra"

    script = (
        "import hashlib, os, time, shutil\n"
        f"src_g       = {repr(src_g)}\n"
        f"model_dir   = {repr(model_dir)}\n"
        f"src_pre     = {repr(src_pretrained)}\n"
        "cache_dir   = os.path.join(model_dir, '.cache', 'huggingface', 'download')\n"
        "os.makedirs(model_dir, exist_ok=True)\n"
        "os.makedirs(cache_dir, exist_ok=True)\n"
        "\n"
        "def copy_with_meta(src, dst_name):\n"
        "    dst = os.path.join(model_dir, dst_name)\n"
        "    shutil.copy2(src, dst)\n"
        "    h = hashlib.sha256()\n"
        "    with open(dst, 'rb') as f:\n"
        "        while True:\n"
        "            chunk = f.read(65536)\n"
        "            if not chunk: break\n"
        "            h.update(chunk)\n"
        "    sha256 = h.hexdigest()\n"
        "    with open(os.path.join(cache_dir, dst_name + '.metadata'), 'w') as f:\n"
        "        f.write('custom\\n' + sha256 + '\\n' + str(int(time.time())) + '\\n')\n"
        "    print(f'  {dst_name}: OK (sha256={sha256[:12]}...)')\n"
        "\n"
        "# G_0: カスタムベースモデル\n"
        "copy_with_meta(src_g, 'G_0.safetensors')\n"
        "\n"
        "# D_0 / WD_0: pretrained_jp_extra からコピー（存在する場合）\n"
        "for fname in ['D_0.safetensors', 'WD_0.safetensors']:\n"
        "    src = os.path.join(src_pre, fname)\n"
        "    if os.path.exists(src):\n"
        "        copy_with_meta(src, fname)\n"
        "    else:\n"
        "        print(f'  {fname}: not in pretrained_jp_extra, HF Hub will download')\n"
    )
    return _run(["python3", "-c", script], log)


def train(model_name: str, log: LogCallback, hf_offline: bool = False) -> int:
    """JP Extra モデルで学習（config は preprocess_all が生成済み）"""
    # CUDA_VISIBLE_DEVICES を明示的に設定する。
    # mm-sbv2 コンテナは推論サーバー向けに CUDA_VISIBLE_DEVICES="" で起動しているため、
    # docker exec 経由では GPU が見えない。
    # "unset + 再設定" で空文字列による上書きを確実に排除する。
    # hf_offline=True の場合は HF_HUB_OFFLINE=1 を追加して HuggingFace への
    # ネットワークアクセスを抑制し、setup_custom_pretrained_g で配置済みの
    # ローカルファイルを強制的に使用する。
    hf_env = "export HF_HUB_OFFLINE=1; " if hf_offline else ""
    cmd = (
        f"unset CUDA_VISIBLE_DEVICES; "
        f"export CUDA_VISIBLE_DEVICES=0; "
        f"{hf_env}"
        f"python train_ms_jp_extra.py"
        f" -m Data/{model_name}"
        f" -c Data/{model_name}/config.json"
    )
    return _run(["bash", "-c", cmd], log)


def evaluate_mos(model_name: str, log: LogCallback) -> float | None:
    """speech_mos.py で MOS スコア評価

    speech_mos.py の実際の出力フォーマット（line 101）:
      "speech_mos.py:101 | {model}.safetensors: {score}"
    このパターンを捕捉してチェックポイントごとの MOS を集め、最高値を返す。
    """
    scores: list[float] = []

    def log_and_capture(chunk: str) -> None:
        log(chunk)
        for line in chunk.splitlines():
            # チェックポイントごとの集計行: "...| ModelName_eXXX_sYYYY.safetensors: 3.37..."
            if "speech_mos.py:101" in line and ".safetensors:" in line:
                try:
                    score = float(line.rsplit(":", 1)[1].strip())
                    scores.append(score)
                except ValueError:
                    pass

    _run([
        "python", "speech_mos.py",
        "--model_name", model_name,
        "--device", "cuda",
    ], log_and_capture)

    # 最高 MOS のチェックポイントをスコアとして返す
    return max(scores) if scores else None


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


def _find_latest_safetensors(model_name: str) -> str | None:
    """
    コンテナ内の /app/model_assets/{model_name}/ から
    最新ステップ(_sXXXX)の safetensors ファイル名を返す。
    """
    client = trainer.get_client()
    container = trainer.get_container(client)
    result = container.exec_run(
        [
            "python3", "-c",
            (
                "import re,os,sys\n"
                f"d='model_assets/{model_name}'\n"
                "if not os.path.isdir(d): sys.exit(1)\n"
                "best=None; mx=-1\n"
                "for f in os.listdir(d):\n"
                "  if not f.endswith('.safetensors'): continue\n"
                "  m=re.search(r'_e\\d+_s(\\d+)',f)\n"
                "  if m and int(m.group(1))>mx: mx=int(m.group(1)); best=f\n"
                "print(best or '',end='')\n"
            ),
        ],
        workdir="/app",
    )
    filename = result.output.decode(errors="replace").strip()
    return filename or None


def merge(model_name: str, log: LogCallback, gender: str = "female") -> bool:
    """
    コンテナ内の gradio_tabs/merge.py を docker exec で直接呼び出し、
    学習済みモデルとベースモデルを3パターンでマージする。
    外部サーバー不要。MERGE_ENABLED=False の場合はスキップ。

    gender: "male" / "female" — マージ先ベースモデルの選択に使用
    """
    if not settings.MERGE_ENABLED:
        log("  [merge] MERGE_ENABLED=False のためスキップします\n")
        return True

    filename = _find_latest_safetensors(model_name)
    if not filename:
        log("  [merge] safetensors ファイルが見つかりません。スキップします\n")
        return True

    model_a_path = f"/app/model_assets/{model_name}/{filename}"

    # gender 引数でベースモデルを選択（モデル名に依存しない）
    if gender == "female":
        model_b_path = f"/app/model_assets/{settings.MERGE_BASE_FEMALE}"
    else:
        model_b_path = f"/app/model_assets/{settings.MERGE_BASE_MALE}"

    log(f"  [merge] model_a : {model_a_path}\n")
    log(f"  [merge] model_b : {model_b_path} ({gender})\n")

    # output_name: {MMDD}_mix_{base_name}_{gender}_{n}
    # model_name の形式は "{MMDD}_{base}_{gender}" なので先頭5文字（日付+アンダースコア）を除いてinsertする
    today = datetime.now().strftime("%m%d")
    m_date = re.match(r"^(\d{4})_(.+)$", model_name)
    if m_date:
        output_base = m_date.group(2)   # "houjyou1_male"
        name_prefix = f"{today}_mix_{output_base}"
    else:
        name_prefix = f"{today}_mix_{model_name}"

    success = 0
    for idx, params in enumerate(_MERGE_PARAM_SETS):
        output_name = f"{name_prefix}_{idx + 1}"
        log(f"  [merge {idx + 1}/3] {output_name} ...\n")

        # 変数をプレースホルダーで埋め込み（f-string内の波括弧衝突を回避）
        script = (
            "import sys; sys.path.insert(0,'/app')\n"
            "from gradio_tabs.merge import merge_models_usual\n"
            "merge_models_usual(\n"
            "  model_path_a=MODEL_A,\n"
            "  model_path_b=MODEL_B,\n"
            "  voice_weight=VOICE_W,\n"
            "  voice_pitch_weight=PITCH_W,\n"
            "  speech_style_weight=STYLE_W,\n"
            "  tempo_weight=TEMPO_W,\n"
            "  output_name=OUTPUT_NAME,\n"
            "  use_slerp_instead_of_lerp=False,\n"
            ")\n"
            "print('merge done: ' + OUTPUT_NAME)\n"
        )
        script = (
            script
            .replace("MODEL_A",    repr(model_a_path))
            .replace("MODEL_B",    repr(model_b_path))
            .replace("VOICE_W",    str(params["voice_weight"]))
            .replace("PITCH_W",    str(params["pitch_weight"]))
            .replace("STYLE_W",    str(params["style_weight"]))
            .replace("TEMPO_W",    str(params["tempo_weight"]))
            .replace("OUTPUT_NAME", repr(output_name))
        )

        code = _run(["python3", "-c", script], log)
        if code == 0:
            log(f"    → ✓ 完了: {output_name}\n")
            success += 1
        else:
            log(f"    → ✗ 失敗 (exit {code})\n")

    log(f"  [merge] {success}/{len(_MERGE_PARAM_SETS)} パターン生成完了\n")
    return True


def merge_custom(
    model_a: str,
    model_b: str,
    voice_weight: float,
    pitch_weight: float,
    style_weight: float,
    tempo_weight: float,
    output_name: str,
    use_slerp: bool,
    log: LogCallback,
) -> int:
    """
    カスタムパラメータで単発マージを実行。
    model_a / model_b は model_assets/ 以下の相対パス
    （例: "jvnv-M2-jp/jvnv-M2-jp_e159_s17000.safetensors"）
    """
    model_a_path = f"/app/model_assets/{model_a}"
    model_b_path = f"/app/model_assets/{model_b}"
    script = (
        "import sys; sys.path.insert(0,'/app')\n"
        "from gradio_tabs.merge import merge_models_usual\n"
        "merge_models_usual(\n"
        "  model_path_a=MODEL_A,\n"
        "  model_path_b=MODEL_B,\n"
        "  voice_weight=VOICE_W,\n"
        "  voice_pitch_weight=PITCH_W,\n"
        "  speech_style_weight=STYLE_W,\n"
        "  tempo_weight=TEMPO_W,\n"
        "  output_name=OUTPUT_NAME,\n"
        "  use_slerp_instead_of_lerp=USE_SLERP,\n"
        ")\n"
        "print('merge done')\n"
    )
    script = (
        script
        .replace("MODEL_A",    repr(model_a_path))
        .replace("MODEL_B",    repr(model_b_path))
        .replace("VOICE_W",    str(voice_weight))
        .replace("PITCH_W",    str(pitch_weight))
        .replace("STYLE_W",    str(style_weight))
        .replace("TEMPO_W",    str(tempo_weight))
        .replace("OUTPUT_NAME", repr(output_name))
        .replace("USE_SLERP",  str(use_slerp))
    )
    return _run(["python3", "-c", script], log)
