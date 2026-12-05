"""
学習・マージの実行。SBV2 のスクリプトを、このコンテナ内のサブプロセスとして動かす。

実行(run)は同時に1件だけ。状態とログはディスクに残すので、
呼び出し側が再起動しても、続きから状態を読める。
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SBV2_DIR = Path(os.environ.get("SBV2_DIR", "/app"))
STATE_DIR = Path(os.environ.get("STATE_DIR", "/state"))
PYTHON = os.environ.get("SBV2_PYTHON", sys.executable)
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "float16")

ANSI = re.compile(r"\x1b\[[0-9;]*m")
MOS_LINE = re.compile(r"speech_mos\.py:\d+\s*\|.*\.safetensors:\s*([0-9]+(?:\.[0-9]+)?)\s*$")

# 学習後の自動マージで作る3パターン
MERGE_PARAM_SETS = [
    {"voice_weight": 0.1, "pitch_weight": 0.0, "style_weight": 0.1, "tempo_weight": 0.0},
    {"voice_weight": 0.2, "pitch_weight": 0.0, "style_weight": 0.1, "tempo_weight": 0.1},
    {"voice_weight": 0.2, "pitch_weight": 0.1, "style_weight": 0.2, "tempo_weight": 0.2},
]


class Busy(Exception):
    """別の実行が動いている"""


class Canceled(Exception):
    pass


class StepFailed(Exception):
    pass


_lock = threading.Lock()
_active: dict = {"id": None, "proc": None, "cancel": False}


def _runs_dir() -> Path:
    d = STATE_DIR / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_path(run_id: str) -> Path:
    return _runs_dir() / f"{run_id}.log"


def load(run_id: str) -> dict | None:
    try:
        return json.loads((_runs_dir() / f"{run_id}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _save(run: dict) -> None:
    path = _runs_dir() / f"{run['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def active_id() -> str | None:
    return _active["id"]


def recover() -> None:
    """起動時に呼ぶ。実行中のまま残っている記録は、中断として扱う"""
    for path in _runs_dir().glob("*.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("state") == "running":
            run.update(state="failed", error="学習APIが再起動したため中断しました", finished=time.time())
            _save(run)


def start(run_id: str, spec: dict) -> dict:
    """実行を始める。同じ番号がすでにあれば、その状態を返す（二重送信に強くする）"""
    with _lock:
        existing = load(run_id)
        if existing:
            return existing
        if _active["id"]:
            raise Busy(_active["id"])
        run = {
            "id": run_id, "kind": spec["kind"], "model_name": spec.get("model_name", ""),
            "state": "running", "step": None, "mos": None, "error": "",
            "created": time.time(), "finished": None,
        }
        _save(run)
        log_path(run_id).write_bytes(b"")
        _active.update(id=run_id, proc=None, cancel=False)
    threading.Thread(target=_execute, args=(run, spec), name=f"run-{run_id}", daemon=True).start()
    return dict(run)


def cancel(run_id: str) -> bool:
    with _lock:
        if _active["id"] != run_id:
            return False
        _active["cancel"] = True
        proc = _active["proc"]
    if proc and proc.poll() is None:
        _kill(proc)
    return True


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class _Context:
    def __init__(self, run: dict):
        self.run = run

    def log(self, text: str) -> None:
        with log_path(self.run["id"]).open("ab") as f:
            f.write(text.encode("utf-8", errors="replace"))

    def step(self, name: str, message: str) -> None:
        self.check_canceled()
        self.run["step"] = name
        _save(self.run)
        self.log(message + "\n")

    def check_canceled(self) -> None:
        if _active["cancel"]:
            raise Canceled()

    def command(self, args: list[str], on_line=None) -> int:
        """SBV2 のディレクトリでコマンドを実行し、出力をそのままログへ流す"""
        self.check_canceled()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("TRAIN_GPU", "0"),
               "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            [PYTHON, *args], cwd=SBV2_DIR, env=env, start_new_session=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        _active["proc"] = proc
        pending = b""
        with log_path(self.run["id"]).open("ab") as out:
            while chunk := proc.stdout.read1(65536):
                out.write(chunk)
                out.flush()
                if on_line:
                    *lines, pending = (pending + chunk).split(b"\n")
                    for line in lines:
                        on_line(ANSI.sub("", line.decode("utf-8", errors="replace")).rstrip("\r"))
        if on_line and pending:
            on_line(ANSI.sub("", pending.decode("utf-8", errors="replace")))
        code = proc.wait()
        _active["proc"] = None
        self.check_canceled()
        return code

    def must(self, label: str, args: list[str], on_line=None) -> None:
        code = self.command(args, on_line)
        if code != 0:
            raise StepFailed(f"{label} failed (exit {code})")


def _execute(run: dict, spec: dict) -> None:
    ctx = _Context(run)
    try:
        if spec["kind"] == "merge":
            run["step"] = "merging"
            _save(run)
            _merge_one(ctx, spec["merge"], required=True)
            run["state"] = "succeeded"
        else:
            run["state"] = _train(ctx, spec)
    except Canceled:
        run["state"] = "canceled"
        ctx.log("\n[canceled] 中止しました\n")
    except StepFailed as e:
        run.update(state="failed", error=str(e))
    except Exception as e:  # 想定外も必ず状態に残す
        run.update(state="failed", error=f"{type(e).__name__}: {e}")
    finally:
        run["finished"] = time.time()
        _save(run)
        with _lock:
            _active.update(id=None, proc=None, cancel=False)


def _train(ctx: _Context, spec: dict) -> str:
    """
    from_step: 1=スライスから / 4=前処理から / 5=学習から
    戻り値は実行の最終状態（succeeded または waiting_edit）
    """
    name = spec["model_name"]
    from_step = spec["from_step"]
    data_dir = SBV2_DIR / "Data" / name
    merge_base = spec.get("merge_base")
    total = 7 if merge_base else 6

    if from_step == 1:
        ctx.step("slicing", f"[step 2/{total}] VADスライス中...")
        ctx.must("slice_audio", ["slice.py", "--model_name", name,
                                 "--input_dir", str(data_dir / "inputs"),
                                 "--min_sec", "2", "--max_sec", "12"])
        ctx.step("transcribing", f"[step 3/{total}] Whisper文字起こし中...")
        ctx.must("transcribe", ["transcribe.py", "--model_name", name, "--model", WHISPER_MODEL,
                                "--language", "ja", "--device", WHISPER_DEVICE,
                                "--compute_type", WHISPER_COMPUTE])
        if spec.get("review"):
            ctx.log("\n[一時停止] 文字起こしが完了しました。\n"
                    "esd.list を確認・編集してから「学習を再開」ボタンを押してください。\n")
            return "waiting_edit"
    elif from_step == 4:
        ctx.log("\n[再開] 前処理から再開します。\n")

    if from_step <= 4:
        ctx.step("preprocessing",
                 f"[step 4/{total}] 前処理中 (epochs={spec['epochs']}, batch={spec['batch_size']})...")
        pretrained = SBV2_DIR / "pretrained_jp_extra"
        if not pretrained.is_dir():
            shutil.copytree(SBV2_DIR / "model_assets" / "pretrained_jp_extra", pretrained)
            ctx.log("pretrained_jp_extra copied OK\n")

        text_failed = []

        def watch(line: str) -> None:
            # preprocess_all は内部の失敗を握りつぶして exit 0 で終わることがある
            if "preprocessing text failed" in line:
                text_failed.append(True)

        ctx.must("preprocess", ["preprocess_all.py", "--model_name", name,
                                "--batch_size", str(spec["batch_size"]),
                                "--epochs", str(spec["epochs"]),
                                "--use_jp_extra", "--yomi_error", "skip"], watch)
        if text_failed:
            raise StepFailed("preprocess failed (text)")
    else:
        ctx.log("[再開] 学習ステップから再開します。既存のチェックポイントがあれば続きから学習します。\n\n")

    ctx.step("training", f"[step 5/{total}] 学習中...")
    ctx.must("train", ["train_ms_jp_extra.py", "-m", f"Data/{name}", "-c", f"Data/{name}/config.json"])

    ctx.step("evaluating", f"[step 6/{total}] MOS評価中...")
    scores: list[float] = []

    def collect(line: str) -> None:
        if found := MOS_LINE.search(line):
            scores.append(float(found.group(1)))

    ctx.command(["speech_mos.py", "--model_name", name, "--device", "cuda"], collect)
    if scores:
        ctx.run["mos"] = max(scores)
        ctx.log(f"  → MOS score: {max(scores):.4f}\n")

    if merge_base:
        ctx.step("merging", f"[step 7/{total}] モデルマージ中...")
        _merge_patterns(ctx, name, merge_base)

    shutil.rmtree(data_dir / "inputs", ignore_errors=True)
    ctx.log("[done] 学習パイプライン完了\n")
    return "succeeded"


def latest_checkpoint(name: str) -> str | None:
    """model_assets/{name}/ の中で、ステップ数(_sNNNN)が最大の safetensors"""
    folder = SBV2_DIR / "model_assets" / name
    best, best_step = None, -1
    if folder.is_dir():
        for f in folder.glob("*.safetensors"):
            if (m := re.search(r"_e\d+_s(\d+)", f.name)) and int(m.group(1)) > best_step:
                best, best_step = f.name, int(m.group(1))
    return best


def _merge_patterns(ctx: _Context, name: str, merge_base: str) -> None:
    latest = latest_checkpoint(name)
    if not latest:
        ctx.log("  [merge] safetensors ファイルが見つかりません。スキップします\n")
        return
    base = re.sub(r"^\d{4}_", "", name)
    prefix = f"{time.strftime('%m%d')}_mix_{base}"
    done = 0
    for index, params in enumerate(MERGE_PARAM_SETS, 1):
        output = f"{prefix}_{index}"
        ctx.log(f"  [merge {index}/{len(MERGE_PARAM_SETS)}] {output} ...\n")
        ok = _merge_one(ctx, {"model_a": f"{name}/{latest}", "model_b": merge_base,
                              "output_name": output, "use_slerp": False, **params}, required=False)
        done += ok
    ctx.log(f"  [merge] {done}/{len(MERGE_PARAM_SETS)} パターン生成完了\n")


def _merge_one(ctx: _Context, merge: dict, required: bool) -> bool:
    assets = SBV2_DIR / "model_assets"
    kwargs = {
        "model_path_a": str(assets / merge["model_a"]),
        "model_path_b": str(assets / merge["model_b"]),
        "voice_weight": float(merge["voice_weight"]),
        "voice_pitch_weight": float(merge["pitch_weight"]),
        "speech_style_weight": float(merge["style_weight"]),
        "tempo_weight": float(merge["tempo_weight"]),
        "output_name": merge["output_name"],
        "use_slerp_instead_of_lerp": bool(merge["use_slerp"]),
    }
    # 値はコードに埋め込まず、引数の JSON として渡す
    script = (
        "import json, sys; sys.path.insert(0, '.')\n"
        "from gradio_tabs.merge import merge_models_usual\n"
        "merge_models_usual(**json.loads(sys.argv[1]))\n"
        "print('merge done')\n"
    )
    code = ctx.command(["-c", script, json.dumps(kwargs)])
    if code != 0:
        if required:
            raise StepFailed(f"merge failed (exit {code})")
        ctx.log(f"    → 失敗 (exit {code})\n")
        return False
    return True
