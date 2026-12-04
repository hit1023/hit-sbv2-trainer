"""画面から変更する設定（data/ui_settings.json に保存）"""
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from app.config import settings
from app.i18n import tr

KEYS = ("editor_url", "app_url")


def _path() -> Path:
    return Path(settings.DB_PATH).parent / "ui_settings.json"


def load() -> dict:
    try:
        saved = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    return {k: str(saved.get(k, "")) for k in KEYS}


def validate(url: str) -> str:
    """空、または http/https の URL だけを通す（javascript: などは弾く）"""
    url = url.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(tr(f"Not a valid http(s) URL: {url}", f"http(s) の URL ではありません: {url}"))
    return url


def save(values: dict) -> None:
    data = {k: validate(values.get(k, "")) for k in KEYS}
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
