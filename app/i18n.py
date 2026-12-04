"""表示言語（cookie "lang" が ja なら日本語、それ以外は英語）"""
from contextvars import ContextVar

_ja: ContextVar[bool] = ContextVar("ja", default=False)


def set_from_cookies(cookies: dict) -> None:
    _ja.set(cookies.get("lang") == "ja")


def tr(en: str, ja: str) -> str:
    return ja if _ja.get() else en


def context(request) -> dict:
    """テンプレートに ja を渡す"""
    return {"ja": request.cookies.get("lang") == "ja"}
