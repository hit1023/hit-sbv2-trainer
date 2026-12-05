"""GPU サーバーの操作先を選ぶ。TRAIN_API_URL があれば学習API、無ければ Docker の直接操作"""
from app.config import settings

if settings.TRAIN_API_URL:
    from app import remote as trainer
else:
    from app import trainer

__all__ = ["trainer"]
