"""
RabbitMQ への接続・送信。

キューは durable、メッセージは persistent なので、RabbitMQ を再起動しても残る。
本文は {"job_id": n} だけ。状態はDBが正。
"""
import json
import logging

import pika

from app.config import settings

log_ = logging.getLogger("mq")


def connect() -> pika.BlockingConnection:
    return pika.BlockingConnection(pika.ConnectionParameters(
        host=settings.RABBITMQ_HOST,
        port=settings.RABBITMQ_PORT,
        credentials=pika.PlainCredentials(settings.RABBITMQ_USER, settings.RABBITMQ_PASSWORD),
        heartbeat=60,
        blocked_connection_timeout=30,
        socket_timeout=5,
        connection_attempts=2,
        retry_delay=1,
    ))


def declare(channel) -> None:
    channel.queue_declare(queue=settings.RABBITMQ_QUEUE, durable=True)


def publish(channel, job_id: int) -> None:
    """confirm_delivery() 済みのチャンネルに送る（受理されなければ例外）"""
    channel.basic_publish(
        exchange="",
        routing_key=settings.RABBITMQ_QUEUE,
        body=json.dumps({"job_id": job_id}).encode(),
        properties=pika.BasicProperties(
            delivery_mode=pika.DeliveryMode.Persistent,
            content_type="application/json",
        ),
        mandatory=True,
    )


def publish_safely(job_id: int) -> bool:
    """Web側から1件送る。失敗しても例外にしない"""
    try:
        connection = connect()
        try:
            channel = connection.channel()
            declare(channel)
            channel.confirm_delivery()
            publish(channel, job_id)
        finally:
            connection.close()
        return True
    except Exception:
        log_.exception("failed to publish job %s", job_id)
        return False


def decode(body: bytes) -> int:
    return int(json.loads(body)["job_id"])
