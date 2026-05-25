FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ffmpeg + curl (yt-dlp バイナリ取得用) + nodejs (n-challenge solver に必要) + git (バージョン表示用)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl nodejs git \
    && rm -rf /var/lib/apt/lists/*

# yt-dlp を GitHub の最新安定版バイナリで直接インストール
# (PyPI 版より更新が速く、nsig extraction など YouTube 側の変更に追従しやすい)
RUN curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp \
        -o /usr/local/bin/yt-dlp \
    && chmod a+rx /usr/local/bin/yt-dlp

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# ビルド時に git ハッシュを VERSION ファイルへ書き込む
# (runtime に git を呼ぶと safe.directory 制限で失敗するため、ビルド時に解決)
RUN git config --global --add safe.directory /app && \
    printf "%s\n%s\n" \
      "$(git rev-parse --short HEAD 2>/dev/null || echo dev)" \
      "$(git log -1 --format='%Y-%m-%d' 2>/dev/null || echo '')" \
    > /app/VERSION

RUN mkdir -p /app/data/uploads

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
