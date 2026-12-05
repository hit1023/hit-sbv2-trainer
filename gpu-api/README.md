# SBV2 Train API

GPU サーバーで動かす学習用の HTTP API です。画面側(SBV2 Trainer)は、この API と
APIキーだけで学習を操作します。SSH 鍵や Docker の接続権限は要りません。

## 起動（GPU サーバーで）

```bash
cp .env.example .env    # SBV2_IMAGE / SBV2_HOME / TRAIN_API_KEY を設定
docker compose up -d --build
curl http://localhost:18010/health
```

画面側の `.env` に `TRAIN_API_URL=http://gpu-server:18010` と `TRAIN_API_KEY` を設定すると、
この API を使う方式に切り替わります。空にすると従来の方式に戻ります。

APIキーは平文の HTTP で流れます。LAN や VPN の中だけで使い、インターネットに公開しないでください。

## 文字起こし

既定は GPU の `large-v3` です。VRAM が約 4GB 必要で、初回はモデル(約 3GB)をダウンロードします。
`.env` の `WHISPER_MODEL` などで変えられます。GPU を使わない場合は
`WHISPER_DEVICE=cpu`、`WHISPER_COMPUTE=int8` にします。

## エンドポイント

`/health` 以外は `X-API-Key` ヘッダーが必要です。

| メソッドとパス | 内容 |
|---|---|
| `GET /gpu` | GPU の使用率と VRAM |
| `POST /datasets/{name}/files` | WAV の受け渡し |
| `GET` / `PUT /datasets/{name}/transcript` | 文字起こし(esd.list)の確認と修正 |
| `POST /runs` | 学習またはマージの開始（同時に1件。実行中は 409） |
| `GET /runs/{id}` / `GET /runs/{id}/log?offset=` | 状態とログ |
| `POST /runs/{id}/cancel` | 中止 |
| `GET /models` / `GET /models/{folder}/zip` / `DELETE /models?path=` | モデル管理 |
