# hit-sbv2-trainer

Style-Bert-VITS2（SBV2）の学習ジョブを管理するWebアプリです。  
WAVファイルをアップロードするだけで、前処理・学習・モデルマージまでのパイプラインを自動実行します。  
GPU サーバーとは、そこで動かす [学習API](gpu-api/README.md)(推奨)と HTTP でつながります。従来の Docker 遠隔操作(`DOCKER_HOST`)も使えます。

---

## 主な機能

- **学習ジョブ管理** — 作成・進捗モニタリング（SSEリアルタイムログ）・キャンセル・再実行・削除
- **ESDエディタ** — 前処理後の `esd.list` をブラウザで確認・編集してから学習を再開
- **モデル管理** — `model_assets/` 内のモデル一覧表示・ZIPダウンロード・一括削除
- **モデルマージ** — 学習済みモデル同士を重みで合成（LERP / SLERP）
- **YouTubeダウンロード** — URLを入力するだけでWAV変換してダウンロード（yt-dlp使用）
- **音声変換** — MP3/M4A/OGG等の音声ファイルをWAVに変換（ffmpeg使用）
- **AIVM変換** — SBV2モデルを `.aivmx` 形式に変換（別途 [変換API](https://github.com/hit1023/hit-sbv2-to-aivm-api) が必要。`AIVM_API_URL` / `AIVM_API_KEY` を設定すると画面側の設定は不要）
- **Slack通知** — 学習完了・失敗時にWebhookで通知（任意）
- **バージョン表示** — 画面右下にgitコミットハッシュを表示

---

## 必要な環境

- Docker / Docker Compose
- GPU サーバー（SBV2 のイメージがあること）で次のどちらか
  - **学習API（推奨）**: [`gpu-api/`](gpu-api/README.md) を起動し、`TRAIN_API_URL` と `TRAIN_API_KEY` を設定する。Docker の接続権限も SSH 鍵も要りません。文字起こしは GPU の `large-v3` が既定です
  - 従来方式: SBV2 コンテナの Docker に `DOCKER_HOST` で接続できること

---

## 構成

- [アーキテクチャとデータフロー](docs/architecture.md)
- [同じ内容のスライド (PowerPoint)](docs/architecture.pptx)

---

## セットアップ

### かんたんセットアップ（インストーラー）

前提: Docker（compose v2）が入ったマシンと、SBV2 のコンテナが動いている GPU サーバー（同じマシンでも可）。

```bash
git clone https://github.com/hit1023/hit-sbv2-trainer.git
cd hit-sbv2-trainer
./install.sh
```

質問に答えると、`.env` の作成（キューのパスワードは自動生成）、GPU サーバーへの接続設定、起動、動作確認まで行います。
`--no-start` を付けると、設定ファイルを作るだけです。SBV2 のコンテナ自体はこのリポジトリに含みません。

**macOS（Docker Desktop）の場合**: フォルダ共有上の SQLite を画面とワーカーの2コンテナで開くと、読み書きに失敗することがあります。
インストーラーは、データを名前付きボリューム `jobdata` に置く設定を作ります。手動で設定する場合は、`trainer` と `worker` の `/app/data` を同じ名前付きボリュームにしてください。

以下は、手動で設定する場合の手順です。

### 1. リポジトリをクローン

```bash
git clone git@github.com:hit1023/hit-sbv2-trainer.git
cd hit-sbv2-trainer
```

### 2. 環境変数を設定

```bash
cp .env.example .env
```

`.env` の設定項目：

| 変数名 | デフォルト値 | 説明 |
|--------|-------------|------|
| `TRAIN_API_URL` | （空） | 学習APIのURL。設定すると下の `DOCKER_*` は使わない |
| `TRAIN_API_KEY` | （空） | 学習APIのキー（API側と同じ値） |
| `DOCKER_HOST` | `ssh://user@gpu-server` | GPUサーバーのDocker接続先（同じマシンなら `unix:///var/run/docker.sock`） |
| `DOCKER_CONTAINER` | `mm-sbv2-sbv2-gpu-1` | 操作対象のSBV2コンテナ名 |
| `SLACK_WEBHOOK_URL` | （空）| 通知先SlackのWebhook URL（省略可） |
| `PORT` | `19001` | WebUIのポート番号 |
| `UPLOAD_DIR` | `/app/data/uploads` | WAVアップロード先（コンテナ内パス） |
| `DB_PATH` | `/app/data/jobs.db` | ジョブ管理SQLiteのパス（コンテナ内） |
| `MERGE_ENABLED` | `False` | 学習後に自動マージを行うか |
| `MERGE_BASE_MALE` | （省略可）| マージ用ベースモデル（男性）のパス |
| `MERGE_BASE_FEMALE` | （省略可）| マージ用ベースモデル（女性）のパス |
| `AIVM_API_URL` | （省略可）| AIVM変換APIのURL |
| `AIVM_API_KEY` | （省略可）| AIVM変換APIのキー |
| `RABBITMQ_PASSWORD` | （必須） | キューのパスワード。英数字で作る（例: `openssl rand -hex 24`） |
| `RABBITMQ_UI_PORT` | `15672` | RabbitMQ 管理画面のポート |

### 3. 起動

```bash
./run.sh
```

または直接：

```bash
docker compose up -d
```

ブラウザで `http://localhost:19001` を開きます。

---

## run.sh — 管理メニュー

```
  ╔════════════════════════════════════════╗
  ║     SBV2 Trainer  管理メニュー         ║
  ╚════════════════════════════════════════╝

  1.  更新 & ビルド & 起動  (git pull → build → up -d)
  2.  ビルド & 起動         (build → up -d)
  3.  起動                  (up -d)
  4.  停止                  (down)
  5.  ログを見る            (logs -f)
  6.  状態を確認            (ps)
  0.  終了
```

---

## 学習フロー

```
WAVアップロード
    ↓
ジョブ作成（モデル名・エポック数・性別等を設定）
    ↓
前処理（音声の正規化・テキスト起こし・esd.list生成）
    ↓
[オプション] ESDエディタでラベルを確認・修正 → 学習再開
    ↓
学習（GPUサーバーのSBV2コンテナで実行）
    ↓
[オプション] モデルマージ（MERGE_ENABLED=True のとき自動実行）
    ↓
完了通知（Slack）
```

### 学習ジョブのステータス

| ステータス | 意味 |
|-----------|------|
| `pending` | キュー待ち |
| `running` | 処理中 |
| `waiting_edit` | ESD確認待ち（ラベルを編集して「学習再開」を押すまで停止） |
| `completed` | 正常完了 |
| `failed` | エラー終了（前処理から・学習からのリトライ可能） |
| `cancelled` | キャンセル済み |

---

## ジョブキュー（RabbitMQ）

| コンテナ | 役割 |
|----------|------|
| `trainer` | 画面。ジョブをDBに登録し、ジョブ番号をキュー `train_jobs` に積む |
| `worker` | キューから1件ずつ受け取り、学習を実行する。終わったら ack する |
| `rabbitmq` | キュー本体。管理画面は `http://<ホスト>:15672`（ユーザー `sbv2`） |

- 状態はDBが正。受け取った時に待ちでなければ（キャンセル等）、何もせず捨てる
- GPUで別の処理が動いている間は、始めずに待つ
- 学習中にワーカーが落ちた場合、そのジョブは `failed` になる（自動では再開しない）
- ワーカーは1つだけにする
- 「ジョブ一覧」の上に、順番待ち・処理中の件数とワーカーの状態を表示する（件数は RabbitMQ の管理API、3秒ごとに更新）
- 同じ画面に GPU 使用率と VRAM の直近15分のグラフを表示する（SBV2 コンテナ内の `nvidia-smi`。画面を開いている間は5秒ごと、学習中は30秒ごとに取得し、メモリにだけ保持）
- 「マージ」画面の単発マージは、まだキューを通らない

---

## モデルマージ

学習後の自動マージのほか、**単発マージ（`/merge-models`）** でも任意のモデルを合成できます。

| パラメータ | 説明 |
|-----------|------|
| `voice_weight` | 声質の混合比率 |
| `pitch_weight` | ピッチの混合比率 |
| `style_weight` | スタイルの混合比率 |
| `tempo_weight` | テンポの混合比率 |
| `use_slerp` | SLERP（球面線形補間）を使用するか（デフォルト: LERP） |

---

## ポート

| ポート | 用途 |
|--------|------|
| `19001` | WebUI（デフォルト、`PORT` 環境変数で変更可） |
