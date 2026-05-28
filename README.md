# hit-sbv2-trainer

Style-Bert-VITS2（SBV2）の学習ジョブを管理するWebアプリです。  
WAVファイルをアップロードするだけで、前処理・学習・モデルマージまでのパイプラインを自動実行します。  
GPU サーバー上のDockerコンテナを `DOCKER_HOST` 経由で遠隔操作します。

---

## 主な機能

- **学習ジョブ管理** — 作成・進捗モニタリング（SSEリアルタイムログ）・キャンセル・再実行・削除
- **ESDエディタ** — 前処理後の `esd.list` をブラウザで確認・編集してから学習を再開
- **モデル管理** — `model_assets/` 内のモデル一覧表示・ZIPダウンロード・一括削除
- **モデルマージ** — 学習済みモデル同士を重みで合成（LERP / SLERP）
- **YouTubeダウンロード** — URLを入力するだけでWAV変換してダウンロード（yt-dlp使用）
- **音声変換** — MP3/M4A/OGG等の音声ファイルをWAVに変換（ffmpeg使用）
- **AIVM変換** — SBV2モデルを `.aivmx` 形式に変換するWebUIへのリンク
- **Slack通知** — 学習完了・失敗時にWebhookで通知（任意）
- **バージョン表示** — 画面右下にgitコミットハッシュを表示

---

## 必要な環境

- Docker / Docker Compose
- GPU サーバー（SBV2コンテナが稼働中）で `DOCKER_HOST` がTCP接続可能なこと

---

## セットアップ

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
| `DOCKER_HOST` | `tcp://192.168.123.X:2375` | GPUサーバーのDockerデーモン接続先 |
| `DOCKER_CONTAINER` | `mm-sbv2-sbv2-gpu-1` | 操作対象のSBV2コンテナ名 |
| `SLACK_WEBHOOK_URL` | （空）| 通知先SlackのWebhook URL（省略可） |
| `PORT` | `19001` | WebUIのポート番号 |
| `UPLOAD_DIR` | `/app/data/uploads` | WAVアップロード先（コンテナ内パス） |
| `DB_PATH` | `/app/data/jobs.db` | ジョブ管理SQLiteのパス（コンテナ内） |
| `MERGE_ENABLED` | `False` | 学習後に自動マージを行うか |
| `MERGE_BASE_MALE` | （省略可）| マージ用ベースモデル（男性）のパス |
| `MERGE_BASE_FEMALE` | （省略可）| マージ用ベースモデル（女性）のパス |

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
ジョブ作成（モデル名・エポック数・性別・ベースモデル等を設定）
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
