# SBV2 Trainer アーキテクチャ

Style-Bert-VITS2 (SBV2) の学習ジョブを、ブラウザから登録して順番に実行する Web アプリです。
WAV をアップロードしたあとはブラウザを閉じても、ジョブはキューから1件ずつ処理されます。

スライド版: [architecture.pptx](architecture.pptx)

## 全体構成

```mermaid
flowchart LR
    U["利用者のブラウザ"]
    subgraph APP["アプリサーバー (docker compose)"]
        W["trainer<br/>画面と API (FastAPI)"]
        Q[("rabbitmq<br/>キュー train_jobs")]
        K["worker<br/>学習ワーカー"]
        D[("共有ボリューム data/<br/>SQLite と WAV")]
    end
    subgraph GPU["GPU サーバー"]
        A["学習API (gpu-api)"]
        C["SBV2 のスクリプトとモデル"]
    end
    S["Slack (任意)"]

    U -- "HTTP" --> W
    W -- "ジョブと WAV を保存" --> D
    W -- "job_id を送信" --> Q
    Q -- "1件ずつ配信" --> K
    K -- "状態とログを更新" --> D
    D -- "状態とログを表示" --> W
    K -- "HTTP + APIキー" --> A
    W -- "モデル管理・マージ" --> A
    A -- "工程を実行" --> C
    K -- "開始・完了・失敗の通知" --> S
```

| コンテナ | 役割 |
|----------|------|
| `trainer` | 画面と API。ジョブを登録し、ジョブ番号をキューに送る |
| `rabbitmq` | キュー本体。管理画面あり（既定ポート 15672） |
| `worker` | キューから1件ずつ受け取り、GPU サーバーで各工程を実行する |

`trainer` と `worker` は同じイメージで、起動コマンドだけが違います。

## データフロー

```mermaid
sequenceDiagram
    actor U as ブラウザ
    participant W as trainer
    participant D as SQLite / data
    participant Q as RabbitMQ
    participant K as worker
    participant G as 学習API (GPU)

    U->>W: WAV と学習設定を送信
    W->>D: ジョブ登録 (pending) と WAV 保存
    W->>Q: {"job_id": n} を送信 (publisher confirm)
    W-->>U: ジョブ画面へ移動
    Q->>K: 配信 (prefetch = 1)
    K->>D: 状態を確認 (待ちでなければ捨てる)
    K->>G: GPU で別の処理が無いか確認
    K->>G: WAV を転送
    loop スライス → 文字起こし → 前処理 → 学習 → 評価 → マージ(任意)
        G->>G: 工程を実行
        K->>G: 状態とログを取りに行く
        K->>D: 状態とログを更新
    end
    U->>W: 進捗を開く
    W->>D: ログを読む
    W-->>U: Server-Sent Events で配信
    K->>D: completed
    K->>Q: ack (ここで初めてキューから消える)
```

### 流れるデータ

| データ | 経路 | 保存先 |
|--------|------|--------|
| WAV ファイル | ブラウザ → trainer → worker → 学習API | `data/uploads/{job_id}/`（工程後に削除） |
| ジョブの状態・ログ・MOS スコア | worker → SQLite → trainer → ブラウザ | `data/jobs.db` |
| キューのメッセージ | trainer → RabbitMQ → worker | `{"job_id": 1}` だけ |
| 学習結果のモデル | GPU サーバー | `model_assets/{model_name}/` |

キューには番号だけを流し、**状態の正はデータベース**にします。
このため、キャンセル済みや処理済みのジョブが配信されても、受け取った側が捨てるだけで済みます。

## ジョブの状態

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> uploading
    pending --> cancelled
    uploading --> slicing
    slicing --> transcribing
    transcribing --> preprocessing
    transcribing --> waiting_edit: 確認モード
    waiting_edit --> resuming: 再開
    waiting_edit --> cancelled
    resuming --> preprocessing
    resuming --> training: 学習から再実行
    preprocessing --> training
    training --> evaluating
    evaluating --> merging: マージ有効時
    evaluating --> completed
    merging --> completed
    completed --> [*]
```

どの実行中の状態からも、エラーや中断があれば `failed` になります。`failed` は画面から再実行できます（`resuming` に戻ります）。

## キューの設計

| 項目 | 設定 | 理由 |
|------|------|------|
| キュー | `train_jobs`（durable） | RabbitMQ を再起動しても消えない |
| メッセージ | persistent | 同上 |
| 送信 | publisher confirm | 受け付けられたことを確認する |
| 受信 | `prefetch_count=1` | GPU は1つなので、同時に1件だけ |
| ack | 処理が終わってから | 途中で落ちたら、メッセージはキューに残る |
| ハートビート | 学習は別スレッドで実行 | 長い学習中も接続を保つ |
| ack の時間制限 | なし | RabbitMQ 4.3 以降のクラシックキューは時間切れを適用しない。版は 4.4 に固定 |

macOS の Docker Desktop では、フォルダ共有上の SQLite を2コンテナで開くと読み書きに失敗することがあるため、データは名前付きボリュームに置きます（インストーラーが設定します）。

## 障害時のふるまい

| 起きること | ふるまい |
|------------|----------|
| 学習中にワーカーが落ちる | GPU 側の実行は続く。起動し直したワーカーが追いかけ直す |
| 学習中に学習APIが再起動する | その実行は失敗になる。画面から再実行する |
| 学習中に RabbitMQ が再起動する | 学習は続き、完了する。再配信されても二重には実行しない |
| ジョブ登録時に RabbitMQ が停止している | 登録は成功し、復旧後にワーカーが拾い直す |
| GPU で別の処理が動いている | 始めずに、空くまで待つ |
| GPU サーバーに接続できない | 失敗にせず、接続できるまで待つ |
| 待っている間にキャンセルする | 実行しない |

失敗した工程の自動再実行はしません。前処理より前で失敗した場合は、ジョブを登録し直します。

## セキュリティ上の注意

- 画面にログイン機能はありません。信頼できるネットワーク内で使ってください。
- 外に公開するのは画面と RabbitMQ 管理画面だけで、AMQP ポートは公開しません。
- キューのパスワードは `.env` に置きます（Git にもイメージにも含めません）。
- 画面側が GPU サーバーに対して持つのは学習APIのキーだけです。SSH 鍵や Docker の接続権限は渡しません。
- 学習APIは平文の HTTP です。LAN や VPN の中だけで使い、インターネットに公開しないでください。

## 現在の制限と今後

| 段階 | 内容 | 状況 |
|------|------|------|
| 1 | 学習ジョブをキュー経由にし、ワーカーを分離 | 実装済み |
| 2 | 単発マージも同じキューに載せる | 予定（今は画面から直接実行） |
| 3 | 失敗時の再試行、デッドレターキュー、途中からの再開 | 予定 |
| 4 | 進捗をイベントとして配信する | 検討中 |

ワーカーは1つだけで動かす前提です。
