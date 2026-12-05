#!/usr/bin/env bash
# SBV2 Trainer installer
#
#   ./install.sh              対話形式で設定して起動
#   ./install.sh --no-start   設定ファイルを作るだけ
#
# 環境変数を指定すると、その質問は飛ばします:
#   GPU_MODE(local|ssh)  GPU_SSH(user@host)  SBV2_CONTAINER  WEB_PORT  UI_PORT  MERGE(y|n)
set -euo pipefail
cd "$(dirname "$0")"

START=1
[ "${1:-}" = "--no-start" ] && START=0

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
info() { printf '  %s\n' "$*"; }
die()  { printf '\n\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

ask() { # ask VAR "質問" "既定値"
  local var=$1 prompt=$2 default=${3:-} answer
  if [ -n "${!var:-}" ]; then return; fi
  if [ -t 0 ]; then
    read -r -p "  $prompt${default:+ [$default]}: " answer || true
  else
    answer=""
  fi
  printf -v "$var" '%s' "${answer:-$default}"
}

say "1. 必要なものを確認します"
command -v docker >/dev/null || die "docker がありません。https://docs.docker.com/engine/install/"
docker compose version >/dev/null 2>&1 || die "docker compose (v2) がありません。"
docker info >/dev/null 2>&1 || die "Docker に接続できません。Docker が起動しているか、権限があるか確認してください。"
command -v openssl >/dev/null || die "openssl がありません。"
info "OK"

if [ -f .env ]; then
  say ".env が既にあります"
  info "上書きしません。不足している項目だけを足します。"
  KEEP_ENV=1
else
  KEEP_ENV=0
fi

set_env() { # 無い項目だけ追記する
  grep -q "^$1=" .env 2>/dev/null || printf '%s=%s\n' "$1" "$2" >> .env
}

if [ "$KEEP_ENV" = 0 ]; then
  say "2. GPU サーバーを指定します"
  info "SBV2 (Style-Bert-VITS2) のコンテナが動いている場所を選びます。"
  info "  local : このマシン"
  info "  ssh   : 別のマシン（SSH 経由。Docker のポートを開けずに済みます）"
  ask GPU_MODE "local / ssh" "local"
  case "$GPU_MODE" in
    local)
      DOCKER_HOST_VALUE="unix:///var/run/docker.sock" ;;
    ssh)
      ask GPU_SSH "接続先 (user@host)" ""
      [[ "$GPU_SSH" =~ ^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+$ ]] || die "user@host の形で指定してください。"
      DOCKER_HOST_VALUE="ssh://$GPU_SSH" ;;
    *) die "local か ssh を指定してください。" ;;
  esac
  ask SBV2_CONTAINER "SBV2 のコンテナ名" "mm-sbv2-sbv2-gpu-1"
  ask WEB_PORT "画面のポート" "19001"
  ask UI_PORT "RabbitMQ 管理画面のポート" "15672"
  ask MERGE "学習後に自動マージしますか (y/n)" "n"

  ( umask 077; : > .env )
  set_env DOCKER_HOST "$DOCKER_HOST_VALUE"
  set_env DOCKER_CONTAINER "$SBV2_CONTAINER"
  set_env PORT "$WEB_PORT"
  set_env RABBITMQ_UI_PORT "$UI_PORT"
  set_env MERGE_ENABLED "$([ "$MERGE" = y ] && echo True || echo False)"
  set_env SLACK_WEBHOOK_URL ""
fi

grep -q '^RABBITMQ_PASSWORD=.' .env || {
  sed -i.bak '/^RABBITMQ_PASSWORD=$/d' .env && rm -f .env.bak
  set_env RABBITMQ_PASSWORD "$(openssl rand -hex 24)"
  info "RabbitMQ のパスワードを生成して .env に保存しました。"
}
chmod 600 .env

say "3. GPU サーバーへの接続を準備します"
DOCKER_HOST_VALUE=$(sed -n 's/^DOCKER_HOST=//p' .env | tail -1)

write_override() { # write_override "volume行"...
  if [ -f docker-compose.override.yml ]; then
    info "docker-compose.override.yml が既にあるので変更しません。"
    return
  fi
  {
    echo "# install.sh が作成しました（Git には含めません）"
    echo "services:"
    for service in trainer worker; do
      echo "  $service:"
      echo "    volumes:"
      for v in "$@"; do echo "      - $v"; done
    done
    case " $* " in
      *" jobdata:/app/data "*) printf 'volumes:\n  jobdata:\n' ;;
    esac
  } > docker-compose.override.yml
  info "docker-compose.override.yml を作りました。"
}

PUBKEY_NOTE=0
VOLUMES=()
# macOS の Docker Desktop では、フォルダ共有上の SQLite を2つのコンテナで開くと
# 読み書きに失敗することがあるので、データは名前付きボリュームに置く
if [ "$(uname -s)" = Darwin ]; then
  if [ -f data/jobs.db ]; then
    info "注意: data/jobs.db が既にあるので、保存先は変えません（README の macOS の項を参照）。"
  else
    VOLUMES+=("jobdata:/app/data")
  fi
fi
case "$DOCKER_HOST_VALUE" in
  unix://*)
    info "このマシンの Docker を使います。"
    info "注意: コンテナに Docker ソケットを渡すと、このマシンを管理者権限で操作できます。"
    info "      画面は信頼できるネットワーク内だけで使ってください。"
    VOLUMES+=("/var/run/docker.sock:/var/run/docker.sock") ;;
  ssh://*)
    command -v ssh-keygen >/dev/null || die "ssh-keygen がありません。"
    target=${DOCKER_HOST_VALUE#ssh://}; host=${target#*@}
    mkdir -p ssh && chmod 700 ssh
    [ -f ssh/id_ed25519 ] || ssh-keygen -q -t ed25519 -N "" -C "sbv2-trainer" -f ssh/id_ed25519
    if [ ! -s ssh/known_hosts ]; then
      ssh-keyscan -t ed25519 "$host" > ssh/known_hosts 2>/dev/null || true
      if [ -s ssh/known_hosts ]; then
        info "接続先のホスト鍵を登録しました。次の指紋が正しいか確認してください:"
        ssh-keygen -lf ssh/known_hosts | sed 's/^/    /'
      else
        info "ホスト鍵を取得できませんでした。接続先を確認して、もう一度実行してください。"
      fi
    fi
    VOLUMES+=("./ssh/id_ed25519:/root/.ssh/id_ed25519:ro" "./ssh/known_hosts:/root/.ssh/known_hosts:ro")
    PUBKEY_NOTE=1 ;;
  *)
    info "DOCKER_HOST=$DOCKER_HOST_VALUE をそのまま使います。"
    case "$DOCKER_HOST_VALUE" in
      tcp://*) info "注意: 暗号化していない TCP の Docker API は、誰でも操作できる状態になりがちです。ssh を勧めます。" ;;
    esac ;;
esac
[ "${#VOLUMES[@]}" -eq 0 ] || write_override "${VOLUMES[@]}"

show_pubkey() {
  [ "$PUBKEY_NOTE" = 1 ] || return 0
  say "GPU サーバー側で必要な作業"
  info "次の1行を、GPU サーバーの接続ユーザーの ~/.ssh/authorized_keys に追加してください"
  info "（この鍵では Docker の操作だけを許可します）:"
  printf '\n    command="docker system dial-stdio",no-port-forwarding,no-agent-forwarding,no-pty %s\n' "$(cat ssh/id_ed25519.pub)"
}

if [ "$START" = 0 ]; then
  show_pubkey
  say "設定ファイルを作りました。起動は: docker compose up -d --build"
  exit 0
fi

say "4. 起動します（初回はビルドに数分かかります）"
mkdir -p data
docker compose up -d --build

say "5. 確認します"
WEB_PORT=$(sed -n 's/^PORT=//p' .env | tail -1); WEB_PORT=${WEB_PORT:-19001}
UI_PORT=$(sed -n 's/^RABBITMQ_UI_PORT=//p' .env | tail -1); UI_PORT=${UI_PORT:-15672}

wait_for() { # wait_for 秒数 コマンド...
  local limit=$1; shift
  for ((i = 0; i < limit; i += 2)); do
    "$@" >/dev/null 2>&1 && return 0
    sleep 2
  done
  return 1
}
web_ok()    { docker compose exec -T trainer curl -sf http://127.0.0.1:8000/jobs/new; }
worker_ok() { docker compose logs worker | grep -q "waiting for jobs"; }
gpu_ok()    { docker compose exec -T trainer python -c "
from app import trainer
trainer.get_container(trainer.get_client())"; }

wait_for 90 web_ok    && info "画面       : OK" || die "画面が起動しません。docker compose logs trainer を確認してください。"
wait_for 90 worker_ok && info "ワーカー   : OK（キューに接続）" || die "ワーカーがキューに接続できません。docker compose logs worker を確認してください。"
if gpu_ok >/dev/null 2>&1; then
  info "GPU サーバー: OK（SBV2 コンテナを確認）"
else
  info "GPU サーバー: 未接続（コンテナ名と接続設定を確認してください。画面は使えます）"
fi

show_pubkey
say "完了しました"
info "画面              : http://localhost:$WEB_PORT"
info "RabbitMQ 管理画面 : http://localhost:$UI_PORT （ユーザー sbv2、パスワードは .env の RABBITMQ_PASSWORD）"
