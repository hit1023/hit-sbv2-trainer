#!/usr/bin/env bash
# SBV2 Trainer installer
#
#   ./install.sh              対話形式で設定して起動
#   ./install.sh --no-start   設定ファイルを作るだけ
#
# 環境変数を指定すると、その質問は飛ばします:
#   TRAIN_API_URL  TRAIN_API_KEY  WEB_PORT  UI_PORT  MERGE(y|n)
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
  say "2. 画面の設定"
  ask WEB_PORT "画面のポート" "19001"
  ask UI_PORT "RabbitMQ 管理画面のポート" "15672"
  ask MERGE "学習後に自動マージしますか (y/n)" "n"

  ( umask 077; : > .env )
  set_env PORT "$WEB_PORT"
  set_env RABBITMQ_UI_PORT "$UI_PORT"
  set_env MERGE_ENABLED "$([ "$MERGE" = y ] && echo True || echo False)"
  set_env SLACK_WEBHOOK_URL ""
fi
chmod 600 .env

say "3. GPU サーバーの学習API を指定します"
if grep -q '^TRAIN_API_URL=.' .env && grep -q '^TRAIN_API_KEY=.' .env; then
  info ".env の設定を使います。"
else
  info "先に GPU サーバーで学習API を起動してください（gpu-api/README.md）。"
  ask TRAIN_API_URL "学習APIのURL" "http://gpu-server:18010"
  [[ "$TRAIN_API_URL" =~ ^https?://[A-Za-z0-9._:-]+/?$ ]] || die "http://host:port の形で指定してください。"
  if [ -z "${TRAIN_API_KEY:-}" ] && [ -t 0 ]; then
    read -r -s -p "  学習APIのキー（入力は表示されません）: " TRAIN_API_KEY || true
    echo
  fi
  [ "${#TRAIN_API_KEY}" -ge 16 ] || die "学習APIのキーは16文字以上です。API 側の TRAIN_API_KEY を指定してください。"
  sed -i.bak -e '/^TRAIN_API_URL=/d' -e '/^TRAIN_API_KEY=/d' .env && rm -f .env.bak
  [ -z "$(tail -c1 .env)" ] || echo >> .env
  set_env TRAIN_API_URL "$TRAIN_API_URL"
  set_env TRAIN_API_KEY "$TRAIN_API_KEY"
fi

grep -q '^RABBITMQ_PASSWORD=.' .env || {
  sed -i.bak '/^RABBITMQ_PASSWORD=$/d' .env && rm -f .env.bak
  set_env RABBITMQ_PASSWORD "$(openssl rand -hex 24)"
  info "RabbitMQ のパスワードを生成して .env に保存しました。"
}
chmod 600 .env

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

# macOS の Docker Desktop では、フォルダ共有上の SQLite を2つのコンテナで開くと
# 読み書きに失敗することがあるので、データは名前付きボリュームに置く
if [ "$(uname -s)" = Darwin ]; then
  if [ -f data/jobs.db ]; then
    info "注意: data/jobs.db が既にあるので、保存先は変えません（README の macOS の項を参照）。"
  else
    write_override "jobdata:/app/data"
  fi
fi
if grep -qs 'id_ed25519\|docker.sock' docker-compose.override.yml; then
  info "注意: docker-compose.override.yml に旧方式の鍵やソケットの指定が残っています。不要なので削除してください。"
fi

if [ "$START" = 0 ]; then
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
import sys
from app import remote
sys.exit(0 if remote.ping() else 1)"; }

wait_for 90 web_ok    && info "画面       : OK" || die "画面が起動しません。docker compose logs trainer を確認してください。"
wait_for 90 worker_ok && info "ワーカー   : OK（キューに接続）" || die "ワーカーがキューに接続できません。docker compose logs worker を確認してください。"
if gpu_ok >/dev/null 2>&1; then
  info "GPU サーバー: OK（学習APIに接続）"
else
  info "GPU サーバー: 未接続（学習APIのURLとキーを確認してください。画面は使えます）"
fi

say "完了しました"
info "画面              : http://localhost:$WEB_PORT"
info "RabbitMQ 管理画面 : http://localhost:$UI_PORT （ユーザー sbv2、パスワードは .env の RABBITMQ_PASSWORD）"
