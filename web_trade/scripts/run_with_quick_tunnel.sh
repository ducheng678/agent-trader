#!/usr/bin/env bash
set -euo pipefail

WEB_TRADE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${WEB_TRADE_ROOT}/.." && pwd)"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  eval "$(
    PROJECT_ROOT="${PROJECT_ROOT}" python - <<'PY'
import os
import shlex
from pathlib import Path

try:
    from dotenv import dotenv_values
except Exception:
    dotenv_values = None

if dotenv_values is not None:
    values = dotenv_values(Path(os.environ["PROJECT_ROOT"]) / ".env")
else:
    values = {}

for key in ("WEB_ADMIN_TOKEN", "WEB_TRADE_HOST", "WEB_TRADE_PORT", "ENABLE_LIVE_TRADING"):
    value = values.get(key)
    if key not in os.environ and value not in (None, ""):
        print(f"export {key}={shlex.quote(str(value))}")
PY
  )"
fi

HOST="${WEB_TRADE_HOST:-127.0.0.1}"
PORT="${WEB_TRADE_PORT:-8787}"

# A quick tunnel publishes this app, which can place real orders, on a
# public URL with no access control in front of it. Require an explicit
# opt-in; prefer a Cloudflare Access (or similar) protected tunnel.
if [[ "${WEB_TRADE_ALLOW_PUBLIC_TUNNEL:-false}" != "true" ]]; then
  echo "Refusing to open a public quick tunnel to a trading app." >&2
  echo "Set WEB_TRADE_ALLOW_PUBLIC_TUNNEL=true to accept the risk, or use an access-protected tunnel." >&2
  exit 1
fi

if [[ -z "${WEB_ADMIN_TOKEN:-}" ]]; then
  WEB_ADMIN_TOKEN="$(python - <<'PY'
import secrets
print(secrets.token_urlsafe(32))
PY
)"
  export WEB_ADMIN_TOKEN
  token_file="${WEB_TRADE_ROOT}/runtime/admin_token"
  mkdir -p "$(dirname "${token_file}")"
  (umask 077 && printf '%s\n' "${WEB_ADMIN_TOKEN}" > "${token_file}")
  echo "Generated WEB_ADMIN_TOKEN for this run; it is in ${token_file} (owner-only)."
fi

if [[ ! -d "${WEB_TRADE_ROOT}/frontend/node_modules" ]]; then
  (cd "${WEB_TRADE_ROOT}/frontend" && npm ci --no-audit --no-fund)
fi

(cd "${WEB_TRADE_ROOT}/frontend" && npm run build)

cloudflared_bin="${CLOUDFLARED_BIN:-}"
if [[ -z "${cloudflared_bin}" ]]; then
  cloudflared_bin="$(command -v cloudflared || true)"
fi

if [[ -z "${cloudflared_bin}" ]]; then
  # Pinned release; its SHA-256 per architecture is in security/checksums.txt
  # under "cloudflared-<version>-linux-<arch>". Bump both together.
  cloudflared_version="2026.11.2"
  verify_sha256="${PROJECT_ROOT}/scripts/security/verify_sha256.sh"
  machine="$(uname -m)"
  case "${machine}" in
    x86_64|amd64) cloudflared_arch="amd64" ;;
    aarch64|arm64) cloudflared_arch="arm64" ;;
    *)
      echo "Unsupported machine architecture for auto-download: ${machine}" >&2
      exit 1
      ;;
  esac
  cloudflared_asset="cloudflared-${cloudflared_version}-linux-${cloudflared_arch}"
  cloudflared_url="https://github.com/cloudflare/cloudflared/releases/download/${cloudflared_version}/cloudflared-linux-${cloudflared_arch}"
  mkdir -p "${WEB_TRADE_ROOT}/runtime/bin"
  cloudflared_bin="${WEB_TRADE_ROOT}/runtime/bin/cloudflared"
  # A cached binary is reused only if it is the pinned, verified release.
  if [[ ! -x "${cloudflared_bin}" ]] || ! "${verify_sha256}" "${cloudflared_bin}" "${cloudflared_asset}" 2>/dev/null; then
    echo "Downloading cloudflared ${cloudflared_version} to ${cloudflared_bin}"
    cloudflared_tmp="$(mktemp "${WEB_TRADE_ROOT}/runtime/bin/.cloudflared.XXXXXX")"
    trap 'rm -f "${cloudflared_tmp}"' EXIT
    curl -fsSL "${cloudflared_url}" -o "${cloudflared_tmp}"
    if ! "${verify_sha256}" "${cloudflared_tmp}" "${cloudflared_asset}"; then
      echo "Refusing to install cloudflared: checksum verification failed for ${cloudflared_asset}" >&2
      exit 1
    fi
    chmod +x "${cloudflared_tmp}"
    mv -f "${cloudflared_tmp}" "${cloudflared_bin}"
    trap - EXIT
  fi
fi

cd "${PROJECT_ROOT}"
export WEB_TRADE_HOST="${HOST}"
export WEB_TRADE_PORT="${PORT}"
export WEB_ADMIN_TOKEN

python -m web_trade.backend.web_trade &
app_pid="$!"

cleanup() {
  kill "${app_pid}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 60); do
  if curl -fsS "http://${HOST}:${PORT}/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

if ! curl -fsS "http://${HOST}:${PORT}/api/health" >/dev/null 2>&1; then
  echo "Backend did not become healthy on http://${HOST}:${PORT}" >&2
  exit 1
fi

echo "Backend: http://${HOST}:${PORT}"
echo "Starting Cloudflare Quick Tunnel. Use Authorization token in the web unlock screen."
exec "${cloudflared_bin}" tunnel --url "http://${HOST}:${PORT}" --no-autoupdate
