#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME_DIR="$ROOT/runtime/proxy/mihomo"
BIN_PATH="$RUNTIME_DIR/mihomo"
VERSION="${MIHOMO_VERSION:-v1.19.24}"
ASSET="${MIHOMO_ASSET:-mihomo-linux-amd64-v1.19.24.gz}"
URL="https://github.com/MetaCubeX/mihomo/releases/download/${VERSION}/${ASSET}"
# The asset's SHA-256 must be listed in security/checksums.txt; overriding
# MIHOMO_VERSION/MIHOMO_ASSET to an unlisted asset is refused.
VERIFY="$ROOT/scripts/security/verify_sha256.sh"

mkdir -p "$RUNTIME_DIR"
tmp_gz="$(mktemp)"
tmp_bin="$(mktemp "$RUNTIME_DIR/.mihomo.XXXXXX")"
trap 'rm -f "$tmp_gz" "$tmp_bin"' EXIT

curl -fsSL "$URL" -o "$tmp_gz"
if ! "$VERIFY" "$tmp_gz" "$ASSET"; then
  echo "Refusing to install mihomo: checksum verification failed for $ASSET" >&2
  exit 1
fi
gzip -dc "$tmp_gz" > "$tmp_bin"
chmod +x "$tmp_bin"
mv -f "$tmp_bin" "$BIN_PATH"
echo "$BIN_PATH"
