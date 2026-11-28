#!/usr/bin/env bash
# Verify a downloaded file against security/checksums.txt.
#
#   scripts/security/verify_sha256.sh <file> <asset-name> [checksums-file]
#
# Exits 0 only when <asset-name> is listed exactly once and the file's SHA-256
# matches. Any other case (unlisted asset, duplicate entry, mismatch, missing
# tool) exits non-zero, so callers can refuse to install.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 <file> <asset-name> [checksums-file]" >&2
  exit 2
fi

file="$1"
asset="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
checksums="${3:-${root}/security/checksums.txt}"

if [[ ! -f "${file}" ]]; then
  echo "checksum: file not found: ${file}" >&2
  exit 1
fi
if [[ ! -f "${checksums}" ]]; then
  echo "checksum: checksums file not found: ${checksums}" >&2
  exit 1
fi

expected="$(awk -v name="${asset}" '!/^[[:space:]]*#/ && NF == 2 && $2 == name { print $1 }' "${checksums}")"
count="$(printf '%s' "${expected}" | grep -c . || true)"
if [[ "${count}" -eq 0 ]]; then
  echo "checksum: ${asset} is not listed in ${checksums}; refusing to install an unverified binary." >&2
  exit 1
fi
if [[ "${count}" -ne 1 ]]; then
  echo "checksum: ${asset} is listed ${count} times in ${checksums}; fix the file." >&2
  exit 1
fi
if [[ ! "${expected}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "checksum: entry for ${asset} is not a SHA-256 hex digest: ${expected}" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "${file}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "${file}" | awk '{print $1}')"
else
  echo "checksum: neither sha256sum nor shasum is available" >&2
  exit 1
fi

if [[ "${actual}" != "${expected}" ]]; then
  echo "checksum: MISMATCH for ${asset}" >&2
  echo "  expected ${expected}" >&2
  echo "  actual   ${actual}" >&2
  exit 1
fi

echo "checksum: ok ${asset} ${actual}" >&2
