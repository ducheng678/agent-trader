"""Generate a development/staging receipt signing key and its trusted-keys file.

    python -m deployment.host.keygen --out-dir /etc/agent-trader/harness --key-id host-rsa-staging-1

Writes ``<key-id>.key`` (PKCS#1 private key, mode 0600) and
``trusted_keys.json`` (``harness-trusted-keys-v1`` with the public key). Point
``MARKET_AGENT_HARNESS_SIGNING_KEY_FILE`` at the key and
``MARKET_AGENT_HARNESS_TRUSTED_KEYS`` at the trusted-keys file. Production
does not use this: its key lives in a key service and only the public PEM is
added to the trusted-keys file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from market_agent.workflow_execution_backend import TRUSTED_KEYS_SCHEMA_VERSION

from deployment.host.rsa_keys import generate_private_key, private_key_pem, public_key_pem


def write_key_pair(out_dir: str | Path, key_id: str) -> tuple[Path, Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    key = generate_private_key()
    key_path = directory / f"{key_id}.key"
    descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii") as handle:
        handle.write(private_key_pem(key))
    os.chmod(key_path, 0o600)
    trusted_path = directory / "trusted_keys.json"
    trusted_path.write_text(json.dumps({
        "schema_version": TRUSTED_KEYS_SCHEMA_VERSION,
        "keys": {key_id: public_key_pem(key.public_key)},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return key_path, trusted_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--key-id", required=True, help="lowercase, hyphen-separated, e.g. host-rsa-staging-1")
    args = parser.parse_args(argv)
    key_path, trusted_path = write_key_pair(args.out_dir, args.key_id)
    print(f"private key: {key_path}\ntrusted keys: {trusted_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
