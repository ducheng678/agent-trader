#!/usr/bin/env python3
"""Render runtime/proxy/mihomo/config.yaml from the Trojan subscriptions.

Security rules (blueprint 6.4 Proxy, SEC-09):

* certificate verification is always on: ``skip-cert-verify`` is written as
  false whatever the subscription asks for (``allowInsecure=1`` is ignored
  and reported on stderr);
* the external controller always has a secret: MIHOMO_EXTERNAL_CONTROLLER_SECRET
  if set, otherwise one generated once and kept in
  ``runtime/proxy/mihomo/controller.secret``; the effective secret is always
  written there (owner-only) so other scripts read it from the file instead
  of a command line;
* the runtime directory is 0700 and every file written here is 0600 (the
  config holds node passwords; nodes.json has them redacted).
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watchers.watcher_proxy_config import WatcherProxyTarget, build_proxy_targets_from_watchers, env_lookup

RUNTIME_DIR = ROOT / "runtime" / "proxy" / "mihomo"
CONFIG_PATH = RUNTIME_DIR / "config.yaml"
NODES_PATH = RUNTIME_DIR / "nodes.json"
SECRET_PATH = RUNTIME_DIR / "controller.secret"
FETCH_UA = os.getenv("TROJANFLARE_SUBSCRIPTION_USER_AGENT", "ClashMetaForAndroid/2.11.5")


@dataclass(frozen=True)
class TrojanNode:
    name: str
    server: str
    port: int
    password: str
    sni: str
    skip_cert_verify: bool

    def dedupe_key(self) -> tuple[str, int, str, str, bool]:
        return (self.server, self.port, self.password, self.sni, self.skip_cert_verify)


def _subscription_urls() -> list[str]:
    urls: list[str] = []
    combined = os.getenv("TROJANFLARE_SUBSCRIPTION_URLS", "")
    if combined.strip():
        urls.extend(item.strip() for item in combined.split(",") if item.strip())
    for key in (
        "TROJANFLARE_SUBSCRIPTION_URL_1",
        "TROJANFLARE_SUBSCRIPTION_URL_2",
        "TROJANFLARE_SUBSCRIPTION_URL_3",
    ):
        value = os.getenv(key, "").strip()
        if value:
            urls.append(value)
    deduped: list[str] = []
    seen: set[str] = set()
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        deduped.append(url)
    if not deduped:
        raise RuntimeError("No subscription URLs configured")
    return deduped


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _fetch_subscription_lines(url: str) -> list[str]:
    response = requests.get(
        url,
        timeout=20,
        headers={
            "User-Agent": FETCH_UA,
            "Accept": "*/*",
        },
    )
    response.raise_for_status()
    payload = response.text.strip()
    decoded = base64.b64decode(payload + "=" * (-len(payload) % 4)).decode("utf-8", "replace")
    return [line.strip() for line in decoded.splitlines() if line.strip()]


def _parse_bool(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _safe_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", ".", " "} else "_" for ch in name).strip()
    return cleaned[:96] or "node"


def write_private(path: Path, text: str) -> None:
    """Atomically write ``text`` to ``path`` with mode 0600 (never briefly world-readable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    os.chmod(path, 0o600)


def controller_secret(secret_path: Path | None = None) -> str:
    """The configured controller secret, else the stored one, else a new one; always stored owner-only."""
    secret_path = secret_path or SECRET_PATH
    secret = os.getenv("MIHOMO_EXTERNAL_CONTROLLER_SECRET", "").strip()
    if not secret:
        try:
            secret = secret_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            secret = ""
    if not secret:
        secret = secrets.token_urlsafe(32)
    write_private(secret_path, secret + "\n")
    return secret


def _parse_trojan_uri(uri: str, sub_idx: int, node_idx: int) -> tuple[TrojanNode, bool]:
    parsed = urlsplit(uri)
    if parsed.scheme != "trojan":
        raise ValueError(f"Unsupported proxy scheme: {parsed.scheme}")
    query = parse_qs(parsed.query or "", keep_blank_values=True)
    label = unquote(parsed.fragment or f"sub{sub_idx}-{node_idx}")
    return TrojanNode(
        name=f"{_safe_name(label)} [S{sub_idx}]",
        server=parsed.hostname or "",
        port=int(parsed.port or 443),
        password=unquote(parsed.username or ""),
        sni=(query.get("sni") or query.get("peer") or [parsed.hostname or ""])[0],
        # Verification is forced on; the subscription's request is only reported.
        skip_cert_verify=False,
    ), _parse_bool((query.get("allowInsecure") or query.get("skip-cert-verify") or ["0"])[0])


def _load_nodes(urls: list[str]) -> list[TrojanNode]:
    nodes: list[TrojanNode] = []
    seen: set[tuple[str, int, str, str, bool]] = set()
    for sub_idx, url in enumerate(urls, start=1):
        for node_idx, line in enumerate(_fetch_subscription_lines(url), start=1):
            node, wanted_insecure = _parse_trojan_uri(line, sub_idx, node_idx)
            if wanted_insecure:
                print(
                    f"[render_mihomo_config] {node.name}: subscription asks to skip certificate "
                    "verification; ignored (verification is always on)",
                    file=sys.stderr,
                )
            if node.dedupe_key() in seen:
                continue
            seen.add(node.dedupe_key())
            nodes.append(node)
    if not nodes:
        raise RuntimeError("No usable Trojan nodes parsed from subscriptions")
    return nodes


def _source_proxy_blocks(
    proxy_name_lines: str,
    default_interval: int,
    targets: list[WatcherProxyTarget],
) -> tuple[list[str], list[str]]:
    group_lines: list[str] = []
    rule_lines: list[str] = []
    for target in targets:
        health_interval = int(env_lookup(target.source_base, "PROXY_HEALTHCHECK_INTERVAL_SECONDS", str(default_interval)))
        group_lines.extend(
            [
                f"  - name: {target.auto_group}",
                "    type: url-test",
                f"    url: {_quote(target.healthcheck_url)}",
                f"    interval: {health_interval}",
                "    tolerance: 50",
                "    proxies:",
                proxy_name_lines,
                f"  - name: {target.selector_group}",
                "    type: select",
                "    proxies:",
                f"      - {target.auto_group}",
                "      - DIRECT",
                proxy_name_lines,
            ]
        )
        rule_lines.extend(f"  - DOMAIN-SUFFIX,{domain},{target.selector_group}" for domain in target.rule_domains)
    return group_lines, rule_lines


def main() -> int:
    load_dotenv(ROOT / ".env")
    from watch_free_sources_modular import build_watchers

    urls = _subscription_urls()
    nodes = _load_nodes(urls)
    mixed_port = int(os.getenv("MIHOMO_MIXED_PORT", "7897"))
    controller = os.getenv("MIHOMO_EXTERNAL_CONTROLLER", "127.0.0.1:9097").strip()
    secret = controller_secret()
    allow_lan = _bool_env("MIHOMO_ALLOW_LAN", False)
    log_level = os.getenv("MIHOMO_LOG_LEVEL", "info").strip() or "info"
    health_url = os.getenv("MIHOMO_HEALTHCHECK_URL", "https://www.gstatic.com/generate_204").strip()
    health_interval = int(os.getenv("MIHOMO_HEALTHCHECK_INTERVAL_SECONDS", "600"))
    proxy_blocks: list[str] = []
    proxy_names: list[str] = []
    for node in nodes:
        proxy_names.append(node.name)
        proxy_blocks.extend(
            [
                f"  - name: {_quote(node.name)}",
                "    type: trojan",
                f"    server: {_quote(node.server)}",
                f"    port: {node.port}",
                f"    password: {_quote(node.password)}",
                "    udp: true",
                f"    sni: {_quote(node.sni)}",
                "    skip-cert-verify: false",
            ]
        )
    proxy_name_lines = "\n".join(f"      - {_quote(name)}" for name in proxy_names)
    watcher_proxy_targets = build_proxy_targets_from_watchers(build_watchers())
    source_group_lines, source_rule_lines = _source_proxy_blocks(proxy_name_lines, health_interval, watcher_proxy_targets)
    config = "\n".join(
        [
            f"mixed-port: {mixed_port}",
            f"allow-lan: {'true' if allow_lan else 'false'}",
            "mode: rule",
            f"log-level: {log_level}",
            f"external-controller: {_quote(controller)}",
            f"secret: {_quote(secret)}",
            "",
            "proxies:",
            *proxy_blocks,
            "",
            "proxy-groups:",
            "  - name: TrojanFlare Auto",
            "    type: url-test",
            f"    url: {_quote(health_url)}",
            f"    interval: {health_interval}",
            "    tolerance: 50",
            "    proxies:",
            proxy_name_lines,
            *source_group_lines,
            "  - name: PROXY",
            "    type: select",
            "    proxies:",
            "      - TrojanFlare Auto",
            "      - DIRECT",
            proxy_name_lines,
            "",
            "rules:",
            *source_rule_lines,
            "  - MATCH,PROXY",
            "",
        ]
    )

    write_private(CONFIG_PATH, config)
    write_private(
        NODES_PATH,
        json.dumps(
            {
                "subscription_count": len(urls),
                "node_count": len(nodes),
                # Passwords stay in config.yaml only.
                "nodes": [{**node.__dict__, "password": "<redacted>"} for node in nodes],
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    print(CONFIG_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
