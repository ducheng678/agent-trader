"""Hardened fetches of URLs that come from source responses (blueprint SEC-09).

A watcher that downloads a media URL found in an API response is fetching an
address chosen by whoever wrote that response. ``SafeFetcher`` bounds that:

* the host must match the source's allowlist (``watcher_fetch.media_hosts`` in
  the security policy; ``*.example.com`` matches subdomains only);
* only ``https`` (and ``http`` when allowed) on the default ports;
* the host must not resolve to a private, loopback, link-local, multicast,
  reserved or otherwise non-global address (server-side request forgery);
  resolution failure refuses the fetch;
* redirects are followed by hand, at most ``max_redirects`` times, and each
  hop is checked again;
* no credentials: the session must not carry ``Authorization`` or ``Cookie``
  headers or cookies, and the request sends none;
* the response ``Content-Type`` must be on the allowlist and the body must
  stay under ``max_bytes`` (checked against ``Content-Length`` and while
  streaming).

Residual risk: the address is checked before ``requests`` connects, so a DNS
answer that changes between the check and the connection (rebinding) is not
caught. The host allowlist is what makes that hard to exploit.

``safe_xml_fromstring`` parses feeds with ``defusedxml``, which refuses entity
expansion and external entities.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlsplit

import defusedxml.ElementTree as _defused_et

_logger = logging.getLogger("watchers.safe_fetch")

DEFAULT_MEDIA_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MEDIA_CONTENT_TYPES: Tuple[str, ...] = ("image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif")
DEFAULT_MAX_REDIRECTS = 3
DEFAULT_MEDIA_HOSTS: Mapping[str, Tuple[str, ...]] = {"truth_social": ("truthsocial.com", "*.truthsocial.com")}
_CREDENTIAL_HEADERS = ("authorization", "cookie", "proxy-authorization")
_REDIRECT_CODES = {301, 302, 303, 307, 308}

Resolver = Callable[[str, int], Sequence[str]]


class FetchRefused(RuntimeError):
    """The fetch was refused before or while reading the response."""


def safe_xml_fromstring(data: bytes | str) -> Any:
    """``ElementTree.fromstring`` that refuses DTD entities and external references."""
    return _defused_et.fromstring(data)


def system_resolver(host: str, port: int) -> Sequence[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


def address_is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_global) and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local)


def host_allowed(host: str, patterns: Iterable[str]) -> bool:
    name = str(host or "").strip().lower().rstrip(".")
    if not name:
        return False
    for pattern in patterns:
        rule = str(pattern or "").strip().lower().rstrip(".")
        if not rule:
            continue
        if rule.startswith("*."):
            if name.endswith(rule[1:]) and name != rule[2:]:
                return True
        elif name == rule:
            return True
    return False


@dataclass(frozen=True)
class FetchLimits:
    allowed_hosts: Tuple[str, ...]
    max_bytes: int = DEFAULT_MEDIA_MAX_BYTES
    content_types: Tuple[str, ...] = DEFAULT_MEDIA_CONTENT_TYPES
    max_redirects: int = DEFAULT_MAX_REDIRECTS
    refuse_private_addresses: bool = True
    allow_http: bool = False


def media_limits_for(source: str, policy_data: Optional[Mapping[str, Any]] = None) -> FetchLimits:
    """Media-fetch limits of ``source`` from the active security policy, or the built-in defaults.

    The defaults equal ``security/policy/base.yaml``; a policy that cannot be
    loaded never widens them.
    """
    section: Mapping[str, Any] = {}
    if policy_data is None:
        try:
            from market_agent.security.policy import active_policy

            section = active_policy().section("watcher_fetch")
        except Exception as exc:  # the policy refuses to load: keep the built-in limits
            _logger.warning("security policy unavailable for watcher fetch limits, using defaults: %s", exc)
    else:
        section = policy_data.get("watcher_fetch", {}) or {}
    hosts_by_source = section.get("media_hosts") or DEFAULT_MEDIA_HOSTS
    return FetchLimits(
        allowed_hosts=tuple(hosts_by_source.get(source, ()) or ()),
        max_bytes=int(section.get("media_max_bytes", DEFAULT_MEDIA_MAX_BYTES)),
        content_types=tuple(section.get("media_content_types", DEFAULT_MEDIA_CONTENT_TYPES)),
        max_redirects=int(section.get("max_redirects", DEFAULT_MAX_REDIRECTS)),
        refuse_private_addresses=bool(section.get("refuse_private_addresses", True)),
    )


@dataclass
class SafeFetcher:
    session: Any
    limits: FetchLimits
    resolver: Resolver = field(default=system_resolver)

    def check_url(self, url: str) -> str:
        parts = urlsplit(str(url or "").strip())
        schemes = {"https", "http"} if self.limits.allow_http else {"https"}
        if parts.scheme.lower() not in schemes:
            raise FetchRefused(f"scheme {parts.scheme or '<none>'!r} is not allowed")
        if parts.username or parts.password:
            raise FetchRefused("credentials in the URL are not allowed")
        host = (parts.hostname or "").lower()
        try:
            port = parts.port
        except ValueError as exc:
            raise FetchRefused(f"invalid port in {url!r}") from exc
        default_port = 443 if parts.scheme.lower() == "https" else 80
        if port not in (None, default_port):
            raise FetchRefused(f"port {port} is not allowed")
        if not host_allowed(host, self.limits.allowed_hosts):
            raise FetchRefused(f"host {host or '<none>'!r} is not on the allowlist")
        if self.limits.refuse_private_addresses:
            try:
                addresses = list(self.resolver(host, port or default_port))
            except OSError as exc:
                raise FetchRefused(f"cannot resolve {host}: {exc}") from exc
            if not addresses:
                raise FetchRefused(f"{host} resolved to no address")
            for address in addresses:
                if not address_is_public(address):
                    raise FetchRefused(f"{host} resolves to non-public address {address}")
        return host

    def _check_session(self) -> None:
        headers = {str(key).lower() for key in (getattr(self.session, "headers", None) or {})}
        leaked = sorted(headers & set(_CREDENTIAL_HEADERS))
        if leaked:
            raise FetchRefused(f"media session carries credential headers: {', '.join(leaked)}")
        jar = getattr(self.session, "cookies", None)
        if jar is not None and len(jar):
            raise FetchRefused("media session carries cookies")

    def download(self, url: str, dest_path: Path, *, timeout: float, suffix_for: Callable[[str], str] = lambda _ct: "") -> Path:
        """Stream ``url`` into ``dest_path`` within the limits; returns the final path.

        A partially written file is removed when a limit trips mid-stream.
        """
        self._check_session()
        current = url
        for _hop in range(self.limits.max_redirects + 1):
            self.check_url(current)
            response = self.session.get(
                current, stream=True, timeout=timeout, allow_redirects=False,
                headers={"Cookie": None, "Authorization": None},
            )
            with response:
                status = int(getattr(response, "status_code", 0) or 0)
                if status in _REDIRECT_CODES:
                    location = (getattr(response, "headers", {}) or {}).get("Location", "")
                    if not location:
                        raise FetchRefused(f"redirect from {current} without a Location")
                    current = urljoin(current, location)
                    continue
                response.raise_for_status()
                return self._save(response, dest_path, suffix_for)
        raise FetchRefused(f"more than {self.limits.max_redirects} redirects")

    def _save(self, response: Any, dest_path: Path, suffix_for: Callable[[str], str]) -> Path:
        headers = getattr(response, "headers", {}) or {}
        content_type = str(headers.get("Content-Type", "") or "").split(";", 1)[0].strip().lower()
        if content_type not in self.limits.content_types:
            raise FetchRefused(f"content type {content_type or '<none>'!r} is not allowed")
        declared = str(headers.get("Content-Length", "") or "").strip()
        if declared.isdigit() and int(declared) > self.limits.max_bytes:
            raise FetchRefused(f"declared size {declared} exceeds {self.limits.max_bytes} bytes")
        final_path = dest_path
        if not final_path.suffix:
            inferred = suffix_for(content_type)
            if inferred:
                final_path = final_path.with_suffix(inferred)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{final_path.name}.", dir=str(final_path.parent))
        written = 0
        try:
            with os.fdopen(fd, "wb") as handle:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > self.limits.max_bytes:
                        raise FetchRefused(f"body exceeds {self.limits.max_bytes} bytes")
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, final_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise
        return final_path


def credential_free_session(session: Any) -> Any:
    """Drop credential headers and cookies from a media session."""
    for name in list(getattr(session, "headers", {}) or {}):
        if str(name).lower() in _CREDENTIAL_HEADERS:
            del session.headers[name]
    jar = getattr(session, "cookies", None)
    if jar is not None:
        jar.clear()
    return session
