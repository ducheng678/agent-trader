"""SEC-09: watcher fetch hardening (SSRF, host allowlist, caps, no credentials) and proxy fixes."""

from __future__ import annotations

import importlib.util
import stat
import sys
import types
from pathlib import Path
from xml.etree.ElementTree import ParseError

import pytest
import requests
from defusedxml import DefusedXmlException

from watchers.safe_fetch import (
    FetchLimits,
    FetchRefused,
    SafeFetcher,
    address_is_public,
    credential_free_session,
    host_allowed,
    media_limits_for,
    safe_xml_fromstring,
)

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ["93.184.216.34"]


class FakeResponse:
    def __init__(self, status=200, headers=None, chunks=(b"img",)):
        self.status_code = status
        self.headers = {"Content-Type": "image/jpeg", **(headers or {})}
        self._chunks = list(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        yield from self._chunks


class FakeSession:
    def __init__(self, responses):
        self.headers = {"User-Agent": "test"}
        self.cookies = requests.cookies.RequestsCookieJar()
        self.responses = dict(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses[url]


def _fetcher(responses, *, resolver=lambda host, port: PUBLIC, **limits):
    session = FakeSession(responses)
    fetcher = SafeFetcher(
        session, FetchLimits(allowed_hosts=("truthsocial.com", "*.truthsocial.com"), **limits), resolver=resolver
    )
    return fetcher, session


@pytest.mark.parametrize(
    "host, allowed",
    [
        ("truthsocial.com", True),
        ("static-assets-1.truthsocial.com", True),
        ("TRUTHSOCIAL.COM.", True),
        ("eviltruthsocial.com", False),
        ("truthsocial.com.evil.example", False),
        ("127.0.0.1", False),
        ("", False),
    ],
)
def test_host_allowlist(host, allowed):
    assert host_allowed(host, ["truthsocial.com", "*.truthsocial.com"]) is allowed


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.5", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1",
     "0.0.0.0", "::1", "fe80::1", "::ffff:127.0.0.1", "fc00::1", "224.0.0.1", "not-an-ip"],
)
def test_non_public_addresses_are_refused(address):
    assert address_is_public(address) is False


def test_public_address_is_allowed():
    assert address_is_public("93.184.216.34") and address_is_public("2606:4700:4700::1111")


def test_download_within_limits(tmp_path):
    url = "https://static-assets-1.truthsocial.com/a.jpg"
    fetcher, session = _fetcher({url: FakeResponse(chunks=[b"ab", b"cd"])})
    saved = fetcher.download(url, tmp_path / "out" / "img", timeout=5, suffix_for=lambda ct: ".jpg")
    assert saved.name == "img.jpg" and saved.read_bytes() == b"abcd"
    _, kwargs = session.calls[0]
    assert kwargs["allow_redirects"] is False
    assert kwargs["headers"] == {"Cookie": None, "Authorization": None}


@pytest.mark.parametrize(
    "url, reason",
    [
        ("https://evil.example/a.jpg", "allowlist"),
        ("http://truthsocial.com/a.jpg", "scheme"),
        ("file:///etc/passwd", "scheme"),
        ("https://truthsocial.com:8443/a.jpg", "port"),
        ("https://user:pw@truthsocial.com/a.jpg", "credentials"),
        ("https://127.0.0.1/a.jpg", "allowlist"),
    ],
)
def test_refused_urls_are_never_requested(tmp_path, url, reason):
    fetcher, session = _fetcher({})
    with pytest.raises(FetchRefused, match=reason):
        fetcher.download(url, tmp_path / "x", timeout=5)
    assert session.calls == []


@pytest.mark.parametrize("resolved", [["169.254.169.254"], ["127.0.0.1"], ["93.184.216.34", "10.0.0.1"], []])
def test_ssrf_allowed_host_resolving_to_private_address_fails_closed(tmp_path, resolved):
    url = "https://media.truthsocial.com/a.jpg"
    fetcher, session = _fetcher({url: FakeResponse()}, resolver=lambda host, port: resolved)
    with pytest.raises(FetchRefused):
        fetcher.download(url, tmp_path / "x", timeout=5)
    assert session.calls == []


def test_dns_failure_fails_closed(tmp_path):
    def broken(host, port):
        raise OSError("no dns")

    fetcher, session = _fetcher({}, resolver=broken)
    with pytest.raises(FetchRefused, match="cannot resolve"):
        fetcher.download("https://truthsocial.com/a.jpg", tmp_path / "x", timeout=5)


def test_redirect_to_disallowed_host_or_proxy_controller_is_refused(tmp_path):
    start = "https://truthsocial.com/a.jpg"
    for target in ("http://127.0.0.1:9097/configs", "https://evil.example/a.jpg", "https://169.254.169.254/latest"):
        fetcher, session = _fetcher({start: FakeResponse(status=302, headers={"Location": target})})
        with pytest.raises(FetchRefused):
            fetcher.download(start, tmp_path / "x", timeout=5)
        assert [call[0] for call in session.calls] == [start]


def test_allowed_redirect_is_followed_and_capped(tmp_path):
    a, b = "https://truthsocial.com/a.jpg", "https://static.truthsocial.com/b.jpg"
    fetcher, _ = _fetcher({a: FakeResponse(status=301, headers={"Location": b}), b: FakeResponse(chunks=[b"ok"])})
    assert fetcher.download(a, tmp_path / "x.jpg", timeout=5).read_bytes() == b"ok"
    loop, _ = _fetcher({a: FakeResponse(status=302, headers={"Location": a})}, max_redirects=2)
    with pytest.raises(FetchRefused, match="redirects"):
        loop.download(a, tmp_path / "y.jpg", timeout=5)


def test_size_and_content_type_caps(tmp_path):
    url = "https://truthsocial.com/a.jpg"
    declared, _ = _fetcher({url: FakeResponse(headers={"Content-Length": "999"})}, max_bytes=10)
    with pytest.raises(FetchRefused, match="declared size"):
        declared.download(url, tmp_path / "a.jpg", timeout=5)
    streamed, _ = _fetcher({url: FakeResponse(chunks=[b"x" * 6, b"x" * 6])}, max_bytes=10)
    with pytest.raises(FetchRefused, match="exceeds"):
        streamed.download(url, tmp_path / "b.jpg", timeout=5)
    assert not list(tmp_path.glob("*b.jpg*")), "a partial download must not be left behind"
    for content_type in ("text/html", "image/svg+xml", ""):
        typed, _ = _fetcher({url: FakeResponse(headers={"Content-Type": content_type})})
        with pytest.raises(FetchRefused, match="content type"):
            typed.download(url, tmp_path / "c.jpg", timeout=5)


def test_session_with_credentials_is_refused_and_can_be_cleaned(tmp_path):
    url = "https://truthsocial.com/a.jpg"
    fetcher, session = _fetcher({url: FakeResponse()})
    session.headers["Cookie"] = "_session=abc"
    with pytest.raises(FetchRefused, match="credential"):
        fetcher.download(url, tmp_path / "a.jpg", timeout=5)
    session.headers["Authorization"] = "Bearer t"
    session.cookies.set("sid", "1")
    credential_free_session(session)
    assert "Cookie" not in session.headers and "Authorization" not in session.headers and not len(session.cookies)
    assert fetcher.download(url, tmp_path / "a.jpg", timeout=5).exists()


def test_media_limits_come_from_the_policy():
    limits = media_limits_for("truth_social")
    assert "*.truthsocial.com" in limits.allowed_hosts
    assert limits.max_bytes == 10485760 and limits.refuse_private_addresses
    assert media_limits_for("unknown_source").allowed_hosts == ()


@pytest.mark.parametrize("module_name, cls_name", [
    ("watchers.truth_social_watcher", "TruthSocialWatcher"),
    ("watchers.truth_social_requests_watcher", "TruthSocialRequestsWatcher"),
])
def test_truth_social_media_fetch_has_no_cookie_and_refuses_internal_urls(monkeypatch, tmp_path, module_name, cls_name):
    monkeypatch.setenv("TRUTHSOCIAL_TOKEN", "test-token")
    monkeypatch.setenv("TRUTHSOCIAL_COOKIE_HEADER", "_session=secret-cookie")
    module = __import__(module_name, fromlist=[cls_name])
    monkeypatch.setattr(module, "TRUTH_MEDIA_DIR", tmp_path / "media")
    watcher = getattr(module, cls_name)("realDonaldTrump")
    assert "Cookie" not in watcher.media_session.headers
    assert "Authorization" not in watcher.media_session.headers
    requested = []
    monkeypatch.setattr(watcher.media_session, "get", lambda url, **kw: requested.append(url) or FakeResponse())
    monkeypatch.setattr(watcher.media_fetcher, "resolver", lambda host, port: PUBLIC)
    post = {
        "id": "1", "created_at": "2026-11-28T00:00:00Z",
        "media_attachments": [{"id": "m", "type": "image", "url": "http://127.0.0.1:9097/configs",
                               "remote_url": "https://evil.example/x.jpg",
                               "preview_url": "https://static-assets-1.truthsocial.com/p.jpg"}],
    }
    saved = watcher._download_images_for_post(post)
    assert requested == ["https://static-assets-1.truthsocial.com/p.jpg"]
    assert len(saved) == 1
    only_bad = {**post, "id": "2", "media_attachments": [{"id": "n", "type": "image", "url": "https://169.254.169.254/x"}]}
    with pytest.raises(FetchRefused):
        watcher._download_images_for_post(only_bad)


# --------------------------------------------------------------------------- XML


BILLION_LAUGHS = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">]>
<rss><channel><item><title>&lol2;</title></item></channel></rss>"""
EXTERNAL_ENTITY = b"""<?xml version="1.0"?>
<!DOCTYPE r [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><rss><channel><item><title>&xxe;</title></item></channel></rss>"""


@pytest.mark.parametrize("payload", [BILLION_LAUGHS, EXTERNAL_ENTITY])
def test_safe_xml_parser_refuses_entities(payload):
    with pytest.raises(DefusedXmlException):
        safe_xml_fromstring(payload)


def test_rss_watcher_uses_the_safe_parser():
    from watchers.common import RssWatcher

    watcher = RssWatcher("test_feed", "https://example.invalid/feed.xml", 60)
    ok = types.SimpleNamespace(content=b"<rss><channel><item><title>t</title></item></channel></rss>", text="")
    assert watcher._parse_xml_root(ok).tag == "rss"
    with pytest.raises(DefusedXmlException):
        watcher._parse_xml_root(types.SimpleNamespace(content=BILLION_LAUGHS, text=BILLION_LAUGHS.decode()))
    with pytest.raises(ParseError):
        watcher._parse_xml_root(types.SimpleNamespace(content=b"<rss>", text="<rss>"))


# --------------------------------------------------------------------------- proxy


def _render_module(tmp_path, monkeypatch):
    path = ROOT / "scripts" / "proxy" / "render_mihomo_config.py"
    spec = importlib.util.spec_from_file_location("render_mihomo_config_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    runtime = tmp_path / "runtime" / "proxy" / "mihomo"
    monkeypatch.setattr(module, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(module, "CONFIG_PATH", runtime / "config.yaml")
    monkeypatch.setattr(module, "NODES_PATH", runtime / "nodes.json")
    monkeypatch.setattr(module, "SECRET_PATH", runtime / "controller.secret")
    return module, runtime


def test_proxy_forces_certificate_verification(tmp_path, monkeypatch):
    module, _ = _render_module(tmp_path, monkeypatch)
    node, wanted_insecure = module._parse_trojan_uri("trojan://pw@node.example:443?allowInsecure=1&sni=x#n", 1, 1)
    assert wanted_insecure is True and node.skip_cert_verify is False
    node, wanted_insecure = module._parse_trojan_uri("trojan://pw@node.example:443?skip-cert-verify=true#n", 1, 2)
    assert wanted_insecure is True and node.skip_cert_verify is False


def test_proxy_controller_secret_is_generated_once_and_owner_only(tmp_path, monkeypatch):
    module, runtime = _render_module(tmp_path, monkeypatch)
    monkeypatch.delenv("MIHOMO_EXTERNAL_CONTROLLER_SECRET", raising=False)
    first = module.controller_secret(runtime / "controller.secret")
    assert len(first) >= 32
    assert module.controller_secret(runtime / "controller.secret") == first
    assert stat.S_IMODE((runtime / "controller.secret").stat().st_mode) == 0o600
    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
    monkeypatch.setenv("MIHOMO_EXTERNAL_CONTROLLER_SECRET", "configured-secret")
    assert module.controller_secret(runtime / "controller.secret") == "configured-secret"


def test_proxy_render_writes_owner_only_config_with_secret_and_verification(tmp_path, monkeypatch):
    module, runtime = _render_module(tmp_path, monkeypatch)
    monkeypatch.delenv("MIHOMO_EXTERNAL_CONTROLLER_SECRET", raising=False)
    monkeypatch.setattr(module, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(module, "_subscription_urls", lambda: ["https://sub.example/x"])
    monkeypatch.setattr(
        module, "_fetch_subscription_lines",
        lambda url: ["trojan://node-password@node.example:443?allowInsecure=1&sni=node.example#Node"],
    )
    fake = types.ModuleType("watch_free_sources_modular")
    fake.build_watchers = lambda: []
    monkeypatch.setitem(sys.modules, "watch_free_sources_modular", fake)
    assert module.main() == 0
    config = (runtime / "config.yaml").read_text()
    assert "skip-cert-verify: true" not in config and "skip-cert-verify: false" in config
    secret = (runtime / "controller.secret").read_text().strip()
    assert secret and f"secret: '{secret}'" in config
    for name in ("config.yaml", "nodes.json", "controller.secret"):
        assert stat.S_IMODE((runtime / name).stat().st_mode) == 0o600, name
    assert "node-password" not in (runtime / "nodes.json").read_text()


def test_proxy_refresh_never_passes_the_secret_in_argv():
    script = (ROOT / "scripts" / "proxy" / "refresh_mihomo_if_due.sh").read_text()
    invocation = next(line for line in script.splitlines() if line.startswith("if python3 -"))
    assert "secret\"" not in invocation.replace("SECRET_PATH", "")
    assert '"$SECRET_PATH"' in invocation
    assert "MIHOMO_EXTERNAL_CONTROLLER_SECRET" not in script


def test_failover_reads_the_generated_secret(tmp_path, monkeypatch):
    import watchers.proxy_failover as failover

    secret_file = tmp_path / "controller.secret"
    secret_file.write_text("from-file\n")
    monkeypatch.setattr(failover, "CONTROLLER_SECRET_PATH", secret_file)
    monkeypatch.delenv("MIHOMO_EXTERNAL_CONTROLLER_SECRET", raising=False)
    assert failover.mihomo_controller_secret() == "from-file"
    monkeypatch.setenv("MIHOMO_EXTERNAL_CONTROLLER_SECRET", "from-env")
    assert failover.mihomo_controller_secret() == "from-env"
