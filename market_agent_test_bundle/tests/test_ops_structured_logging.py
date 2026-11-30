from __future__ import annotations

import io
import json
import logging

import pytest

from market_agent import logging_utils
from market_agent.ops import structured_logging as sl

PRIVATE_KEY = "0x" + "ab" * 32


@pytest.fixture(autouse=True)
def _clean_logging(monkeypatch):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    sl.reset_process_logging()
    yield
    sl.reset_process_logging()


def _record(message="hello", **extra):
    record = logging.LogRecord("market_agent.test", logging.WARNING, __file__, 1, message, None, None)
    record.__dict__.update(extra)
    return record


def test_resolve_log_format_defaults_to_json_only_in_production():
    # Unset is strict (security.environment.is_strict): JSON.
    assert sl.resolve_log_format({}) == "json"
    assert sl.resolve_log_format({"MARKET_AGENT_ENVIRONMENT": "test", "ENABLE_LIVE_TRADING": "true"}) == "json"
    assert sl.resolve_log_format({"MARKET_AGENT_ENVIRONMENT": "development"}) == "text"
    assert sl.resolve_log_format({"MARKET_AGENT_ENVIRONMENT": "production"}) == "json"
    assert sl.resolve_log_format({"MARKET_AGENT_ENVIRONMENT": "production", "LOG_FORMAT": "text"}) == "text"
    assert sl.resolve_log_format({"LOG_FORMAT": "JSON"}) == "json"
    assert sl.resolve_log_format({"LOG_FORMAT": "bogus", "MARKET_AGENT_ENVIRONMENT": "test"}) == "text"


def test_json_formatter_emits_required_fields_and_extras():
    formatter = sl.JsonLinesFormatter("trader")
    with sl.bind_trace_id("trace-123"):
        line = formatter.format(_record("order sent", symbol="BTC", size=0.1))
    payload = json.loads(line)
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "market_agent.test"
    assert payload["message"] == "order sent"
    assert payload["trace_id"] == "trace-123"
    assert payload["service"] == "trader"
    assert payload["symbol"] == "BTC" and payload["size"] == 0.1
    assert payload["ts"].endswith("Z") and "T" in payload["ts"]


def test_json_formatter_includes_exception():
    formatter = sl.JsonLinesFormatter()
    try:
        raise RuntimeError(f"boom {PRIVATE_KEY}")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    payload = json.loads(formatter.format(record))
    assert "RuntimeError" in payload["exception"]
    assert PRIVATE_KEY not in payload["exception"]


@pytest.mark.parametrize(
    "key",
    ["api_key", "HL_SECRET_KEY", "access_token", "password", "Set-Cookie", "Authorization", "apiKey", "privateKey"],
)
def test_sensitive_keys_are_masked(key):
    assert sl.is_sensitive_key(key)
    assert sl.redact({key: "value"}) == {key: sl.REDACTED}


@pytest.mark.parametrize("key", ["input_tokens", "keyword", "monkey", "symbol", "trace_id", "item_id"])
def test_ordinary_keys_stay_visible(key):
    assert not sl.is_sensitive_key(key)
    assert sl.redact({key: 5}) == {key: 5}


def test_redact_text_masks_private_keys_bearer_and_assignments():
    text = f"signer={PRIVATE_KEY} hdr=Bearer abc.DEF-123 api_key=sk-live-1 password: 'hunter2' tokens=55"
    masked = sl.redact_text(text)
    assert PRIVATE_KEY not in masked
    assert "abc.DEF-123" not in masked
    assert "sk-live-1" not in masked
    assert "hunter2" not in masked
    assert "Bearer " + sl.REDACTED in masked
    assert "tokens=55" in masked
    # A 0x address (40 hex) is not a private key and stays.
    address = "0x" + "1" * 40
    assert sl.redact_text(address) == address


def test_redact_nested_structures():
    value = {"outer": [{"secret": "s", "note": f"key {PRIVATE_KEY}"}], "count": 2}
    redacted = sl.redact(value)
    assert redacted["outer"][0]["secret"] == sl.REDACTED
    assert PRIVATE_KEY not in redacted["outer"][0]["note"]
    assert redacted["count"] == 2


def test_formatter_redacts_extra_fields_and_message():
    formatter = sl.JsonLinesFormatter()
    line = formatter.format(_record(f"using {PRIVATE_KEY}", api_key="sk-1", headers={"Authorization": "Bearer x"}))
    assert PRIVATE_KEY not in line and "sk-1" not in line and "Bearer x" not in line
    payload = json.loads(line)
    assert payload["api_key"] == sl.REDACTED
    assert payload["headers"]["Authorization"] == sl.REDACTED


def test_redacting_filter_masks_text_handler_output():
    stream = io.StringIO()
    sl.configure_process_logging("trader", log_format="text", stream=stream)
    logging.getLogger("market_agent.test").warning("token=%s", "abc123")
    assert stream.getvalue().strip() == f"token={sl.REDACTED}"


def test_configure_process_logging_json_is_idempotent():
    stream = io.StringIO()
    sl.configure_process_logging("watcher", log_format="json", stream=stream)
    sl.configure_process_logging("watcher", log_format="json", stream=stream)
    logging.getLogger("market_agent.test").info("once", extra={"source": "fed"})
    lines = [line for line in stream.getvalue().splitlines() if line]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["service"] == "watcher" and payload["source"] == "fed"
    assert sl.current_log_format() == "json"


def test_configure_rejects_unknown_format():
    with pytest.raises(ValueError):
        sl.configure_process_logging("trader", log_format="xml")


def test_print_line_text_mode_output_is_unchanged(capsys):
    logging_utils.print_line("[openai_call_start]", "phase=a", sep=" ")
    logging_utils.print_line("a", "b", sep="-", end="!\n")
    assert capsys.readouterr().out == "[openai_call_start] phase=a\na-b!\n"


def test_print_line_json_mode_parses_tag_and_fields(capsys, monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "json")
    with sl.bind_trace_id("t-1"):
        logging_utils.print_line(f"[openai_call_failed] phase=entry attempt=2/3 key={PRIVATE_KEY}")
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    payload = json.loads(out[0])
    assert payload["event"] == "openai_call_failed"
    assert payload["level"] == "ERROR"
    assert payload["trace_id"] == "t-1"
    assert payload["fields"]["phase"] == "entry"
    assert payload["fields"]["key"] == sl.REDACTED
    assert PRIVATE_KEY not in out[0]


def test_print_line_json_via_configured_handler(capsys):
    sl.configure_process_logging("trader", log_format="json")
    logging_utils.print_line("plain message")
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["message"] == "plain message" and payload["service"] == "trader"


def test_log_event_text_and_json(capsys, monkeypatch):
    logging_utils.log_event("order_sent", symbol="BTC", api_key="sk-1")
    assert capsys.readouterr().out.strip() == f"[order_sent] symbol=BTC api_key={sl.REDACTED}"
    monkeypatch.setenv("LOG_FORMAT", "json")
    logging_utils.log_event("order_sent", level="warning", symbol="BTC", api_key="sk-1")
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["event"] == "order_sent" and payload["level"] == "WARNING"
    assert payload["fields"] == {"symbol": "BTC", "api_key": sl.REDACTED}


def test_bind_trace_id_nests_and_restores(no_bound_trace):
    assert sl.get_trace_id() == ""
    with sl.bind_trace_id("outer"):
        with sl.bind_trace_id() as inner:
            assert sl.get_trace_id() == inner and len(inner) == 32
        assert sl.get_trace_id() == "outer"
    assert sl.get_trace_id() == ""
    token = sl.set_trace_id("manual")
    assert sl.get_trace_id() == "manual"
    sl.reset_trace_id(token)
    assert sl.get_trace_id() == ""


def test_event_trace_id_is_stable_and_respects_existing():
    event = {"source": "fed", "item_id": "abc"}
    first = sl.ensure_event_trace_id(event)
    assert event["trace_id"] == first and len(first) == 32
    assert sl.event_trace_id({"source": "fed", "item_id": "abc"}) == first
    assert sl.event_trace_id({"source": "fed", "item_id": "other"}) != first
    assert sl.ensure_event_trace_id({"trace_id": "given"}) == "given"
    assert sl.event_trace_id({"raw": {"trace_id": "nested"}}) == "nested"
    assert sl.ensure_event_trace_id(event) == first


def test_event_trace_id_matches_watcher_dataclass():
    from watchers.common import Event

    watcher_event = Event(source="fed", item_id="abc", title="t", url="u")
    assert sl.event_trace_id(watcher_event) == sl.event_trace_id({"source": "fed", "item_id": "abc"})


def test_stdout_bridge_turns_bare_prints_into_json(capsys):
    sl.configure_process_logging("trader", log_format="json")
    try:
        print("[new_events] count=2 latest=fed")
        print("block line 1\nblock line 2")
        print("partial", end="")
        print(" done")
    finally:
        sl.reset_process_logging()
    lines = capsys.readouterr().out.strip().splitlines()
    payloads = [json.loads(line) for line in lines]
    assert [p["message"] for p in payloads] == [
        "[new_events] count=2 latest=fed",
        "block line 1\nblock line 2",
        "partial done",
    ]
    assert payloads[0]["event"] == "new_events" and payloads[0]["service"] == "trader"
    import sys

    assert not isinstance(sys.stdout, sl.StdoutJsonBridge)


def test_text_mode_does_not_install_bridge():
    import sys

    sl.configure_process_logging("trader", log_format="text")
    assert not isinstance(sys.stdout, sl.StdoutJsonBridge)
