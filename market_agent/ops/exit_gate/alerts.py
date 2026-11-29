"""Fire a synthetic alert through the configured Alertmanager and record receipt.

    python -m market_agent.ops.exit_gate fire-test-alert --alertname ModelBudgetAbove80Percent
    python -m market_agent.ops.exit_gate fire-test-alert --confirm <test_id> --receipt-code <code> --confirmed-by alice

The first call posts one alert to ``$ALERTMANAGER_URL/api/v2/alerts`` with the
rule's own labels (so it follows the real route to a person), plus
``exit_gate_test="true"``, and a one-time receipt code in its annotations. The
code is not printed: the person who received the notification reads it there.
The second call checks the code and only then writes an ``alert_fired`` drill
record. Without the code nothing is recorded, so a push that never reached
anyone cannot count. Passing ``--confirmed-by`` on the first call asks for the
code interactively instead.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import glob
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import secrets
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit
import urllib.request

from market_agent.ops.exit_gate.drills import DEFAULT_DRILLS_DIR, build_record, parse_time, write_drill_record

ALERT_TEST_SCHEMA = "exit-gate-alert-test-v1"
DEFAULT_PENDING_DIR = Path("runtime") / "exit_gate" / "alert_tests"
CONFIRM_WITHIN = timedelta(hours=24)
ALERT_DURATION = timedelta(minutes=10)

Transport = Callable[[str, bytes, Mapping[str, str], float], int]


class AlertTestError(RuntimeError):
    pass


def alertmanager_url(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    url = str(source.get("ALERTMANAGER_URL", "") or "").strip().rstrip("/")
    if not url:
        raise AlertTestError("ALERTMANAGER_URL is not set")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise AlertTestError("ALERTMANAGER_URL must be an http(s) URL")
    return url


def _redacted(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    netloc = host + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def rule_labels(alertname: str, rules_root: Path, patterns: tuple[str, ...] = ("ops/alerts/*.rules.yml",)) -> Optional[dict[str, str]]:
    """The labels of the alert rule named ``alertname`` (``None`` when no rule has that name)."""

    import yaml

    for pattern in patterns:
        for name in sorted(glob.glob(str(rules_root / pattern))):
            if name.endswith(".test.yml"):
                continue
            data = yaml.safe_load(Path(name).read_text(encoding="utf-8")) or {}
            for group in data.get("groups") or ():
                for rule in (group or {}).get("rules") or ():
                    if isinstance(rule, Mapping) and rule.get("alert") == alertname:
                        return {str(k): str(v) for k, v in (rule.get("labels") or {}).items()}
    return None


def _urllib_transport(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> int:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310 - scheme checked: http(s) only
        return int(response.status)


def _code_hash(code: str) -> str:
    return sha256(code.strip().upper().encode("utf-8")).hexdigest()


def fire(alertname: str, *, rules_root: Path, url: str, pending_dir: Path = DEFAULT_PENDING_DIR,
         now: Optional[datetime] = None, transport: Transport = _urllib_transport,
         timeout: float = 10.0) -> tuple[dict[str, Any], Path]:
    """Push the test alert; returns the pending record (without the code) and where it was written."""

    labels = rule_labels(alertname, rules_root)
    if labels is None:
        raise AlertTestError(f"no alert rule named {alertname!r} in ops/alerts/*.rules.yml")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    test_id = secrets.token_hex(6)
    code = secrets.token_hex(3).upper()
    alert = {
        "labels": {**labels, "alertname": alertname, "exit_gate_test": "true", "instance": "exit-gate-test"},
        "annotations": {
            "summary": f"EXIT-GATE TEST of {alertname}. Receipt code {code}.",
            "description": f"Synthetic test alert {test_id}; nothing is wrong. Confirm receipt with: python -m "
                           f"market_agent.ops.exit_gate fire-test-alert --confirm {test_id} --receipt-code {code} "
                           "--confirmed-by <your name>",
        },
        "startsAt": moment.isoformat(),
        "endsAt": (moment + ALERT_DURATION).isoformat(),
        "generatorURL": "market_agent.ops.exit_gate",
    }
    endpoint = f"{url}/api/v2/alerts"
    status = transport(endpoint, json.dumps([alert]).encode("utf-8"), {"Content-Type": "application/json"}, timeout)
    if not 200 <= status < 300:
        raise AlertTestError(f"Alertmanager answered HTTP {status}")
    record = {"schema": ALERT_TEST_SCHEMA, "test_id": test_id, "alertname": alertname, "labels": alert["labels"],
              "pushed_at": moment.isoformat(timespec="seconds"), "alertmanager": _redacted(endpoint),
              "http_status": status, "receipt_code_sha256": _code_hash(code), "confirmed_at": None,
              "confirmed_by": None, "drill_record": None}
    pending_dir.mkdir(parents=True, exist_ok=True)
    path = pending_dir / f"{test_id}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record, path


def confirm(test_id: str, *, receipt_code: str, confirmed_by: str, pending_dir: Path = DEFAULT_PENDING_DIR,
            drills_dir: Path = DEFAULT_DRILLS_DIR, now: Optional[datetime] = None) -> Path:
    """Check the receipt code and write the ``alert_fired`` drill record; returns its path."""

    if not str(confirmed_by or "").strip():
        raise AlertTestError("--confirmed-by names the person who received the alert")
    if not test_id or any(ch not in "0123456789abcdef" for ch in test_id):
        raise AlertTestError("unknown test id")
    path = pending_dir / f"{test_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AlertTestError(f"no pending test alert {test_id}") from error
    if record.get("schema") != ALERT_TEST_SCHEMA:
        raise AlertTestError(f"{path} is not a test-alert record")
    if record.get("confirmed_at"):
        raise AlertTestError(f"test alert {test_id} was already confirmed")
    if not hmac.compare_digest(_code_hash(receipt_code), str(record.get("receipt_code_sha256"))):
        raise AlertTestError("the receipt code does not match the one sent with the alert")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pushed = parse_time(record.get("pushed_at"))
    if pushed is None or moment - pushed > CONFIRM_WITHIN:
        raise AlertTestError("the test alert is older than 24 hours; fire a new one")
    drill = build_record(
        kind="alert_fired", network="none", duration_seconds=max(0.0, (moment - pushed).total_seconds()),
        operator=confirmed_by, evidence=[str(path)], started_at=pushed, now=moment,
        recorded_by="market_agent.ops.exit_gate fire-test-alert",
        details={"alertname": record["alertname"], "test_id": test_id, "confirmed_by": confirmed_by.strip(),
                 "pushed_at": record["pushed_at"], "alertmanager": record.get("alertmanager"),
                 "http_status": record.get("http_status"), "labels": record.get("labels")})
    drill_path = write_drill_record(drill, drills_dir)
    record.update(confirmed_at=moment.isoformat(timespec="seconds"), confirmed_by=confirmed_by.strip(),
                  drill_record=str(drill_path))
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return drill_path
