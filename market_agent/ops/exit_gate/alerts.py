"""Fire a synthetic alert through the configured Alertmanager and record receipt.

Both steps run under the exit-gate recorder (its service user, which alone
reads ``EXIT_GATE_RECORDER_KEY_FILE``)::

    sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate fire-test-alert \\
        --alertname ModelBudgetAbove80Percent
    sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate fire-test-alert \\
        --confirm <test_id> --receipt-code <code> --confirmed-by alice

The first call posts one alert to ``$ALERTMANAGER_URL/api/v2/alerts`` with the
rule's own labels (so it follows the real route to a person), plus
``exit_gate_test="true"``, and a one-time receipt code in its annotations. The
code is 128 random bits; it is never printed and never stored: the pending
file (mode 0600, in a 0700 directory) keeps only its HMAC under the recorder
key, so the file cannot be brute-forced into a code. The code expires after
:data:`CONFIRM_WITHIN`, is single use, and :data:`MAX_ATTEMPTS` wrong codes void
the test.

The second call authenticates the registered operator who received the
notification (``ops/operators.json``), checks the code and only then writes
a receipt file (the record's evidence) and a signed ``alert_fired`` drill
record. Without the code nothing is recorded, so a push that never reached
anyone cannot count. Passing ``--confirmed-by`` on the first call asks for the
code interactively instead.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import glob
import hmac
import json
import os
from pathlib import Path
import secrets
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit
import urllib.request

from market_agent.ops.exit_gate.drills import (
    ALERT_RECORDER,
    DEFAULT_DRILLS_DIR,
    build_record,
    compute_signature,
    key_id,
    parse_time,
    write_drill_record,
)

ALERT_TEST_SCHEMA = "exit-gate-alert-test-v2"
ALERT_RECEIPT_SCHEMA = "exit-gate-alert-receipt-v1"
DEFAULT_PENDING_DIR = Path("runtime") / "exit_gate" / "alert_tests"
CONFIRM_WITHIN = timedelta(hours=24)
ALERT_DURATION = timedelta(minutes=10)
RECEIPT_CODE_BYTES = 16  # 128 bits
MAX_ATTEMPTS = 5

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


def _code_mac(key: bytes, test_id: str, code: str) -> str:
    return compute_signature(key, f"exit-gate-receipt:{test_id}:{code.strip().upper()}")


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)


def _write_private(path: Path, body: Mapping[str, Any], *, exclusive: bool = False) -> None:
    """Write JSON readable by the recorder only (0600); ``exclusive`` refuses an existing file."""

    text = json.dumps(dict(body), indent=2, sort_keys=True) + "\n"
    if exclusive:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)


def fire(alertname: str, *, rules_root: Path, url: str, key: bytes, pending_dir: Path = DEFAULT_PENDING_DIR,
         now: Optional[datetime] = None, transport: Transport = _urllib_transport,
         timeout: float = 10.0) -> tuple[dict[str, Any], Path]:
    """Push the test alert; returns the pending record (without the code) and where it was written."""

    labels = rule_labels(alertname, rules_root)
    if labels is None:
        raise AlertTestError(f"no alert rule named {alertname!r} in ops/alerts/*.rules.yml")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    test_id = secrets.token_hex(8)
    code = secrets.token_hex(RECEIPT_CODE_BYTES).upper()
    alert = {
        "labels": {**labels, "alertname": alertname, "exit_gate_test": "true", "instance": "exit-gate-test"},
        "annotations": {
            "summary": f"EXIT-GATE TEST of {alertname}. Receipt code {code}.",
            "description": f"Synthetic test alert {test_id}; nothing is wrong. Confirm receipt with: python -m "
                           f"market_agent.ops.exit_gate fire-test-alert --confirm {test_id} --receipt-code {code} "
                           "--confirmed-by <your operator id>",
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
              "pushed_at": moment.isoformat(timespec="seconds"),
              "expires_at": (moment + CONFIRM_WITHIN).isoformat(timespec="seconds"),
              "alertmanager": _redacted(endpoint), "http_status": status,
              "receipt_code_hmac": _code_mac(key, test_id, code), "key_id": key_id(key), "failed_attempts": 0,
              "confirmed_at": None, "confirmed_by": None, "drill_record": None}
    _private_dir(pending_dir)
    path = pending_dir / f"{test_id}.json"
    _write_private(path, record, exclusive=True)
    return record, path


def confirm(test_id: str, *, receipt_code: str, confirmed_by: str, key: bytes,
            pending_dir: Path = DEFAULT_PENDING_DIR, drills_dir: Path = DEFAULT_DRILLS_DIR,
            now: Optional[datetime] = None) -> Path:
    """Check the receipt code and write the receipt file and the ``alert_fired`` drill record; returns its path.

    ``confirmed_by`` must already be an authenticated, registered operator
    (the CLI authenticates before it calls this).
    """

    operator = str(confirmed_by or "").strip()
    if not operator:
        raise AlertTestError("--confirmed-by names the operator who received the alert")
    if not test_id or len(test_id) > 64 or any(ch not in "0123456789abcdef" for ch in test_id):
        raise AlertTestError("unknown test id")
    path = pending_dir / f"{test_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AlertTestError(f"no pending test alert {test_id}") from error
    if not isinstance(record, dict) or record.get("schema") != ALERT_TEST_SCHEMA:
        raise AlertTestError(f"{path} is not a test-alert record")
    if record.get("confirmed_at") or (pending_dir / f"{test_id}.used").exists():
        raise AlertTestError(f"test alert {test_id} was already confirmed (a receipt code is single use)")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pushed, expires = parse_time(record.get("pushed_at")), parse_time(record.get("expires_at"))
    if pushed is None or expires is None or moment > expires:
        raise AlertTestError("the receipt code has expired; fire a new test alert")
    attempts = int(record.get("failed_attempts") or 0)
    if attempts >= MAX_ATTEMPTS:
        raise AlertTestError(f"{MAX_ATTEMPTS} wrong receipt codes: this test alert is void; fire a new one")
    if record.get("key_id") != key_id(key):
        raise AlertTestError("the test alert was fired with another recorder key")
    if not hmac.compare_digest(_code_mac(key, test_id, receipt_code), str(record.get("receipt_code_hmac"))):
        record["failed_attempts"] = attempts + 1
        _write_private(path, record)
        raise AlertTestError("the receipt code does not match the one sent with the alert")
    try:  # single use: only one confirmation can claim the code
        os.close(os.open(pending_dir / f"{test_id}.used", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        raise AlertTestError(f"test alert {test_id} was already confirmed (a receipt code is single use)") from None
    receipt = pending_dir / f"{test_id}.receipt.json"
    _write_private(receipt, {
        "schema": ALERT_RECEIPT_SCHEMA, "test_id": test_id, "alertname": record["alertname"],
        "labels": record.get("labels"), "pushed_at": record["pushed_at"], "alertmanager": record.get("alertmanager"),
        "http_status": record.get("http_status"), "confirmed_at": moment.isoformat(timespec="seconds"),
        "confirmed_by": operator, "receipt_code_verified": True}, exclusive=True)
    drill = build_record(
        kind="alert_fired", network="none", duration_seconds=max(0.0, (moment - pushed).total_seconds()),
        operator=operator, evidence=[str(receipt)], started_at=pushed, now=moment, recorded_by=ALERT_RECORDER,
        details={"alertname": record["alertname"], "test_id": test_id, "confirmed_by": operator,
                 "pushed_at": record["pushed_at"], "alertmanager": record.get("alertmanager"),
                 "http_status": record.get("http_status"), "labels": record.get("labels"),
                 "receipt_verified": True})
    drill_path = write_drill_record(drill, drills_dir, key=key)
    record.update(confirmed_at=moment.isoformat(timespec="seconds"), confirmed_by=operator,
                  drill_record=str(drill_path))
    _write_private(path, record)
    return drill_path
