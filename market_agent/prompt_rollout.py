"""Prompt release rollout: draft -> shadow -> canary(fraction) -> active (AGT-09).

One :class:`PromptRollout` per *track* (``workflow`` for the governed
workflow's base releases, ``live`` for the live engine's prompt bundles)
records, in a small SQLite file:

* the stage of every registered release and the **text digest** it had when
  it was registered. A release whose text changes afterwards is refused, so a
  prompt edit can never ride on an earlier evaluation or activation;
* the active release and the previous active release (the rollback target);
* the canary fraction, and an append-only audit of every transition.

Allowed transitions::

    draft  -> shadow                      (no traffic effect; evaluate offline/replay)
    shadow -> canary(f)                   (gate: signed evaluation report for the digest)
    canary -> canary(f')                  (gate again; change the fraction)
    canary -> active                      (gate; the old active becomes the rollback target)
    shadow/canary -> draft                (abort)
    active -> rolled_back, previous -> active   (rollback)

The evaluation gate itself is the caller's (``PromptReleaseManager`` passes
``PromptReleaseGate`` from :mod:`market_agent.evaluation.gates`). Routing is
deterministic: :meth:`select` sends a routing key (workflow ID or trace ID) to
the canary when ``bucket(key) < fraction``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import logging
from pathlib import Path
import re
import sqlite3
import time
from typing import TYPE_CHECKING, Callable, Iterator

if TYPE_CHECKING:
    from market_agent.prompt_bundles import LivePin, LivePromptBundle


class RolloutError(RuntimeError):
    """A rollout transition was refused."""


class Stage(str, Enum):
    DRAFT = "draft"
    SHADOW = "shadow"
    CANARY = "canary"
    ACTIVE = "active"
    RETIRED = "retired"
    ROLLED_BACK = "rolled_back"


_TRANSITIONS: dict[str, tuple[frozenset[Stage], Stage]] = {
    "shadow": (frozenset({Stage.DRAFT, Stage.RETIRED, Stage.ROLLED_BACK}), Stage.SHADOW),
    "canary": (frozenset({Stage.SHADOW, Stage.CANARY}), Stage.CANARY),
    "promote": (frozenset({Stage.CANARY}), Stage.ACTIVE),
    "abort": (frozenset({Stage.SHADOW, Stage.CANARY}), Stage.DRAFT),
}
_DIGEST = re.compile(r"[0-9a-f]{64}")
_TRACKS = frozenset({"workflow", "live"})
MAX_CANARY_FRACTION = 0.5


@dataclass(frozen=True, slots=True)
class RolloutRecord:
    release_id: str
    text_digest: str
    stage: Stage
    canary_fraction: float
    updated_at: float


@dataclass(frozen=True, slots=True)
class RolloutState:
    track: str
    active: str | None
    previous: str | None
    shadow: str | None
    canary: str | None
    canary_fraction: float
    records: tuple[RolloutRecord, ...]


def routing_bucket(track: str, release_id: str, routing_key: str) -> float:
    """Deterministic value in [0, 1) for a routing key."""

    digest = sha256(f"{track}\x00{release_id}\x00{routing_key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


class PromptRollout:
    def __init__(self, path: Path | str, *, track: str, clock: Callable[[], float] = time.time) -> None:
        if track not in _TRACKS:
            raise ValueError(f"prompt rollout track must be one of {sorted(_TRACKS)}")
        self.path = Path(path)
        self.track = track
        self._clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS rollout_release (track TEXT NOT NULL, release_id TEXT NOT NULL, "
                "text_digest TEXT NOT NULL, stage TEXT NOT NULL, canary_fraction REAL NOT NULL DEFAULT 0, "
                "updated_at REAL NOT NULL, PRIMARY KEY (track, release_id))")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS rollout_pointer (track TEXT PRIMARY KEY, active TEXT, previous TEXT)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS rollout_audit (sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
                "track TEXT NOT NULL, release_id TEXT NOT NULL, action TEXT NOT NULL, from_stage TEXT, "
                "to_stage TEXT NOT NULL, canary_fraction REAL NOT NULL, text_digest TEXT NOT NULL, at REAL NOT NULL)")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=10.0)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            connection.commit()

    # -- reads ---------------------------------------------------------------

    def _records(self, connection: sqlite3.Connection) -> dict[str, RolloutRecord]:
        rows = connection.execute(
            "SELECT release_id,text_digest,stage,canary_fraction,updated_at FROM rollout_release "
            "WHERE track=? ORDER BY release_id", (self.track,)).fetchall()
        return {row[0]: RolloutRecord(row[0], row[1], Stage(row[2]), float(row[3]), float(row[4])) for row in rows}

    def _pointer(self, connection: sqlite3.Connection) -> tuple[str | None, str | None]:
        row = connection.execute("SELECT active,previous FROM rollout_pointer WHERE track=?", (self.track,)).fetchone()
        return (row[0], row[1]) if row else (None, None)

    def state(self) -> RolloutState:
        with self._connection() as connection:
            records = self._records(connection)
            active, previous = self._pointer(connection)
        shadow = next((item.release_id for item in records.values() if item.stage is Stage.SHADOW), None)
        canary = next((item for item in records.values() if item.stage is Stage.CANARY), None)
        return RolloutState(
            track=self.track, active=active, previous=previous, shadow=shadow,
            canary=None if canary is None else canary.release_id,
            canary_fraction=0.0 if canary is None else canary.canary_fraction,
            records=tuple(records.values()),
        )

    def record(self, release_id: str) -> RolloutRecord | None:
        with self._connection() as connection:
            return self._records(connection).get(release_id)

    def select(self, routing_key: str | None) -> str | None:
        """The release serving ``routing_key``: the canary for its fraction, else the active one."""

        state = self.state()
        if state.canary and routing_key and routing_bucket(self.track, state.canary, routing_key) < state.canary_fraction:
            return state.canary
        return state.active

    def history(self, *, limit: int = 100) -> tuple[dict[str, object], ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT sequence,release_id,action,from_stage,to_stage,canary_fraction,text_digest,at "
                "FROM rollout_audit WHERE track=? ORDER BY sequence DESC LIMIT ?", (self.track, int(limit))).fetchall()
        keys = ("sequence", "release_id", "action", "from_stage", "to_stage", "canary_fraction", "text_digest", "at")
        return tuple(dict(zip(keys, row)) for row in rows)

    # -- writes --------------------------------------------------------------

    @staticmethod
    def _check_digest(text_digest: str) -> None:
        if type(text_digest) is not str or not _DIGEST.fullmatch(text_digest):
            raise RolloutError("prompt text digest is invalid")

    def _write(self, connection: sqlite3.Connection, release_id: str, text_digest: str, stage: Stage,
               fraction: float, action: str, from_stage: Stage | None) -> RolloutRecord:
        now = float(self._clock())
        connection.execute(
            "INSERT INTO rollout_release (track,release_id,text_digest,stage,canary_fraction,updated_at) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(track,release_id) DO UPDATE SET stage=excluded.stage, "
            "canary_fraction=excluded.canary_fraction, updated_at=excluded.updated_at",
            (self.track, release_id, text_digest, stage.value, fraction, now))
        connection.execute(
            "INSERT INTO rollout_audit (track,release_id,action,from_stage,to_stage,canary_fraction,text_digest,at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (self.track, release_id, action, None if from_stage is None else from_stage.value, stage.value,
             fraction, text_digest, now))
        return RolloutRecord(release_id, text_digest, stage, fraction, now)

    def _registered(self, connection: sqlite3.Connection, release_id: str, text_digest: str) -> RolloutRecord:
        self._check_digest(text_digest)
        if type(release_id) is not str or not release_id.strip():
            raise RolloutError("prompt release ID is invalid")
        record = self._records(connection).get(release_id)
        if record is None:
            return self._write(connection, release_id, text_digest, Stage.DRAFT, 0.0, "register", None)
        if record.text_digest != text_digest:
            raise RolloutError(
                f"prompt release {release_id} text changed after it was registered "
                f"({record.text_digest[:12]} -> {text_digest[:12]}); ship it as a new release")
        return record

    def register(self, release_id: str, text_digest: str) -> RolloutRecord:
        with self._transaction() as connection:
            return self._registered(connection, release_id, text_digest)

    def transition(self, release_id: str, text_digest: str, action: str, *, fraction: float = 0.0) -> RolloutRecord:
        if action not in _TRANSITIONS:
            raise RolloutError(f"unknown rollout action {action!r}")
        allowed, target = _TRANSITIONS[action]
        if action == "canary":
            if type(fraction) not in (int, float) or not 0.0 < float(fraction) <= MAX_CANARY_FRACTION:
                raise RolloutError(f"canary fraction must be in (0, {MAX_CANARY_FRACTION}]")
            fraction = float(fraction)
        else:
            fraction = 0.0
        with self._transaction() as connection:
            record = self._registered(connection, release_id, text_digest)
            active, previous = self._pointer(connection)
            if record.stage not in allowed:
                raise RolloutError(
                    f"prompt release {release_id} is {record.stage.value}; {action} needs "
                    + " or ".join(sorted(stage.value for stage in allowed)))
            if action in {"shadow", "canary"} and release_id == active:
                raise RolloutError("the active release cannot re-enter shadow or canary")
            occupied = Stage.SHADOW if action == "shadow" else Stage.CANARY if action == "canary" else None
            if occupied is not None:
                for other in self._records(connection).values():
                    if other.stage is occupied and other.release_id != release_id:
                        raise RolloutError(f"{other.release_id} is already in {occupied.value}; abort it first")
            if action == "promote":
                self._set_active(connection, release_id, active, demoted=Stage.RETIRED)
            return self._write(connection, release_id, text_digest, target, fraction, action, record.stage)

    def _set_active(self, connection: sqlite3.Connection, release_id: str, active: str | None, *,
                    demoted: Stage) -> None:
        if active is not None and active != release_id:
            old = self._records(connection).get(active)
            if old is not None:
                self._write(connection, active, old.text_digest, demoted, 0.0, "demote", old.stage)
            connection.execute(
                "INSERT INTO rollout_pointer (track,active,previous) VALUES (?,?,?) "
                "ON CONFLICT(track) DO UPDATE SET active=excluded.active, previous=excluded.previous",
                (self.track, release_id, active))
        elif active is None:
            connection.execute(
                "INSERT INTO rollout_pointer (track,active,previous) VALUES (?,?,NULL) "
                "ON CONFLICT(track) DO UPDATE SET active=excluded.active",
                (self.track, release_id))

    def mark_active(self, release_id: str, text_digest: str, *, action: str) -> RolloutRecord:
        """Record that ``release_id`` is now active (bootstrap, adopt, direct activation)."""

        if action not in {"bootstrap", "adopt", "activate"}:
            raise RolloutError("mark_active action is invalid")
        with self._transaction() as connection:
            record = self._registered(connection, release_id, text_digest)
            active, _ = self._pointer(connection)
            self._set_active(connection, release_id, active, demoted=Stage.RETIRED)
            return self._write(connection, release_id, text_digest, Stage.ACTIVE, 0.0, action, record.stage)

    def rollback(self, *, verify: Callable[[str, str], None] | None = None) -> tuple[str, str]:
        """Make the previous active release active again; returns ``(restored, rolled_back)``.

        ``verify(release_id, recorded_digest)`` runs before anything changes
        and raises to refuse the target (withdrawn, or its text no longer has
        the recorded digest).
        """

        with self._transaction() as connection:
            active, previous = self._pointer(connection)
            if active is None or previous is None:
                raise RolloutError("no previous prompt release is available for rollback")
            records = self._records(connection)
            if previous not in records:
                raise RolloutError("the rollback target was never registered")
            if verify is not None:
                try:
                    verify(previous, records[previous].text_digest)
                except RolloutError:
                    raise
                except Exception as error:
                    raise RolloutError(f"rollback target {previous} cannot be verified: {error}") from error
            current = records.get(active)
            if current is not None:
                self._write(connection, active, current.text_digest, Stage.ROLLED_BACK, 0.0, "rollback", current.stage)
            restored = records[previous]
            self._write(connection, previous, restored.text_digest, Stage.ACTIVE, 0.0, "restore", restored.stage)
            connection.execute("UPDATE rollout_pointer SET active=?, previous=NULL WHERE track=?",
                               (previous, self.track))
            return previous, active

    def sync_rollback(self, restored: str, restored_digest: str) -> None:
        """Follow a rollback decided by another authority (the shared activation store)."""

        with self._transaction() as connection:
            self._registered(connection, restored, restored_digest)
            active, _ = self._pointer(connection)
            records = self._records(connection)
            if active is not None and active != restored and active in records:
                old = records[active]
                self._write(connection, active, old.text_digest, Stage.ROLLED_BACK, 0.0, "rollback", old.stage)
            restored_record = self._records(connection)[restored]
            self._write(connection, restored, restored_digest, Stage.ACTIVE, 0.0, "restore", restored_record.stage)
            connection.execute(
                "INSERT INTO rollout_pointer (track,active,previous) VALUES (?,?,NULL) "
                "ON CONFLICT(track) DO UPDATE SET active=excluded.active, previous=NULL",
                (self.track, restored))


# ---------------------------------------------------------------------------
# Live engine track
# ---------------------------------------------------------------------------

LIVE_ROLLOUT_PATH_ENV = "LIVE_PROMPT_ROLLOUT_PATH"
_UNAVAILABLE_REASON: ContextVar[str | None] = ContextVar("live_prompts_unavailable", default=None)


@contextmanager
def unavailable_live_prompts(reason: str) -> Iterator[None]:
    """Within the block, :meth:`LivePromptSelector.from_env` returns :class:`UnavailableLivePrompts`.

    The trader uses it to build its engine after the live prompt release
    failed to load, so it can start in its no-new-entries mode (M5).
    """

    token = _UNAVAILABLE_REASON.set(str(reason))
    try:
        yield
    finally:
        _UNAVAILABLE_REASON.reset(token)


class LivePromptSelector:
    """Serve the live engine's active prompt release, or its canary for a share of traces.

    Built once at engine start. Which release is active (AGT-09, strict mode):

    * with a rollout store (``LIVE_PROMPT_ROLLOUT_PATH``): its active record.
      An empty store bootstraps only to the release and digest pinned in the
      reviewed file ``prompts/live/ACTIVE``; an environment pin, if also set,
      must agree with it;
    * without a store: ``LIVE_PROMPT_RELEASE`` plus ``LIVE_PROMPT_RELEASE_DIGEST``,
      which must also agree with ``prompts/live/ACTIVE`` (the operator's pin
      confirms the reviewed one).

    Strict mode never falls back to "the newest file". The chosen release's
    file must match ``prompts/MANIFEST.sha256`` (checked by the bundle loader)
    and its ``bundle_digest`` must equal the digest recorded when it entered
    the rollout and any pinned digest; otherwise :class:`PromptBundleError`
    is raised and the trader starts in its no-new-entries mode.
    """

    def __init__(self, *, rollout: PromptRollout | None = None, strict: bool | None = None,
                 release_id: str | None = None, prompts_root: Path | None = None,
                 pin: LivePin | None = None) -> None:
        from market_agent.prompt_bundles import LivePin, resolve_live_pin

        if strict is None:
            from market_agent.security.environment import is_strict

            strict = is_strict()
        self._strict = bool(strict)
        self._rollout = rollout
        self._prompts_root = prompts_root
        self._canary_cache: dict[str, LivePromptBundle] = {}
        if pin is None and release_id is not None:
            pin = LivePin(release_id, None, "caller")
        stored = rollout.state().active if rollout is not None else None
        if stored is not None:
            self.active = self._load(stored)
            return
        if rollout is None:
            if pin is None or (self._strict and pin.bundle_digest is None):
                pin = resolve_live_pin(strict=self._strict, prompts_root=prompts_root)
            if self._strict:
                self._require_reviewed(pin)
            self.active = self._load(pin.release_id)
            pin.check(self.active)
            return
        # Empty store: bootstrap to the reviewed pin only.
        if self._strict:
            pin = self._require_reviewed(pin)
        elif pin is None:
            pin = resolve_live_pin(strict=False, prompts_root=prompts_root)
        self.active = self._load(pin.release_id)
        pin.check(self.active)
        rollout.mark_active(self.active.release_id, self.active.bundle_digest, action="bootstrap")

    def _require_reviewed(self, pin: LivePin | None) -> LivePin:
        """The reviewed pin of ``prompts/live/ACTIVE``; ``pin``, if given, must agree with it."""

        from market_agent.prompt_bundles import PromptBundleError, load_live_active

        reviewed = load_live_active(prompts_root=self._prompts_root).pin
        if pin is not None and (pin.release_id != reviewed.release_id or (
                pin.bundle_digest is not None and pin.bundle_digest != reviewed.bundle_digest)):
            raise PromptBundleError(
                f"live prompt pin {pin.release_id} ({pin.source}) disagrees with {reviewed.source} "
                f"({reviewed.release_id} {reviewed.bundle_digest[:12]}); strict mode serves only the reviewed pin")
        return reviewed

    @classmethod
    def from_env(cls) -> LivePromptSelector | UnavailableLivePrompts:
        import os

        from market_agent.prompt_bundles import env_live_pin

        unavailable = _UNAVAILABLE_REASON.get()
        if unavailable is not None:
            return UnavailableLivePrompts(unavailable)
        path = os.getenv("LIVE_PROMPT_ROLLOUT_PATH", "").strip()
        return cls(rollout=PromptRollout(path, track="live") if path else None, pin=env_live_pin())

    def _load(self, release_id: str) -> LivePromptBundle:
        from market_agent.prompt_bundles import PromptBundleError, load_live_bundle

        bundle = load_live_bundle(release_id, prompts_root=self._prompts_root, strict=self._strict)
        if bundle.withdrawn:
            raise PromptBundleError(f"live prompt release {release_id} is withdrawn: {bundle.withdrawn_reason}")
        record = None if self._rollout is None else self._rollout.record(release_id)
        if record is not None and record.text_digest != bundle.bundle_digest:
            message = (f"live prompt release {release_id} digest {bundle.bundle_digest[:12]} does not match "
                       f"{record.text_digest[:12]} recorded at {record.stage.value}")
            if self._strict:
                raise PromptBundleError(message + " (refused in strict mode)")
            logging.getLogger(__name__).warning(message)
        return bundle

    def bundle_for(self, routing_key: str | None) -> LivePromptBundle:
        if self._rollout is None or not routing_key:
            return self.active
        state = self._rollout.state()
        if (state.canary is None or state.active != self.active.release_id
                or routing_bucket("live", state.canary, routing_key) >= state.canary_fraction):
            return self.active
        if state.canary not in self._canary_cache:
            self._canary_cache[state.canary] = self._load(state.canary)
        return self._canary_cache[state.canary]


@dataclass(frozen=True, slots=True)
class _UnavailableBundle:
    reason: str
    release_id: str = "unavailable"
    # No evaluation report can name this digest, so no fallback model is enabled.
    bundle_digest: str = "0" * 64


class UnavailableLivePrompts:
    """Stand-in selector while the live prompt release cannot be loaded or verified.

    The trader starts with it in its no-new-entries mode (M5): every prompt
    request raises, so no model call is made, while exits, stops and the risk
    session keep running.
    """

    def __init__(self, reason: str) -> None:
        self.reason = str(reason)
        self.active = _UnavailableBundle(self.reason)

    def bundle_for(self, routing_key: str | None) -> LivePromptBundle:
        from market_agent.prompt_bundles import PromptBundleError

        del routing_key
        raise PromptBundleError(f"live prompt release unavailable: {self.reason}")


def _live_gate(bundle_digest: str, release_id: str | None = None, *,
               prompts_root: Path | None = None) -> tuple[bool, str]:
    """Strict mode: what lets a live release enter canary or become active (EVAL-08, AGT-09).

    Both are required:

    * a passing, HMAC-signed evaluation report of the live engine for this
      bundle digest (``python -m market_agent.evaluation_cli run
      --executor-factory market_agent.evaluation.factories:production_live_executor``;
      accepted by :func:`market_agent.evaluation.gates.live_report_refusals`,
      which binds ``binding.prompt_release_hash`` to the digest and records the
      model IDs), found in ``MARKET_AGENT_PROMPT_GATE_REPORT_DIR`` (default
      ``evals/reports``); and
    * a two-person approval of ``(release_id, bundle_digest)`` in the
      reviewed file ``prompts/live/ACTIVE``.

    The approval is an additional requirement, never a substitute for the
    report. Entering shadow is not gated (that is how a release is evaluated).
    """

    import os

    from market_agent.evaluation.gates import REPOSITORY_ROOT, find_passing_live_report, gate_bypass_allowed
    from market_agent.prompt_bundles import PromptBundleError, load_live_active
    from market_agent.security.environment import environment_name

    environment = environment_name()
    if gate_bypass_allowed(environment):
        return True, f"gate bypass allowed in environment {environment!r}"
    missing: list[str] = []
    approval = None
    if release_id is None:
        missing.append("no release named")
    else:
        try:
            approval = load_live_active(prompts_root=prompts_root).approval(release_id, bundle_digest)
        except PromptBundleError as error:
            missing.append(str(error))
        else:
            if approval is None:
                missing.append(f"no two-person approval of {release_id} {bundle_digest[:12]} in prompts/live/ACTIVE")
    configured = os.getenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", "").strip()
    report_dir = Path(configured) if configured else REPOSITORY_ROOT / "evals" / "reports"
    report = find_passing_live_report(report_dir, bundle_digest, environment=environment)
    if report is None:
        missing.append(f"no passing signed live-engine evaluation report for {bundle_digest[:12]} in {report_dir}")
    if missing or approval is None:
        return False, "; ".join(missing)
    return True, f"report {report}; approved by {', '.join(approval.approvers)}"


def verified_live_target(release_id: str, recorded_digest: str, *, prompts_root: Path | None = None) -> None:
    """Refuse a live rollback target that is withdrawn or whose text changed since it was recorded."""

    from market_agent.prompt_bundles import load_live_bundle

    bundle = load_live_bundle(release_id, prompts_root=prompts_root)
    if bundle.withdrawn:
        raise RolloutError(f"rollback target {release_id} is withdrawn: {bundle.withdrawn_reason}")
    if bundle.bundle_digest != recorded_digest:
        raise RolloutError(
            f"rollback target {release_id} digest {bundle.bundle_digest[:12]} does not match the "
            f"recorded {recorded_digest[:12]}")


def main(argv: list[str] | None = None) -> int:
    """``python -m market_agent.prompt_rollout live status|shadow|canary|promote|abort|rollback``.

    The governed workflow's base releases move through the backend API
    (``/v1/prompt-releases/{id}:shadow``, ``:canary``, ``:activate``,
    ``:rollback``), which owns the shared activation store. This command drives
    the live engine's track, stored at ``LIVE_PROMPT_ROLLOUT_PATH``; the
    trader reads it at start and on every call.
    """

    import argparse
    import json
    import os

    from market_agent.prompt_bundles import PromptBundleError, load_live_bundle

    parser = argparse.ArgumentParser(prog="python -m market_agent.prompt_rollout")
    parser.add_argument("track", choices=("live",))
    parser.add_argument("command", choices=("status", "shadow", "canary", "promote", "abort", "rollback"))
    parser.add_argument("release_id", nargs="?")
    parser.add_argument("--fraction", type=float, default=0.0)
    args = parser.parse_args(argv)
    path = os.getenv("LIVE_PROMPT_ROLLOUT_PATH", "").strip()
    if not path:
        parser.error(f"{LIVE_ROLLOUT_PATH_ENV} must name the live rollout store")
    rollout = PromptRollout(path, track="live")
    try:
        if args.command == "rollback":
            restored, rolled_back = rollout.rollback(verify=verified_live_target)
            print(json.dumps({"restored": restored, "rolled_back": rolled_back}))
            return 0
        if args.command != "status":
            if not args.release_id:
                parser.error("a release ID is required")
            bundle = load_live_bundle(args.release_id)
            if bundle.withdrawn:
                raise RolloutError(f"{args.release_id} is withdrawn: {bundle.withdrawn_reason}")
            if args.command in {"canary", "promote"}:
                allowed, reason = _live_gate(bundle.bundle_digest, args.release_id)
                if not allowed:
                    raise RolloutError(f"prompt release gate denied {args.command}: {reason}")
            rollout.transition(args.release_id, bundle.bundle_digest, args.command, fraction=args.fraction)
    except (RolloutError, PromptBundleError, ValueError) as error:
        print(f"refused: {error}")
        return 2
    state = rollout.state()
    print(json.dumps({"track": state.track, "active": state.active, "previous": state.previous,
                      "shadow": state.shadow, "canary": state.canary, "canary_fraction": state.canary_fraction}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
