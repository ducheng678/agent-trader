"""Staged promotion of releases: development -> staging (testnet) -> production (ENG-09).

``deploy/stages/stages.json`` defines the stages, the network and policy
preset each runs, the configuration overlay it loads and the release it is
pinned to. ``deploy/promotions.jsonl`` is the append-only record of what was
promoted where, what ran in staging and every rollback. Each line carries the
SHA-256 of the previous line (a hash chain) and, when a key is configured
(``RELEASE_PROMOTION_KEY_FILE``: owner-only, at least 32 bytes), an HMAC of
its own hash made with the order journal's helper
(:func:`market_agent.execution.order_journal.compute_hmac`). Appending first
verifies the whole chain, so an edited or truncated history refuses new
entries.

Promotion rules:

* every promotion needs a release manifest that passes its checks;
* a stage with ``requires`` needs a ``promote`` record of the same release
  into that stage and a ``ran`` record there of at least
  ``min_prior_stage_hours`` (production requires staging);
* a stage with ``require_scorecard`` needs the dry-run exit-gate scorecard
  (``python -m market_agent.ops.exit_gate check``): it must validate against
  the ``exit-gate-scorecard-v1`` schema
  (:func:`market_agent.ops.exit_gate.report.scorecard_problems`), carry the
  verdict ``PASS`` (:data:`REQUIRED_SCORECARD_VERDICT`), and be referenced by
  its SHA-256 (``--scorecard-sha256``, the hash the go/no-go reviewers saw);
  the record keeps that hash, the verdict and the scorecard's generation time;
* a stage with ``require_signature`` needs the HMAC key, and the chain must
  verify with it.

In the production stage the configuration-version pointer may only name a
release with a signed ``promote`` record into production, or one that was
active in production before (a signed production ``rollback`` record):
:func:`production_admission_problem`, used by ``promote.py rollback`` and by
every :class:`~market_agent.backend.config_version.ConfigVersionWatcher`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from market_agent.backend import release_manifest as manifests

STAGES_FILE = Path("deploy") / "stages" / "stages.json"
PROMOTIONS_FILE = Path("deploy") / "promotions.jsonl"
STAGES_SCHEMA = "agent-trader-stages-v1"
ACTIONS = ("promote", "ran", "rollback")
PRODUCTION_STAGE = "production"
REQUIRED_SCORECARD_VERDICT = "PASS"
_GENESIS = "0" * 64


class PromotionError(RuntimeError):
    """A promotion, run record or rollback is refused."""


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    network: str
    policy_preset: str
    overlay: str
    release: str | None
    requires: str | None
    min_prior_stage_hours: float
    require_scorecard: bool
    require_signature: bool


def load_stages(root: Path = manifests.REPO_ROOT) -> dict[str, Stage]:
    path = Path(root) / STAGES_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PromotionError(f"{STAGES_FILE} cannot be read") from error
    if not isinstance(data, dict) or data.get("schema_version") != STAGES_SCHEMA or not isinstance(data.get("stages"), list):
        raise PromotionError(f"{STAGES_FILE} must be {{schema_version: {STAGES_SCHEMA}, stages: [...]}}")
    stages: dict[str, Stage] = {}
    for item in data["stages"]:
        if not isinstance(item, dict) or not str(item.get("name", "")).strip():
            raise PromotionError("every stage needs a name")
        stage = Stage(
            name=str(item["name"]), network=str(item.get("network", "")), policy_preset=str(item.get("policy_preset", "")),
            overlay=str(item.get("overlay", "")), release=item.get("release"), requires=item.get("requires"),
            min_prior_stage_hours=float(item.get("min_prior_stage_hours", 0) or 0),
            require_scorecard=bool(item.get("require_scorecard", False)),
            require_signature=bool(item.get("require_signature", False)),
        )
        if stage.release is not None and not manifests.valid_version(str(stage.release)):
            raise PromotionError(f"stage {stage.name} pins an invalid release {stage.release!r}")
        if stage.requires is not None and stage.requires not in stages:
            raise PromotionError(f"stage {stage.name} requires {stage.requires!r}, which must be listed before it")
        stages[stage.name] = stage
    return stages


def pin_stage(root: Path, stage: str, version: str) -> None:
    """Record ``version`` as the release ``stage`` is pinned to in stages.json."""

    path = Path(root) / STAGES_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data["stages"]:
        if item.get("name") == stage:
            item["release"] = version
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- key and chain


def load_key(path_text: str) -> bytes:
    """The promotion HMAC key: a regular, owner-only file of at least 32 bytes."""

    path = Path(path_text).expanduser()
    try:
        info = path.stat()
    except OSError as error:
        raise PromotionError(f"RELEASE_PROMOTION_KEY_FILE {path} is unreadable: {error.strerror}") from None
    if not stat.S_ISREG(info.st_mode):
        raise PromotionError(f"RELEASE_PROMOTION_KEY_FILE {path} is not a regular file")
    if info.st_mode & 0o077:
        raise PromotionError(f"RELEASE_PROMOTION_KEY_FILE {path} must be owner-only (chmod 600)")
    key = path.read_bytes().strip()
    if len(key) < 32:
        raise PromotionError("RELEASE_PROMOTION_KEY_FILE must hold at least 32 bytes")
    return key


def key_from_env(env: Mapping[str, str] | None = None) -> bytes | None:
    source = os.environ if env is None else env
    path = str(source.get("RELEASE_PROMOTION_KEY_FILE", "") or "").strip()
    return load_key(path) if path else None


def _entry_hash(entry: Mapping[str, Any]) -> str:
    body = {key: value for key, value in entry.items() if key not in {"entry_hash", "hmac"}}
    return hashlib.sha256(manifests.canonical(body).encode("utf-8")).hexdigest()


def _sign(key: bytes, entry_hash: str) -> str:
    from market_agent.execution.order_journal import compute_hmac

    return compute_hmac(key, entry_hash)


def read_entries(path: Path) -> list[dict[str, Any]]:
    if not Path(path).is_file():
        return []
    entries = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as error:
            raise PromotionError(f"{path.name} line {number} is not JSON") from error
        if not isinstance(entry, dict):
            raise PromotionError(f"{path.name} line {number} is not an object")
        entries.append(entry)
    return entries


def verify_chain(entries: list[Mapping[str, Any]], key: bytes | None) -> list[str]:
    """Problems with the hash chain and, with ``key``, every signature (signed lines only)."""

    problems: list[str] = []
    previous = _GENESIS
    for index, entry in enumerate(entries, start=1):
        if entry.get("seq") != index:
            problems.append(f"line {index}: seq {entry.get('seq')!r} breaks the sequence")
        if entry.get("prev_hash") != previous:
            problems.append(f"line {index}: prev_hash does not match the previous line")
        digest = _entry_hash(entry)
        if entry.get("entry_hash") != digest:
            problems.append(f"line {index}: entry_hash does not match its content")
        signature = entry.get("hmac")
        if key is not None and signature is not None and not hmac.compare_digest(str(signature), _sign(key, digest)):
            problems.append(f"line {index}: HMAC does not verify with RELEASE_PROMOTION_KEY_FILE")
        previous = str(entry.get("entry_hash", ""))
    return problems


def append_entry(path: Path, fields: Mapping[str, Any], key: bytes | None, *, require_signature: bool) -> dict[str, Any]:
    path = Path(path)
    entries = read_entries(path)
    problems = verify_chain(entries, key)
    if problems:
        raise PromotionError("promotions history does not verify: " + "; ".join(problems[:5]))
    if require_signature and key is None:
        raise PromotionError("this stage needs a signed record: set RELEASE_PROMOTION_KEY_FILE")
    entry: dict[str, Any] = {"seq": len(entries) + 1, "prev_hash": entries[-1]["entry_hash"] if entries else _GENESIS}
    entry.update(fields)
    digest = _entry_hash(entry)
    entry["entry_hash"] = digest
    entry["hmac"] = _sign(key, digest) if key is not None else None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return entry


# --------------------------------------------------------------------------- commands


def _manifest_for(root: Path, version: str, releases_dir: Path | None) -> dict[str, Any]:
    manifest = manifests.load_manifest(version, releases_dir=releases_dir, root=root)
    directory = manifests.release_dir(version, releases_dir=releases_dir, root=root)
    problems = manifests.manifest_problems(manifest, directory=directory)
    if problems:
        raise PromotionError(f"release {version} manifest is invalid: " + "; ".join(problems[:5]))
    return manifest


def _manifest_sha(root: Path, version: str, releases_dir: Path | None) -> str:
    return manifests.sha256_file(manifests.manifest_path(version, releases_dir=releases_dir, root=root))


def _scorecard(path: Path | None, version: str, *, gate: bool = False,
               expected_sha256: str | None = None) -> dict[str, Any] | None:
    """The scorecard reference to record; ``gate`` applies the exit-gate scorecard rules."""

    if path is None:
        return None
    try:
        raw = Path(path).read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise PromotionError(f"scorecard {path} cannot be read as JSON") from error
    if not isinstance(data, dict):
        raise PromotionError("the scorecard must be a JSON object")
    named = data.get("release_version", data.get("release"))
    if named is not None and str(named) != version:
        raise PromotionError(f"the scorecard is for release {named}, not {version}")
    digest = hashlib.sha256(raw).hexdigest()
    reference: dict[str, Any] = {"path": str(path), "sha256": digest}
    if not gate:
        return reference
    from market_agent.ops.exit_gate.report import scorecard_problems

    problems = scorecard_problems(data)
    if problems:
        raise PromotionError("the scorecard is not a valid exit-gate scorecard: " + "; ".join(problems[:5]))
    if data.get("verdict") != REQUIRED_SCORECARD_VERDICT:
        raise PromotionError(f"the scorecard verdict is {data.get('verdict')!r}; promotion needs "
                             f"{REQUIRED_SCORECARD_VERDICT}")
    wanted = str(expected_sha256 or "").strip().lower()
    if not wanted:
        raise PromotionError("reference the scorecard by its hash: --scorecard-sha256 <sha256 the go/no-go "
                             "reviewers signed off>")
    if not hmac.compare_digest(wanted, digest):
        raise PromotionError(f"the scorecard sha256 is {digest[:12]}, not the referenced {wanted[:12]}")
    reference.update(schema=data.get("schema"), verdict=data.get("verdict"), generated_at=data.get("generated_at"),
                     code_revision=data.get("code_revision"))
    return reference


def production_admission_problem(version: str, config_version: str, *, promotions: Path,
                                 key: bytes | None, stage: str = PRODUCTION_STAGE) -> str | None:
    """Why ``version`` may not run in ``stage`` (``None`` when it may).

    It may when ``deploy/promotions.jsonl`` verifies (hash chain, and every
    HMAC when ``key`` is given) and holds a signed ``promote`` record of this
    release and configuration version into ``stage``, or a signed ``rollback``
    record of it in ``stage`` (a release that was active there before).
    Unsigned lines never count: anyone can append one.
    """

    try:
        entries = read_entries(Path(promotions))
    except PromotionError as error:
        return f"{PROMOTIONS_FILE} is unreadable: {error}"
    problems = verify_chain(entries, key)
    if problems:
        return f"{PROMOTIONS_FILE} does not verify: " + "; ".join(problems[:3])
    for entry in entries:
        if (entry.get("hmac") and entry.get("stage") == stage and entry.get("release") == version
                and entry.get("config_version") == config_version and entry.get("action") in ("promote", "rollback")):
            return None
    return (f"release {version} (config {str(config_version)[:12]}) was never promoted to {stage} and was not "
            f"active there before: no signed promote or rollback record in {PROMOTIONS_FILE}; promote it first "
            "(scripts/release/promote.py promote)")


def promote(version: str, stage_name: str, *, by: str, root: Path = manifests.REPO_ROOT,
            scorecard: Path | None = None, note: str = "", key: bytes | None = None,
            releases_dir: Path | None = None, promotions: Path | None = None,
            now: float | None = None, update_pin: bool = True,
            scorecard_sha256: str | None = None) -> dict[str, Any]:
    root = Path(root)
    if not by.strip():
        raise PromotionError("a promotion needs --by (who promotes)")
    stages = load_stages(root)
    stage = stages.get(stage_name)
    if stage is None:
        raise PromotionError(f"unknown stage {stage_name!r}; expected one of {', '.join(stages)}")
    manifest = _manifest_for(root, version, releases_dir)
    log = Path(promotions) if promotions else root / PROMOTIONS_FILE
    entries = read_entries(log)
    if stage.require_signature:
        if key is None:
            raise PromotionError(f"promotion to {stage.name} needs a signed record: set RELEASE_PROMOTION_KEY_FILE")
        problems = verify_chain(entries, key)
        if problems:
            raise PromotionError("promotions history does not verify: " + "; ".join(problems[:5]))
        # Only signed evidence counts: an unsigned line can be written by anyone.
        entries = [entry for entry in entries if entry.get("hmac")]
    if stage.requires is not None:
        promoted = [e for e in entries if e.get("action") == "promote" and e.get("stage") == stage.requires
                    and e.get("release") == version and e.get("config_version") == manifest["config_version"]]
        if not promoted:
            raise PromotionError(f"release {version} was never promoted to {stage.requires}; "
                                 f"{stage.name} requires it to run there first")
        ran = [e for e in entries if e.get("action") == "ran" and e.get("stage") == stage.requires
               and e.get("release") == version and float(e.get("hours") or 0) >= stage.min_prior_stage_hours]
        if not ran:
            raise PromotionError(f"release {version} has no {stage.requires} run of at least "
                                 f"{stage.min_prior_stage_hours:g} h recorded (promote.py ran)")
    card = _scorecard(scorecard, version, gate=stage.require_scorecard, expected_sha256=scorecard_sha256)
    if stage.require_scorecard and card is None:
        raise PromotionError(f"promotion to {stage.name} needs --scorecard (the evaluation scorecard of this release)")
    entry = append_entry(log, {
        "at": time.time() if now is None else now, "action": "promote", "stage": stage.name, "release": version,
        "config_version": manifest["config_version"], "manifest_sha256": _manifest_sha(root, version, releases_dir),
        "git_sha": manifest["git_sha"], "by": by.strip(), "note": note, "scorecard": card, "hours": None,
    }, key, require_signature=stage.require_signature)
    if update_pin:
        pin_stage(root, stage.name, version)
    return entry


def record_run(version: str, stage_name: str, *, hours: float, by: str, root: Path = manifests.REPO_ROOT,
               note: str = "", evidence: Path | None = None, key: bytes | None = None,
               releases_dir: Path | None = None, promotions: Path | None = None,
               now: float | None = None) -> dict[str, Any]:
    root = Path(root)
    stages = load_stages(root)
    if stage_name not in stages:
        raise PromotionError(f"unknown stage {stage_name!r}")
    if not hours > 0:
        raise PromotionError("a run record needs --hours > 0")
    manifest = _manifest_for(root, version, releases_dir)
    log = Path(promotions) if promotions else root / PROMOTIONS_FILE
    if not any(e.get("action") == "promote" and e.get("stage") == stage_name and e.get("release") == version
               for e in read_entries(log)):
        raise PromotionError(f"release {version} was never promoted to {stage_name}")
    return append_entry(log, {
        "at": time.time() if now is None else now, "action": "ran", "stage": stage_name, "release": version,
        "config_version": manifest["config_version"], "manifest_sha256": _manifest_sha(root, version, releases_dir),
        "git_sha": manifest["git_sha"], "by": by.strip(), "note": note, "hours": float(hours),
        "scorecard": None if evidence is None else {"path": str(evidence),
                                                     "sha256": manifests.sha256_file(Path(evidence))},
    }, key, require_signature=stages[stage_name].require_signature)


def record_rollback(version: str, stage_name: str, *, by: str, reason: str, switch_seconds: float | None,
                    root: Path = manifests.REPO_ROOT, key: bytes | None = None,
                    releases_dir: Path | None = None, promotions: Path | None = None,
                    now: float | None = None) -> dict[str, Any]:
    root = Path(root)
    stages = load_stages(root)
    if stage_name not in stages:
        raise PromotionError(f"unknown stage {stage_name!r}")
    manifest = _manifest_for(root, version, releases_dir)
    return append_entry(Path(promotions) if promotions else root / PROMOTIONS_FILE, {
        "at": time.time() if now is None else now, "action": "rollback", "stage": stage_name, "release": version,
        "config_version": manifest["config_version"], "manifest_sha256": _manifest_sha(root, version, releases_dir),
        "git_sha": manifest["git_sha"], "by": by.strip(), "note": reason, "hours": None, "scorecard": None,
        "switch_seconds": switch_seconds,
    }, key, require_signature=stages[stage_name].require_signature)


def promoted_versions(root: Path = manifests.REPO_ROOT, promotions: Path | None = None) -> set[str]:
    log = Path(promotions) if promotions else Path(root) / PROMOTIONS_FILE
    return {str(e.get("release")) for e in read_entries(log) if e.get("action") == "promote"}
