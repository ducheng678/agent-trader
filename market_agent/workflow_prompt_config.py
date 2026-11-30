"""Git-tracked prompt release loading and atomic local activation management."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from threading import RLock
from typing import Callable, Iterable, Iterator, Protocol

from pydantic import Field, model_validator

from market_agent.backend.prompt_activation_store import (
    PendingPromptActivationAudit,
    PromptActivationState,
    PromptActivationStore,
    PromptReleasePointer,
)
from market_agent.workflow_contracts import ContractModel, Digest, ShortText
from market_agent.prompt_bundles import (
    AgentPromptBundle,
    PromptBundleError,
    default_agent_bundle,
    load_agent_bundle,
    release_from_json,
)
from market_agent.prompt_rollout import PromptRollout, RolloutError, RolloutRecord, Stage
from market_agent.workflow_prompt_release import PromptRelease, PromptReleaseRegistry, canonical_json


_PLACEHOLDER = re.compile(r"\{\{|\}\}|\$\{|\{(?:trace_id|task_id|tenant_id|workflow_id|run_id|now|timestamp)\}")


class PromptConfigurationError(RuntimeError):
    pass


class PromptReleaseManifest(ContractModel):
    release: PromptRelease
    output_schema_hash: Digest
    manifest_hash: Digest

    @model_validator(mode="after")
    def validate_manifest(self) -> PromptReleaseManifest:
        content = self.model_dump(mode="json", exclude={"manifest_hash"})
        if self.manifest_hash != sha256(canonical_json(content).encode("utf-8")).hexdigest():
            raise ValueError("prompt manifest hash does not match canonical content")
        if _PLACEHOLDER.search(self.release.stable_system_prefix):
            raise ValueError("stable system prefix cannot contain dynamic runtime placeholders")
        return self


@dataclass(frozen=True, slots=True)
class PromptPin:
    release_id: str
    release_digest: str
    output_schema_hash: str
    manifest_hash: str
    release: PromptRelease


@dataclass(frozen=True, slots=True)
class PromptReleaseComponent:
    """One agent-specific release frozen into a workflow-wide prompt pin."""

    profile_id: str
    output_schema_digest: str
    release: PromptRelease


@dataclass(frozen=True, slots=True)
class WorkflowPromptPin:
    """Immutable base release plus every prompt component used by one run."""

    base: PromptPin
    components: tuple[PromptReleaseComponent, ...]
    release_digest: str

    @classmethod
    def capture(
        cls,
        base: PromptPin,
        components: Iterable[tuple[PromptRelease, str]],
    ) -> WorkflowPromptPin:
        base = base if isinstance(base, PromptPin) else PromptPin(**base)
        frozen: list[PromptReleaseComponent] = []
        for component, schema_digest in components:
            component = PromptRelease.model_validate(component)
            if type(schema_digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", schema_digest):
                raise ValueError("prompt component schema digest is invalid")
            frozen.append(PromptReleaseComponent(
                profile_id=component.release_id,
                output_schema_digest=schema_digest,
                release=component,
            ))
        if not frozen or len({item.profile_id for item in frozen}) != len(frozen):
            raise ValueError("workflow prompt components must be non-empty and unique")
        frozen.sort(key=lambda item: item.profile_id)
        digest = sha256(canonical_json({
            "base_release_id": base.release_id,
            "base_release_digest": base.release_digest,
            "base_manifest_hash": base.manifest_hash,
            "components": tuple({
                "profile_id": item.profile_id,
                "release_digest": item.release.digest,
                "output_schema_digest": item.output_schema_digest,
            } for item in frozen),
        }).encode("utf-8")).hexdigest()
        return cls(base=base, components=tuple(frozen), release_digest=digest)

    @property
    def release_id(self) -> str:
        return self.base.release_id

    def component(self, profile_id: str, output_schema_digest: str) -> PromptReleaseComponent:
        match = next((item for item in self.components if item.profile_id == profile_id), None)
        if match is None or match.output_schema_digest != output_schema_digest:
            raise PromptConfigurationError("invocation is not bound to the workflow prompt pin")
        return match

    def registry(self) -> PromptReleaseRegistry:
        return PromptReleaseRegistry(releases=tuple(item.release for item in self.components))

    def system_prefix(self, profile_id: str, output_schema_digest: str) -> str:
        component = self.component(profile_id, output_schema_digest)
        return (
            self.base.release.stable_system_prefix.rstrip()
            + "\n"
            + component.release.stable_system_prefix.lstrip()
        )


@dataclass(frozen=True, slots=True)
class PromptActivation:
    active_release_id: str
    previous_release_id: str | None
    action: str
    revision: int | None = None

    def __post_init__(self) -> None:
        if self.revision is not None and (type(self.revision) is not int or self.revision < 1):
            raise ValueError("prompt activation revision must be positive")


@dataclass(frozen=True, slots=True)
class PendingPromptAudit:
    sequence: int
    activation: PromptActivation
    release_id: str
    release_digest: str
    manifest_hash: str


class ReleaseGate(Protocol):
    def __call__(self, pin: PromptPin, action: str) -> bool: ...


class ReleaseHook(Protocol):
    def __call__(self, activation: PromptActivation, pin: PromptPin) -> object: ...


MANIFEST_DIGEST_FILENAME = "MANIFEST.sha256"
_DIGEST_LINE = re.compile(r"^([0-9a-f]{64})  (\S(?:.*\S)?)$")


def _git_available(repository: Path) -> bool:
    return shutil.which("git") is not None and (repository / ".git").exists()


def render_manifest_digest(*, prompts_root: Path, git_root: Path) -> str:
    """Return the canonical ``MANIFEST.sha256`` text for every prompt manifest."""

    root = prompts_root.resolve(strict=True)
    repository = git_root.resolve(strict=True)
    lines = []
    for path in sorted(root.rglob("*.json")):
        relative = path.resolve(strict=True).relative_to(repository).as_posix()
        lines.append(f"{sha256(path.read_bytes()).hexdigest()}  {relative}")
    return "".join(line + "\n" for line in lines)


def _read_manifest_digest(root: Path) -> dict[str, str]:
    digest_path = root / MANIFEST_DIGEST_FILENAME
    if digest_path.is_symlink() or not digest_path.is_file():
        raise PromptConfigurationError(
            "git is unavailable and the committed prompt manifest digest file is missing; "
            "refusing to load unverified prompt manifests")
    entries: dict[str, str] = {}
    for line in digest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = _DIGEST_LINE.fullmatch(line)
        if match is None or match.group(2) in entries:
            raise PromptConfigurationError("prompt manifest digest file is malformed")
        entries[match.group(2)] = match.group(1)
    if not entries:
        raise PromptConfigurationError("prompt manifest digest file lists no manifests")
    return entries


def load_git_tracked_releases(*, prompts_root: Path, git_root: Path) -> tuple[PromptReleaseManifest, ...]:
    """Load prompt manifests whose integrity is proven by git or the committed digest.

    In a checkout, every manifest must be tracked by git. In an exported tree
    without ``.git`` or without a git binary (for example the Docker image),
    every manifest must instead match ``prompts/MANIFEST.sha256`` exactly: same
    file set and the same SHA-256 content digests. CI checks that this file
    matches ``git ls-files`` and the tracked content. If neither check can pass
    the loader refuses to start.
    """

    root = prompts_root.resolve(strict=True)
    repository = git_root.resolve(strict=True)
    if root != repository and repository not in root.parents:
        raise PromptConfigurationError("prompts root must be inside the git root")
    use_git = _git_available(repository)
    expected_digests = None if use_git else _read_manifest_digest(root)
    seen: set[str] = set()
    manifests: list[PromptReleaseManifest] = []
    for path in sorted(root.rglob("*.json")):
        if path.is_symlink() or not path.is_file():
            raise PromptConfigurationError("prompt manifest must be a regular tracked file")
        relative = path.resolve(strict=True).relative_to(repository).as_posix()
        if expected_digests is None:
            completed = subprocess.run(
                ("git", "-C", str(repository), "ls-files", "--error-unmatch", "--", relative),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            if completed.returncode != 0:
                raise PromptConfigurationError(f"prompt manifest is not git tracked: {relative}")
        else:
            expected = expected_digests.get(relative)
            if expected is None:
                raise PromptConfigurationError(f"prompt manifest is not listed in the committed digest: {relative}")
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise PromptConfigurationError(f"prompt manifest does not match the committed digest: {relative}")
            seen.add(relative)
        if path.parent != root:
            # Agent and live prompt bundles (AGT-09) share the integrity check
            # above; their content is parsed by market_agent.prompt_bundles.
            continue
        try:
            decoded = json.loads(path.read_text(encoding="utf-8"))
            release = decoded.get("release") if isinstance(decoded, dict) else None
            if isinstance(release, dict):
                release = release_from_json(release).model_dump(mode="python")
                decoded = dict(decoded, release=release)
            manifests.append(PromptReleaseManifest.model_validate(decoded))
        except Exception as error:
            raise PromptConfigurationError(f"invalid prompt manifest: {relative}") from error
    if expected_digests is not None and seen != set(expected_digests):
        raise PromptConfigurationError("prompt manifests listed in the committed digest are missing")
    if not manifests:
        raise PromptConfigurationError("no git-tracked prompt manifests were found")
    identifiers = tuple(item.release.release_id for item in manifests)
    if len(identifiers) != len(set(identifiers)):
        raise PromptConfigurationError("prompt release IDs must be unique")
    return tuple(manifests)


class PromptReleaseManager:
    """Pins immutable releases while atomically switching a durable active pointer."""

    def __init__(
        self,
        *,
        manifests: tuple[PromptReleaseManifest, ...],
        registry_path: Path,
        release_gate: ReleaseGate | None = None,
        audit_hook: ReleaseHook | None = None,
        metric_hook: ReleaseHook | None = None,
        activation_store: PromptActivationStore | None = None,
        agent_bundles: dict[str, AgentPromptBundle] | None = None,
        rollout_path: Path | None = None,
        strict: bool | None = None,
    ) -> None:
        if not manifests:
            raise ValueError("at least one prompt manifest is required")
        copied = tuple(PromptReleaseManifest.model_validate(item.model_dump(mode="python")) for item in manifests)
        ids = tuple(item.release.release_id for item in copied)
        if len(ids) != len(set(ids)):
            raise ValueError("prompt release IDs must be unique")
        self._manifests = {item.release.release_id: item for item in copied}
        self._registry_path = Path(registry_path)
        self._release_gate = release_gate
        self._audit_hook = audit_hook
        self._metric_hook = metric_hook
        self._activation_store = activation_store
        self._agent_bundles = dict(agent_bundles or {})
        unknown = set(self._agent_bundles) - set(self._manifests)
        if unknown:
            raise ValueError(f"agent prompt bundles name unknown base releases: {sorted(unknown)}")
        if strict is None:
            from market_agent.security.environment import is_strict

            strict = is_strict()
        self._strict = bool(strict)
        self._lock = RLock()
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_registry()
        self._rollout = PromptRollout(
            rollout_path or self._registry_path.with_name(self._registry_path.stem + ".rollout.sqlite3"),
            track="workflow",
        )

    @classmethod
    def from_git(
        cls,
        *,
        prompts_root: Path,
        git_root: Path,
        registry_path: Path,
        release_gate: ReleaseGate | None = None,
        audit_hook: ReleaseHook | None = None,
        metric_hook: ReleaseHook | None = None,
        activation_store: PromptActivationStore | None = None,
        strict: bool | None = None,
    ) -> PromptReleaseManager:
        manifests = load_git_tracked_releases(prompts_root=prompts_root, git_root=git_root)
        if strict is None:
            from market_agent.security.environment import is_strict

            strict = is_strict()
        bundles: dict[str, AgentPromptBundle] = {}
        for manifest in manifests:
            # AGT-09: every base release ships its agent prompts. In strict
            # mode a bundle that does not match prompts/MANIFEST.sha256 is
            # refused (the process does not start); relaxed mode warns.
            try:
                bundles[manifest.release.release_id] = load_agent_bundle(
                    manifest.release.release_id, prompts_root=prompts_root, strict=strict)
            except PromptBundleError as error:
                raise PromptConfigurationError(
                    f"prompt release {manifest.release.release_id} has no valid agent prompt bundle: {error}"
                ) from error
        return cls(
            manifests=manifests,
            registry_path=registry_path,
            release_gate=release_gate,
            audit_hook=audit_hook,
            metric_hook=metric_hook,
            activation_store=activation_store,
            agent_bundles=bundles,
            strict=strict,
        )

    def current(self) -> PromptPin:
        """The active release, after checking this host's prompt text against the recorded digest.

        The activation (shared store or registry) records the text digest of
        the base prefix and every agent prompt. A host whose prompt files give
        another digest is refused in strict mode, whether or not it has a
        local rollout record of the release.
        """

        return self._current(verify=True)

    def _current(self, *, verify: bool) -> PromptPin:
        if self._activation_store is not None:
            state = self._read_shared_state()
            if state is None:
                raise PromptConfigurationError("no active prompt release")
            return self._pin_shared_pointer(state.active, verify_text=verify)
        with self._lock, self._connection() as connection:
            active, _ = self._state(connection)
            recorded = self._recorded_text(connection)[0]
        if active is None:
            raise PromptConfigurationError("no active prompt release")
        pin = self._pin(active)
        if verify:
            self._verify_recorded_text(active, recorded)
        return pin

    def pin(self, release_id: str | None = None) -> PromptPin:
        if release_id is None:
            return self.current()
        return self._pin(release_id)

    def registry(self) -> PromptReleaseRegistry:
        """Return immutable copies of every Git-validated release for a driver.

        Selection remains an ingress-time operation through ``current``.  The
        registry only provides the driver's immutable digest and capability
        validation boundary.
        """
        with self._lock:
            return PromptReleaseRegistry(releases=tuple(
                PromptRelease.model_validate(manifest.release.model_dump(mode="python"))
                for _, manifest in sorted(self._manifests.items())
            ))

    @property
    def activation_store(self) -> PromptActivationStore | None:
        """Return the configured authority so production readiness can verify wiring."""
        return self._activation_store

    def activate(self, release_id: str) -> PromptActivation:
        pin = self._pin(release_id)
        self._require_gate(pin, "activate")
        active_before = self._active_release_id()
        if active_before is not None and active_before != pin.release_id:
            self._require_canary(pin.release_id)
        if self._activation_store is not None:
            activation = self._activate_shared(pin)
            self._record_rollout_activation(activation, active_before)
            return activation
        with self._lock, self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active, _ = self._state(connection)
            if active == pin.release_id:
                connection.commit()
                return PromptActivation(active_release_id=pin.release_id, previous_release_id=active, action="activate_noop")
            active_text, _ = self._recorded_text(connection)
            connection.execute(
                "UPDATE prompt_release_registry SET active_release_id = ?, previous_release_id = ?, "
                "active_text_digest = ?, previous_text_digest = ? WHERE registry_id = 1",
                (pin.release_id, active, self.text_digest(pin.release_id), active_text))
            self._record_activation(connection, PromptActivation(
                active_release_id=pin.release_id, previous_release_id=active, action="activate"), pin)
            connection.commit()
        activation = PromptActivation(active_release_id=pin.release_id, previous_release_id=active, action="activate")
        self._record_rollout_activation(activation, active_before)
        self._emit(activation, pin)
        return activation

    def rollback_previous(self) -> PromptActivation:
        if self._activation_store is not None:
            activation = self._rollback_shared()
            self._rollout.sync_rollback(activation.active_release_id, self.text_digest(activation.active_release_id))
            return activation
        with self._lock, self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active, previous = self._state(connection)
            if active is None or previous is None:
                connection.rollback()
                raise PromptConfigurationError("no previous prompt release is available for rollback")
            pin = self._pin(previous)
            _, previous_text = self._recorded_text(connection)
            try:
                self._verify_recorded_text(previous, previous_text)
            except PromptConfigurationError:
                connection.rollback()
                raise
            self._require_gate(pin, "rollback")
            connection.execute(
                "UPDATE prompt_release_registry SET active_release_id = ?, previous_release_id = NULL, "
                "active_text_digest = ?, previous_text_digest = NULL WHERE registry_id = 1",
                (previous, self.text_digest(previous)))
            self._record_activation(connection, PromptActivation(
                active_release_id=previous, previous_release_id=active, action="rollback"), pin)
            connection.commit()
        activation = PromptActivation(active_release_id=previous, previous_release_id=active, action="rollback")
        self._rollout.sync_rollback(previous, self.text_digest(previous))
        self._emit(activation, pin)
        return activation

    # -- AGT-09: agent prompts, text digests and the rollout state machine ----

    def components(self, release_id: str) -> AgentPromptBundle:
        """The agent prompt bundle that ships with base release ``release_id``.

        A manager built directly from manifests (tests, embedded hosts) without
        bundles uses the bootstrap release's bundle for every base release.
        """

        if release_id not in self._manifests:
            raise PromptConfigurationError("unknown prompt release")
        bundle = self._agent_bundles.get(release_id)
        return bundle if bundle is not None else default_agent_bundle()

    def text_digest(self, release_id: str) -> str:
        """Digest of every prompt text a run on ``release_id`` sends (base prefix and agent prompts)."""

        pin = self._pin(release_id)
        bundle = self.components(release_id)
        return sha256(canonical_json({
            "base_release_id": pin.release_id,
            "base_release_digest": pin.release_digest,
            "base_manifest_hash": pin.manifest_hash,
            "agents": sorted((item.release_id, item.digest) for item in bundle.releases),
        }).encode("utf-8")).hexdigest()

    @property
    def rollout(self) -> PromptRollout:
        return self._rollout

    @property
    def strict(self) -> bool:
        return self._strict

    def begin_shadow(self, release_id: str) -> RolloutRecord:
        """Register a release and put it in shadow (no traffic; evaluate it offline and on replay)."""

        self._pin(release_id)
        return self._rollout_transition(release_id, "shadow")

    def begin_canary(self, release_id: str, fraction: float) -> RolloutRecord:
        """Route ``fraction`` of runs to a shadowed release; needs a passing evaluation report."""

        pin = self._pin(release_id)
        self._require_gate(pin, "canary")
        return self._rollout_transition(release_id, "canary", fraction=fraction)

    def abort_rollout(self, release_id: str) -> RolloutRecord:
        self._pin(release_id)
        return self._rollout_transition(release_id, "abort")

    def select(self, routing_key: str | None = None) -> PromptPin:
        """The pin for one run: the canary for its share of routing keys, otherwise the active release."""

        active = self.current()
        self._verify_text(active.release_id)
        state = self._rollout.state()
        if state.active != active.release_id or state.canary is None:
            return active
        chosen = self._rollout.select(routing_key)
        if chosen is None or chosen == active.release_id or chosen not in self._manifests:
            return active
        self._verify_text(chosen)
        return self._pin(chosen)

    def shadow_pin(self) -> PromptPin | None:
        shadow = self._rollout.state().shadow
        if shadow is None or shadow not in self._manifests:
            return None
        self._verify_text(shadow)
        return self._pin(shadow)

    def verify_runtime_text(self) -> str:
        """Check the active release's prompt text against the digest recorded when it went live.

        A release with no record (a store created before AGT-09) is adopted
        with a warning. A mismatch means the prompt files changed under an
        active release: strict mode refuses to start, otherwise it warns.
        """

        active = self.current()
        record = self._rollout.record(active.release_id)
        digest = self.text_digest(active.release_id)
        if record is None:
            _warn_prompt(f"prompt release {active.release_id}: no rollout record; adopting text digest {digest[:12]}")
            try:
                self._rollout.mark_active(active.release_id, digest, action="adopt")
            except RolloutError as error:
                raise PromptConfigurationError(str(error)) from error
            return digest
        self._verify_text(active.release_id)
        return digest

    def _verify_recorded_text(self, release_id: str, recorded: str | None) -> None:
        """Compare this host's prompt text digest with the one the activation recorded.

        ``recorded`` is ``None`` for an activation written before the digest
        was stored; the local rollout record stands in, and strict mode
        refuses when there is none.
        """

        if recorded is None:
            record = self._rollout.record(release_id)
            if record is None:
                message = (f"prompt release {release_id}: the activation records no prompt text digest "
                           "and this host has no rollout record of it; re-activate it to record one")
                if self._strict:
                    raise PromptConfigurationError(message + " (refused in strict mode)")
                _warn_prompt(message)
                return
            recorded = record.text_digest
        digest = self.text_digest(release_id)
        if digest != recorded:
            message = (f"prompt release {release_id} text digest {digest[:12]} on this host does not match "
                       f"the activated digest {recorded[:12]}; ship changed prompts as a new release")
            if self._strict:
                raise PromptConfigurationError(message + " (refused in strict mode)")
            _warn_prompt(message)

    def _verify_text(self, release_id: str) -> None:
        record = self._rollout.record(release_id)
        if record is None:
            return
        digest = self.text_digest(release_id)
        if record.text_digest != digest:
            message = (f"prompt release {release_id} text digest {digest[:12]} does not match the digest "
                       f"{record.text_digest[:12]} recorded when it entered {record.stage.value}; "
                       "ship changed prompts as a new release")
            if self._strict:
                raise PromptConfigurationError(message + " (refused in strict mode)")
            _warn_prompt(message)

    def _rollout_transition(self, release_id: str, action: str, *, fraction: float = 0.0) -> RolloutRecord:
        try:
            return self._rollout.transition(release_id, self.text_digest(release_id), action, fraction=fraction)
        except RolloutError as error:
            raise PromptConfigurationError(str(error)) from error

    def _active_release_id(self) -> str | None:
        try:
            return self._current(verify=False).release_id
        except PromptConfigurationError as error:
            if str(error) == "no active prompt release":
                return None
            raise

    def _require_canary(self, release_id: str) -> None:
        record = self._rollout.record(release_id)
        if record is not None and record.stage is Stage.CANARY:
            return
        if self._strict:
            stage = "unregistered" if record is None else record.stage.value
            raise PromptConfigurationError(
                f"prompt release {release_id} is {stage}; strict mode activates only through shadow and canary")

    def _record_rollout_activation(self, activation: PromptActivation, active_before: str | None) -> None:
        if activation.action != "activate":
            return
        release_id = activation.active_release_id
        digest = self.text_digest(release_id)
        record = self._rollout.record(release_id)
        try:
            if record is not None and record.stage is Stage.CANARY:
                self._rollout.transition(release_id, digest, "promote")
            else:
                self._rollout.mark_active(release_id, digest,
                                          action="bootstrap" if active_before is None else "activate")
        except RolloutError as error:
            raise PromptConfigurationError(str(error)) from error

    def replay_pending_audit(self, *, limit: int = 100) -> int:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("prompt audit replay limit is invalid")
        if self._audit_hook is None:
            return 0
        if self._activation_store is not None:
            return self._replay_shared_pending_audit(limit)
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT sequence,active_release_id,previous_release_id,action,release_digest,manifest_hash "
                "FROM prompt_release_audit WHERE external_audit_delivered=0 ORDER BY sequence LIMIT ?",
                (limit,),
            ).fetchall()
        delivered = 0
        for sequence, active, previous, action, digest, manifest_hash in rows:
            pin = self._pin(str(active))
            if pin.release_digest != digest or pin.manifest_hash != manifest_hash:
                raise PromptConfigurationError("pending prompt audit no longer matches Git release")
            activation = PromptActivation(active_release_id=str(active), previous_release_id=previous, action=str(action))
            try:
                self._audit_hook(activation, pin)
            except Exception:
                continue
            with self._lock, self._connection() as connection:
                changed = connection.execute(
                    "UPDATE prompt_release_audit SET external_audit_delivered=1 "
                    "WHERE sequence=? AND external_audit_delivered=0",
                    (sequence,),
                ).rowcount
            delivered += int(changed == 1)
        return delivered

    def pending_audits(self, *, limit: int = 100) -> tuple[PendingPromptAudit, ...]:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("prompt pending audit limit is invalid")
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT sequence,active_release_id,previous_release_id,action,release_digest,manifest_hash "
                "FROM prompt_release_audit WHERE external_audit_delivered=0 ORDER BY sequence LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(PendingPromptAudit(
            sequence=int(sequence),
            activation=PromptActivation(active_release_id=str(active), previous_release_id=previous, action=str(action)),
            release_id=str(active), release_digest=str(digest), manifest_hash=str(manifest_hash),
        ) for sequence, active, previous, action, digest, manifest_hash in rows)

    def _initialize_registry(self) -> None:
        with self._connection() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS prompt_release_registry (registry_id INTEGER PRIMARY KEY CHECK (registry_id = 1), active_release_id TEXT, previous_release_id TEXT)")
            connection.execute("INSERT OR IGNORE INTO prompt_release_registry (registry_id, active_release_id, previous_release_id) VALUES (1, NULL, NULL)")
            # AGT-09: the prompt text digest of the active and previous release.
            columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(prompt_release_registry)")}
            for column in ("active_text_digest", "previous_text_digest"):
                if column not in columns:
                    connection.execute(f"ALTER TABLE prompt_release_registry ADD COLUMN {column} TEXT")
            connection.execute("CREATE TABLE IF NOT EXISTS prompt_release_audit (sequence INTEGER PRIMARY KEY AUTOINCREMENT, active_release_id TEXT NOT NULL, previous_release_id TEXT, action TEXT NOT NULL, release_digest TEXT NOT NULL, manifest_hash TEXT NOT NULL, external_audit_delivered INTEGER NOT NULL DEFAULT 0 CHECK (external_audit_delivered IN (0,1)))")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._registry_path, isolation_level=None)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _state(connection: sqlite3.Connection) -> tuple[str | None, str | None]:
        row = connection.execute("SELECT active_release_id, previous_release_id FROM prompt_release_registry WHERE registry_id = 1").fetchone()
        if row is None or any(value is not None and type(value) is not str for value in row):
            raise PromptConfigurationError("prompt release registry is malformed")
        return row[0], row[1]

    @staticmethod
    def _recorded_text(connection: sqlite3.Connection) -> tuple[str | None, str | None]:
        row = connection.execute(
            "SELECT active_text_digest, previous_text_digest FROM prompt_release_registry WHERE registry_id = 1"
        ).fetchone()
        if row is None or any(value is not None and type(value) is not str for value in row):
            raise PromptConfigurationError("prompt release registry is malformed")
        return row[0], row[1]

    def _pin(self, release_id: str) -> PromptPin:
        if type(release_id) is not str or not release_id:
            raise PromptConfigurationError("prompt release ID is invalid")
        manifest = self._manifests.get(release_id)
        if manifest is None:
            raise PromptConfigurationError("unknown prompt release")
        release = PromptRelease.model_validate(manifest.release.model_dump(mode="python"))
        return PromptPin(
            release_id=release.release_id,
            release_digest=release.digest,
            output_schema_hash=manifest.output_schema_hash,
            manifest_hash=manifest.manifest_hash,
            release=release,
        )

    def _pointer(self, pin: PromptPin) -> PromptReleasePointer:
        return PromptReleasePointer(
            release_id=pin.release_id,
            release_digest=pin.release_digest,
            manifest_hash=pin.manifest_hash,
            text_digest=self.text_digest(pin.release_id),
        )

    def _pin_shared_pointer(self, pointer: PromptReleasePointer, *, verify_text: bool = False) -> PromptPin:
        if type(pointer) is not PromptReleasePointer:
            raise PromptConfigurationError("shared prompt activation state is malformed")
        manifest = self._manifests.get(pointer.release_id)
        if manifest is None:
            raise PromptConfigurationError("shared prompt release manifest is unavailable locally")
        pin = self._pin(pointer.release_id)
        if pin.release_digest != pointer.release_digest:
            raise PromptConfigurationError("shared prompt release digest does not match local manifest")
        if pin.manifest_hash != pointer.manifest_hash:
            raise PromptConfigurationError("shared prompt manifest hash does not match local manifest")
        if verify_text:
            self._verify_recorded_text(pointer.release_id, pointer.text_digest)
        return pin

    def _read_shared_state(self) -> PromptActivationState | None:
        assert self._activation_store is not None
        try:
            state = self._activation_store.read()
        except Exception as error:
            raise PromptConfigurationError("shared prompt activation store is unavailable") from error
        if state is not None and type(state) is not PromptActivationState:
            raise PromptConfigurationError("shared prompt activation state is malformed")
        return state

    def _activate_shared(self, pin: PromptPin) -> PromptActivation:
        assert self._activation_store is not None
        pointer = self._pointer(pin)
        with self._lock:
            state = self._read_shared_state()
            if state is None:
                try:
                    changed = self._activation_store.bootstrap(pointer)
                except Exception as error:
                    raise PromptConfigurationError("shared prompt activation store is unavailable") from error
                if type(changed) is not PromptActivationState or changed.active != pointer:
                    raise PromptConfigurationError("shared prompt activation changed concurrently")
                previous_release_id = None
            else:
                self._pin_shared_pointer(state.active)
                if state.active == pointer:
                    return PromptActivation(
                        active_release_id=pin.release_id,
                        previous_release_id=state.active.release_id,
                        action="activate_noop",
                    )
                try:
                    changed = self._activation_store.compare_and_swap(
                        state.revision,
                        pointer,
                        state.active,
                        "activate",
                    )
                except Exception as error:
                    raise PromptConfigurationError("shared prompt activation store is unavailable") from error
                if changed is None:
                    raise PromptConfigurationError("shared prompt activation changed concurrently")
                expected = PromptActivationState(
                    active=pointer,
                    previous=state.active,
                    revision=state.revision + 1,
                )
                if changed != expected:
                    raise PromptConfigurationError("shared prompt activation state is malformed")
                previous_release_id = state.active.release_id
            activation = PromptActivation(
                active_release_id=pin.release_id,
                previous_release_id=previous_release_id,
                action="activate",
                revision=changed.revision,
            )
            self._record_local_audit(activation, pin)
        self._emit_shared(activation, pin)
        return activation

    def _rollback_shared(self) -> PromptActivation:
        assert self._activation_store is not None
        with self._lock:
            state = self._read_shared_state()
            if state is None or state.previous is None:
                raise PromptConfigurationError("no previous prompt release is available for rollback")
            self._pin_shared_pointer(state.active)
            pin = self._pin_shared_pointer(state.previous, verify_text=True)
            self._require_gate(pin, "rollback")
            try:
                changed = self._activation_store.compare_and_swap(
                    state.revision,
                    state.previous,
                    None,
                    "rollback",
                )
            except Exception as error:
                raise PromptConfigurationError("shared prompt activation store is unavailable") from error
            if changed is None:
                raise PromptConfigurationError("shared prompt activation changed concurrently")
            expected = PromptActivationState(
                active=state.previous,
                previous=None,
                revision=state.revision + 1,
            )
            if changed != expected:
                raise PromptConfigurationError("shared prompt activation state is malformed")
            activation = PromptActivation(
                active_release_id=state.previous.release_id,
                previous_release_id=state.active.release_id,
                action="rollback",
                revision=changed.revision,
            )
            self._record_local_audit(activation, pin)
        self._emit_shared(activation, pin)
        return activation

    def _replay_shared_pending_audit(self, limit: int) -> int:
        assert self._activation_store is not None
        try:
            records = self._activation_store.pending_audits(limit=limit)
        except Exception as error:
            raise PromptConfigurationError("shared prompt activation store is unavailable") from error
        delivered = 0
        for record in records:
            if type(record) is not PendingPromptActivationAudit:
                raise PromptConfigurationError("shared prompt activation audit is malformed")
            pin = self._pin_shared_pointer(record.active)
            activation = PromptActivation(
                active_release_id=record.active.release_id,
                previous_release_id=(
                    None if record.previous is None else record.previous.release_id
                ),
                action=record.action,
                revision=record.revision,
            )
            try:
                assert self._audit_hook is not None
                self._audit_hook(activation, pin)
            except Exception:
                continue
            try:
                acknowledged = self._activation_store.acknowledge_audit(record.revision)
            except Exception:
                continue
            delivered += int(acknowledged)
        return delivered

    def _record_local_audit(self, activation: PromptActivation, pin: PromptPin) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._record_activation(connection, activation, pin)
            connection.commit()

    def _emit_shared(self, activation: PromptActivation, pin: PromptPin) -> None:
        """Deliver the shared outbox event using its immutable revision identity."""

        assert self._activation_store is not None
        assert activation.revision is not None
        if self._audit_hook is not None:
            try:
                self._audit_hook(activation, pin)
            except Exception:
                pass
            else:
                try:
                    self._activation_store.acknowledge_audit(activation.revision)
                except Exception:
                    pass
        self._emit_metric(activation, pin)

    def _require_gate(self, pin: PromptPin, action: str) -> None:
        if self._release_gate is not None and self._release_gate(pin, action) is not True:
            raise PromptConfigurationError("prompt release gate denied activation")

    def _emit(self, activation: PromptActivation, pin: PromptPin) -> None:
        if self._audit_hook is not None:
            try:
                self._audit_hook(activation, pin)
            except Exception:
                pass
            else:
                with self._lock, self._connection() as connection:
                    connection.execute(
                        "UPDATE prompt_release_audit SET external_audit_delivered = 1 WHERE sequence = (SELECT MAX(sequence) FROM prompt_release_audit WHERE active_release_id = ? AND action = ?)",
                        (activation.active_release_id, activation.action),
                    )
        self._emit_metric(activation, pin)

    def _emit_metric(self, activation: PromptActivation, pin: PromptPin) -> None:
        if self._metric_hook is not None:
            try:
                self._metric_hook(activation, pin)
            except Exception:
                pass

    @staticmethod
    def _record_activation(connection: sqlite3.Connection, activation: PromptActivation,
                           pin: PromptPin) -> None:
        connection.execute(
            "INSERT INTO prompt_release_audit (active_release_id,previous_release_id,action,release_digest,manifest_hash) VALUES (?,?,?,?,?)",
            (activation.active_release_id, activation.previous_release_id, activation.action,
             pin.release_digest, pin.manifest_hash),
        )


def default_prompt_manager(*, registry_path: Path, git_root: Path | None = None,
                           release_gate: ReleaseGate | None = None,
                           audit_hook: ReleaseHook | None = None,
                           metric_hook: ReleaseHook | None = None,
                           activation_store: PromptActivationStore | None = None) -> PromptReleaseManager:
    root = (git_root or Path(__file__).resolve().parents[1]).resolve()
    manager = PromptReleaseManager.from_git(
        prompts_root=root / "prompts",
        git_root=root,
        registry_path=registry_path,
        release_gate=release_gate,
        audit_hook=audit_hook,
        metric_hook=metric_hook,
        activation_store=activation_store,
    )
    try:
        manager.current()
    except PromptConfigurationError as error:
        if str(error) != "no active prompt release":
            raise
        manager.activate("default-v1")
    manager.verify_runtime_text()
    return manager


def _warn_prompt(message: str) -> None:
    import logging

    logging.getLogger(__name__).warning(message)
