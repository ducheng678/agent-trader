"""Rollback by switching a configuration version, without a redeploy (ENG-09).

A **configuration-version pointer** (a small JSON file, path in
``MARKET_AGENT_CONFIG_VERSION_FILE``) names the release whose runtime values a
process must use::

    {"release": "0.1.0", "policy_preset": "live", "set_at": 1764400000.0,
     "set_by": "alice", "reason": "rollback after alert X"}

``policy_preset`` is optional (default: the preset the process started with).
Every process that runs :class:`ConfigVersionWatcher` (the backend, and the
trader through :func:`install_config_version_reload`) re-reads the pointer on
``SIGHUP`` and every ``MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS`` (default
30 s), so a switch lands well inside the 5-minute target. On a change it:

1. loads ``deploy/releases/<release>/release.json`` and checks it is well formed;
2. checks the policy preset: allowed for this process (live trading refuses
   ``dev`` and ``shadow``), and its hash as computed from the policy files on
   disk equals the hash the release recorded. The policy files are not
   switched by the pointer; a release whose policy differs from the files on
   disk needs a redeploy and is refused here;
3. checks risk limits only get tighter compared with the preset in use,
   unless the target (preset, hash) is an approved policy release in
   ``security/policy/releases.json`` (a looser release needs its
   ``second_approver``); that file is only read;
4. checks the live prompt pin names an existing, not withdrawn release whose
   bundle digest matches, and that the release's model-policy snapshot
   matches its hash and parses;
5. then, under :data:`config_version_lock`, sets ``SECURITY_POLICY_PRESET``,
   ``LIVE_PROMPT_RELEASE``, ``LIVE_PROMPT_RELEASE_DIGEST`` and
   ``MODEL_POLICY_PATH`` together and publishes one immutable
   :class:`RuntimeConfig` snapshot.

A pointer that fails any check is not applied: the process keeps its current
values, readiness reports ``config_version: degraded`` and the rejection is
counted. Readers that want a consistent set should use :meth:`current` or hold
:data:`config_version_lock` around a unit of work (the trader's loop
iteration), so a switch happens between iterations.

Each applying process writes ``<pointer>.status/<process>.json`` (release,
configuration version, when it applied and how long after ``set_at``), which
``scripts/release/rollback_drill.py`` reads to measure the switch.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from market_agent.backend import release_manifest as manifests

_logger = logging.getLogger("market_agent.backend.config_version")

POINTER_ENV = "MARKET_AGENT_CONFIG_VERSION_FILE"
RELEASES_DIR_ENV = "MARKET_AGENT_RELEASES_DIR"
CHECK_SECONDS_ENV = "MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS"
ROLLBACK_TARGET_SECONDS = 300.0
DEFAULT_CHECK_SECONDS = 30.0
SWITCHED_ENV = ("SECURITY_POLICY_PRESET", "LIVE_PROMPT_RELEASE", "LIVE_PROMPT_RELEASE_DIGEST", "MODEL_POLICY_PATH",
                "MARKET_AGENT_RELEASE", "MARKET_AGENT_CONFIG_VERSION")

#: Held while a switch is applied. Hold it around a unit of work that must see
#: one consistent configuration; the switch then waits for it to finish.
config_version_lock = threading.RLock()

# Risk fields where a larger number is looser. For the absolute USD caps 0
# means "off" (no cap), the loosest value.
_LARGER_IS_LOOSER = ("max_leverage", "max_position_notional_to_equity", "daily_loss_limit_ratio",
                     "max_drawdown_ratio", "max_risk_orders_per_minute", "max_planned_loss_ratio")
_ZERO_IS_OFF = ("max_order_notional_usd", "max_position_notional_usd")


class ConfigVersionError(RuntimeError):
    """A configuration-version pointer cannot be applied."""


@dataclass(frozen=True, slots=True)
class Pointer:
    release: str
    policy_preset: str | None = None
    set_at: float | None = None
    set_by: str = ""
    reason: str = ""


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """The values one configuration version switches, as one immutable snapshot."""

    release: str
    config_version: str
    policy_preset: str
    policy_hash: str
    live_prompt_release: str
    live_prompt_digest: str
    model_policy_path: str
    model_policy_sha256: str

    def environment(self) -> dict[str, str]:
        return {
            "SECURITY_POLICY_PRESET": self.policy_preset,
            "LIVE_PROMPT_RELEASE": self.live_prompt_release,
            "LIVE_PROMPT_RELEASE_DIGEST": self.live_prompt_digest,
            "MODEL_POLICY_PATH": self.model_policy_path,
            "MARKET_AGENT_RELEASE": self.release,
            "MARKET_AGENT_CONFIG_VERSION": self.config_version,
        }


@dataclass(frozen=True, slots=True)
class SwitchResult:
    changed: bool
    release: str | None
    config_version: str | None
    error: str | None = None
    switch_seconds: float | None = None


# --------------------------------------------------------------------------- pointer file


def read_pointer(path: Path) -> Pointer | None:
    """The pointer at ``path``; ``None`` when there is none yet."""

    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ConfigVersionError(f"configuration-version pointer {path} cannot be read") from error
    try:
        data = json.loads(text)
    except ValueError as error:
        raise ConfigVersionError(f"configuration-version pointer {path} is not JSON") from error
    if not isinstance(data, dict) or not manifests.valid_version(str(data.get("release", ""))):
        raise ConfigVersionError("configuration-version pointer must name a release version")
    preset = data.get("policy_preset")
    if preset is not None and (type(preset) is not str or not preset.strip()):
        raise ConfigVersionError("configuration-version pointer policy_preset must be a preset name")
    set_at = data.get("set_at")
    if set_at is not None and (not isinstance(set_at, (int, float)) or isinstance(set_at, bool)):
        raise ConfigVersionError("configuration-version pointer set_at must be a Unix time")
    return Pointer(release=str(data["release"]), policy_preset=preset, set_at=None if set_at is None else float(set_at),
                   set_by=str(data.get("set_by", "") or ""), reason=str(data.get("reason", "") or ""))


def write_pointer(path: Path, pointer: Pointer) -> None:
    """Replace the pointer atomically (write a temporary file, then rename)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {key: value for key, value in asdict(pointer).items() if value not in (None, "")}
    if "set_at" not in body:
        body["set_at"] = time.time()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(body, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def status_path(pointer_path: Path, process: str) -> Path:
    return Path(str(pointer_path) + ".status") / f"{process}.json"


def read_status(pointer_path: Path, process: str) -> dict[str, Any] | None:
    try:
        data = json.loads(status_path(pointer_path, process).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# --------------------------------------------------------------------------- rules


def _limit(value: Any, *, zero_is_off: bool) -> float:
    if value is None or (zero_is_off and float(value) == 0.0):
        return float("inf")
    return float(value)


def loosened_risk_fields(current: Mapping[str, Any], target: Mapping[str, Any]) -> list[str]:
    """Risk fields on which ``target`` is looser than ``current`` (empty: same or tighter)."""

    looser: list[str] = []
    for name in _LARGER_IS_LOOSER + _ZERO_IS_OFF:
        zero_is_off = name in _ZERO_IS_OFF
        if _limit(target.get(name), zero_is_off=zero_is_off) > _limit(current.get(name), zero_is_off=zero_is_off):
            looser.append(name)
    current_symbols = {str(item).upper() for item in (current.get("symbol_allowlist") or ())}
    target_symbols = {str(item).upper() for item in (target.get("symbol_allowlist") or ())}
    # An empty allowlist allows every symbol.
    if (current_symbols and not target_symbols) or (target_symbols - current_symbols and current_symbols):
        looser.append("symbol_allowlist")
    if bool(target.get("allow_env_overrides")) and not bool(current.get("allow_env_overrides")):
        looser.append("allow_env_overrides")
    return looser


def approved_policy_release(preset: str, digest: str, releases: list[Mapping[str, Any]]) -> bool:
    """``True`` when (preset, digest) is a policy release with all its approvals recorded.

    The rules are those of ``security/policy/releases.json`` (SEC-13): every
    listed release is approved, except that a ``looser`` one needs a
    ``second_approver`` other than its author.
    """

    for item in releases:
        if item.get("preset") != preset or item.get("hash") != digest:
            continue
        approver = str(item.get("second_approver", "") or "").strip()
        author = str(item.get("author", "") or "").strip()
        if str(item.get("direction", "")) != "looser" or (approver and approver != author):
            return True
    return False


# --------------------------------------------------------------------------- resolution


class ReleaseResolver:
    """Turns a release version (and preset) into a checked :class:`RuntimeConfig`."""

    def __init__(self, *, releases_dir: Path | None = None, repo_root: Path | None = None,
                 policy_dir: Path | None = None, prompts_root: Path | None = None) -> None:
        self.repo_root = Path(repo_root or manifests.REPO_ROOT)
        self.releases_dir = Path(releases_dir) if releases_dir else self.repo_root / manifests.RELEASES_DIR
        self.policy_dir = Path(policy_dir) if policy_dir else self.repo_root / "security" / "policy"
        self.prompts_root = Path(prompts_root) if prompts_root else self.repo_root / "prompts"

    def risk_section(self, preset: str) -> dict[str, Any]:
        from market_agent.security.policy import build_policy_data

        return dict(build_policy_data(preset, self.policy_dir)["risk"])

    def resolve(self, version: str, preset: str, env: Mapping[str, str]) -> RuntimeConfig:
        from market_agent.prompt_bundles import PromptBundleError, load_live_bundle
        from market_agent.providers.policy import ModelPolicyError, load_model_policy
        from market_agent.security.policy import PolicyError, load_policy, preset_from_env

        manifest = manifests.load_manifest(version, releases_dir=self.releases_dir)
        directory = manifests.release_dir(version, releases_dir=self.releases_dir)
        problems = manifests.manifest_problems(manifest, directory=directory)
        if problems:
            raise ConfigVersionError(f"release {version} is malformed: " + "; ".join(problems[:5]))
        try:
            preset_from_env({**env, "SECURITY_POLICY_PRESET": preset})
            policy = load_policy(preset, policy_dir=self.policy_dir, env=env)
        except PolicyError as error:
            raise ConfigVersionError(f"policy preset {preset!r} is refused: {error}") from None
        recorded = manifest["policy"]["presets"].get(preset)
        if recorded != policy.hash:
            raise ConfigVersionError(
                f"release {version} recorded policy {preset} hash {str(recorded)[:12]}, the policy files on this "
                f"host hash to {policy.hash[:12]}; a policy rollback needs that release's files (redeploy)")
        live = manifest["prompt_pins"]["live"]
        try:
            bundle = load_live_bundle(str(live["release_id"]), prompts_root=self.prompts_root)
        except PromptBundleError as error:
            raise ConfigVersionError(f"release {version} live prompt pin is unusable: {error}") from None
        if bundle.withdrawn:
            raise ConfigVersionError(f"release {version} pins withdrawn live prompt {bundle.release_id}")
        if bundle.bundle_digest != live["bundle_digest"]:
            raise ConfigVersionError(f"release {version} live prompt digest does not match {bundle.release_id}")
        snapshot = directory / str(manifest["model_policy"].get("snapshot") or manifests.MODEL_POLICY_SNAPSHOT)
        try:
            model = load_model_policy(snapshot)
        except ModelPolicyError as error:
            raise ConfigVersionError(f"release {version} model policy snapshot is unusable: {error}") from None
        if model.digest != manifest["model_policy"]["sha256"]:
            raise ConfigVersionError(f"release {version} model policy snapshot does not match its hash")
        return RuntimeConfig(
            release=version, config_version=str(manifest["config_version"]), policy_preset=preset,
            policy_hash=policy.hash, live_prompt_release=bundle.release_id, live_prompt_digest=bundle.bundle_digest,
            model_policy_path=str(snapshot.resolve()), model_policy_sha256=model.digest,
        )

    def check_risk_direction(self, current_preset: str, target: RuntimeConfig) -> None:
        from market_agent.security.policy import load_releases

        if current_preset == target.policy_preset:
            return
        looser = loosened_risk_fields(self.risk_section(current_preset), self.risk_section(target.policy_preset))
        if not looser:
            return
        if approved_policy_release(target.policy_preset, target.policy_hash, load_releases(self.policy_dir)):
            _logger.warning("configuration switch to %s loosens %s; allowed by an approved policy release",
                            target.release, ", ".join(looser))
            return
        raise ConfigVersionError(
            f"switching to release {target.release} (preset {target.policy_preset}) would loosen risk limits "
            f"({', '.join(looser)}) and that policy is not an approved release; refused")


# --------------------------------------------------------------------------- watcher


class ConfigVersionWatcher:
    """Applies the configuration-version pointer on SIGHUP and on a periodic check."""

    def __init__(self, pointer_path: Path | str, *, resolver: ReleaseResolver | None = None,
                 env: MutableMapping[str, str] | None = None, interval_seconds: float = DEFAULT_CHECK_SECONDS,
                 process: str = "backend", clock: Callable[[], float] = time.time,
                 on_switch: Callable[[RuntimeConfig], None] | None = None) -> None:
        if not 0 < float(interval_seconds) <= ROLLBACK_TARGET_SECONDS:
            raise ValueError("the configuration-version check interval must be within the 300 s rollback target")
        self.pointer_path = Path(pointer_path)
        self.resolver = resolver or ReleaseResolver()
        self.env: MutableMapping[str, str] = os.environ if env is None else env
        self.interval = float(interval_seconds)
        self.process = process
        self._clock = clock
        self._on_switch = on_switch
        self._current: RuntimeConfig | None = None
        self._pointer: Pointer | None = None
        self._startup_preset = str(self.env.get("SECURITY_POLICY_PRESET", "") or "dev").strip().lower() or "dev"
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self.switches = 0
        self.rejections = 0
        self.last_switch_seconds: float | None = None

    @classmethod
    def from_settings(cls, settings: Any, *, process: str = "backend") -> ConfigVersionWatcher:
        releases = str(os.getenv("MARKET_AGENT_RELEASES_DIR", "") or "").strip()
        return cls(str(settings.config_version_file), resolver=ReleaseResolver(releases_dir=Path(releases) if releases else None),
                   interval_seconds=float(getattr(settings, "config_version_check_seconds", DEFAULT_CHECK_SECONDS)),
                   process=process)

    def current(self) -> RuntimeConfig | None:
        return self._current

    def check(self) -> SwitchResult:
        """Read the pointer and switch if it names something new. Never raises."""

        try:
            pointer = read_pointer(self.pointer_path)
        except ConfigVersionError as error:
            return self._rejected(str(error))
        if pointer is None:
            return SwitchResult(False, None, None)
        current = self._current
        preset = (pointer.policy_preset or (current.policy_preset if current else self._startup_preset)).lower()
        if current is not None and current.release == pointer.release and current.policy_preset == preset:
            self._pointer = pointer
            self.last_error = None
            return SwitchResult(False, current.release, current.config_version)
        try:
            target = self.resolver.resolve(pointer.release, preset, self.env)
            self.resolver.check_risk_direction(current.policy_preset if current else self._startup_preset, target)
        except (ConfigVersionError, manifests.ReleaseError) as error:
            return self._rejected(str(error))
        except Exception as error:  # an unexpected failure must not switch half-way
            return self._rejected(f"{type(error).__name__}: {error}")
        with config_version_lock:
            self.env.update(target.environment())
            self._current = target
            self._pointer = pointer
        applied_at = self._clock()
        seconds = None if pointer.set_at is None else max(0.0, applied_at - pointer.set_at)
        self.last_switch_seconds = seconds
        self.switches += 1
        self.last_error = None
        self._write_status(target, pointer, applied_at, seconds)
        _logger.warning("configuration version switched to release %s (%s, preset %s)%s", target.release,
                        target.config_version, target.policy_preset,
                        "" if seconds is None else f" {seconds:.1f}s after the pointer was set")
        if self._on_switch is not None:
            try:
                self._on_switch(target)
            except Exception:
                _logger.exception("configuration switch listener failed")
        return SwitchResult(True, target.release, target.config_version, switch_seconds=seconds)

    def _rejected(self, message: str) -> SwitchResult:
        if message != self.last_error:
            _logger.error("configuration-version pointer not applied: %s", message)
        self.last_error = message
        self.rejections += 1
        current = self._current
        return SwitchResult(False, current.release if current else None,
                            current.config_version if current else None, error=message)

    def _write_status(self, target: RuntimeConfig, pointer: Pointer, applied_at: float, seconds: float | None) -> None:
        path = status_path(self.pointer_path, self.process)
        body = {"process": self.process, "pid": os.getpid(), "release": target.release,
                "config_version": target.config_version, "policy_preset": target.policy_preset,
                "applied_at": applied_at, "pointer_set_at": pointer.set_at, "switch_seconds": seconds}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.tmp")
            temporary.write_text(json.dumps(body, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, path)
        except OSError:
            _logger.warning("configuration-version status file %s could not be written", path)

    # -- triggers -----------------------------------------------------------
    def request_reload(self, *_: Any) -> None:
        """Signal-safe: wake the watcher thread to check now (the SIGHUP handler)."""

        self._wake.set()

    def install_sighup(self) -> bool:
        """Route SIGHUP to :meth:`request_reload` (main thread only; ``False`` elsewhere)."""

        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGHUP"):
            return False
        signal.signal(signal.SIGHUP, self.request_reload)
        return True

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="market-agent-config-version", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.interval)
            self._wake.clear()
            if self._stop.is_set():
                return
            self.check()

    # -- reporting ----------------------------------------------------------
    def readiness(self) -> str:
        if self.last_error is not None:
            return "degraded"  # still serving the previous, checked configuration
        return "ok"

    def export_metrics(self, metrics: Any) -> None:
        metrics.set_gauge("market_agent_config_version_switches", float(self.switches))
        metrics.set_gauge("market_agent_config_version_rejections", float(self.rejections))
        metrics.set_gauge("market_agent_config_version_pointer_rejected", 1.0 if self.last_error else 0.0)
        if self.last_switch_seconds is not None:
            metrics.set_gauge("market_agent_config_version_switch_seconds", self.last_switch_seconds)
        current = self._current
        if current is not None:
            metrics.set_gauge("market_agent_config_version_info", 1.0,
                              {"release": current.release, "config_version": current.config_version,
                               "policy_preset": current.policy_preset})


def install_config_version_reload(*, process: str = "trader", env: MutableMapping[str, str] | None = None,
                                  install_signal: bool = True) -> ConfigVersionWatcher | None:
    """Start the configuration-version watcher for this process (``None`` when no pointer is configured).

    Call it once at startup, before the process reads its policy preset,
    prompt pin or model policy. It applies the pointer synchronously (a
    pointer that names an unusable release is refused and logged; the process
    keeps its environment), installs the SIGHUP handler when called from the
    main thread, and checks periodically in a daemon thread.
    """

    source = os.environ if env is None else env
    pointer = str(source.get("MARKET_AGENT_CONFIG_VERSION_FILE", "") or "").strip()
    if not pointer:
        return None
    releases = str(source.get("MARKET_AGENT_RELEASES_DIR", "") or "").strip()
    try:
        interval = float(str(source.get("MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS", "") or DEFAULT_CHECK_SECONDS))
    except ValueError:
        interval = DEFAULT_CHECK_SECONDS
    watcher = ConfigVersionWatcher(pointer, resolver=ReleaseResolver(releases_dir=Path(releases) if releases else None),
                                   env=source, interval_seconds=min(max(interval, 1.0), ROLLBACK_TARGET_SECONDS),
                                   process=process)
    watcher.check()
    if install_signal:
        watcher.install_sighup()
    watcher.start()
    return watcher
