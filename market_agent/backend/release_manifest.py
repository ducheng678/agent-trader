"""Versioned release manifests (blueprint ENG-09).

A release is one immutable record of what a deployment runs:

``deploy/releases/<version>/release.json``
    version, the git commit it was cut from, the container image digest (a
    placeholder until CI fills it), the policy hash of every preset, the
    prompt pins, the model-policy hash, the migration level and the
    configuration version (a digest of everything a rollback switches).
``deploy/releases/<version>/model_policy.json``
    a byte copy of ``config/model_policy.json`` at that release, so a
    rollback can point ``MODEL_POLICY_PATH`` back at it without a redeploy.

``python scripts/release/make_release.py`` writes both from the working tree;
``--check`` verifies every committed release and that the newest one still
describes the tree. A version that was promoted
(``deploy/promotions.jsonl``) is never rewritten.

Everything here reads the repository; nothing calls the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "agent-trader-release-v1"
RELEASES_DIR = Path("deploy") / "releases"
MANIFEST_NAME = "release.json"
MODEL_POLICY_SNAPSHOT = "model_policy.json"
IMAGE_DIGEST_PLACEHOLDER = "sha256:pending"
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_IMAGE_DIGEST = re.compile(r"^sha256:(pending|[0-9a-f]{64})$")
_CHANGELOG_HEADING = re.compile(r"^## \[(?P<version>[^\]]+)\](?: - (?P<date>\d{4}-\d{2}-\d{2}))?\s*$")
# Fields --check compares with the tree. git_sha, image_digest and created_at
# describe the build and legitimately differ.
TREE_FIELDS = ("policy", "policy_hash", "prompt_pins", "model_policy", "model_policy_hash", "migrations",
               "config_version")


class ReleaseError(RuntimeError):
    """A release manifest is missing, malformed or does not match what it describes."""


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def valid_version(version: str) -> bool:
    return isinstance(version, str) and bool(_VERSION.fullmatch(version))


def project_version(root: Path = REPO_ROOT) -> str:
    """``[project] version`` of ``pyproject.toml``: the release version."""

    import tomllib

    data = tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(((data.get("project") or {}).get("version")) or "")
    if not valid_version(version):
        raise ReleaseError(f"pyproject.toml version {version!r} is not a semantic version")
    return version


def git_sha(root: Path = REPO_ROOT) -> str:
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,  # noqa: S607
                                check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise ReleaseError("git rev-parse HEAD failed; pass --git-sha") from error
    sha = result.stdout.strip()
    if not _GIT_SHA.fullmatch(sha):
        raise ReleaseError("git rev-parse HEAD did not print a commit SHA")
    return sha


# --------------------------------------------------------------------------- tree inputs


def policy_hashes(root: Path = REPO_ROOT) -> dict[str, str]:
    """The canonical hash of every security policy preset as the tree defines it."""

    from market_agent.security.policy import PRESETS, build_policy_data, policy_hash

    directory = Path(root) / "security" / "policy"
    return {preset: policy_hash(preset, build_policy_data(preset, directory)) for preset in PRESETS}


def prompt_pins(root: Path = REPO_ROOT) -> dict[str, Any]:
    """The live pin (``prompts/live/ACTIVE``) and the digest of every prompt release file."""

    from market_agent.prompt_bundles import load_live_active, load_live_bundle

    prompts = Path(root) / "prompts"
    active = load_live_active(prompts_root=prompts)
    bundle = load_live_bundle(active.release_id, prompts_root=prompts, strict=False)
    if bundle.bundle_digest != active.bundle_digest:
        raise ReleaseError(f"prompts/live/ACTIVE digest does not match release {active.release_id}")
    files = {}
    for path in sorted(prompts.rglob("*.json")):
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    manifest = prompts / "MANIFEST.sha256"
    return {
        "live": {"release_id": active.release_id, "bundle_digest": active.bundle_digest},
        "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
        "files": files,
    }


def model_policy_info(path: Path) -> dict[str, Any]:
    from market_agent.providers.policy import load_model_policy

    policy = load_model_policy(path)
    return {"policy_version": policy.policy_version, "sha256": policy.digest, "snapshot": MODEL_POLICY_SNAPSHOT}


def migration_levels() -> dict[str, int]:
    from market_agent.backend.database import JOBS_POSTGRES_MIGRATIONS, JOBS_SQLITE_MIGRATIONS

    return {
        "jobs_sqlite": max(item.version for item in JOBS_SQLITE_MIGRATIONS),
        "jobs_postgres": max(item.version for item in JOBS_POSTGRES_MIGRATIONS),
    }


def config_version_of(policy: Mapping[str, Any], pins: Mapping[str, Any], model_policy: Mapping[str, Any]) -> str:
    """The digest of everything a configuration rollback switches."""

    body = {"policy": policy.get("presets"), "live_prompt": pins.get("live"),
            "model_policy": model_policy.get("sha256")}
    return "cfg-" + sha256_bytes(canonical(body).encode("utf-8"))[:16]


def tree_fields(root: Path = REPO_ROOT) -> dict[str, Any]:
    root = Path(root)
    presets = policy_hashes(root)
    releases_file = root / "security" / "policy" / "releases.json"
    policy = {"presets": presets, "releases_sha256": sha256_file(releases_file)}
    pins = prompt_pins(root)
    model = model_policy_info(root / "config" / "model_policy.json")
    return {
        "policy": policy,
        "policy_hash": sha256_bytes(canonical(presets).encode("utf-8")),
        "prompt_pins": pins,
        "model_policy": model,
        "model_policy_hash": model["sha256"],
        "migrations": migration_levels(),
        "config_version": config_version_of(policy, pins, model),
    }


def build_manifest(root: Path = REPO_ROOT, *, version: str | None = None, commit: str | None = None,
                   image_digest: str | None = None, created_at: str | None = None) -> dict[str, Any]:
    root = Path(root)
    resolved_version = version or project_version(root)
    if not valid_version(resolved_version):
        raise ReleaseError(f"release version {resolved_version!r} is not a semantic version")
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "version": resolved_version,
        "git_sha": commit or git_sha(root),
        "image_digest": image_digest or IMAGE_DIGEST_PLACEHOLDER,
        "created_at": created_at or date.today().isoformat(),
        "changelog": f"CHANGELOG.md#{resolved_version.replace('.', '')}",
    }
    manifest.update(tree_fields(root))
    return manifest


# --------------------------------------------------------------------------- storage


def release_dir(version: str, *, releases_dir: Path | None = None, root: Path = REPO_ROOT) -> Path:
    """``<releases_dir or deploy/releases>/<version>`` (a store may live outside the repo)."""

    if not valid_version(version):
        raise ReleaseError(f"release version {version!r} is not a semantic version")
    base = Path(releases_dir) if releases_dir is not None else Path(root) / RELEASES_DIR
    return base / version


def manifest_path(version: str, *, releases_dir: Path | None = None, root: Path = REPO_ROOT) -> Path:
    return release_dir(version, releases_dir=releases_dir, root=root) / MANIFEST_NAME


def load_manifest(version: str, *, releases_dir: Path | None = None, root: Path = REPO_ROOT) -> dict[str, Any]:
    path = manifest_path(version, releases_dir=releases_dir, root=root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReleaseError(f"release manifest {path} cannot be read") from error
    if not isinstance(data, dict):
        raise ReleaseError(f"release manifest {path} is not a JSON object")
    return data


def list_versions(*, releases_dir: Path | None = None, root: Path = REPO_ROOT) -> list[str]:
    base = Path(releases_dir) if releases_dir is not None else Path(root) / RELEASES_DIR
    if not base.is_dir():
        return []
    versions = [path.name for path in base.iterdir() if (path / MANIFEST_NAME).is_file() and valid_version(path.name)]
    return sorted(versions, key=version_key)


def version_key(version: str) -> tuple[Any, ...]:
    match = _VERSION.fullmatch(version)
    if not match:
        return (0, 0, 0, version)
    major, minor, patch = (int(part) for part in match.groups())
    pre = version.partition("-")[2]
    # A pre-release sorts before its release.
    return (major, minor, patch, 0 if pre else 1, pre)


def write_release(manifest: Mapping[str, Any], *, root: Path = REPO_ROOT, releases_dir: Path | None = None,
                  model_policy_source: Path | None = None) -> Path:
    """Write ``release.json`` and the model-policy snapshot; returns the release directory."""

    version = str(manifest["version"])
    target = release_dir(version, releases_dir=releases_dir, root=root)
    target.mkdir(parents=True, exist_ok=True)
    source = Path(model_policy_source) if model_policy_source else Path(root) / "config" / "model_policy.json"
    data = source.read_bytes()
    if sha256_bytes(data) != manifest["model_policy"]["sha256"]:
        raise ReleaseError("model policy changed while the release was being written")
    (target / MODEL_POLICY_SNAPSHOT).write_bytes(data)
    (target / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


# --------------------------------------------------------------------------- checks


def changelog_versions(root: Path = REPO_ROOT) -> dict[str, str | None]:
    """``{version: date}`` of every ``## [version] - YYYY-MM-DD`` heading in CHANGELOG.md."""

    path = Path(root) / "CHANGELOG.md"
    if not path.is_file():
        return {}
    found: dict[str, str | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _CHANGELOG_HEADING.match(line)
        if match and match.group("version") != "Unreleased":
            found[match.group("version")] = match.group("date")
    return found


def manifest_problems(manifest: Mapping[str, Any], *, directory: Path | None = None) -> list[str]:
    """Structural problems of one manifest (and of its snapshot when ``directory`` is given)."""

    problems: list[str] = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    version = manifest.get("version")
    if not valid_version(str(version)):
        problems.append("version must be a semantic version")
    if not _GIT_SHA.fullmatch(str(manifest.get("git_sha", ""))):
        problems.append("git_sha must be a 40-character commit SHA")
    if not _IMAGE_DIGEST.fullmatch(str(manifest.get("image_digest", ""))):
        problems.append("image_digest must be sha256:<64 hex> or the placeholder sha256:pending")
    policy = manifest.get("policy")
    presets = policy.get("presets") if isinstance(policy, Mapping) else None
    if not isinstance(presets, Mapping) or not presets or not all(_HEX64.fullmatch(str(v)) for v in presets.values()):
        problems.append("policy.presets must map every preset to a 64-hex hash")
    elif manifest.get("policy_hash") != sha256_bytes(canonical(dict(presets)).encode("utf-8")):
        problems.append("policy_hash does not match policy.presets")
    pins = manifest.get("prompt_pins")
    live = pins.get("live") if isinstance(pins, Mapping) else None
    if not isinstance(live, Mapping) or not str(live.get("release_id", "")) \
            or not _HEX64.fullmatch(str(live.get("bundle_digest", ""))):
        problems.append("prompt_pins.live must name a release and its bundle digest")
    model = manifest.get("model_policy")
    if not isinstance(model, Mapping) or not _HEX64.fullmatch(str(model.get("sha256", ""))):
        problems.append("model_policy.sha256 must be a 64-hex hash")
    elif manifest.get("model_policy_hash") != model.get("sha256"):
        problems.append("model_policy_hash does not match model_policy.sha256")
    migrations = manifest.get("migrations")
    if not isinstance(migrations, Mapping) or not migrations or \
            not all(type(value) is int and value >= 1 for value in migrations.values()):
        problems.append("migrations must map each store to its schema version")
    if isinstance(policy, Mapping) and isinstance(pins, Mapping) and isinstance(model, Mapping) \
            and manifest.get("config_version") != config_version_of(policy, pins, model):
        problems.append("config_version does not match the policy, live prompt pin and model policy")
    if directory is not None and isinstance(model, Mapping):
        snapshot = Path(directory) / str(model.get("snapshot") or MODEL_POLICY_SNAPSHOT)
        if not snapshot.is_file():
            problems.append(f"model policy snapshot {snapshot.name} is missing")
        elif sha256_file(snapshot) != model.get("sha256"):
            problems.append("model policy snapshot does not match model_policy.sha256")
    return problems


def check_releases(root: Path = REPO_ROOT, *, releases_dir: Path | None = None,
                   compare_tree: bool = True) -> list[str]:
    """Every problem with the committed releases; empty means ``--check`` passes.

    * each manifest is well formed and its snapshot matches;
    * each released version has a CHANGELOG.md entry;
    * the manifest of the ``pyproject.toml`` version exists and, with
      ``compare_tree``, still describes the tree (policy, prompts, model
      policy, migrations). Bump the version and run ``make_release.py`` when
      it does not.
    """

    root = Path(root)
    problems: list[str] = []
    versions = list_versions(releases_dir=releases_dir, root=root)
    logged = changelog_versions(root)
    for version in versions:
        manifest = load_manifest(version, releases_dir=releases_dir, root=root)
        directory = manifest_path(version, releases_dir=releases_dir, root=root).parent
        for problem in manifest_problems(manifest, directory=directory):
            problems.append(f"{version}: {problem}")
        if manifest.get("version") != version:
            problems.append(f"{version}: manifest version {manifest.get('version')!r} does not match its directory")
        if version not in logged:
            problems.append(f"{version}: CHANGELOG.md has no '## [{version}] - YYYY-MM-DD' entry")
    current = project_version(root)
    if current not in versions:
        problems.append(f"no release manifest for the pyproject.toml version {current}; "
                        "run python scripts/release/make_release.py")
    elif compare_tree:
        manifest = load_manifest(current, releases_dir=releases_dir, root=root)
        expected = tree_fields(root)
        for name in TREE_FIELDS:
            if manifest.get(name) != expected[name]:
                problems.append(
                    f"{current}: {name} no longer matches the tree; bump the version in pyproject.toml, add a "
                    "CHANGELOG.md entry and run python scripts/release/make_release.py")
    return problems
