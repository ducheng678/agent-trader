"""Registered reviewers for the weekly review queue (EVAL-11).

A label only counts when it comes from a reviewer in the committed registry
``evals/reviewers.json`` (CODEOWNERS-protected). Each entry is one real
person::

    {"reviewer_id": "jdoe", "name": "Jane Doe", "github": "jdoe",
     "os_users": ["jdoe"], "token_sha256": ["<sha256 of the reviewer's token>"]}

The CLI never takes the reviewer from a free-form flag. It authenticates the
person running it, either

* from a reviewer token file (``--token-file``): the SHA-256 of the token must
  be one of that reviewer's ``token_sha256`` entries (tokens are random
  secrets of at least 32 characters each reviewer keeps to themselves), or
* from the effective OS user (``pwd.getpwuid(os.geteuid())``, not the
  spoofable ``$USER``/``$LOGNAME``), mapped through ``os_users``.

Registry rules: reviewer IDs, names, GitHub handles, OS users and token
hashes are each unique across entries (one person, one entry; one account,
one person), and shared accounts (``root`` and the service user) never map to
a reviewer.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

REGISTRY_SCHEMA = "reviewer-registry-v1"
DEFAULT_REGISTRY = Path(__file__).resolve().parents[3] / "evals" / "reviewers.json"
SHARED_ACCOUNTS = frozenset({"root", "agent-trader", "nobody", "daemon"})
MIN_TOKEN_LENGTH = 32
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ReviewerAuthError(ValueError):
    """The person running the review CLI is not a registered reviewer."""


@dataclass(frozen=True)
class Reviewer:
    reviewer_id: str
    name: str
    github: str
    os_users: tuple[str, ...]
    token_sha256: tuple[str, ...]


class ReviewerRegistry:
    """The validated reviewer registry; label counting uses only its IDs."""

    def __init__(self, reviewers: Mapping[str, Reviewer], *, digest: str = "") -> None:
        self._reviewers = dict(reviewers)
        self.digest = digest

    @classmethod
    def from_document(cls, document: object) -> ReviewerRegistry:
        if not isinstance(document, dict) or document.get("schema_version") != REGISTRY_SCHEMA:
            raise ValueError(f"reviewer registry must declare schema_version {REGISTRY_SCHEMA!r}")
        entries = document.get("reviewers")
        if not isinstance(entries, list):
            raise ValueError("reviewer registry needs a reviewers list")
        reviewers: dict[str, Reviewer] = {}
        seen: dict[str, set[str]] = {"name": set(), "github": set(), "os_user": set(), "token": set()}

        def claim(kind: str, value: str) -> None:
            if value in seen[kind]:
                raise ValueError(f"reviewer registry repeats {kind} {value!r}: each entry must be a distinct person")
            seen[kind].add(value)

        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("reviewer registry entries must be objects")
            reviewer_id = str(entry.get("reviewer_id") or "")
            name = " ".join(str(entry.get("name") or "").split())
            github = str(entry.get("github") or "").strip().lower()
            if not _ID.fullmatch(reviewer_id):
                raise ValueError(f"reviewer_id {reviewer_id!r} is not a valid identifier")
            if reviewer_id in reviewers:
                raise ValueError(f"reviewer registry repeats reviewer_id {reviewer_id!r}")
            if not name or not github:
                raise ValueError(f"reviewer {reviewer_id!r} needs a name and a github handle")
            claim("name", name.lower())
            claim("github", github)
            os_users = tuple(str(user).strip() for user in entry.get("os_users") or ())
            tokens = tuple(str(token).strip().lower() for token in entry.get("token_sha256") or ())
            for user in os_users:
                if not user or user in SHARED_ACCOUNTS:
                    raise ValueError(f"reviewer {reviewer_id!r} maps a shared or empty OS account {user!r}")
                claim("os_user", user)
            for token in tokens:
                if not _HEX64.fullmatch(token):
                    raise ValueError(f"reviewer {reviewer_id!r} has a token_sha256 that is not 64 hex characters")
                claim("token", token)
            if not os_users and not tokens:
                raise ValueError(f"reviewer {reviewer_id!r} has no way to authenticate (os_users or token_sha256)")
            reviewers[reviewer_id] = Reviewer(reviewer_id, name, github, os_users, tokens)
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return cls(reviewers, digest=sha256(canonical).hexdigest())

    @classmethod
    def load(cls, path: str | Path | None = None) -> ReviewerRegistry:
        path = DEFAULT_REGISTRY if path is None else path
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"reviewer registry is unreadable: {path}") from error
        return cls.from_document(document)

    @property
    def reviewer_ids(self) -> frozenset[str]:
        return frozenset(self._reviewers)

    def is_registered(self, reviewer_id: str) -> bool:
        return reviewer_id in self._reviewers

    def require(self, reviewer_id: str) -> str:
        if reviewer_id not in self._reviewers:
            raise ReviewerAuthError(f"{reviewer_id!r} is not a registered reviewer (evals/reviewers.json)")
        return reviewer_id

    def by_os_user(self, user: str) -> str:
        if user in SHARED_ACCOUNTS:
            raise ReviewerAuthError(f"OS account {user!r} is shared and cannot label; use --token-file")
        for reviewer in self._reviewers.values():
            if user in reviewer.os_users:
                return reviewer.reviewer_id
        raise ReviewerAuthError(f"OS user {user!r} is not mapped to a registered reviewer (evals/reviewers.json)")

    def by_token(self, token: str) -> str:
        token = token.strip()
        if len(token) < MIN_TOKEN_LENGTH:
            raise ReviewerAuthError(f"reviewer token must be at least {MIN_TOKEN_LENGTH} characters")
        digest = sha256(token.encode("utf-8")).hexdigest()
        for reviewer in self._reviewers.values():
            if digest in reviewer.token_sha256:
                return reviewer.reviewer_id
        raise ReviewerAuthError("reviewer token does not match a registered reviewer")


def effective_os_user() -> str:
    """The effective OS account name (from the UID, so ``$USER`` cannot change it)."""

    try:
        import pwd

        return pwd.getpwuid(os.geteuid()).pw_name
    except (ImportError, KeyError, AttributeError) as error:  # pragma: no cover - non-POSIX
        raise ReviewerAuthError("cannot determine the OS user; use --token-file") from error


def authenticate(registry: ReviewerRegistry, *, token_file: str | Path | None = None,
                 os_user: str | None = None) -> str:
    """The registered reviewer ID of the person running the CLI."""

    if token_file:
        try:
            token = Path(token_file).read_text(encoding="utf-8")
        except OSError as error:
            raise ReviewerAuthError(f"reviewer token file is unreadable: {token_file}") from error
        return registry.by_token(token)
    return registry.by_os_user(os_user if os_user is not None else effective_os_user())


def registry_summary(registry: ReviewerRegistry) -> dict[str, Any]:
    return {"reviewers": sorted(registry.reviewer_ids), "sha256": registry.digest}


__all__ = ["DEFAULT_REGISTRY", "Reviewer", "ReviewerAuthError", "ReviewerRegistry", "authenticate",
           "effective_os_user", "registry_summary"]
