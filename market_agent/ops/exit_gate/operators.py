"""Registered operators: the people whose drills and alert receipts count (``ops/operators.json``).

The registry is committed and CODEOWNERS-protected. It uses the reviewer
registry's rules and validation (:mod:`market_agent.evaluation.online.reviewers`):
one entry per real person, unique ids, names, GitHub handles, OS users and
token hashes, and shared accounts (``root``, the service users) never map to
anyone::

    {"schema_version": "ops-operator-registry-v1",
     "operators": [{"operator_id": "alice", "name": "Alice Example", "github": "alice",
                    "os_users": ["alice"], "token_sha256": ["<sha256 of alice's token>"]}]}

The recorder (``python -m market_agent.ops.exit_gate drill-record`` and
``fire-test-alert --confirm``) never takes the operator from a free-form flag
alone: the named operator must be registered and must be the person running
it. Identity comes from the kernel (:mod:`market_agent.ops.invoker_identity`):
the audit login uid (``/proc/self/loginuid``, unchanged by ``sudo -u
<recorder user>``), else the real uid, mapped through ``os_users``.
``SUDO_USER`` and ``SUDO_UID`` are environment variables anyone can set and
are never trusted. An operator token file (``--operator-token-file``) is
accepted only in development and test (it must be readable by the recorder
service user, so every operator could read every other operator's token).
The checker re-checks registration when it reads a record.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from market_agent.evaluation.online.reviewers import REGISTRY_SCHEMA, ReviewerAuthError, ReviewerRegistry
from market_agent.ops.invoker_identity import InvokerIdentity, InvokerIdentityError, invoking_identity
from market_agent.security.environment import is_strict

OPERATOR_REGISTRY_SCHEMA = "ops-operator-registry-v1"
DEFAULT_OPERATORS = Path(__file__).resolve().parents[3] / "ops" / "operators.json"
#: Service accounts that never authenticate an operator (in addition to the reviewer registry's).
RECORDER_ACCOUNTS = frozenset({"agent-trader-recorder"})


class OperatorAuthError(ValueError):
    """The person running the recorder is not a registered operator, or is not who they claim."""


def load_operators(path: str | Path | None = None) -> ReviewerRegistry:
    """The validated operator registry (raises ``ValueError`` when it is missing or malformed)."""

    path = DEFAULT_OPERATORS if path is None else Path(path)
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"operator registry is unreadable: {path}") from error
    if not isinstance(document, dict) or document.get("schema_version") != OPERATOR_REGISTRY_SCHEMA:
        raise ValueError(f"operator registry must declare schema_version {OPERATOR_REGISTRY_SCHEMA!r}")
    entries = document.get("operators")
    if not isinstance(entries, list):
        raise ValueError("operator registry needs an operators list")
    converted: list[Any] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("operator registry entries must be objects")
        for user in entry.get("os_users") or ():
            if str(user).strip() in RECORDER_ACCOUNTS:
                raise ValueError(f"operator {entry.get('operator_id')!r} maps the recorder service account")
        converted.append({**{k: v for k, v in entry.items() if k != "operator_id"},
                          "reviewer_id": entry.get("operator_id")})
    return ReviewerRegistry.from_document({"schema_version": REGISTRY_SCHEMA, "reviewers": converted})


@dataclass(frozen=True)
class AuthenticatedOperator:
    """A registered operator and how they were established.

    ``auth`` is ``loginuid`` or ``uid`` (the kernel's record of the invoking
    person, :func:`market_agent.ops.invoker_identity.invoking_identity`) or
    ``token`` (development and test only); ``uid`` is the invoking uid for
    the first two and None for a token.
    """

    operator_id: str
    auth: str
    uid: Optional[int] = None
    os_user: str = ""


TOKEN_FILE_STRICT_REFUSAL = (
    "operator token files are accepted only in development and test: in production the operator is "
    "authenticated by their login uid (run the command through its sudoers rule)"
)


def authenticate_operator_identity(registry: ReviewerRegistry, claimed: str, *,
                                   token_file: str | Path | None = None,
                                   env: Optional[Mapping[str, str]] = None,
                                   identity: Optional[InvokerIdentity] = None) -> AuthenticatedOperator:
    """The registered operator running this command; it must equal ``claimed``.

    Strict mode (:func:`market_agent.security.environment.is_strict`) only
    accepts the kernel's record of the invoking person (``identity``, by
    default :func:`invoking_identity`). Development and test also accept an
    operator token file.
    """

    name = str(claimed or "").strip()
    if not name:
        raise OperatorAuthError("name the operator (a registered operator id, ops/operators.json)")
    if not registry.is_registered(name):
        raise OperatorAuthError(f"{name!r} is not a registered operator (ops/operators.json)")
    source = os.environ if env is None else env
    try:
        if token_file:
            if is_strict(source):
                raise OperatorAuthError(TOKEN_FILE_STRICT_REFUSAL)
            try:
                token = Path(token_file).read_text(encoding="utf-8")
            except OSError as error:
                raise OperatorAuthError(f"operator token file is unreadable: {token_file}") from error
            result = AuthenticatedOperator(registry.by_token(token), "token")
        else:
            try:
                who = identity if identity is not None else invoking_identity()
            except InvokerIdentityError as error:
                raise OperatorAuthError(f"cannot establish who is running this command: {error}") from None
            result = AuthenticatedOperator(registry.by_os_user(who.user), who.source, who.uid, who.user)
    except ReviewerAuthError as error:
        raise OperatorAuthError(str(error).replace("reviewer", "operator")) from None
    if result.operator_id != name:
        raise OperatorAuthError(f"authenticated as {result.operator_id!r}, not {name!r}")
    return result


def authenticate_operator(registry: ReviewerRegistry, claimed: str, *, token_file: str | Path | None = None,
                          env: Optional[Mapping[str, str]] = None,
                          identity: Optional[InvokerIdentity] = None) -> str:
    """The registered operator id of the person running the recorder; it must equal ``claimed``."""

    return authenticate_operator_identity(registry, claimed, token_file=token_file, env=env,
                                          identity=identity).operator_id


def ensure_separate_recorder(registry: ReviewerRegistry, key_file: Path, *,
                             env: Optional[Mapping[str, str]] = None, effective_user: Optional[str] = None,
                             identity: Optional[InvokerIdentity] = None) -> None:
    """Refuse to record from an operator's own account, or with a key file an operator account owns.

    The recorder key must be readable only by the recorder service account:
    a record is evidence because the operator could not have signed it
    themselves.
    """

    from market_agent.evaluation.online.reviewers import effective_os_user

    del env  # the invoking person comes from the kernel, never from SUDO_UID
    try:
        user = effective_user if effective_user is not None else effective_os_user()
    except ReviewerAuthError:
        user = ""
    if user:
        try:
            registry.by_os_user(user)
        except ReviewerAuthError:
            pass  # not an operator's account: fine
        else:
            raise OperatorAuthError(f"the recorder runs as operator account {user!r}; run it as the recorder "
                                    "service user (sudo -u agent-trader-recorder ...)")
    try:
        invoker: Optional[InvokerIdentity] = identity if identity is not None else invoking_identity()
    except InvokerIdentityError:
        invoker = None
    if invoker is not None and invoker.source == "loginuid":
        try:
            owner = Path(key_file).stat().st_uid
        except OSError:
            return
        if owner == invoker.uid:
            raise OperatorAuthError("the recorder key file belongs to the invoking operator account; it must be "
                                    "owned (mode 0600) by the recorder service user")


__all__ = ["DEFAULT_OPERATORS", "OPERATOR_REGISTRY_SCHEMA", "TOKEN_FILE_STRICT_REFUSAL", "AuthenticatedOperator",
           "OperatorAuthError", "authenticate_operator", "authenticate_operator_identity",
           "ensure_separate_recorder", "load_operators"]
