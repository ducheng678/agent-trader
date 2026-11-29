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
it, authenticated by an operator token file (``--operator-token-file``) or,
when the recorder runs through ``sudo -u <recorder user>``, by ``SUDO_USER``
mapped through ``os_users``. The checker re-checks registration when it reads
a record.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from market_agent.evaluation.online.reviewers import REGISTRY_SCHEMA, ReviewerAuthError, ReviewerRegistry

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


def authenticate_operator(registry: ReviewerRegistry, claimed: str, *, token_file: str | Path | None = None,
                          env: Optional[Mapping[str, str]] = None) -> str:
    """The registered operator id of the person running the recorder; it must equal ``claimed``."""

    name = str(claimed or "").strip()
    if not name:
        raise OperatorAuthError("name the operator (a registered operator id, ops/operators.json)")
    if not registry.is_registered(name):
        raise OperatorAuthError(f"{name!r} is not a registered operator (ops/operators.json)")
    source = os.environ if env is None else env
    try:
        if token_file:
            try:
                token = Path(token_file).read_text(encoding="utf-8")
            except OSError as error:
                raise OperatorAuthError(f"operator token file is unreadable: {token_file}") from error
            authenticated = registry.by_token(token)
        elif str(source.get("SUDO_USER", "") or "").strip():
            authenticated = registry.by_os_user(str(source["SUDO_USER"]).strip())
        else:
            raise OperatorAuthError("run the recorder as its service user through sudo (SUDO_USER names you) or "
                                    "pass --operator-token-file")
    except ReviewerAuthError as error:
        raise OperatorAuthError(str(error).replace("reviewer", "operator")) from None
    if authenticated != name:
        raise OperatorAuthError(f"authenticated as {authenticated!r}, not {name!r}")
    return name


def ensure_separate_recorder(registry: ReviewerRegistry, key_file: Path, *,
                             env: Optional[Mapping[str, str]] = None, effective_user: Optional[str] = None) -> None:
    """Refuse to record from an operator's own account, or with a key file an operator account owns.

    The recorder key must be readable only by the recorder service account:
    a record is evidence because the operator could not have signed it
    themselves.
    """

    from market_agent.evaluation.online.reviewers import effective_os_user

    source = os.environ if env is None else env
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
    sudo_uid = str(source.get("SUDO_UID", "") or "").strip()
    if sudo_uid.isdigit():
        try:
            owner = Path(key_file).stat().st_uid
        except OSError:
            return
        if owner == int(sudo_uid):
            raise OperatorAuthError("the recorder key file belongs to the invoking operator account; it must be "
                                    "owned (mode 0600) by the recorder service user")


__all__ = ["DEFAULT_OPERATORS", "OPERATOR_REGISTRY_SCHEMA", "OperatorAuthError", "authenticate_operator",
           "ensure_separate_recorder", "load_operators"]
