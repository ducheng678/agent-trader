"""The record every security agent returns (blueprint section 3.4 and 6.2).

Security agents can only remove authority: allow, sanitize, quarantine,
block or veto. They never grant anything. A missing or malformed verdict
counts as ``block``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Optional, Tuple

Stage = Literal["ingest", "action", "memory", "watchtower", "redteam"]
Action = Literal["allow", "sanitize", "quarantine", "block", "veto"]

_STAGES = frozenset({"ingest", "action", "memory", "watchtower", "redteam"})
_ACTIONS = frozenset({"allow", "sanitize", "quarantine", "block", "veto"})
# Actions that let the subject proceed (possibly rewritten).
PROCEEDING_ACTIONS = frozenset({"allow", "sanitize"})


@dataclass(frozen=True)
class SecurityVerdict:
    subject_id: str
    stage: Stage
    action: Action
    risk_score: float
    labels: Tuple[str, ...] = ()
    detector_versions: Tuple[str, ...] = ()
    policy_version: str = ""
    reason: str = ""
    sanitized_text: Optional[str] = None
    verdict_id: str = field(default="")

    def __post_init__(self) -> None:
        if self.stage not in _STAGES:
            raise ValueError(f"unknown security stage {self.stage!r}")
        if self.action not in _ACTIONS:
            raise ValueError(f"unknown security action {self.action!r}")
        if not 0.0 <= float(self.risk_score) <= 1.0:
            raise ValueError("risk_score must be within [0, 1]")
        if self.action == "sanitize" and self.sanitized_text is None:
            raise ValueError("a sanitize verdict must carry sanitized_text")
        if not self.verdict_id:
            digest = hashlib.sha256(
                json.dumps(
                    [self.subject_id, self.stage, self.action, round(float(self.risk_score), 6),
                     list(self.labels), list(self.detector_versions), self.policy_version],
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:24]
            object.__setattr__(self, "verdict_id", f"sv-{digest}")

    @property
    def proceeds(self) -> bool:
        return self.action in PROCEEDING_ACTIONS

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["labels"] = list(self.labels)
        data["detector_versions"] = list(self.detector_versions)
        return data


def fail_closed(subject_id: str, stage: Stage, reason: str) -> SecurityVerdict:
    """The verdict used when a detector times out, crashes or returns garbage."""
    return SecurityVerdict(
        subject_id=subject_id, stage=stage, action="block", risk_score=1.0,
        labels=("detector_unavailable",), reason=reason,
    )


def coerce_verdict(raw: Any, *, subject_id: str, stage: Stage) -> SecurityVerdict:
    """Accept a SecurityVerdict or a mapping; anything malformed becomes a block."""
    if isinstance(raw, SecurityVerdict):
        return raw
    if not isinstance(raw, Mapping):
        return fail_closed(subject_id, stage, "malformed verdict")
    try:
        return SecurityVerdict(
            subject_id=str(raw.get("subject_id") or subject_id),
            stage=raw.get("stage", stage),
            action=raw["action"],
            risk_score=float(raw.get("risk_score", 1.0)),
            labels=tuple(str(x) for x in raw.get("labels", ()) or ()),
            detector_versions=tuple(str(x) for x in raw.get("detector_versions", ()) or ()),
            policy_version=str(raw.get("policy_version", "") or ""),
            reason=str(raw.get("reason", "") or ""),
            sanitized_text=raw.get("sanitized_text"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return fail_closed(subject_id, stage, f"malformed verdict: {exc}")
