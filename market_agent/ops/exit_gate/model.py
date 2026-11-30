"""Result types of the exit-gate checker: evidence items, sections and the roll-up rule.

Every evidence item is ``PASS``, ``FAIL`` or ``NO-EVIDENCE``. A section (one
of the six dimensions, the minimum-evidence rules or the acceptance
checklist) is ``FAIL`` when any item fails, else ``NO-EVIDENCE`` when any item
has no evidence, else ``PASS``. The gate passes only when every section
passes: ``NO-EVIDENCE`` never counts as a pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

PASS = "PASS"
FAIL = "FAIL"
NO_EVIDENCE = "NO-EVIDENCE"
STATUSES = (PASS, FAIL, NO_EVIDENCE)


def combine(statuses: Iterable[str]) -> str:
    """``FAIL`` beats ``NO-EVIDENCE`` beats ``PASS``; an empty list has no evidence."""

    values = list(statuses)
    if not values:
        return NO_EVIDENCE
    if FAIL in values:
        return FAIL
    if NO_EVIDENCE in values:
        return NO_EVIDENCE
    return PASS


@dataclass
class Item:
    """One evidence item: what was checked, what it found and which artifacts it relied on."""

    id: str
    title: str
    status: str
    detail: str = ""
    artifacts: list[str] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "status": self.status, "detail": self.detail,
                "artifacts": list(self.artifacts), "measured": dict(self.measured)}


def passed(item_id: str, title: str, detail: str = "", *, artifacts: Sequence[str] = (), **measured: Any) -> Item:
    return Item(item_id, title, PASS, detail, list(artifacts), dict(measured))


def failed(item_id: str, title: str, detail: str, *, artifacts: Sequence[str] = (), **measured: Any) -> Item:
    return Item(item_id, title, FAIL, detail, list(artifacts), dict(measured))


def missing(item_id: str, title: str, detail: str, *, artifacts: Sequence[str] = (), **measured: Any) -> Item:
    return Item(item_id, title, NO_EVIDENCE, detail, list(artifacts), dict(measured))


def derived(item_id: str, title: str, parts: Sequence[Item], detail: str = "") -> Item:
    """An item whose status is the combination of other items (artifacts and details carried over)."""

    artifacts: list[str] = []
    for part in parts:
        for artifact in part.artifacts:
            if artifact not in artifacts:
                artifacts.append(artifact)
    explanation = detail or "; ".join(f"{part.id} {part.status}" for part in parts)
    return Item(item_id, title, combine(part.status for part in parts), explanation, artifacts,
                {"relies_on": [part.id for part in parts]})


@dataclass
class Section:
    id: str
    name: str
    question: str
    items: list[Item]

    @property
    def status(self) -> str:
        return combine(item.status for item in self.items)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "question": self.question, "status": self.status,
                "items": [item.as_dict() for item in self.items]}
