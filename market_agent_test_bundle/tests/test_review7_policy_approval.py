"""Review 7 L1: an UNSIGNED: placeholder never approves a loosening; a later signed release may.

Before: ``release_approval_problem`` accepted ``"second_approver": "UNSIGNED: ..."``
as a person, and the live release note said that signing the SAFE-01 entry
also approves the review3 loosening while the code still required the review3
entry's own second approver.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.security import policy as policy_mod
from market_agent.security.policy import load_releases, release_approval_problem, release_problems

LOOSE = "1" * 64
LATER = "2" * 64


def _release(digest: str, direction: str, author: str = "alice", **extra):
    return {"preset": "live", "hash": digest, "author": author, "reason": "r", "approved_at": "2026-11-29",
            "direction": direction, **extra}


@pytest.mark.parametrize("placeholder", ["UNSIGNED: a second reviewer", "unsigned:bob", " Unsigned: x "])
def test_an_unsigned_placeholder_is_not_a_second_approver(placeholder):
    releases = [_release("0" * 64, "initial"), _release(LOOSE, "looser", second_approver=placeholder)]
    problem = release_approval_problem("live", LOOSE, releases)
    assert problem is not None and "has no second_approver" in problem and "UNSIGNED" in problem


def test_a_later_release_that_lists_the_hash_approves_the_loosening():
    releases = [_release("0" * 64, "initial"), _release(LOOSE, "looser"),
                _release(LATER, "tighter", author="carol", second_approver="dave", approves=[LOOSE])]
    assert release_approval_problem("live", LATER, releases) is None
    # The loosening itself, active on its own, is still unapproved (the approval comes later in the chain).
    assert release_approval_problem("live", LOOSE, releases) is not None


@pytest.mark.parametrize("later", [
    {"author": "carol", "second_approver": "UNSIGNED: someone"},          # placeholder approver
    {"author": "UNSIGNED: the owner", "second_approver": "dave"},         # the approving release is unsigned
    {"author": "carol", "second_approver": "carol"},                      # its own author
    {"author": "carol", "second_approver": "alice"},                      # the loosening's author
    {"author": "carol", "second_approver": ""},                           # nobody
])
def test_the_later_approval_needs_a_distinct_signed_second_approver(later):
    releases = [_release("0" * 64, "initial"), _release(LOOSE, "looser"),
                _release(LATER, "tighter", approves=[LOOSE], **later)]
    assert release_approval_problem("live", LATER, releases) is not None


def test_approves_must_name_an_earlier_release_of_the_same_preset():
    releases = [_release("0" * 64, "initial"), _release(LOOSE, "looser"),
                _release(LATER, "tighter", approves=["f" * 64])]
    assert any("approves" in problem for problem in release_problems(releases))
    assert any("approves" in problem for problem in
               release_problems([_release(LOOSE, "looser", approves=[])]))
    assert not any("approves" in problem for problem in
                   release_problems(releases[:2] + [_release(LATER, "tighter", approves=[LOOSE])]))


def test_the_shipped_live_note_matches_the_code(tmp_path, monkeypatch):
    releases = load_releases()
    assert release_problems(releases) == []
    live = [item for item in releases if item.get("preset") == "live"]
    review3 = next(item for item in live if "review3" in str(item.get("author")))
    latest = live[-1]
    assert latest.get("approves") == [review3["hash"]]
    assert "approves" in latest["reason"]
    # Unsigned today: the shipped chain is refused, naming the review3 entry.
    assert "has no second_approver" in (release_approval_problem("live", latest["hash"], releases) or "")
    # Signing the latest entry (author and a distinct second approver) also approves the review3 loosening.
    signed = [dict(item) for item in releases]
    for item in signed:
        if item is not None and item.get("hash") == latest["hash"]:
            item["author"] = "the owner"
            item["second_approver"] = "a second reviewer"
    assert release_approval_problem("live", latest["hash"], signed) is None
    # And the strict loader agrees.
    target = tmp_path / "security" / "policy"
    import shutil

    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, target)
    (target / "releases.json").write_text(json.dumps({"releases": signed}), encoding="utf-8")
    monkeypatch.setattr(policy_mod, "REQUIRE_LOOSENING_APPROVAL", True)
    loaded = policy_mod.load_policy("live", policy_dir=Path(target), env={"MARKET_AGENT_ENVIRONMENT": "production"})
    assert loaded.hash == latest["hash"]
