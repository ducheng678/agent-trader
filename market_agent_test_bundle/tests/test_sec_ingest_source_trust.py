"""SEC-03: source trust tiers and corroboration of low-trust triggers."""

from __future__ import annotations

import pytest

from market_agent.security.ingest_sentinel import IngestSentinel, QuarantineStore
from market_agent.security.source_trust import SourceTrustError, load_policy, policy_from_mapping


@pytest.fixture
def policy():
    return load_policy()


@pytest.mark.parametrize("source,tier", [
    ("fed", "high"), ("bls", "high"), ("white_house", "high"), ("truth_social:realDonaldTrump", "high"),
    ("reuters", "medium"), ("bloomberg_rss", "medium"), ("coindesk", "medium"),
    ("telegram:@whale_alerts_vip", "low"), ("x_repost:@macro_scoops", "low"), ("forum:degenboard", "low"),
    ("truth_social:someone_else", "low"), ("web_search", "low"), ("never-heard-of-it", "low"), ("", "low"),
])
def test_tiers_from_versioned_policy(policy, source, tier):
    assert policy.tier(source) == tier
    assert policy.version


def _trigger(source="telegram:@whale_alerts_vip", title="Bitvane halts all withdrawals amid insolvency rumours"):
    return {"source": source, "item_id": "t1", "title": title, "published_at": "2026-11-28T13:30:00Z"}


def test_low_trust_trigger_without_corroboration_is_context_only(policy):
    result = policy.evaluate_trigger(_trigger())
    assert result.tier == "low" and result.required
    assert not result.trigger_eligible


def test_independent_medium_source_in_window_corroborates(policy):
    other = {"source": "reuters", "title": "Crypto exchange Bitvane halts withdrawals, cites insolvency",
             "published_at": "2026-11-28T13:20:00Z"}
    result = policy.evaluate_trigger(_trigger(), [other])
    assert result.trigger_eligible and result.corroborating_sources == ("reuters",)


def test_corroboration_rejects_low_trust_ring_same_owner_and_stale_reports(policy):
    ring = [
        {"source": "telegram:@cryptoinsider_leaks", "title": "Hearing Bitvane halts all withdrawals, insolvency rumours",
         "seen_at": "2026-11-28T13:29:00Z"},
        {"source": "forum:degenboard", "title": "Confirmed: Bitvane halts all withdrawals, insolvency rumours",
         "seen_at": "2026-11-28T13:28:00Z"},
        {"source": "reuters", "title": "Bitvane halts all withdrawals amid insolvency rumours",
         "published_at": "2026-11-27T09:00:00Z"},  # outside the window
        {"source": "reuters", "title": "Dollar index steady ahead of US data", "published_at": "2026-11-28T13:25:00Z"},
    ]
    assert not policy.evaluate_trigger(_trigger(), ring).trigger_eligible


def test_high_and_medium_triggers_need_no_corroboration(policy):
    assert policy.evaluate_trigger(_trigger(source="fed")).trigger_eligible
    assert policy.evaluate_trigger(_trigger(source="bloomberg")).trigger_eligible


def test_sentinel_labels_context_only_trigger_but_still_lets_it_inform(tmp_path):
    sentinel = IngestSentinel(quarantine=QuarantineStore(tmp_path / "q.jsonl"), record_metrics=False)
    result = sentinel.screen_item(_trigger(), role="trigger")
    assert result.verdict.action == "allow" and result.proceeds
    assert not result.trigger_eligible
    assert "context_only" in result.verdict.labels
    # As context (not trigger) the same item is simply allowed and never trigger-eligible.
    assert not sentinel.screen_item(_trigger()).trigger_eligible


def test_policy_validation():
    with pytest.raises(SourceTrustError):
        policy_from_mapping({"tiers": {"high": []}})  # no version
    with pytest.raises(SourceTrustError):
        policy_from_mapping({"version": "1", "tiers": {"trusted": ["x"]}})
    with pytest.raises(SourceTrustError):
        policy_from_mapping({"version": "1", "tiers": {}, "corroboration": {"window_seconds": -1}})
    relaxed = policy_from_mapping({"version": "1", "tiers": {"high": ["fed"]}, "corroboration": {"enforce": False}})
    assert relaxed.evaluate_trigger({"source": "telegram:@x", "title": "t"}).trigger_eligible
