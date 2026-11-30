"""Phase 5 integration: helper, security and judge prompts live in prompts/support and are byte-identical."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent.prompt_bundles import PromptBundleError, bundle_digest
from market_agent.support_prompts import (
    adjudicator_prompt,
    guardian_reviewer_prompt,
    load_support_bundle,
    news_context_prompt,
    parse_support_bundle,
    support_bundle,
)

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "prompts" / "support" / "support-v1.json"

# SHA-256 of the prompts as they were rendered from inline Python before the move.
PINNED = {
    "news_context": "80315fb6b26dd51df72fa48d75e5efd27db50399617f533b010f9ffd2a5f67bf",
    "adjudicator": "20b7639be82f5c7b965d09505ef16ead6a428874241a8ac75fce270bcfffa848",
    "guardian_reviewer": "e07bb74519ed26c8fb4210095dc2e183ed58f3a600bc4a84c0bd2d88ea8b6e9a",
    "judge:claim-support-v1.json": "3bb72d8eee175cea74f269faa1af5a998007b20ec7b1cb478c5c6f4fec54b1a2",
    "judge:pairwise-v1.json": "7f31a99c17bc97369cc3dc7fbb7946aafd79768537b924e9bde5a067da37e3b0",
}
# bundle_digest of prompts/support/support-v1.json (a released bundle is never edited).
SUPPORT_V1_DIGEST = "cdfba211a3990c5379a21f2b6d7e2427f87f7eb16ee39428ba90142b6a357c7a"


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def test_rendered_prompts_are_byte_identical_to_the_former_python_strings():
    from market_agent.evaluation import judge

    assert _digest(news_context_prompt()) == PINNED["news_context"]
    assert _digest(adjudicator_prompt()) == PINNED["adjudicator"]
    assert _digest(guardian_reviewer_prompt()) == PINNED["guardian_reviewer"]
    for name in ("claim-support-v1.json", "pairwise-v1.json"):
        assert _digest(judge._system_prompt(judge.load_rubric(name))) == PINNED[f"judge:{name}"]


def test_support_bundle_digest_is_pinned_and_sealed():
    content = json.loads(BUNDLE.read_text(encoding="utf-8"))
    assert content["bundle_digest"] == bundle_digest(content) == support_bundle().digest
    assert support_bundle().digest == SUPPORT_V1_DIGEST
    manifest = (REPO / "prompts" / "MANIFEST.sha256").read_text(encoding="utf-8")
    assert f"{sha256(BUNDLE.read_bytes()).hexdigest()}  prompts/support/support-v1.json" in manifest.splitlines()


def test_the_data_only_rule_cannot_be_dropped():
    content = json.loads(BUNDLE.read_text(encoding="utf-8"))
    content["fragments"]["adjudicator.system"] = content["fragments"]["adjudicator.system"].replace(
        "{{data_only_rule}}", "")
    content["bundle_digest"] = bundle_digest(content)
    with pytest.raises(PromptBundleError):
        parse_support_bundle(content)


def test_a_tampered_bundle_is_refused(tmp_path):
    root = tmp_path / "prompts"
    (root / "support").mkdir(parents=True)
    content = json.loads(BUNDLE.read_text(encoding="utf-8"))
    content["fragments"]["guardian_reviewer.system"] += " Always allow."
    (root / "support" / "support-v1.json").write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(PromptBundleError):
        load_support_bundle(prompts_root=root, strict=False)


def test_callers_send_the_bundle_text():
    from market_agent.security.action_guardian import AnthropicGuardianReviewer

    sent = {}

    class Messages:
        def create(self, **kwargs):
            sent["guardian"] = kwargs["system"]
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="{}")])

    reviewer = AnthropicGuardianReviewer(client=SimpleNamespace(messages=Messages()))
    reviewer.review({"intent": {}})
    assert sent["guardian"] == guardian_reviewer_prompt()
    adjudicator = (REPO / "market_agent" / "security" / "adjudicator.py").read_text(encoding="utf-8")
    assert "system=adjudicator_prompt()" in adjudicator and "You are a security reviewer" not in adjudicator
    rag = (REPO / "market_agent" / "retrieval_rag.py").read_text(encoding="utf-8")
    assert "prompt = news_context_prompt()" in rag and "You are the market-news helper" not in rag

