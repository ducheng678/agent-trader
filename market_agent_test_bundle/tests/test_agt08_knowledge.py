"""AGT-08: knowledge corpus, chunking, hybrid retrieval, rerank, cite-or-refuse, point in time."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from market_agent.knowledge import (
    NO_SUPPORT,
    KnowledgeBase,
    KnowledgeCorpusError,
    ModelReranker,
    load_corpus,
)
from market_agent.knowledge.corpus import REQUIRED_FIELDS
from market_agent.knowledge.text import CHUNK_MAX_TOKENS, CHUNK_MIN_TOKENS, chunk_text, count_tokens
from market_agent.local_knowledge_base import KnowledgeDocument as PolicyDocument
from market_agent.local_knowledge_base import LocalKnowledgeBase

AT = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def base() -> KnowledgeBase:
    return KnowledgeBase(load_corpus())


def _doc(folder: Path, name: str, *, doc_id: str, as_of: str, valid_until: str, body: str,
         status: str = "") -> None:
    extra = f"status: {status}\n" if status else ""
    folder.joinpath(name).write_text(
        f"---\nid: {doc_id}\ntitle: {doc_id} title\nas_of: {as_of}\nvalid_until: {valid_until}\n"
        f"source: test\nowner: test\nkind: playbook\n{extra}---\n{body}\n", encoding="utf-8")


def test_repository_corpus_has_front_matter_and_the_required_documents(base):
    corpus = base.corpus
    ids = {document.doc_id for document in corpus.documents}
    assert {"instrument-btc-perp", "instrument-eth-perp", "instrument-sol-perp", "postmortem-template",
            "playbook-macro-release", "playbook-fomc-decision", "runbook-incident-playbook"} <= ids
    for document in corpus.documents:
        for name in ("title", "source", "owner"):
            assert getattr(document, name).strip()
        assert document.as_of < document.valid_until
    # Examples (illustrative calendar rows, the example post-mortem) never load by default.
    assert not any(document.example for document in corpus.documents)
    examples = load_corpus(include_examples=True)
    assert {"calendar-example-cpi-1", "postmortem-example-cpi-stop-run"} <= {d.doc_id for d in examples.documents}
    assert all("ILLUSTRATIVE" in d.body or "illustrative" in d.body for d in examples.documents if d.example)


@pytest.mark.parametrize("missing", REQUIRED_FIELDS)
def test_document_missing_front_matter_is_refused(tmp_path, missing):
    fields = {"id": "doc-a", "title": "T", "as_of": "2026-01-01", "valid_until": "2027-01-01",
              "source": "s", "owner": "o"}
    fields.pop(missing)
    head = "".join(f"{key}: {value}\n" for key, value in fields.items())
    tmp_path.joinpath("a.md").write_text(f"---\n{head}---\nbody text\n", encoding="utf-8")
    with pytest.raises(KnowledgeCorpusError):
        load_corpus(tmp_path)


def test_chunks_are_256_to_512_tokens_with_overlap(base):
    long_text = " ".join(f"Sentence {index} about funding rates and stops." for index in range(400))
    pieces = chunk_text(long_text)
    assert len(pieces) > 3
    for piece in pieces:
        assert CHUNK_MIN_TOKENS <= piece.token_count <= CHUNK_MAX_TOKENS
        assert count_tokens(piece.text) == piece.token_count
    for left, right in zip(pieces, pieces[1:]):
        assert right.start_token < left.start_token + left.token_count  # overlapping windows
    multi = [chunk for chunk in base.chunks if chunk.doc_id == "runbook-incident-playbook"]
    assert len(multi) > 1 and all(CHUNK_MIN_TOKENS <= chunk.token_count <= CHUNK_MAX_TOKENS for chunk in multi)
    assert all(chunk.token_count <= CHUNK_MAX_TOKENS for chunk in base.chunks)


@pytest.mark.parametrize(("query", "expected"), [
    ("How is funding paid on the BTC perpetual?", "instrument-btc-perp"),
    ("SOL size decimals and minimum order notional", "instrument-sol-perp"),
    ("ETH typical daily volatility and ATR", "instrument-eth-perp"),
    ("What do we do after a hot CPI print?", "playbook-macro-release"),
    ("FOMC hawkish hold press conference reversal", "playbook-fomc-decision"),
    ("crowded long with extreme funding and rising open interest", "playbook-funding-squeeze"),
    ("how do I restore memory after poisoning", "runbook-memory-poisoning"),
    ("post-mortem template for a losing trade", "postmortem-template"),
])
def test_hybrid_retrieval_cites_the_relevant_document(base, query, expected):
    result = base.retrieve(query, at=AT)
    assert result.status == "supported"
    assert 1 <= len(result.chunks) <= 5
    assert result.doc_ids[0] == expected
    assert all(chunk_id.startswith("kb:") for chunk_id in result.chunk_ids)
    assert result.as_citation_block() == {"status": "supported", "citations": list(result.chunk_ids)}


@pytest.mark.parametrize("query", ["What is the capital of France?", "best pizza recipe with basil",
                                   "who won the football world cup"])
def test_unsupported_queries_refuse_instead_of_returning_nearest_junk(base, query):
    result = base.retrieve(query, at=AT)
    assert result.status == NO_SUPPORT and result.chunks == ()
    assert result.as_citation_block()["message"] == "no supporting document"


def test_point_in_time_excludes_future_and_expired_documents(tmp_path):
    body = "Funding squeeze rules for crowded BTC longs with extreme funding and rising open interest. " * 4
    _doc(tmp_path, "old.md", doc_id="old-rule", as_of="2025-01-01", valid_until="2026-01-01", body=body)
    _doc(tmp_path, "new.md", doc_id="new-rule", as_of="2026-06-01", valid_until="2027-06-01", body=body)
    kb = KnowledgeBase(load_corpus(tmp_path))
    query = "crowded BTC long extreme funding"
    assert kb.retrieve(query, at=datetime(2025, 6, 1, tzinfo=timezone.utc)).doc_ids == ("old-rule",)
    assert kb.retrieve(query, at=datetime(2026, 7, 1, tzinfo=timezone.utc)).doc_ids == ("new-rule",)
    assert kb.retrieve(query, at=datetime(2026, 3, 1, tzinfo=timezone.utc)).status == NO_SUPPORT
    with pytest.raises(ValueError):
        kb.retrieve(query, at=datetime(2026, 3, 1))  # naive time is refused


def test_model_reranker_can_reorder_but_falls_back_on_bad_output(base):
    deterministic = base.retrieve("How is funding paid on the BTC perpetual?", at=AT)

    def prefer_last(query, candidates):
        return {chunk_id: (0.99 if index == len(candidates) - 1 else 0.5) for index, (chunk_id, _text)
                in enumerate(candidates)}

    model = KnowledgeBase(base.corpus, reranker=ModelReranker(prefer_last, name="test-model"))
    reordered = model.retrieve("How is funding paid on the BTC perpetual?", at=AT)
    assert reordered.reranker == "test-model" and reordered.status == "supported"
    bad = KnowledgeBase(base.corpus, reranker=ModelReranker(lambda q, c: {"kb:invented#000": 1.0}))
    assert bad.retrieve("How is funding paid on the BTC perpetual?", at=AT).chunk_ids == deterministic.chunk_ids


def test_informational_lookup_answers_from_the_corpus_with_chunk_citations(base):
    policy = PolicyDocument(document_id="runtime-policy-no-orders",
                            text="The informational workflow does not have exchange order execution authority.",
                            answer="does not have exchange order execution authority")
    lookup = LocalKnowledgeBase((policy,), corpus=base, clock=lambda: AT)
    exact = lookup.lookup("informational workflow exchange order execution authority")
    assert exact.citations == ("runtime-policy-no-orders",)
    answer = lookup.lookup("How often is funding paid on the BTC perpetual?")
    assert answer is not None and answer.citations[0].startswith("kb:instrument-btc-perp")
    chunk = base.chunk(answer.citations[0])
    assert answer.answer in " ".join(chunk.text.split())  # an extract, never generated text
    assert lookup.lookup("What is the capital of France?") is None
    assert LocalKnowledgeBase(()).lookup("funding BTC perpetual") is None  # no corpus: old behaviour


def test_governed_context_carries_cited_chunks_or_an_explicit_refusal(monkeypatch, tmp_path):
    from market_agent.knowledge.context import NO_SUPPORT_SOURCE, knowledge_context_values
    from market_agent.workflow_contracts import WorkflowRequest
    from market_agent.workflow_production_application import _request_context_records

    request = WorkflowRequest(workflow_id="wf-kb", trace_id="0af7651916cd43dd8448eb211c80319c",
                              user_query="Assess the BTC funding squeeze risk with extreme funding",
                              trigger_reason="active_user_query", active_symbol="BTC")
    values = knowledge_context_values(request, AT)
    assert values and all(source.startswith("knowledge-") for source, _ in values)
    records = {record.claim.source_id: record for record in _request_context_records(request, AT.timestamp())}
    for source, value in values:
        record = records[source]
        assert record.uncertainty is None
        assert record.claim.observed_at <= AT
        assert value["knowledge_chunk"] in record.claim.value
    _doc(tmp_path, "x.md", doc_id="unrelated", as_of="2026-01-01", valid_until="2027-01-01",
         body="Gardening notes about tomatoes and watering schedules. " * 10)
    monkeypatch.setenv("MARKET_AGENT_KNOWLEDGE_DIR", str(tmp_path))
    refused = knowledge_context_values(request, AT)
    assert [source for source, _ in refused] == [NO_SUPPORT_SOURCE]
    assert refused[0][1]["status"] == "no_supporting_document"
    monkeypatch.setenv("WORKFLOW_KNOWLEDGE_RETRIEVAL", "false")
    assert knowledge_context_values(request, AT) == []


def test_completion_factory_accepts_cited_knowledge_only_with_market_evidence(tmp_path, monkeypatch):
    import market_agent.workflow_execution_backend as execution_backend

    # Host bindings install trust roots process-wide; keep them test-local.
    for name in ("_TRUST_LATCH", "_RECEIPT_ONLY_KEYS", "_PINNED_PUBLIC_KEYS", "_EXPECTED_TRUST_CONFIG_DIGEST"):
        monkeypatch.setattr(execution_backend, name, getattr(execution_backend, name))
    from deployment.host.staging_run import default_payload
    from market_agent.knowledge.context import knowledge_context_values
    from market_agent_test_bundle.tests.test_host_bindings import _playbook, _running

    from market_agent_test_bundle.tests.test_host_bindings import write_key_pair

    keys = tmp_path / "keys"
    keys.mkdir()
    write_key_pair(keys, "host-rsa-test-1")
    payload = default_payload("passive_event")
    payload["user_query"] = "Assess BTC: spot ETF inflows, funding rate and crowded positioning; long, short or no_trade."
    bindings, request = _running(keys, tmp_path, payload)
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)
    now = datetime.now(timezone.utc)
    knowledge = [source for source, _ in knowledge_context_values(request, now)]
    assert knowledge and knowledge[0].startswith("knowledge-")

    cited = _playbook(request, evidence=("trigger-event", "trade-symbol-context", knowledge[0]))
    assert set(factory(request, cited, view)) == {"confidence_observation", "confidence_artifact"}
    only = _playbook(request, evidence=(knowledge[0],))
    assert factory.derive(request, only, view) is None and factory.last_rejection == "only_knowledge_cited"
    invented = _playbook(request, evidence=("trigger-event", "knowledge-invented-doc-000"))
    assert factory.derive(request, invented, view) is None and factory.last_rejection == "evidence_not_in_context"
