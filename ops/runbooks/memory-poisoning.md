# Memory poisoning: quarantine, roll back, restore

**Severity:** critical when poisoned memory reached a prompt or a trade; warning when the Memory Warden stopped it.

## What it means

Someone got text into memory that tries to steer the agent: an instruction hidden in an event, a "lesson" crafted
for promotion, or a poisoned web-search result. Two memories are involved:

- **Long-term memory** (knowledge revisions and lessons in the memory repository). The Memory Warden
  (`market_agent/security/memory_warden.py`, SEC-05) screens every candidate at proposal and before promotion and
  quarantines instead of promoting when it finds instruction-like content, missing provenance, or corroboration that
  does not come from two independent, non-model evidence groups.
- **Web-search memory** on the live path (the helper's "market mainline"). It is a structured record
  `{summary, citations, created_at, expires_at, symbol}` in `HELPER_MARKET_MAINLINE_LATEST_PATH`
  (default `logs/latest_helper_market_mainline.json`). It is screened before it is cached or persisted, it expires
  after `HELPER_MARKET_MAINLINE_TTL_SECONDS` (default 6 hours), and an expired, uncited or failing record is never
  rehydrated after a restart.

Quarantine never deletes anything. It is an append-only log at `SECURITY_MEMORY_QUARANTINE_PATH` (JSONL). Set this
path in production; without it the quarantine lives in process memory and a rollback from another process has no
effect.

## First three checks

1. Security verdicts for `stage="memory"` (`security_verdicts_total{stage="memory"}`) and the quarantine log:
   `python -m market_agent.security.memory_warden list` (one JSON line per quarantined record, with labels and reason).
2. Which source: the `source` field of the quarantined records and of the events they cite
   (`provenance.source_id`, `provenance.independent_group`). One source or several?
3. Did anything reach a decision: search the trader audit log for `security_guardian_verdict` and
   `market_mainline_call_debug` in the same window, and orders placed since the source was first seen.

## Immediate action

1. If poisoned memory may have influenced a live order, halt first (`python -m market_agent.execution halt --reason
   "memory poisoning: <source>"`), then continue here.
2. **Web-search memory:** stop using the persisted mainline. Either move the file aside
   (`mv logs/latest_helper_market_mainline.json logs/latest_helper_market_mainline.json.incident-<date>`) and restart
   the trader, or set `HELPER_MARKET_MAINLINE_TTL_SECONDS=1` and restart so every record counts as expired. Keep the
   moved file as evidence.
3. **Long-term memory: roll back the source.** Quarantine every record from that provenance source or independent
   group and everything that cites or derives from it:

   ```python
   from market_agent.backend.container import build_container        # or open the repository directly
   from market_agent.security.memory_warden import MemoryWarden, QuarantineStore

   container = build_container()
   repository = container.governed_memory_repository or container.memory_repository
   warden = MemoryWarden(repository=repository, tenant_id="<tenant>", quarantine=QuarantineStore.from_env())
   ids = warden.rollback_source(source_id="<provenance.source_id>",      # or independent_group="<group>"
                                actor="<your name>", reason="<incident id>: <what you saw>")
   print(len(ids), ids)
   ```

4. Run a re-verification of high-weight knowledge so anything else that no longer passes is quarantined too:
   `warden.reverify()` (returns the checked and quarantined record IDs). It is meant to run on a schedule as well.
5. Make sure retrieval reads through the quarantine: the repository handed to retrieval must be wrapped in
   `QuarantineFilteredRepository(repository, QuarantineStore.from_env())`, which hides quarantined records and
   knowledge whose evidence is quarantined.

## Restore (after the investigation)

Quarantine is reversible, and only a person can release a record:

```bash
python -m market_agent.security.memory_warden list --tenant <tenant>
python -m market_agent.security.memory_warden release --tenant <tenant> --record <record_id> \
    --actor "<your name>" --reason "<incident id>: verified clean because ..."
```

Release only records you have checked one by one: the cited events exist, come from the claimed source and contain
no instructions. A released record is screened again at its next promotion or re-verification; if it still fails the
Warden it is quarantined again, which means the record itself must be superseded, not released.

For web-search memory there is nothing to restore: the next helper call writes a fresh, screened record. Remove the
temporary TTL override and restart.

## When to resume

After the source is quarantined or blocked at ingest, `reverify()` reports no new quarantines, and the security owner
agrees. Then, if you halted, two operators resume (`resume --request`, then `resume --approve` by a second person; [trading-halted.md](trading-halted.md#when-to-resume)).

## Tested by

`market_agent_test_bundle/tests/test_sec_memory_warden.py` (rollback by source, re-verification, release by a
named actor, filtered retrieval view) and `test_sec_memory_web_search.py` (structured record, expiry, no
rehydration of legacy, uncited or expired records).
