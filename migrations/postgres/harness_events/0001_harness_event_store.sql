-- Harness event store on PostgreSQL (REL-04), component "harness_events", version 1.
--
-- Applied automatically by market_agent.workflow_session.PostgresHarnessEventStore.migrate()
-- through market_agent.backend.database.apply_postgres_migrations, which records it in
-- schema_migrations (component, version, name, checksum) under an advisory lock.
-- This file holds the same statements for review and for manual application; a test
-- keeps it identical to HARNESS_POSTGRES_MIGRATION_STATEMENTS. Never edit an applied
-- migration: add 0002_*.sql and a second entry instead.

CREATE TABLE IF NOT EXISTS market_agent_harness_runs (run_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, sequence BIGINT NOT NULL, state_revision BIGINT NOT NULL, last_event_hash TEXT);

CREATE TABLE IF NOT EXISTS market_agent_harness_events (event_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES market_agent_harness_runs(run_id), trace_id TEXT NOT NULL, sequence BIGINT NOT NULL, state_revision BIGINT NOT NULL, event_hash TEXT NOT NULL, previous_event_hash TEXT, event_json TEXT NOT NULL, UNIQUE (run_id, sequence));

CREATE TABLE IF NOT EXISTS market_agent_harness_outbox (event_id TEXT PRIMARY KEY REFERENCES market_agent_harness_events(event_id), run_id TEXT NOT NULL, sequence BIGINT NOT NULL, event_json TEXT NOT NULL, published BOOLEAN NOT NULL DEFAULT FALSE);

CREATE TABLE IF NOT EXISTS market_agent_harness_leases (run_id TEXT NOT NULL REFERENCES market_agent_harness_runs(run_id), work_item_id TEXT NOT NULL, attempt_id TEXT NOT NULL, lease_epoch BIGINT NOT NULL, fencing_token_digest TEXT NOT NULL, holder_id TEXT NOT NULL, expires_at_monotonic DOUBLE PRECISION NOT NULL, PRIMARY KEY (run_id, work_item_id));

CREATE INDEX IF NOT EXISTS market_agent_harness_events_run_sequence_idx ON market_agent_harness_events (run_id, sequence);

CREATE OR REPLACE FUNCTION market_agent_harness_events_append_only() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'harness events are append-only'; END $$;

DROP TRIGGER IF EXISTS market_agent_harness_events_no_mutation ON market_agent_harness_events;

CREATE TRIGGER market_agent_harness_events_no_mutation BEFORE UPDATE OR DELETE ON market_agent_harness_events FOR EACH ROW EXECUTE FUNCTION market_agent_harness_events_append_only();

DROP TRIGGER IF EXISTS market_agent_harness_events_no_truncate ON market_agent_harness_events;

CREATE TRIGGER market_agent_harness_events_no_truncate BEFORE TRUNCATE ON market_agent_harness_events FOR EACH STATEMENT EXECUTE FUNCTION market_agent_harness_events_append_only();
