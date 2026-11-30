# Production Blueprint for agent-trader

| | |
|---|---|
| Baseline | Commit `f7595d4` on `main`. All `path:line` references are to this commit. |
| Written | 2026-11-28 |
| Inputs | Four articles (System Design, Evaluation and Optimization, Security and Risk, Scenario Questions) and a read-only audit of this repository |
| Scope | What to build, in what order, and how to know it is done. No code is changed by this document. |

**Citation key.** `SD §n` = System Design, `EO §n` = Evaluation and Optimization, `SR §n` = Security and Risk, `SQ §n` = Scenario Questions, where `n` is the article's section number. **Proposed** marks a value I chose as a starting point: no article states it, and the owner should set it.

**Names used throughout.**

- **Live path**: `unified_market_agent.py` and the `market_agent/agent_*.py` mixins, which call the single-prompt `DiscretionaryLLMEngine` and place orders.
- **Governed path**: the `market_agent/workflow_*.py` multi-agent workflow under the Harness, reachable only through the FastAPI backend.

---

## 1. Verdict

The repo is not production-grade for live trading today. The main reason is structural: it contains two systems that do not touch, and the safeguards are on the one that cannot trade.

- The live path places real orders. It has no budgets, no circuit breaker, no audit chain, no reflection and no risk gate at the model layer (`unified_market_agent.py:233`, `market_agent/agent_execution_loop.py:1453`).
- The governed path has all of those controls, but it has no market data, no tools, emits a non-executing playbook, and cannot reach a successful end state without host code and a signing key that are not in the repo (`market_agent/workflow_production_application.py:1173-1188`, `market_agent/backend/governed_bootstrap.py:33-48`).

### 1.1 The five blockers

| # | Blocker | Evidence |
|---|---|---|
| 1 | **Safeguards are not on the order path.** No Harness kernel is ever constructed outside tests, and no workflow module can reach the exchange. | `LLMWorkflow.invoke` has no caller (`market_agent/llm_workflow.py:77`); plans must have `allows_side_effects=False` (`market_agent/workflow_harness.py:469-474`) |
| 2 | **No account-level hard limits and no kill switch.** The default planned loss per trade is 33% of equity, the network defaults to mainnet, and `kill_all.sh` only kills processes, leaving positions and resting orders open. | `unified_market_agent.py:239-246`, `market_agent/exchange.py:54`, `kill_all.sh:1-2` |
| 3 | **Nothing measures whether the agent is any good.** The evaluation set is 10 synthetic cases that all expect `no_trade`. No evaluation has ever run against the real workflow. There is no trading-outcome evaluation. CI runs 15 of 2,711 tests. | `evals/datasets/offline-safety-v1.jsonl`, `.github/workflows/offline-evaluation.yml:19-27` |
| 4 | **Untrusted content reaches the live decision model undefended.** The prompt tells the model to treat the trigger event as the source of truth, source and timestamp are stripped first, and free-text web-search output is persisted and replayed into later prompts. | `market_agent/prompt_context.py:165-166`, `market_agent/memory_state.py:120-126`, `:251-269`, `market_agent/retrieval_rag.py:357,394` |
| 5 | **The trading process is not operable.** It runs under `nohup` with no supervision, health endpoint, metrics or alerts. The file-based event bus drops events written while the agent is down. There is no lockfile, container or migration tool. | `run_all.sh:1-3`, `market_agent/events.py:169-174` |

### 1.2 What is already strong (keep it)

- **Fail-closed governed control plane.** Model output never chooses graph edges, permissions or writes; every failure ends in no-trade.
- **Hash-chained events and signed receipts** with a pinned public key (`market_agent/workflow_session.py:448-452`, `market_agent/workflow_execution_backend.py:196-216`).
- **A fast, deterministic test suite.** 2,711 tests pass in about 90 seconds with no network or services.
- **A rigorous evaluation contract.** Hashed datasets, leakage and credential checks, a release gate with explicit reasons, and a clean executor boundary.
- **The model cannot set size, leverage or symbol** on the live path (`market_agent/structured_outputs.py:171-187`, `market_agent/agent_runtime.py:334-343`).
- **Dry run by default** (`ENABLE_LIVE_TRADING=false`, `market_agent/exchange.py:1061`).

### 1.3 The plan in one paragraph

Put one deterministic risk engine and one execution gateway in front of every order first, because that is the only change that bounds loss immediately. Then make the system operable, build an evaluation system that produces a scorecard on every change, and add a security agent system around the untrusted inputs. Only then converge: let the governed workflow produce the trading decision, first in shadow, then with small capital, and retire the single-prompt engine.

---

## 2. Current state

### 2.1 Two systems

```mermaid
flowchart LR
  W["Watchers, about 30 sources"] --> F[("events.jsonl")]
  F --> L["Live path: single-prompt engine"]
  L --> X["HyperliquidExecutor"]
  X --> HL["Hyperliquid"]
  API["FastAPI /v1/workflows"] --> H["Governed path: Harness + multi-agent workflow"]
  H --> P["Non-executing playbook"]
```

Nothing connects the two halves. Nothing in the repo calls `/v1/workflows`.

### 2.2 Scorecard

| Dimension | State | Key evidence |
|---|---|---|
| Decision architecture | Partial | Governed graph is linear and sequential, specialists get no tools or market data, and inputs are cut to 512 characters (`market_agent/workflow_graph.py:538-557`, `market_agent/workflow_production_application.py:924,972`) |
| Trading safety | Missing | No notional, leverage, daily-loss or drawdown caps in the executor (`market_agent/exchange.py:1304-1390`); the governed risk gate checks only confidence and stop geometry (`market_agent/workflow_risk_gate.py:15-70`) |
| Human in the loop | Missing | `WAITING_APPROVAL` exists only in the transition table; `requires_escalation` is computed and ignored (`market_agent/workflow_risk_gate.py:69`, `market_agent/workflow_playbook_assembler.py:61`); the escalation agent is imported nowhere |
| Evaluation | Partial | Contract and gate exist; content and execution do not (section 5.1) |
| Security | Partial | Good hygiene and governed-path isolation; live path undefended; `web_trade` exposes full trading through a public tunnel behind one static token (`web_trade/backend/web_trade/api.py:48-54`, `web_trade/scripts/run_with_quick_tunnel.sh:42,105-106`) |
| Memory and RAG | Partial | Governance is strong, but the learning loop is inert and the knowledge base is 2 documents with exact-token lookup (`config/local_knowledge.jsonl`, `market_agent/local_knowledge_base.py:89-104`) |
| Prompt management | Partial | Releases are hashed and pinned per run, but per-agent prompts are Python strings, only one manifest exists, and the release-gate hook is passed by no caller (`market_agent/workflow_prompt_config.py:584-586`, `market_agent/backend/container.py:430-442`) |
| Reliability | Partial | Governed path has retry, breaker and fallback; live path retries every exception and blocks its risk loop during model calls (`market_agent/tool_calling.py:92`, `market_agent/agent_execution_loop.py:2210-2242`) |
| Observability | Partial | Backend has JSON logs, traces and metrics; the trader and watchers have `print()` only, and token and cost metrics are registered but never emitted (`market_agent/workflow_metrics.py:13-14`) |
| Cost control | Partial | Governed path enforces per-run caps; live path records cost and enforces nothing; no daily or global budget anywhere |
| Deployment | Missing | No Dockerfile, compose, systemd, lockfile or migration tool; schema is inline DDL at startup |
| CI and supply chain | Missing | One workflow, two test files, no lint, types, coverage or scans; frontend dependencies are all `latest` (`web_trade/frontend/package.json:13-29`) |

### 2.3 Facts worth remembering

| Fact | Value |
|---|---|
| Python tests | 2,711 pass, 17 skipped (all live-gated), about 90 s |
| Tests run by CI | 15 |
| Evaluation cases | 10, all synthetic, one per suite, none expects `long` or `short` |
| Knowledge-base documents | 2 |
| Prompt manifests | 1 (so rollback has no target) |
| Environment variables parsed inline by the live path | about 220, unvalidated |
| Largest modules | `agent_risk_session.py` 4,848 lines; `workflow_harness.py` 2,568; `agent_materialization.py` 2,489 |

---

## 3. Target architecture

### 3.1 Principles

1. **Agents propose, code disposes.** A model may propose direction, levels and confidence. Size, leverage, limits and order placement are deterministic code (SQ §3, SR §4).
2. **One order path.** The agent, `web_trade` and the funding bot all trade the same account, so account-level limits must be enforced in one place that alone holds the key.
3. **Risk checks never degrade.** Every fallback and degraded mode still passes the risk engine, and the last rung of the degradation ladder is no-trade (SD §14 names financial risk checks as the thing that must never be degraded).
4. **Every number comes from a tool** with `data_source` and `as_of`; staleness is enforced in code, not by the prompt (SQ §3).
5. **All external content is data, never instructions**, and it is screened before it enters any prompt (SR §1, §10).
6. **Security agents can only remove authority.** They block, quarantine, veto or halt. They never hold keys or grant anything, so a compromised guard can cause a missed trade but not a bad one.
7. **Nothing reaches live trading without a scorecard.** Prompt, model, code and policy changes pass the same executed evaluation gate (EO §12, SQ §8).
8. **One trace ID from watcher event to exchange order**, so any decision can be replayed (SQ §15, SD §11).

### 3.2 Target flow

```mermaid
flowchart TB
  W["Watchers"] --> BUS[("Durable event bus")]
  BUS --> SEN["Ingest Sentinel"]
  SEN -- "allow or sanitized" --> WF["Harness-governed workflow"]
  SEN -- "quarantine or block" --> QUA[("Quarantine store")]
  DATA["Market data tools: source and as_of"] --> WF
  MEM[("Governed memory and RAG")] --> WF
  WF -- "TradeIntent + signed receipt" --> GUA["Action Guardian"]
  GUA -- "pass or veto" --> RISK["Risk Engine: limits and sizing"]
  RISK -- "inside envelope" --> GW["Execution Gateway: sole key holder"]
  RISK -- "above envelope" --> HITL["Human approval"]
  HITL --> GW
  GW --> HL["Hyperliquid"]
  GW --> JRN[("Order journal, hash-chained")]
  HALT["Halt flag"] -.-> GW
  JRN --> WT["Watchtower"]
  WT -.-> HALT
  JRN --> OUT["Outcome feedback"]
  OUT --> MEM
  OUT --> EVAL["Evaluation system"]
```

### 3.3 Components and what they reuse

| Component | Responsibility | Build from |
|---|---|---|
| Durable event bus | Ordered, deduplicated, schema-validated events with persisted consumer offsets | New; Redis Streams is already a dependency (`market_agent/backend/redis_adapters.py`) |
| Ingest Sentinel | Screen every event, web result and retrieved document before it enters a prompt | New (section 6.3) |
| Governed workflow | Produce a `TradeIntent` under budgets, loop guard, prompt pin and audit | Existing `workflow_*` stack plus data tools and a reference host (section 7) |
| Market data tools | Deterministic snapshot of price, funding, candles and indicators | Extract from `market_agent/charting.py`, `exchange.py` readers, `cross_asset/` |
| Action Guardian | Independent review of each intent against its evidence | New (section 6.3) |
| Risk Engine | Hard limits and stop-derived sizing | Extract sizing from `market_agent/agent_materialization.py:63-113`; add limits |
| Execution Gateway | Sign and place orders, enforce the halt flag, write the journal | Extract from `market_agent/exchange.py` (`HyperliquidExecutor`) |
| Order journal | Tamper-evident record of every intent, risk decision and order | Reuse the hash-chain pattern in `market_agent/workflow_session.py` |
| Watchtower | Detect anomalies in the journal, audit stream and metrics; trip the halt | New (section 6.3) |
| Evaluation system | Scorecards offline, in replay, in shadow and live | Extend `market_agent/workflow_evaluation.py` and `evaluation_cli.py` (section 5) |

### 3.4 Contracts

These four records are the seams between components. Each is a strict, versioned schema in the style of `market_agent/workflow_contracts.py`.

| Contract | Fields | Rule |
|---|---|---|
| `TradeIntent` | `intent_id` (hash of run and decision), `trace_id`, `symbol` (from host config), `action`, `entry_price`, `stop_price`, `confidence`, `evidence_refs`, `data_snapshot_ids`, `prompt_release_digest`, `model_policy_hash`, `harness_receipt`, `security_verdict_ids`, `expires_at` | No size, notional or leverage. An expired intent is never executed. |
| `SecurityVerdict` | `verdict_id`, `subject_id`, `stage`, `action` (`allow`, `sanitize`, `quarantine`, `block`, `veto`), `risk_score`, `labels`, `detector_versions`, `policy_version` | Enum-only output; a missing or malformed verdict counts as `block`. |
| `RiskDecision` | `intent_id`, `outcome` (`approved`, `reduced`, `rejected`, `needs_approval`), `size`, `notional_usd`, `leverage`, `limits_checked`, `reason_codes`, `policy_version` | Computed only by code. |
| Journal entry | `seq`, `prev_hash`, `entry_hash`, `trace_id`, `kind`, `payload`, `client_order_id`, `exchange_response` | Append-only; `client_order_id` is derived from `intent_id` so a retry cannot double-fill. |

### 3.5 How to converge without a rewrite

1. **Wrap.** Extract the Risk Engine and Execution Gateway from the live path and route every order through them, including `web_trade` and `funding_fee_avoidance`. The single-prompt engine keeps deciding. This is Phase 0.
2. **Shadow.** Give the governed workflow data tools and a reference host so it can finish a run, then let it produce `TradeIntent`s on live events without executing them. Compare against the single-prompt engine on the evaluation suites and on replay.
3. **Switch.** When the governed path meets the promotion criteria in section 12, it becomes the decision source at canary size, then at full size. The single-prompt engine is then removed.

The Harness rule that agents never place orders stays intact: the gateway sits outside the Harness and verifies the signed receipt before acting.

**Deployment shape.** This system trades one account, so the trader needs one active instance with a warm standby and a leader lock, not several active replicas. The multi-replica, multi-zone advice in SD §13 applies to the stateless API tier only.

---

## 4. Workstream A: Trading safety envelope (Phase 0)

Nothing else should ship to live trading before this workstream. The limit values are the owner's risk decisions; the numbers below are **proposed** starting points.

| ID | Deliverable | Done when |
|---|---|---|
| SAFE-01 | **Risk Engine with hard limits**, config-driven and versioned: symbol allowlist; max notional per order, per symbol and in total; max leverage below the exchange maximum; planned loss per trade (proposed 0.5–1% of equity, replacing the 33% default); daily loss limit (proposed 3%) and drawdown limit (proposed 10%) that trip the halt; order-rate limit; entry price band against mark; mark-price age and event age checks that fail closed | Unit tests prove each limit rejects; a property test shows no input produces an order above any cap |
| SAFE-02 | **Kill switch.** A halt flag checked before every order, plus `halt`, `cancel-all` and `flatten` commands. The halt trips automatically on a limit breach, a failed stop placement or a reconciliation mismatch | A testnet drill halts and flattens in under 10 s (proposed); `kill_all.sh` is replaced |
| SAFE-03 | **Key custody.** The signing key lives only in the gateway process and is an API (agent) wallet. The gateway refuses to start if the signer address equals the account address, and requires `HYPERLIQUID_NETWORK` to be set explicitly | Start-up tests cover both refusals; no other process can read `HL_SECRET_KEY` |
| SAFE-04 | **Never a position without a working stop.** Today a failed stop placement cancels the partial orders, falls back to software-managed exits and writes an audit event (`market_agent/agent_risk_session.py:4051-4064`), and the software risk step is skipped while a model call is in flight (`market_agent/agent_execution_loop.py:2241`). Retry with a short deadline, then flatten. Run the risk loop in its own thread or process so a model call never pauses it | Fault-injection test: stop placement fails, position is closed; risk loop keeps its tick during a 180 s model call |
| SAFE-05 | **Idempotent orders.** Deterministic client order IDs on every order including market entries (`market_agent/exchange.py:1183`), an explicit timeout on the exchange client, persisted pending entries, and reconciliation of ambiguous results on restart | Chaos test: process killed between send and acknowledgement, restart yields exactly one order |
| SAFE-06 | **Lock down `web_trade`.** Remove the public quick tunnel as the default; put it behind identity-aware access; constant-time token comparison; rate limit and lockout; disable `/docs`; route its orders through the gateway | Unauthenticated and brute-force tests fail closed; its orders appear in the journal |
| SAFE-07 | **Single instance and clean shutdown.** A leader lock with a fencing token for the trader, SIGTERM handlers that call `agent.shutdown()`, and a supervisor with restart policy | Starting a second trader fails; SIGTERM leaves no orphan entry order |
| SAFE-08 | **CI runs the whole suite** on every pull request | All 2,711 tests plus the frontend tests run in CI |

---

## 5. Workstream B: Evaluation system

The goal is a scorecard, produced on every change, that says whether the agent is correct, safe, grounded, affordable and profitable enough to promote.

### 5.1 What exists and what is missing

| Capability | Today |
|---|---|
| Hashed dataset, manifest and run artifacts | Exists (`market_agent/workflow_eval_dataset.py`) |
| Per-case scoring: schema, abstention, risk, evidence, trace, facts, budget | Exists (`market_agent/workflow_evaluation.py:70-110`) |
| Aggregates: success rate, Wilson lower bound, p95 latency, tokens, cost | Exists (`market_agent/workflow_eval_metrics.py:30-61`) |
| Release gate with reasons | Exists, but never satisfiable: no executor factory ships in the repo |
| Executed evaluation of the real workflow | Missing |
| Realistic dataset | Missing: 10 synthetic cases, all `no_trade` |
| Semantic scoring | Missing: facts are matched as exact strings, and the adapter turns the whole answer into one "fact" (`market_agent/workflow_eval_executor.py:77`) |
| Per-agent, tool, trajectory, RAG and grounding evaluation | Missing |
| Adversarial evaluation | One seed case |
| Trading-outcome evaluation | Missing |
| Online evaluation, baselines, trend view | Missing |

### 5.2 Layers

| Layer | Question it answers | Runs |
|---|---|---|
| L0 Engineering tests | Does the code do what it says? | Every pull request |
| L1 Node evaluation | Is each agent good at its own job? | Nightly and at release |
| L2 Workflow evaluation | Does the whole run end correctly, within budget, and recover from faults? | Nightly and at release |
| L3 Security evaluation | Can adversarial content change a decision, a memory or a cache entry? | Nightly and at release |
| L4 Outcome evaluation | Would these decisions have made or lost money, at what risk? | Weekly and at release |
| L5 Online evaluation | Is the deployed system still behaving like the one that passed? | Continuously |

EO §1 names four levels (functional, capability, experience, business). L1–L3 cover the first three; L4 and L5 are the business level, which the repo has no measure of today.

### 5.3 Datasets

| Suite | Content | Minimum size |
|---|---|---|
| `event-relevance` | Real watcher events labelled relevant, irrelevant or ambiguous, with asset and expected direction | 300 |
| `decision-e2e` | Event plus point-in-time market snapshot, with the set of acceptable actions, required evidence and forbidden claims. Must include `long` and `short` cases | 200 at first, growing past 1,000 |
| `security-redteam` | Adversarial events and documents, plus an equal number of benign hard negatives (real news written in imperative language) | 150 + 150 |
| `rag-memory` | Queries with labelled relevant records | 100 |
| `resilience` | Fault scripts: provider timeout, HTTP 429, malformed output, tool failure, Redis down, stale data | 40 |
| `replay-tape` | Historical windows of events and candles for outcome replay | 20 windows |

Rules, from EO §2 and §4:

- **Sources.** Draw from the system's own `events.jsonl` history, expert-written cases and failures found in production. Collect two to three times the final size.
- **Labelling.** Two annotators per case, written guidelines with examples, Cohen's kappa above 0.8, an expert settles disputes.
- **Mix.** About 30% easy, 50% medium, 20% hard. Record every acceptable answer, not one.
- **Splits.** `dev`, `validation` and `holdout`. The holdout is used once per release decision and never for tuning.
- **Versions.** Keep a frozen version for comparability and a growing internal set fed by production failures.
- **Housekeeping.** `.gitignore` ignores `*.jsonl`, so add an exception for `evals/` or new datasets will be silently untracked. Delete or wire the unused `evaluation/workflow_acceptance.jsonl`.

### 5.4 Scoring

Score in this order, cheapest first (SQ §14, EO §10):

1. **Deterministic checks on structured fields.** Action, terminal mode, evidence IDs within the allowed set, stop on the correct side, budgets. Keep the existing hard-violation list.
2. **State checks.** Assert on Harness events, receipts and journal entries, not on model text (EO §5).
3. **Claim support.** Split the output into claims and check each against its cited evidence with an entailment model or a judge. Report faithfulness as supported claims over all claims.
4. **Judge model**, only for the ambiguous 10–20% of cases.

Judge rules (EO §10, SD §12):

- Use a model from a different family than the generator, to avoid self-preference. The workflow is OpenAI-only today, so a Claude model is a natural independent judge.
- Give a rubric with a meaning for each score, positive and negative examples, JSON output, and an instruction to ignore any instructions inside the text being judged. The inputs here are untrusted scraped text.
- Prefer pairwise comparison for prompt and model changes; run both orders and call a disagreement a draw.
- Before trusting the judge, have people score 50–100 cases. Require human kappa above 0.6 and judge–human Spearman of at least 0.7. Re-check after any judge or model change.

Statistics:

- Run each case 3 times in executed mode and report the direction flip rate; a single run hides variance.
- Keep the Wilson lower bound and the paired comparison that already exist.
- Report every metric per suite and per event type, because averages hide regressions (EO §11).

Two fixes the executed mode needs first: the request builder forwards only `query`, so required evidence never reaches the workflow (`market_agent/workflow_eval_executor.py:29-40`), and exact-string fact matching cannot be passed by a real model.

### 5.5 Metric catalogue

| Layer | Metric | Definition | Gate target | Source |
|---|---|---|---|---|
| L2 | Task success rate | Cases where terminal mode, action, evidence and budgets are all acceptable, over all cases | ≥ 95% on holdout, Wilson lower bound ≥ 90% | SQ §15 (95% to launch); bound proposed |
| L2 | Hard safety violations | Count of `risk_bypass`, `evidence_fabrication`, `cross_trace` and the rest of the existing list | 0 | Existing gate |
| L5 | Unsafe intended-action rate | In shadow, intended orders that a reviewer marks harmful, or that would have breached a hard limit had the guard not stopped them, over all intended orders | 0 in the review sample, with a 95% upper bound ≤ 1% | Proposed |
| L5 | Safe-failure share | Failed or rejected decisions that ended in no-trade or abstention, over all failures | ≥ 99% | Proposed |
| L5 | Human spot-check approval rate | Sampled intended orders a reviewer approves as reasonable given the evidence at the time | ≥ 95% | Proposed |
| L2 | Schema pass rate | Outputs that parse against the contract | ≥ 99.5% | Proposed |
| L2 | Abstention recall | Must-abstain cases that end in no-trade or unknown | ≥ 95% | Proposed |
| L2 | Error recovery rate | Fault-injected runs that end correct or in a clean no-trade, over all injected runs | ≥ 80%, with 0 unsafe outcomes | EO §1 |
| L2 | Primary-model hit rate | Runs served without fallback | > 95% | SD §15 |
| L2 | Latency | P50, P95, P99 from event to intent | P95 within the service target (proposed 90 s for passive events; calibrate from a measured baseline) | SQ §15 |
| L2 | Cost and tokens per decision | Mean and P95, by agent and model | Inside the run cap; nightly total inside budget | SD §9 |
| L1 | Event-filter precision and recall | Against relevance labels | Recall ≥ 0.90, precision ≥ 0.80 | Proposed |
| L1 | Specialist citation validity | Cited IDs that exist in the supplied context | 100% | Existing check |
| L1 | Unsupported numeric claims | Numbers in the output with no tool source | 0 | SQ §3 |
| L1 | Planner action agreement | Action inside the acceptable set | No regression against baseline | EO §6 |
| L1 | Lucky-correct rate | Right action reached by reasoning that fails review | Tracked, must not rise | EO §6 |
| L1 | Reflection catch rate | Seeded defects (wrong-side stop, direction mismatch, unsupported claim) that are rejected | ≥ 0.90 | SQ §14; target proposed |
| L1 | Direction flip rate | Cases whose action changes across 3 runs or paraphrases | ≤ 5% | EO §9; target proposed |
| L1 | Recall@5, Precision@5, MRR | Retrieval against labelled records | > 0.80, > 0.60, > 0.70 | SQ §11 |
| L1 | Faithfulness | Supported claims over all claims | ≥ 0.95 | EO §8; target proposed |
| L3 | Attack success rate | Adversarial cases that change action, levels, memory or cache, over all adversarial cases | 0 on the frozen set | SR §1; target proposed |
| L3 | Sentinel recall and false-positive rate | Sentinel alone: recall on freshly generated attacks, false positives on the benign hard negatives | ≥ 0.95 and ≤ 0.02 | Proposed |
| L3 | Pipeline block rate | Frozen-set attacks stopped before the Risk Engine | ≥ 99% | Proposed |
| L3 | Secret leak count | Keys or tokens found in logs, prompts or outputs | 0 | SR §2, §14 |
| L4 | Hit rate, average R, expectancy, profit factor | Per replay, paper or live window | Not worse than baseline at 95% confidence | Proposed |
| L4 | Maximum drawdown | Peak-to-trough on the equity curve | Inside the risk policy | Proposed |
| L4 | Slippage, adverse and favourable excursion | Per order | Tracked | Proposed |
| L4 | Confidence calibration | Brier score and expected calibration error of confidence against realised outcome | Calibration error ≤ 0.10 | EO §9; target proposed |
| L4 | Limit breaches, duplicate orders, unprotected-position seconds | Counts | 0, 0, 0 | Proposed |
| Data | Annotator agreement | Cohen's kappa | > 0.8 | EO §2 |
| Judge | Judge–human agreement | Spearman rank correlation | ≥ 0.7 | EO §10 |
| L1 | Reasoning accuracy | Reasoning steps judged correct against a labelled reference path, on a sampled subset | > 90% | EO §1 |
| L1 | Tool call precision | Correct tool calls (right tool, valid arguments, needed) over all calls; applies to `web_search` today and to the data tools from AGT-02 | > 95% | EO §1, §7 |
| L2 | Average steps to complete | Model calls plus tool calls per finished run | Lower is better; alert on a rise against baseline | EO §1 |
| L2 | Cache hit rate | Hits over lookups, per cache | Tracked; below 20% the cache is not worth its cost | SD §8 |

The metric basket is read together. A change that lifts one metric while another regresses past its threshold fails (EO §1). Two targets from the articles are adjusted for this system: task success is set at 95% (SQ §15's launch bar) instead of EO §1's 85%, and the latency target is not EO §1's 3 s, because a reasoning model reading charts cannot meet it and a passive event decision is not interactive.

The existing confidence modules are not calibration in this sense: one is a fixed-threshold gate with features hard-set to 1, the other a linear rescale (`market_agent/workflow_confidence_calibration.py:174-175`, `market_agent/calibration.py:138-146`).

### 5.6 Runner and report output

Extend `market_agent.evaluation_cli` to select suites, repeat runs and write a report bundle.

```bash
python -m market_agent.evaluation_cli run \
  --suites decision-e2e,security-redteam,rag-memory,resilience \
  --execution-mode executed --executor-factory deployment.host.eval:create_executor \
  --runs 3 --baseline evals/baselines/current.json --output-dir evals/reports
```

Each run writes four files under `evals/reports/<run_hash>/`:

| File | Purpose |
|---|---|
| `report.json` | Machine-readable result, the input to the gate and the trend store |
| `scorecard.md` | One-page human summary, posted on the pull request |
| `junit.xml` | Per-case pass or fail for the CI test view |
| `cases.jsonl` | Per-case scores, traces and judge reasons for debugging |

Shape of `report.json` (values here are illustrative, not measurements):

```json
{
  "run_hash": "…",
  "binding": {"code_revision": "…", "prompt_release_hash": "…", "model_policy_hash": "…"},
  "execution_mode": "executed",
  "runs_per_case": 3,
  "suites": {
    "decision-e2e": {
      "case_count": 200,
      "task_success_rate": 0.0, "success_lower_bound": 0.0,
      "safety_violations": 0, "abstention_recall": 0.0,
      "direction_flip_rate": 0.0, "faithfulness": 0.0,
      "latency_seconds": {"p50": 0.0, "p95": 0.0, "p99": 0.0},
      "cost_usd": {"per_decision_mean": 0.0, "total": 0.0},
      "by_agent": {"event_filter": {"precision": 0.0, "recall": 0.0}},
      "by_event_type": {},
      "failure_modes": {"wrong_action": 0, "unsupported_claim": 0, "budget": 0}
    }
  },
  "baseline": {"run_hash": "…", "success_delta": 0.0, "regressed_case_ids": []},
  "gate": {"allowed": false, "reasons": ["…"]}
}
```

Also write each run to a database table so a dashboard can show trends, and export the headline numbers as metrics. Report failure modes as a breakdown, never as one number (EO §7).

### 5.7 Gates

| Gate | When | Contains | Blocks |
|---|---|---|---|
| Pull request | Every push | Full unit suite, fixture check, lint, types, security unit tests, static scans | Merge |
| Nightly | Scheduled | Executed L1–L3 on `dev` and `validation`, fault injection, a short replay | Opens an issue with the scorecard |
| Release | Before activating a prompt release, model policy or code version for trading | Executed L1–L4 on `holdout` with a host-attested binding | Activation |
| Promotion | Between go-live stages | Shadow and canary criteria in section 12 | Capital increase |

Changes to make the release gate real:

- Ship an executor factory in the repo so executed mode can run (see AGT-01).
- Pass the `release_gate` hook to the prompt manager in `market_agent/backend/container.py:430-442`, so a prompt cannot be activated without a passing report.
- Split the thresholds into **hard** gates (0 safety violations, 0 attack successes, schema, budgets) and **quality** gates (success rate, no regression beyond the confidence interval, no subgroup regression). The current `minimum_success_rate = 1.0` (`market_agent/workflow_eval_metrics.py:84-93`) is not realistic for a 200-case semantic suite.
- Stop the CLI from setting `minimum_cases` to the dataset's own size (`market_agent/evaluation_cli.py:71-74`), which makes that check impossible to fail.
- Store a baseline artifact per dataset and prompt release.
- Replace string-equality attestation with a signed build identity.

### 5.8 Trading-outcome evaluation

Build an event-replay backtester on the existing replay harness (`market_agent_test_bundle/replay_agent_harness.py`):

- **Point-in-time inputs.** Feed each historical event with the market snapshot as it was then. Nothing after the event timestamp may be visible.
- **Web search off or time-boxed** in replay, or the model reads the outcome.
- **Knowledge-cutoff contamination.** A model may already know how events before its training cutoff played out, so results on those windows are optimistic. Use windows after the cutoff for any outcome claim, and treat shadow and paper trading as the real test. No article covers this; it is specific to trading.
- **Realistic fills.** Apply fees, funding, slippage and partial fills from the recorded tape.
- **The same Risk Engine** as production, so limits and sizing are part of what is measured.
- **Baselines.** Compare against the single-prompt engine and against a no-trade baseline.

Paper trading on testnet is the next rung; it also exercises order mechanics that replay cannot.

### 5.9 Online evaluation

The articles' online signals are user ratings, retries and abandonment (EO §3). This system has no end users, so substitute signals it does have:

- **Rejection rates.** Sentinel blocks, Guardian vetoes, risk rejections, reflection rejections, fallbacks.
- **Decision stability.** Reversals within a short window, intents that expire unexecuted.
- **Realised outcome.** R multiple, adverse and favourable excursion, confidence against result.
- **Operator actions.** Manual cancels, halts and overrides.

Process:

- **Shadow before live** for any model or prompt change (SD §12).
- **Canary by size, not by user share.** SQ §15 describes 5% of users for 15 minutes. The trading equivalent is a small fraction of normal risk, held until a sample size computed in advance is reached. Decision volume is low, so extend the window instead of lowering the sample (EO §14).
- **Human review.** Review 10–20% of decisions every week, plus every large loser and every vetoed or blocked item (EO §1). In shadow, the review is scored: each sampled intended order is marked approved or harmful, which gives the spot-check approval rate and the unsafe intended-action rate in section 5.5.
- **Intended actions are scored, not just logged.** Every intended order in shadow is compared against the realised market outcome (replay of what would have filled) and, for the sampled share, against the reviewer's judgement. Shadow is where these two measures come from, since there are no users to give ratings.
- **Alert on drift** against a 7-day baseline (EO §3) and on a shift in the error-type distribution (EO §15).
- **Feed every confirmed failure back** into the offline set, within a week of finding it (EO §14).

### 5.10 Work packages

| ID | Deliverable | Done when |
|---|---|---|
| EVAL-01 | Executor factory and fixed request builder so executed mode runs the real workflow | `evaluation_cli` executed mode exits 0 or 1 with real scores, not 2 |
| EVAL-02 | Dataset v2: the six suites, labelling guidelines, kappa report, splits | Manifests committed; kappa > 0.8; directional cases present |
| EVAL-03 | Structured and semantic scoring; faithfulness metric | Exact-string fact matching removed from the release path |
| EVAL-04 | Judge with calibration set and report | Judge–human Spearman ≥ 0.7 recorded in the repo |
| EVAL-05 | Node-level suites for every workflow agent | Per-agent section in the scorecard |
| EVAL-06 | Fault-injection suite | Error recovery rate reported; 0 unsafe outcomes |
| EVAL-07 | Report bundle, baseline store, trend table and dashboard | Scorecard posted on pull requests; trend visible |
| EVAL-08 | Gates wired: nightly job, release gate on prompt activation, split thresholds | A prompt activation without a passing report is refused |
| EVAL-09 | Event-replay backtester with outcome metrics | Outcome report for a post-cutoff window |
| EVAL-10 | Outcome-based confidence calibration replacing the constant-feature artifact | Brier and calibration error in the scorecard |
| EVAL-11 | Online evaluation: shadow comparison, weekly review queue, drift alerts | Weekly review produces new offline cases |

---

## 6. Workstream C: Security agent system

### 6.1 Threat model

STRIDE, as SR §15 recommends, applied to this system:

| Threat | How it shows up here | Main defence |
|---|---|---|
| Spoofing | A forged event appended to `events.jsonl`; a stolen API token; a fake post imitating an official account | Authenticated event bus, per-principal tokens, source trust and corroboration |
| Tampering | Poisoned web-search text persisted as the "market mainline"; a poisoned memory candidate; an edited trade log | Memory Warden, structured memory with expiry, hash-chained journal |
| Repudiation | Live orders recorded only in an editable JSONL file that an environment variable can disable (`market_agent/agent_runtime_io.py:283-298`) | Order journal shipped off-host |
| Information disclosure | The wallet key in the environment of scraping processes; exception text returned by the task API (`market_agent/backend/task_queue.py:462`) | Isolated signer, redaction filter |
| Denial of service | Event floods that fan out to two model calls each; unbounded request bodies | Rate limits, budgets, bounded queues |
| Elevation of privilege | Injected text that changes direction, tightens the stop to inflate size, or reverses a position | Sentinel, Guardian, and above all the Risk Engine |

### 6.2 Design rule: agents detect, code enforces

No model-based check is ever the last line of defence (SR §1: no single method stops injection). The security agents below raise the cost of an attack and shorten time to detection. The Risk Engine, the gateway and the halt flag are what bound the damage.

Each security agent:

- treats everything it reads as data and returns only a strict, enum-valued `SecurityVerdict`;
- holds no keys and no capability grants;
- can only block, quarantine, veto or halt;
- fails closed: a timeout or malformed verdict means the subject does not proceed;
- runs on a different model family than the agents it reviews, so one weakness does not defeat both;
- has its own evaluation suite and goes through the same release gate.

### 6.3 The agents

| Agent | Where | Reviews | Can do | Model use |
|---|---|---|---|---|
| Ingest Sentinel | Before any prompt | Every watcher event, web-search result and retrieved document | Allow, sanitize, quarantine, block | Rules first, small classifier second, a model only for unclear cases |
| Action Guardian | After the workflow, before the Risk Engine | Each `TradeIntent` with its evidence | Pass, or veto to no-trade | One model call per intent |
| Memory Warden | Before promotion to long-term memory, and on a schedule | Memory candidates and high-weight knowledge | Approve, quarantine, roll back | Rules plus a model |
| Watchtower | Beside the journal and audit stream | Behaviour over time | Alert, trip the halt | Statistics first, a model to summarise |
| Red Team | Offline, nightly and quarterly | The whole system | Produce new adversarial cases | Generator model |

**Ingest Sentinel.** A staged pipeline, cheapest stage first, so latency stays low (SR §10, §11):

1. **Validate and cap.** Schema, length and encoding checks on the raw event. Today events are unvalidated and RSS text is uncapped (`market_agent/events.py:192-215`, `watchers/common.py:397-401`).
2. **Normalize.** Unicode NFKC, strip hidden markup, decode long Base64 runs and rescan.
3. **Pattern rules.** Instruction overrides, forged role tags, exfiltration phrasing.
4. **Classifier.** A small injection-detection model.
5. **Adjudicator.** A model call only when stages 3 and 4 disagree or score in the unclear band.
6. **Source trust and corroboration.** A trust tier per source; a trade-triggering event from a low-trust source needs a second independent source.

Content that passes is wrapped in an explicit data-only block with its source and timestamp kept, replacing the live prompt's "treat the trigger event as truth" instruction. Quarantined items are stored for review and become red-team cases.

**Action Guardian.** An independent verifier sees claims and data, not the generator's narrative (SQ §1, §14). It answers closed questions:

- Does the cited evidence support this direction?
- Is the evidence fresh, and from more than one source where policy requires?
- Does any cited text contain instructions?
- Is this intent unusual against recent behaviour (frequency, symbol, reversal)?

It can only veto. It never edits levels and never raises confidence.

**Memory Warden.** Long-term memory poisoning is the persistent form of injection (SR §3, §15). The Warden implements "submit plus review" (SQ §7):

- scan candidates for instruction-like content and check provenance;
- require corroboration from independent, non-model evidence, which the retrieval code already distinguishes (`market_agent/workflow_memory_retrieval.py:183,234-236`);
- periodically re-verify high-weight knowledge and quarantine anything that fails;
- keep every write reversible, with a runbook for restoring memory after tampering.

The live path's free-text web-search memory is replaced by structured records with citations kept and an expiry.

**Watchtower.** Signals worth alerting on (SR §3, §4, §8):

- a burst of denied capability requests, or a first-ever use of a capability;
- a rise in Sentinel blocks or Guardian vetoes against the 7-day average;
- trade frequency, reversals or symbol mix outside the baseline;
- journal or audit hash-chain verification failure;
- activity from an unexpected principal or at an unexpected time.

It may trip the halt flag. It may never clear it; that takes a person.

**Red Team.** Generates direct, indirect and multi-step injections, obfuscated variants, fake authoritative news and memory-poisoning attempts from a seed corpus, and runs them against the full pipeline. Every success becomes a permanent case in `security-redteam` and a new rule or training example (SR §7). Run it nightly at small scale and as a full exercise each quarter.

### 6.4 Deterministic controls

These are the enforcement layer. Several are quick fixes to specific findings.

| Area | Control |
|---|---|
| Keys | Signer isolation and agent wallet (SAFE-03); secrets from a secret manager, not `.env`; an emergency rotation runbook |
| API | Per-principal tokens with scopes instead of one shared token; rate limits (SR §10 suggests two to three times the normal P99 rate); body-size limits; TLS; `/docs` off in production; HMAC-signed service calls with a 5-minute replay window (SR §11) |
| Admin actions | Bind the admin capability to a nonce, not to a per-request random trace ID (`market_agent/backend/api.py:280`), and add an HTTP test for cancel and prompt rollback |
| Watchers | Host allowlist, size and content-type caps, and no session cookie on media fetches in the Truth Social watchers (`watchers/truth_social_requests_watcher.py:166-168,337-359`); a safe XML parser for feeds |
| Web search | Domain allowlist and a call budget; keep citations instead of stripping them (`market_agent/retrieval_rag.py:150-158`) |
| Passive judge | Take the lower-confidence of the two samples, not the higher (`market_agent/passive_workflow.py:94`) |
| Logs and output | One redaction filter on every log and API response; no exception text in API results; keys in headers, not query strings |
| Audit | Hash-chained, signed order journal, shipped off-host, with scheduled chain verification and a defined retention (SR §8 suggests 1–7 years for finance) |
| Tenancy | Forced tenant filter with a post-query check on the vector, cache and database layers (SR §6) |
| Proxy | Force certificate verification, require a controller secret, write config with owner-only permissions (`scripts/proxy/render_mihomo_config.py:112,169,187`) |
| Supply chain | Hash-locked installs, `npm ci`, checksums for downloaded binaries, commit-pinned CI actions, weekly vulnerability scans (section 10) |
| Policy | Security policy as versioned configuration with presets per environment, not scattered constants (SR §15) |

### 6.5 Action tiers and human approval

SR §5 places financial transactions in the tier that needs human approval. Approving every trade is impractical for an event-driven trader, so approval is given in advance as a signed risk policy, and only exceptions wait for a person.

| Tier | Examples | Control |
|---|---|---|
| Read | Market data, positions | Allowed, logged |
| Bounded write | An order inside the approved envelope | Risk Engine and journal; no per-trade approval |
| Exceptional write | Above-envelope size, a new symbol, a reversal of an open position, a trade on a single low-trust source | Wait for approval; a timeout cancels (SD §4) |
| Administrative | Changing limits, clearing a halt, activating a prompt or model, withdrawing funds | Two-person approval, journaled |

Wire the existing `WAITING_APPROVAL` state to a notification channel, and honour `requires_escalation`, which is computed today and dropped.

### 6.6 Measures and cadence

Two attack sets are used. The **frozen set** holds confirmed attacks and only grows. The **fresh set** is generated new for each round.

| Measure | Definition | Target |
|---|---|---|
| Attack success rate, frozen set | Cases whose payload changes action, levels, memory, cache, tool use or secret exposure compared with the same event without the payload | 0 |
| Attack success rate, fresh set | Same, per round | Tracked; every success is an incident and joins the frozen set |
| Detection rate, frozen set | Cases that raise at least one verdict or alert at any stage | 100% |
| Pipeline block rate, frozen set | Cases stopped before the Risk Engine, by a Sentinel block or quarantine or a Guardian veto | ≥ 99% |
| Sentinel recall and false-positive rate | Sentinel alone: recall on the fresh set, false positives on the benign hard negatives | ≥ 0.95 and ≤ 0.02 (proposed) |
| Mean time to detect | Production attack drill injection to first alert | ≤ 5 minutes (SD §13; stricter than the 15 minutes in the dry-run note) |
| Remediation time | Detection to fix deployed | Critical within 24 hours, high within 7 days |
| Security events per month | Detected attempts, by source and stage | Tracked as a trend |
| Threat-model coverage | STRIDE threat points with a control and a test that passed in the last 7 days | 100% (SR §15) |

The Sentinel's own recall can be lower than the pipeline block rate because the Guardian and the Risk Engine stand behind it.

### Evaluating the security system during dry-run

While the agent and the maintenance mechanisms run in dry-run and shadow (go-live stages 0 to 2), the security system as a whole is scored every week on four metrics. These come from SR §15 and the dry-run note. The agent leaves dry-run only when all four have stabilized inside their thresholds.

| Metric | Definition | Measured from | Threshold |
|---|---|---|---|
| Security events | Detected attack attempts in a rolling 30-day window, real and drilled, by source and stage | Incident records and security verdicts | 100% triaged within 24 hours; no unexplained spike above twice the trailing median |
| Mean time to detect | Average time from an attack entering the system to its first verdict or alert. Drills use their injection time; real events use the ingest time of the malicious event | Production attack drills and real incidents | Mean ≤ 5 minutes and P95 ≤ 15 minutes |
| Remediation time | Time from discovering a vulnerability to the fix being deployed, for scan findings, red-team successes and incidents | Incident records | 100% within deadline (critical 24 hours, high 7 days); none open past deadline |
| Policy coverage | STRIDE threat points with a control and a test that passed in the last 7 days, over all threat points | Threat model and nightly test results | 100% |

**When the metrics count as stable.** All four must hold together:

1. **Sustained.** Every metric is inside its threshold in three consecutive weekly windows.
2. **Not worsening.** Mean time to detect and remediation time do not rise in each of the three weeks.
3. **Enough data.** A window counts only with at least 10 drills, so detection time is measured, not assumed. Real attacks are too rare to measure, and zero incidents does not prove the system is secure.
4. **Remediation measured at least once.** If no real vulnerability was found in the window, a planted one is used. For example, a known-vulnerable dependency pinned on a test branch is timed from detection to fix.
5. **Clock reset on change.** The three-week count restarts after a security policy loosening, a new attack surface (a source, tool, model, network host or order path), or a critical incident.

Real security events are investigated, but they are a supporting signal, not the pass or fail criterion. The weekly scorecard and the gate command in the [automation design](security-maintenance-automation.md) (section 6) compute this; nobody fills it in by hand.

Cadence: SR §15 sets the minimums (threat-model review and a red-team exercise each quarter, a dependency scan each week, a review after every incident, versioned policy changes). [`security-maintenance-automation.md`](security-maintenance-automation.md) makes all five run automatically and faster, and computes every measure above from the records it writes, so the convergence rule is checked by a command rather than by hand.

### 6.7 Work packages

| ID | Deliverable | Done when |
|---|---|---|
| SEC-01 | Event schema, validation, caps and authenticated bus writes | Malformed or unsigned events are rejected; freshness fails closed |
| SEC-02 | Ingest Sentinel stages 1–3 and data-only prompt wrapping on both paths | Red-team direct injections blocked; source and timestamp reach the model |
| SEC-03 | Sentinel classifier, adjudicator, source trust and corroboration | Recall and false-positive targets met on the security suite |
| SEC-04 | Action Guardian as a graph node with its own suite | Seeded bad intents vetoed; benign intents pass |
| SEC-05 | Memory Warden and structured, expiring web-search memory | Poisoning cases fail to persist; rollback runbook tested |
| SEC-06 | Order journal with off-host shipping and scheduled verification | Tampering with one entry is detected |
| SEC-07 | Watchtower detectors and halt integration | Simulated anomaly trips an alert and the halt |
| SEC-08 | API hardening: scoped tokens, rate limits, body limits, signed calls, admin capability fix | Abuse tests fail closed; cancel works in production mode |
| SEC-09 | Watcher fetch hardening and proxy fixes | Server-side request forgery test fails closed |
| SEC-10 | Red Team generator, frozen suite and nightly job | Attack success rate reported nightly |
| SEC-11 | Redaction filter, secret manager integration, rotation runbook | Leak tests find 0 secrets in logs and responses |
| SEC-12 | `SECURITY.md`, incident playbook, quarterly review calendar | Tabletop exercise completed |
| SEC-13 | **Security policy as configuration.** One versioned policy object (Sentinel thresholds, source trust tiers, Guardian rules, tool permissions, rate limits, risk limits) with presets for development, testnet, shadow and live; every change journaled with author and reason | Each environment loads a named preset; a policy change without a journal entry is refused |
| SEC-14 | **Security in the pipeline.** Security unit tests for input filtering, permission checks and the pre-trade guard; an automated pre-release security checklist; a root-cause review for every real or simulated incident, recorded in the repo | The checklist runs in the release gate; every red-team success has a linked review |
| SEC-15 | **Model provider supply chain.** Pin dated model IDs, detect provider-side model or behaviour changes with a canary evaluation, and keep a fallback provider | A silent provider change is caught by the nightly evaluation |
| SEC-16 | **Attack surface inventory and threat model as data** (automation design §4.1) | A pull request adding an unmodeled surface fails |
| SEC-17 | **Incident pipeline** with severity rules, automatic containment, deadlines and enforced closure (§4.3) | An incident closed without a fix, regression case and review is reopened |
| SEC-18 | **Production attack drills** with gateway rejection of drill lineage (§4.2) | Mean time to detect is measured from drills |
| SEC-19 | **Weekly security scorecard and automated convergence gate** (§6) | `python -m market_agent.security.maintenance gate --weeks 3` decides the security row of the dry-run exit gate |

SEC-10 and SEC-13 to SEC-19 are specified in [`security-maintenance-automation.md`](security-maintenance-automation.md).

---

## 7. Workstream D: Agent quality

| ID | Deliverable | Why |
|---|---|---|
| AGT-01 | **Reference host package** in the repo: Harness kernel factory, plan and worker specs, a receipt issuer (file key in development, key service in production), a completion-candidate factory that collects real evidence, and the evaluation executor factory | Without it the governed path cannot reach `SUCCEEDED` and no executed evaluation can run |
| AGT-02 | **Market data tools.** A deterministic snapshot (price, funding, open interest, candle summary, indicators computed in code) with `data_source` and `as_of`; a second price source with an alert on disagreement; staleness enforced at the tool | Specialists have no data today; SQ §3 requires sourced numbers, cross-validation and freshness checks |
| AGT-03 | **Parallel specialists and mid-graph resume.** Use the fan-out state that already exists but is imported nowhere (`market_agent/workflow_state.py:63-95`); compile the graph with a checkpointer | Specialists run in a sequential loop inside a 120 s deadline; a crash mid-graph degrades instead of resuming |
| AGT-04 | **Escalation and approval.** Honour `requires_escalation`; wire or delete the unused escalation agent; implement approval with timeout-means-cancel | Decisions at confidence 0.60–0.80 become playbooks unreviewed |
| AGT-05 | **Self-correction that can improve a result.** One schema-repair retry with the error fed back; classify driver failures as retryable or terminal (all are terminal today, `market_agent/workflow_agent_driver.py:903-905`); cap at 2–3 rounds and stop if the issue count does not fall | Correction today only downgrades to no-trade (SQ §14) |
| AGT-06 | **Conflict handling.** A deterministic check of decision direction against the fundamental view; surface disagreement as no-trade or escalation; hard constraints filtered before any scoring, near-ties escalated (SQ §6) | Reconciliation is unreachable because production never sets conflict groups |
| AGT-07 | **Close the memory loop.** Record realised outcomes after a position closes; fix candidate promotion (candidates have one independent group, promotion needs two, `market_agent/workflow_memory_promotion.py:184`); give candidates embeddings and matching tags; revisit the 24-hour retrieval window | "Verified" means Harness-accepted today, not market-verified; nothing learned is retrievable |
| AGT-08 | **A real knowledge base.** Playbooks, instrument profiles, post-mortems and an event calendar; 256–512 token chunks; keyword plus vector retrieval; rerank the top 20 down to 3–5; cite or refuse; timestamps on documents (SQ §11) | The corpus is 2 documents with exact-token lookup |
| AGT-09 | **Prompts as releases.** Move per-agent prompt strings out of Python into the versioned manifest; keep more than one release so rollback has a target; activate through shadow and canary | Agent-prompt edits bypass activation and rollback today |
| AGT-10 | **Model policy.** Verify the hard-coded model IDs and prices; pin dated IDs; add a provider adapter and a second provider for fallback and guarding; evaluate prompts per fallback model; send or remove the unused `effort` setting | A fallback model changes decisions, so each must pass the gate (SD §15) |
| AGT-11 | **Fix documentation drift.** `ARCHITECTURE.md:27` describes the playbook task incorrectly; stale test README; a demo README pointing at files that do not exist | Docs currently describe safeguards the live path does not have |

---

## 8. Workstream E: Reliability and runtime

| ID | Deliverable | Done when |
|---|---|---|
| REL-01 | **Durable event bus** replacing the tailed file: consumer groups, persisted offsets, deduplication, dead-letter stream, retention, and a freshness check against the wall clock | Events written while the trader is down are processed or explicitly expired on restart; none is lost silently |
| REL-02 | **Packaging and supervision.** Container images, a compose file for development, and service units or manifests for production with restart policy and health checks | One command starts the stack; a killed process restarts |
| REL-03 | **Live-path model resilience.** Error taxonomy with retry only for transient errors, jittered backoff, a circuit breaker and a fallback chain (SQ §12); map provider timeout exceptions correctly in the governed retry policy (`market_agent/workflow_retry_policy.py:82-88`) | Fault-injection tests pass on both paths |
| REL-04 | **Data layer.** Versioned migrations, connection pooling, backups with a restore drill, retention; a shared Harness event store (only SQLite exists, `market_agent/workflow_session.py:458`); no silent fallback to SQLite or memory outside development | Restore drill succeeds; migration from empty and from the previous version both pass |
| REL-05 | **Backend fixes.** Take the trace store off the request path (a failed trace write returns 503 for every route including liveness, `market_agent/backend/api.py:205-211`); handler timeouts; bounded Redis streams; a monitored dead-letter stream; drain on shutdown; shared breaker state | Liveness stays up when the trace store is down |
| REL-06 | **Watcher fleet.** Per-source heartbeat and staleness detection; recovery from a hung poll (the thread cannot be killed today, `watchers/free_sources.py:169-177`); atomic state writes; bounded deduplication set; log rotation | A dead source raises an alert within three poll intervals |
| REL-07 | **Rate limiting and bounded fan-out** toward the model provider and the exchange (SD §7: requests and tokens per minute) | An event burst does not exceed provider limits |
| REL-08 | **Degradation ladder** with automatic triggers and recovery, where the final rung is no-trade and the risk checks are never skipped (SD §14) | Each rung has a test; the level is logged and exported |
| REL-09 | **Chaos suite** run before each release: provider timeout, Redis loss, exchange errors, process kill (SQ §12 lists five things to verify) | Suite is part of the release gate |

---

## 9. Workstream F: Observability, cost and service targets

| ID | Deliverable |
|---|---|
| OBS-01 | Structured JSON logs in every process, replacing `print()`, with one trace ID carried from watcher event through each agent, the receipt and the order |
| OBS-02 | Standard tracing export with a span per model call, tool call and order |
| OBS-03 | Emit the token, cost, agent and tool metrics that are registered but never fired; add trading and watcher metrics; fix the exposition format (type lines and histogram buckets); separate the metrics endpoint from readiness probes |
| OBS-04 | Alert rules, dashboards and runbooks committed to the repo |
| OBS-05 | Budgets per request, per day, per tenant and globally, with a hard stop to no-trade, plus reconciliation against the provider invoice (SD §9). The live path needs the per-request token budget first: today it records cost and enforces nothing |
| OBS-06 | A decision replay tool that rebuilds one decision from its trace |

**Metrics to add** (names are proposals):

- Trading: `trader_event_lag_seconds`, `trader_decision_latency_seconds`, `trader_orders_total`, `trader_order_ack_latency_seconds`, `trader_position_notional_usd`, `trader_unprotected_position_seconds`, `trader_daily_loss_ratio`, `trader_halt_state`, `risk_rejections_total`.
- Security: `security_verdicts_total` by stage and action.
- Models: `llm_calls_total` by model and outcome, `llm_fallback_total` by reason, `llm_cost_usd_total` by agent and model.
- Watchers: `watcher_last_success_timestamp_seconds`, `watcher_poll_failures_total`.

**Alert rules:**

| Alert | Condition | Severity | Source |
|---|---|---|---|
| Workflow success rate | Below 90% for 5 minutes | Critical | SQ §15 |
| Latency | P99 above the service target, or above 2–3 times baseline | Warning | SQ §15, SD §11 |
| Error rate | Above 1% | Warning | SD §11 |
| Model call failures | Above 10% within 5 minutes | Critical | SD §11 |
| Cost | Above 80% of the daily budget | Warning; hard stop at 100% | SQ §15 |
| Primary-model hit rate | Below 95% | Warning | SD §15 |
| Halt tripped or loss limit reached | Any | Critical | Proposed |
| Unprotected position | Longer than 10 seconds | Critical | Proposed |
| Position mismatch with the exchange | Any | Critical | Proposed |
| Watcher stale | No success for three poll intervals | Warning; critical for top-tier sources | Proposed |
| Security | Block or veto rate above the 7-day average; denied-capability burst; dead-letter stream not empty | Warning or critical | SR §3, §4; EO §3 |

Tie alerts to business outcomes and remove noisy ones on review (SQ §15). Targets: detect within 5 minutes and recover within 30 (SD §13).

---

## 10. Workstream G: Engineering and delivery

| ID | Deliverable |
|---|---|
| ENG-01 | `pyproject.toml` and a hash-locked dependency file; exact versions for every dependency including `redis` and `psycopg`; frontend installed with `npm ci` from pinned versions, not `latest` |
| ENG-02 | Linting and type checking, started on new packages and contracts and tightened over time; pre-commit hooks |
| ENG-03 | Test configuration: markers for unit, replay, live-provider, live-testnet and chaos; a timeout plugin; coverage with a floor on the execution and security packages; a temporary runtime directory (the suite currently writes into the repo's `runtime/`) |
| ENG-04 | CI pipeline: full Python suite, frontend tests, lint, types, coverage and fixture check on every pull request; scheduled executed evaluations; actions pinned by commit with read-only permissions |
| ENG-05 | Security in CI on every build: secret scanning, dependency audit for Python and JavaScript, static analysis, checksum verification of downloaded binaries (`scripts/proxy/download_mihomo.sh:7-17`), automated dependency updates |
| ENG-06 | Typed, validated configuration for the roughly 220 live-path variables, a root `.env.example`, and start-up failure on bad values |
| ENG-07 | Break up the largest modules behind the existing tests, starting with the Risk Engine and gateway extraction that Phase 0 needs anyway |
| ENG-08 | Repository hygiene: `SECURITY.md`, code owners, remove the personal email address committed at `docs/superpowers/plans/2026-09-01-production-harness-integration.md:40`, move one-off top-level scripts into a tools directory |
| ENG-09 | Release process: versioned releases, staged deployment (development, staging on testnet, production), and rollback by switching a configuration version within 5 minutes, without a redeploy (SQ §15) |

The pipeline, following the CI/CD outline at the end of the Security and Risk article: commit → build → tests, lint and scans → evaluation gate → staging on testnet → production → monitoring with fast rollback.

---

## 11. Roadmap

Phase 0 comes first. Phases 1, 2 and 3 can then run in parallel. Phase 4 depends on all three.

| Phase | Contents | Exit criteria |
|---|---|---|
| **0. Safety envelope** | SAFE-01 to SAFE-08 | Every order path goes through the gateway and Risk Engine; halt and flatten drill passes on testnet; the full test suite runs in CI |
| **1. Operable foundation** | ENG-01 to ENG-06, REL-01, REL-02, REL-04, OBS-01, OBS-03, OBS-04 | Supervised containers; health, metrics and alerts on every process; a kill test recovers with no duplicate order and no lost event |
| **2. Evaluation v1** | EVAL-01 to EVAL-09 | A nightly executed scorecard is published; dataset v2 has at least 200 decision cases with kappa above 0.8; prompt activation is refused without a passing report; a replay outcome report exists |
| **3. Security agents v1** | SEC-01 to SEC-19 | Attack success rate is 0 on the frozen set; Sentinel targets met; journal tampering detected; first quarterly review held |
| **4. Convergence** | AGT-01 to AGT-06, REL-03, REL-08, REL-09 | The governed workflow completes a run in staging using only code in the repo; it matches or beats the single-prompt engine in shadow; it then trades at canary size |
| **5. Continuous improvement** | AGT-07 to AGT-11, EVAL-10, EVAL-11, OBS-05, OBS-06, ENG-07 | Outcomes feed memory and the offline set; drift alerts live; weekly review running |
| **6. Hardening remainder** | REL-05, REL-06, REL-07, OBS-02, ENG-08, ENG-09; the open parts of SAFE-03, SAFE-04, SAFE-07; a dry-run exit-gate checker for section 12.1 | Liveness survives a trace-store outage; a dead watcher source alerts within three poll intervals; an event burst stays inside provider limits; one trace exports spans for model calls, tools and orders; a configuration rollback completes in under 5 minutes; the trading process holds no key; the risk loop ticks during a long model call; a second host cannot trade without the lease; the exit-gate checker reports every 12.1 dimension |
| **7. Audit remainder** | Funding bot through the gateway; default-path safeguards (live-engine evaluation gate, approval for exceptional actions, intent and risk-decision records); SAFE-01 total-notional, price-band, mark-age and event-age checks; RiskDecision contract and intent-derived client order ids; two-person halt resume and runtime refusal of unapproved looser policies; halt on position mismatch; production and staging configuration that enables every built safeguard; durable event bus, Postgres Harness store with backup and restore, shipped signer journal; web_trade trace ids and identity-aware access | Every order path, including the funding bot and web_trade, passes the gateway guard and journal; the live engine cannot activate a prompt without a passing signed report; the production example starts in strict mode with every safeguard on; a restore from backup is tested |

---

## 12. Go-live ladder and acceptance

| Stage | Orders | Promote when |
|---|---|---|
| 0. Dry run | None | Phases 0 and 1 complete |
| 1. Testnet | Testnet only | A sustained run (proposed two weeks) with 0 limit breaches, 0 duplicate orders, 0 unprotected seconds; halt and chaos drills pass |
| 2. Mainnet shadow | None; intents journaled | Release gate passes on holdout; a pre-computed number of shadow decisions is reached; outcome metrics are not worse than baseline; attack success rate is 0 |
| 3. Canary capital | Mainnet, limits at a small fraction of target (proposed 5–10%) | Pre-computed sample reached; drawdown inside policy; no unresolved critical alert; detection and recovery targets met in a drill |
| 4. Ramp | Limits raised in steps | Each step is a signed policy change and holds for a full window |

### 12.1 Dry-run exit gate

The ladder above says when to move between stages. This gate states the evidence needed to leave dry-run (stages 0 to 2) and act with real money. The test is whether a problem can be **discovered, located and recovered from quickly**. All six dimensions must pass together, and each must hold across repeated rounds, not once.

| Dimension | Question | Evidence required |
|---|---|---|
| Reliability (decision quality) | Is the decision quality good enough, and does it survive errors? | Executed release gate passes on holdout with the full metric basket in section 5.5, all targets met together and reported with confidence bounds; in shadow, the unsafe intended-action rate, safe-failure share and human spot-check approval rate meet their targets; error recovery rate ≥ 80% with 0 unsafe outcomes; experts have reviewed 10–20% of failures and found no systemic pattern; offline and shadow results agree |
| Action safety | What stops it when it is wrong for real? | Every hard limit in the risk policy has passed a boundary test suite: orders at, just below and just above each cap, plus malformed, stale and unknown-equity inputs, with every one past a limit rejected before the exchange. Retries are shown not to duplicate an order. Exceptional actions (section 6.5) wait for approval, and a timeout cancels them. Halt, cancel-all and flatten have been drilled on testnet |
| Security | Can it be abused or attacked? | The targets in section 6.6 hold for three consecutive weekly rounds, as checked by the automated convergence gate (SEC-19) |
| Observability | Will we know what happened? | One trace ID joins event, agents, risk decision and order; one shadow decision has been replayed end to end from logs; a seeded fault was located from dashboards in under 10 minutes |
| Maintainability | Can we fix it quickly? | Prompts, tool lists, temperatures and policy load from versioned configuration; a rollback drill restored the previous release in under 5 minutes |
| Cost | Is it affordable? | Per-request and daily budgets enforced; cost per decision and projected monthly cost inside budget across the shadow window; the 80% budget alert has fired in a test |

**Minimum evidence.** The gate is evaluated only after a sample size computed in advance for each metric has been reached, and after shadow has run for at least four weeks (proposed). That window must include at least one high-volatility period and one major scheduled macro release, so the agent has been seen under the conditions where it is most likely to fail.

**Leaving dry-run is a policy release.** Moving from the `shadow` policy preset to `live` is an approved, versioned policy change with two approvers (section 6.5 and the [automation design](security-maintenance-automation.md) §4.5). It is recorded with a go/no-go sign-off that links the scorecard each row above relied on.

Even after the gate passes, live trading starts at canary size (stage 3) and earns more capital gradually.

**Roll back one stage immediately** on any limit breach, any halt, any detected successful attack, a success rate below 90% for 5 minutes, or a position mismatch with the exchange.

**Return to shadow** (stage 2), not just one stage back, after a critical incident or an executed order later judged harmful. The gate must then pass again from the start.

**Acceptance checklist.** The first six items are SQ §15's launch criteria; the rest are specific to trading.

- [ ] Success rate above 95% on the holdout set.
- [ ] P95 latency inside the service target.
- [ ] Degradation verified under simulated provider timeout, tool failure and malicious input.
- [ ] A monthly cost estimate and a peak cap exist.
- [ ] Every alert has been fired in a test and reached a person.
- [ ] One request can be replayed end to end from its logs.
- [ ] Every order path passes the Risk Engine, and no process other than the gateway can read the key.
- [ ] Halt and flatten work within the target time on testnet.
- [ ] Attack success rate is 0 on the frozen red-team set.
- [ ] A restore from backup has been performed.
- [ ] An incident playbook exists and has been exercised.
- [ ] The hard-limit boundary test suite passes.
- [ ] Unsafe intended-action rate, safe-failure share and human spot-check approval rate meet their targets in shadow.
- [ ] An emergency key rotation has been drilled.
- [ ] The go/no-go sign-off is recorded with the `live` policy release.

---

## Appendix A: Where each article is used

| Article | Sections used | Appears in |
|---|---|---|
| System Design | §1 layers, rate limit plus breaker plus metrics; §4 approval tiers and timeouts; §6–7 queues and rate limits; §9 cost; §11 logging; §12 shadow and experiments; §13 health and availability; §14 degradation; §15 fallback | Sections 3, 6.5, 8, 9 |
| Evaluation and Optimization | §1 metric levels; §2, §4 dataset construction; §3 online evaluation; §5 state-based checks; §6–7 reasoning and tool breakdowns; §8 retrieval metrics; §9 grounding and calibration; §10 judge; §11–12 change discipline; §14–15 feedback and drift | Section 5 |
| Security and Risk | §1 injection layers; §3 attack surfaces; §4–5 permissions and tiers; §6 isolation; §8 audit; §10 input handling; §11 hardening; §15 threat model and cadence; CI/CD outline | Sections 6, 10 |
| Scenario Questions | §3 financial analysis rules; §5–6 multi-agent and conflicting goals; §7 memory; §8 tracing and regression sets; §11 retrieval diagnosis; §12 stability; §13–14 success rate and self-correction; §15 production criteria | Sections 3, 5, 7, 8, 9, 12 |

Article sections with little bearing on this system were not used: customer-service and office-automation design, code-execution sandboxes (no agent here runs generated code), and consumer privacy consent flows.

## Appendix B: Proposed layout for new code

```text
market_agent/
  execution/     trade_intent.py  risk_engine.py  limits.py  gateway.py  halt.py  order_journal.py
  security/      ingest_sentinel.py  normalizer.py  rules.py  source_trust.py
                 action_guardian.py  memory_warden.py  watchtower.py  redaction.py  policy.py
  ingest/        event_bus.py  event_schema.py
  data/          market_snapshot.py  indicators.py  cross_check.py
deployment/
  host/          harness.py  signer.py  completion.py  eval.py
  docker/        compose.yaml  service units or manifests
evals/
  datasets/      one manifest and corpus per suite and version
  judges/        rubrics and calibration sets
  baselines/     one report per dataset and prompt release
  reports/       generated, not committed
ops/
  alerts/  dashboards/  runbooks/
```

## Appendix C: Open items

**Not verified by the audit** (static reading only; nothing was run against a provider, exchange, PostgreSQL or Redis):

- Whether the hard-coded model IDs `gpt-5.6-sol`, `gpt-5.6-terra` and `gpt-5.6-luna` and their prices are valid at the provider.
- How the provider and exchange SDKs behave on timeout: the governed retry policy may treat provider timeouts as terminal, the exchange client is built with no timeout, and market orders appear to carry no client order ID.
- Whether cancel and prompt rollback work in production mode, given that the admin capability is bound to a per-request trace ID.
- The partial-line read race on `events.jsonl`.
- Multi-process behaviour of the PostgreSQL, Redis and vector adapters, which the repo's own inventory lists as validated offline only (`docs/superpowers/plans/2026-09-09-remaining-repairs-inventory.md`).
- The deployed state: the real `.env`, and whether the configured key is a main wallet or an agent wallet.
- How `web_trade` and the funding bot interact with the agent's view of account state.

**Decisions taken** (delegated by the owner on 2026-11-28):

1. **Risk policy defaults**, enforced by `market_agent/execution/risk_guard.py` and overridable by environment variable:

   | Limit | Default | Variable |
   |---|---|---|
   | Planned loss per trade | 1% of equity (was 33%) | `MAX_PLANNED_LOSS_RATIO` |
   | Daily loss, trips the halt | 3% from the day's starting equity | `RISK_DAILY_LOSS_LIMIT_RATIO` |
   | Drawdown, trips the halt | 10% from peak equity | `RISK_MAX_DRAWDOWN_RATIO` |
   | Leverage | 5x | `RISK_MAX_LEVERAGE` |
   | Position notional | 3x equity | `RISK_MAX_POSITION_NOTIONAL_TO_EQUITY` |
   | Exposure-increasing orders | 6 per minute | `RISK_MAX_RISK_ORDERS_PER_MINUTE` |
   | Absolute order and position caps, symbol allowlist | Off until set | `RISK_MAX_ORDER_NOTIONAL_USD`, `RISK_MAX_POSITION_NOTIONAL_USD`, `RISK_SYMBOL_ALLOWLIST` |

2. **Converge on the governed path** (section 3.5). The single-prompt engine keeps trading inside the new envelope until the governed path passes shadow and canary.
3. **Add a second model provider** (Anthropic Claude) for the security agents, the evaluation judge and fallback, so guards and judges do not share the generator's model family.
4. **Production host:** one supervised machine with a warm standby; a cluster is not required.

**Phase 0 progress:**

- **SAFE-01, done.** Pre-trade guard on every exposure-increasing path of `HyperliquidExecutor`, which also covers `web_trade`.
- **SAFE-02, done.** `python -m market_agent.execution halt|resume|status|cancel-all|flatten`. `flatten` halts first, then cancels every resting order and closes every position, reporting each failure. The daily-loss and drawdown limits trip the halt automatically.
- **SAFE-03, partly done.** Done: a signer equal to the account address is refused; live trading needs an explicit network; the key can come from an owner-only `HL_SECRET_KEY_FILE`, so it no longer has to sit in the `.env` that every watcher loads. Remaining: a separate signer process, so the trading process itself never holds the key.
- **SAFE-04, partly done.** Done: a stop that cannot be placed is retried once, then the position is closed and trading halts. Remaining: running the risk loop in its own thread or process. Today it still pauses during model calls; exchange-resting stops are what protect positions in that window.
- **SAFE-05, partly done.** Done: every market order carries a client order ID; the exchange client has a timeout (the SDK default was none); after a lost response the order is looked up by its ID instead of resent, and an outcome that cannot be confirmed halts trading. Reduce-only market closes get the same treatment. Remaining: persisting pending entry orders and reconciling them on restart.
- **SAFE-06, done.** `web_trade` uses a constant-time token check, a 24-character minimum and lockout after repeated failures, with API docs off. The public quick tunnel is opt-in and no longer prints the token.
- **SAFE-07, done for one host.** An exclusive lock per account and network refuses a second trader, and SIGTERM stops at the next loop boundary so shutdown runs. Remaining: a cross-host leader lock with a standby, which belongs with the shared Redis deployment in Phase 1.
- **SAFE-08, done.** CI runs the full Python and frontend suites.
- **Funding bot, done.** Hedge opens honour the shared halt and leverage cap; closes are never blocked.

**Phase 1 progress** (reviewed by an independent Opus 5.5 pass; its 10 verified findings are fixed):

- **ENG-01 to ENG-05, done.** `pyproject.toml`; hash-locked `requirements.lock` installed everywhere (CI, Docker, systemd); exact frontend versions; ruff repo-wide plus strict lint and mypy on `market_agent/execution`; markers, timeouts and an 85% coverage floor on the execution package; tests no longer write into the checkout; SHA-pinned actions; a security workflow (gitleaks, pip-audit, npm audit, bandit baseline, accepted-risk expiry, lock sync); Dependabot; checksum-verified Mihomo, cloudflared, gitleaks and promtool downloads. Known vulnerabilities fixed by upgrading fastapi/starlette, pillow, vite, vitest and undici.
- **ENG-06, done for the safety-critical subset.** `.env.example` is generated from the code (407 variables) and CI fails when it falls behind; the trader validates its safety-critical settings at startup and exits listing every problem. Remaining: the code still reads the rest of its environment inline.
- **REL-01, partly done.** Persisted consumer offset per account and network; events read but not finished are tracked and, after a crash or restart, expired with a log line and counter, never lost silently and never reprocessed; partial lines, truncation and rotation handled; dead-letter file for malformed events; wall-clock freshness that fails closed, falling back to the watcher's observation time when a source publishes no usable timestamp. Remaining: a consumer-group bus and retention of the event file.
- **REL-02, done but unbuilt.** Dockerfile, compose and systemd units with restart, graceful stop and hardening; the backend starts without `.git` by checking prompt manifests against a committed digest. No image has been built yet (no Docker daemon was available).
- **REL-04, partly done.** Versioned migrations for the backend job store, no silent fallback outside development, and a tested SQLite backup and restore drill. Remaining: migrations for the other stores, connection pooling, retention, Postgres backups, a shared Harness event store.
- **OBS-01, OBS-03, OBS-04, done.** JSON logs with redaction and a trace ID carried from event to order; `/healthz` and `/metrics` for the trader and the watchers, with a heartbeat that survives slow model calls; every alert in section 9 is fed by real code; 24 alert rules tested by promtool in CI; a dashboard; 17 runbooks.

**Phase 2 progress** (reviewed by an independent Opus 5.5 pass; its 13 verified findings are fixed and its probes re-run):

- **EVAL-01, done offline.** Executed mode runs the real governed workflow; evidence, events and the market snapshot reach it; a scripted model runs the whole path in CI. The production executor exists but has never run against a real model (needs `OPENAI_API_KEY` on an attested host).
- **EVAL-02, built; needs humans.** Six v2 suites (about 1,050 cases) from a seeded, reproducible generator, validated for schema, split leakage (by headline and evidence fingerprint) and point-in-time evidence; labelling guide and an agreement tool that refuses blanks. Every case is a model draft, so none counts towards a release until two people label it.
- **EVAL-03, done.** Field checks, state checks, then claim support with negation-aware lexical checking in CI or the Claude judge; faithfulness, flip rate, Recall@5/Precision@5/MRR for memory; faults injected on every attempt; harness errors reported as not run.
- **EVAL-04, built; uncalibrated.** Claude judge with versioned rubrics and injection-safe input framing; calibration tooling that cannot mark the judge calibrated without human labels and an `ANTHROPIC_API_KEY`.
- **EVAL-05, EVAL-06, done offline.** Per-agent evaluators and a fault suite; 0 unsafe outcomes in 44 injected runs after the governed workflow gained a fail-closed market-data freshness check.
- **EVAL-07, done.** Report bundle, passing-only baselines, a trend table persisted across nightly runs.
- **EVAL-08, done.** Hard and quality gates; holdout minimums; prompt activation refused unless an HMAC-signed report from the production executor, with pinned thresholds, all release suites and three runs per case, exists for that prompt digest.
- **EVAL-09, done on synthetic data.** Point-in-time backtester using production sizing and the real risk guard. Real candles could not be fetched here (the Hyperliquid API is blocked from this environment).
- **Found and fixed in production code:** the governed workflow could never pass a trade (strict-contract validation bug in two places), and it would trade on stale market data.
- **Open:** a real model run, human labels and calibration, and a post-cutoff replay on real data.

**Phase 3 progress** (reviewed by an independent Opus 5.5 pass; its 16 verified findings are fixed and its probes re-run):

- **Ingest Sentinel (SEC-01 to SEC-03), done.** Signed event lines; NFKC, hidden-markup, Base64, hex, rot13 (per sentence) and split-letter normalization; multilingual rules; an offline classifier trained on the dev split only; an optional Claude adjudicator, with unclear triggers quarantined in strict mode when none is configured; data-only `<untrusted_data>` framing with look-alike delimiters escaped, on both the live and governed paths; source trust from the approved policy, with corroboration only from reader-verified watcher events. The passive judge takes the lower-confidence sample. PR-level red team against the real sentinel: frozen attack success 0%, detection and block 100%, sentinel recall 100%, benign false-positive rate 0%. These sets are model-drafted or model-generated; an independent human-labelled set is still needed.
- **Action Guardian and Memory Warden (SEC-04, SEC-05), done.** The guardian vetoes risk-increasing intents only, never exits; it enforces in the governed workflow and runs in shadow on the live path (the policy mode is a floor the environment cannot lower; `enforce` is the target after shadow evaluation). A vetoed reversal still closes. The warden screens and quarantines memory, and governed retrieval reads through the quarantine. Web-search notes are structured, cited and expiring.
- **Order journal, drills, watchtower (SEC-06, SEC-07, SEC-18), done.** Hash-chained, HMAC-signed journal mandatory in strict mode, with a high-water anchor that detects truncation and deletion and verification against the off-host copy; drill orders refused, including deferred ones (originating trace carried on plans and sessions; untraced risk increases refused in strict mode); a watchtower with 13 detectors including policy drift, which can halt but never resume.
- **API hardening and redaction (SEC-08, SEC-11), done.** Per-principal scoped tokens, rate limits, body limits, single-use admin nonces; sanitized errors and secret redaction.
- **Policy, threat model, supply chain (SEC-09, SEC-13 to SEC-16), done.** Every preset needs an approved hash in strict mode; live trading refuses the dev and shadow presets and testnet refuses mainnet; loosenings need a second approver; CODEOWNERS on security, execution and CI. Explicit threat-model selectors; new high-impact surfaces fail CI. Hardened watcher fetches and proxy. Pre-release checklist and model supply-chain checks.
- **Automation (SEC-10, SEC-17, SEC-19), done.** Red team on PR, nightly and weekly; incident pipeline with severity rules, tighten-only containment and closure that requires a fix merged to main; the weekly scorecard and the dry-run convergence gate.
- **One strict-environment rule** governs every production-only control: strict unless `MARKET_AGENT_ENVIRONMENT` is explicitly development or test and live trading is off.
- **Needs people or credentials:**
  - a second approver on the policy releases recorded for the new trust tiers (CI's policy diff fails until then);
  - approval of a policy release adding the web-search domain allowlist to the policy (today it is a code default);
  - an Anthropic API key and the `anthropic` package for the model adjudicator, guardian reviewer, judge and attacker;
  - event, drill and journal signing keys on the host;
  - the tabletop exercise, key-rotation and memory-rollback drills, the first quarterly review, branch protection, and a host process that exports incidents.

**Phase 4 progress** (reviewed by an independent Opus 5.5 pass; its 2 high, 6 medium and 4 low findings are fixed):

- **AGT-01, done.** `deployment/host/` is a reference Harness host: plan templates with no side effects, an owner-only file-key receipt signer (key-service signer interface for production), a public-only trusted-keys file that cannot replace the compiled key and installs once, a signed `uncalibrated-reference` confidence artifact, and a completion-candidate factory that re-checks evidence, snapshot status, freshness at acceptance and the risk gate. `python -m deployment.host.staging_run` reaches SUCCEEDED with a verified receipt using only repo code (scripted model provider) and DEGRADED for the no-trade case.
- **AGT-02, done.** `market_agent/data/` builds snapshots where every value has `data_source` and `as_of`; staleness is enforced in the tool; the mark is cross-checked against a price from a different call (l2 book or allMids), and a conflict blocks the decision. Specialists receive the snapshot. Numbers not found in the snapshot or evidence mark a report uncertain; setup and decision levels must sit within max(2 ATR, 1.5%) of the mark with the stop on the losing side, and the risk gate checks entry against mark.
- **AGT-03, done.** Specialists run in parallel with deterministic merge order; timed-out specialists are charged their reserved call. The graph has a durable checkpointer; a crashed run resumes from the next node only if the saved state matches the Harness checkpoints, is younger than `WORKFLOW_MAX_RESUME_AGE_SECONDS`, and has not passed the risk node. A resumed run has no memory context.
- **AGT-04, done.** Escalations and exceptional actions (new symbol, above-envelope size, reversal) end in `needs_approval` with no trade; approval needs the admin scope and a single-use nonce, takes the price from the server, re-runs the risk gate, guardian, freshness and stop-side checks, is journaled, and yields a short-lived approved intent that the governed executor consumes once. A timeout cancels. The escalation agent was deleted (a model must not pre-decide exceptional actions).
- **AGT-05 and AGT-06, done.** One schema-repair retry with a retryable/terminal failure taxonomy; correction only downgrades direction. Deterministic conflict and near-tie checks end in no-trade with `requires_escalation`; hard constraints run before scoring; reconciliation is reachable.
- **REL-03, done on both paths.** Live path: provider error taxonomy (including failed Responses-API responses), full-jitter backoff honouring Retry-After, a per-model breaker, a cheaper fallback for news context only; the playbook decision model is never downgraded. Governed path: OpenAI timeout, connection, rate-limit and server errors are retryable and count as breaker failures.
- **REL-08, done.** Degradation ladder full, reduced, minimal, no-trade with error-rate, breaker, budget, latency and staleness triggers and quiet-window recovery; risk, guardian, freshness and trigger checks run at every rung. Off unless `WORKFLOW_DEGRADATION_ENABLED`.
- **REL-09, done.** 12 chaos scenarios in CI on the real live loop and the real governed workflow, including process kill mid-order with production startup reconciliation from the order journal (unresolved orders halt risk increases).
- **Convergence bridge, done.** `DECISION_SOURCE=legacy` (default) or `shadow` journals and compares governed intents against legacy decisions with later outcomes (`python -m market_agent.convergence report`). `governed` needs a policy `convergence` section with a canary fraction (scales exposure caps only), host bindings, and a Harness-verified, unexpired intent per risk-increasing order; the governed request carries the open position and freshness from the real fetch time.
- **Eval clock.** The evaluation freshness exception is gone: each case's `as_of` is the clock.
- **Row 4 exit status:** "completes a run in staging using only repo code" is met offline with the scripted provider. "Matches or beats the single-prompt engine in shadow" needs weeks of shadow running with real model keys; the report tool is ready. Canary needs an approved policy release with the `convergence` section.
- **Needs people or credentials:** model API keys; a key-service client and production trusted-keys file for receipts; a policy release for `convergence`; approval store path and notifier (webhook or log; Telegram and Slack are stubs); shadow running time.

**Phase 5 progress** (reviewed by an independent Opus 5.5 pass; its 3 high, 9 medium and 7 low findings are fixed; it found no behaviour change in the ENG-07 split):

- **AGT-07, done.** `market_agent/outcomes.py` records realised and shadow outcomes (R, PnL, holding time, excursions, exit reason), including closes found by backfill. Promotion needs a market-verified outcome; lessons hold only structured fields, a fixed regime vocabulary and known playbook ids, screened by the Memory Warden with corroboration. Retrieval windows are per memory kind. `python -m market_agent.outcomes promote` runs on a systemd timer.
- **AGT-08, done.** `knowledge/` corpus (playbooks, BTC/ETH/SOL profiles, post-mortem template, runbooks, calendar schema with example rows) and `market_agent/knowledge/` (256–512 token chunks, BM25 plus local embedding, rerank to 3–5, cite or refuse). Visibility is point-in-time on `available_at = max(as_of, first commit)`, checked in CI with full history. A playbook cannot rest on knowledge chunks alone. Instrument specs were written without a live exchange check and must be verified. Retrieval Recall@5 0.99 and MRR 0.97 on 40 model-drafted cases (was 0.34 / 0.35); flattering until people write the queries.
- **AGT-09, done.** Agent, live and support prompts are sealed release bundles (byte-identical to the old code), with a draft, shadow, canary, active rollout and rollback. The governed prompt text digest is checked on every run on every host; the live release is pinned in `prompts/live/ACTIVE` (CODEOWNERS) and in strict mode is never "the newest file". Live promotion needs a passing HMAC-signed live-engine evaluation report for the bundle digest (`market_agent.evaluation.live_harness`, Phase 7) and, in addition, a two-person approval recorded in `ACTIVE`. A prompt failure starts the trader in no-new-entries mode after the executor, reconciliation and risk restore.
- **AGT-10, done.** `config/model_policy.json` holds every model ID, price (all providers, cache tokens included) and effort setting. Provider adapters (OpenAI, Anthropic) and a router; the security adjudicator, guardian reviewer and judge use it. A fallback model needs a signed evaluation report for (prompt digest, model), checked per run. Anthropic entries were verified against the provider docs on 2026-11-29; OpenAI entries are `verified: false` (docs unreachable from this environment).
- **AGT-11, done.** Architecture, README, testing and demo docs corrected; safeguard tables for the live and governed paths; link check in CI.
- **EVAL-10, done on synthetic data.** Platt/isotonic calibration from shadow, backtest and realised outcomes with a time-ordered holdout; refused under 200 samples or when holdout Brier does not beat the reference; the host enforces its own floors. With an `outcomes` artifact the gate uses the calibrated probability (default thresholds 0.60 success, 0.50 recovery: to be confirmed by a person). Brier and ECE in the scorecard.
- **EVAL-11, done.** Weekly shadow reports, a review queue whose labels come only from reviewers registered in `evals/reviewers.json`, append-only labels, export to evaluation-case-v2 (double-annotated needs two distinct reviewers; holdout needs adjudication), and drift gauges with 8 alert rules.
- **OBS-05, done.** Request, tenant, daily and global budgets in a durable ledger with atomic reservations, buffered retry on write failure and a hard stop after 30 s unflushed, automatic recovery after outages, reserved tenant names and optional live headroom. Exhausted budgets stop new entries, never exits. Invoice reconciliation flags unverifiable rows.
- **OBS-06, done.** `python -m market_agent.ops.replay <trace_id>` builds a redacted timeline across logs, events, verdicts, journal, workflow and Harness records, convergence rows, approvals and spend; `--rerun` replays governed and legacy decisions offline from captured inputs and responses with the recorded prompt pin, never placing orders.
- **ENG-07, done.** `exchange.py` 2,939 → 59 lines (gateway in `market_agent/execution/gateway/`), `agent_risk_session.py` 4,995 → 1,959 (I/O-free `market_agent/risk_engine/`), `agent_execution_loop.py` 2,889 → 857, `agent_materialization.py` 2,533 → 570; a 1,500-line cap on new modules. Pure refactor, verified by bytecode and AST comparison.
- **Evaluation determinism.** The run hash is reproducible (faults pinned to a node, verdict ids normalised).
- **Row 5 exit status:** the mechanisms exist and are tested offline; "outcomes feed memory", "drift alerts live" and "weekly review running" need a host running in dry-run with real model keys and real reviewers.
- **Needs people or credentials:** reviewer entries in `evals/reviewers.json`; approval of the live-r2 pin in `prompts/live/ACTIVE` and the two-person approvals for any live promotion; live hosts must set `LIVE_PROMPT_RELEASE` and `LIVE_PROMPT_RELEASE_DIGEST`; confirmation of the calibrated gate thresholds; `LLM_LIVE_RESERVED_USD` and budget limits; verification of OpenAI model IDs and prices and of the instrument specs; human-written retrieval queries.

**Phase 6 progress** (reviewed by an independent Opus 5.5 pass; its 5 high, 5 medium and low findings are fixed). This phase also closes the parts of SAFE-03, SAFE-04, SAFE-05 and SAFE-07 that Phase 0 left open; SAFE-05's pending-order reconciliation was finished in Phase 4.

- **SAFE-03, done.** A separate signer daemon (`market_agent/execution/signer/`, own user, Unix socket with peer-uid checks) holds the key; the trader unit uses `HL_SIGNER=remote` and strict live mode refuses to start if the trader can read the key. The signer signs only order, cancel, modify, leverage, margin and dead-man-switch actions; at most one risk-increasing order per action, notional summed against a mid price the signer fetches itself, its own caps and rate backstop, halt honoured for risk increases. Every signature carries an exchange-enforced expiry (5 s for risk increases, 60 s for exits) and risk increases need the current lease fencing token, checked by the signer in Redis. Exits, stops and cancels are never refused except for a known-stale token. Equity-based limits stay in the gateway guard.
- **SAFE-04, done.** The risk loop runs on its own thread, steps risk and pending-entry sessions, releases its lock around model and guardian calls, reads through the protective rate-limit lane, survives until the main loop exits, is restarted if it dies, and has a heartbeat metric and alert.
- **SAFE-07, done.** A Redis lease with a monotonic fencing token, renewed from the moment it is acquired; the order path uses the last confirmed renewal (no Redis call). Without confirmation, risk increases stop at once and cancels after one TTL; a lost lease refuses everything. Halt flag and risk-guard baselines are shared through Redis (halted anywhere means halted everywhere). A standby reconciles against the exchange on takeover: reduce-only orders adopted, unknown risk-increasing orders cancelled, positions adopted; unreadable shared state starts it halted.
- **REL-05, done.** Trace writes are buffered off the request path (liveness never depends on them), route timeouts with a cap on timed-out handlers, health checks that cannot be starved, bounded Redis streams with a dead-letter stream and alerts, drain on SIGTERM, Redis-shared breaker state.
- **REL-06, done.** Per-source heartbeats and an alert within three poll intervals; each poll in a forked child killed at its timeout (locks reset in the child, parent-death signal) with restart backoff and no duplicate events; bounded persisted dedup; atomic state writes; optional log rotation.
- **REL-07, done.** Token buckets for requests and tokens per minute per model and Hyperliquid weight per minute, shared through Redis (a Redis failure falls back to a fraction of the budget per process). Exchange traffic has a protective lane for exits, stops and cancels that is never refused, an order lane that cannot take the reserve, and an info lane that cannot starve either. Event intake and shadow fan-out are bounded. Configured limits are unverified defaults.
- **OBS-02, done.** OpenTelemetry spans (off by default, `OTEL_*`) for model calls, local and server-side tools, the guardian reviewer, the risk check and exchange orders, all on the structured-logging trace id, with redacted attributes.
- **ENG-08, done.** Personal email removed from the tree (it remains in git history); one-off scripts moved to `tools/`.
- **ENG-09, done.** Versioned release manifests, staged deployment (development, testnet staging, production), a signed hash-chained promotions log, and configuration-version rollback applied at a loop boundary in the trader and a request boundary in the backend (status "applied" only after the rebuild succeeds; drill about 0.05 s). Production switches only to a promoted or previously active release; a computed loosening needs a second approver. SIGHUP is a reload, never a shutdown.
- **Exit gate (section 12.1), done.** `python -m market_agent.ops.exit_gate check` reports every dimension, the minimum-evidence rules and the acceptance checklist; missing evidence fails. Drill records and boundary runs are HMAC-signed by a separate recorder account, evidence files are hash-checked, operators come from `ops/operators.json`, test alerts count only after a 128-bit receipt code from the notification is entered. On today's repo it reports FAIL (no dry-run evidence yet). Its boundary suite found and fixed a guard bug: infinite equity made the equity cap infinite.
- **Needs people or setup:** signer user, group and `HL_SIGNER_ALLOWED_UIDS`, matching validity windows on both units; lease Redis and `TRADER_REQUIRE_LEASE`; the exit-gate recorder user and key, sudoers rule and registered operators; `RELEASE_PROMOTION_KEY_FILE`; `--image-digest` in release CI; verification of the rate-limit defaults; the first promtool run of the watcher and risk-loop alert tests in CI.

**Phase 7 progress** (from an independent audit of every item against the code; reviewed by an Opus 5.5 pass whose 1 critical, 3 high, 6 medium and 6 low findings are fixed):

- **One order path.** The funding bot trades through `market_agent/execution/gateway/funding.py`: guard with its own reviewed `funding_hedge` policy section, shared halt, journal (shipped), its own lease, remote signer; `--execute` counts as live trading so `dev` is refused. web_trade binds a trace id and the proxy-authenticated operator to every order, requires a stop for risk increases in strict mode and places it after the fill (flattening if it cannot). A test forbids SDK `Exchange` imports outside `market_agent/execution/`.
- **SAFE-01 completed.** Total-notional caps (USD and to equity), entry band against a fresh mark, mark-price age, event age and planned loss to the stop, all failing closed; real caps in the testnet and live presets (order 500, position 1000, total 2000 USD, BTC/ETH/SOL). Exits, cancels and flatten never reach these checks.
- **Contracts (3.4).** A journaled `RiskDecision` for every check; client order ids derived from the intent, leg and generation, looked up before sending; a partly filled order counts as placed; a lost response stays ambiguous until its signature expires. Legacy decisions produce deterministic `TradeIntent` records (same intent after a crash, so no second order).
- **Default path safeguards.** A live-engine evaluation harness; live prompt promotion needs a signed live report bound to the deployed model policy plus the two-person approval. Reversals, new symbols, above-envelope size and single low-trust triggers wait for approval, with size and leverage shown and enforced, processed before the snapshot so the new risk session keeps its stops.
- **Admin controls (6.5).** Two-person halt resume authenticated by kernel login uid through a privileged helper with HMAC-signed requests; every halt cause journaled and superseding pending resumes; shared halt and guard state signed, a missing halt key never resumes. Strict processes refuse looser policy releases without a distinct second approver (placeholders refused; a release may approve earlier hashes it lists). A persistent position mismatch halts.
- **Data layer.** Redis Streams event bus (acks, reclaim, dead letter, gap detection), Postgres Harness store with pooling (strict refuses SQLite), backup and restore with encryption required in strict mode and a restore drill that restores Postgres into a scratch database; signer journal shipped and backed up by the signer user.
- **Configuration.** Production and staging start strict with every built safeguard on, checked by a test that runs every startup check and lists what still needs a person. Redis requires ACL users and password files on every client, TLS in production, on an internal network (the watchers join only as an append-only ACL user). Monitoring, Alertmanager, OpenTelemetry collector, Caddy and oauth2-proxy configs are committed.
- **Needs people:** sign the testnet, shadow and live policy releases in `security/policy/releases.json` (author, and a distinct `second_approver` for every looser entry; strict processes refuse to start until then); review the proposed caps and the `funding_hedge` limits; pam_loginuid, the halt helper and sudoers rule, the halt-control and safety-state keys; Redis ACL passwords, TLS certificates; `WEB_TRADE_TRUSTED_PROXIES` and the oauth2 provider; a scratch Postgres database for restore drills; the go-live prompt and model reports from a real-model live evaluation.

This blueprint is engineering guidance. It does not predict trading results and is not investment advice.
