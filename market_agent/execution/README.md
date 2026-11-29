# market_agent.execution

Everything that can move money, and the controls around it. This directory is
the strict ruff/mypy scope (`pyproject.toml`).

| Module | Role |
|---|---|
| `gateway/` | Execution Gateway (ENG-07): the only code that calls the exchange |
| `risk_guard.py` | Pre-trade limits, halt switch, signer checks |
| `order_journal.py` | Hash-chained order journal (SEC-06) |
| `reconcile.py` | Startup reconciliation of the journal against the exchange (REL-09) |
| `emergency.py` | Flatten / cancel-all |
| `key_custody.py` | Signing-key loading; strict-live signer checks (`HL_SIGNER=remote`) |
| `signer/` | Signer daemon that alone holds the key (SAFE-03): socket protocol, signing policy, `RemoteSigner` client |
| `process_guard.py` | Single-instance lock, graceful shutdown |
| `lease.py` | Cross-host leader lease with fencing token and standby (SAFE-07) |

## Gateway boundaries

`HyperliquidExecutor` is assembled from one mixin per concern; each module
owns one boundary and nothing else:

| Module | Boundary |
|---|---|
| `gateway/rest_reader.py` | `HyperliquidRestReader`: read-only info/REST access, position snapshots |
| `gateway/orders.py` | `HyperliquidExecutor`: place, cancel, modify, leverage, reduce/close primitives. Every method that calls the SDK `Exchange` lives here, so the `order:HyperliquidExecutor.*` surface ids are unchanged |
| `gateway/idempotency.py` | client order id allocation; lookup of a lost response by cloid (never resend blindly) |
| `gateway/journal.py` | the `_journaled` decorator (one `requested` and one `completed`/`error` entry per call) and journal writes |
| `gateway/guards.py` | pre-trade guard, drill and untraced-order refusals for risk increases |
| `gateway/reconciliation.py` | the once-per-process startup reconciliation call |
| `gateway/sizing.py` | pure precision, sizing and exchange-result parsing helpers |
| `gateway/position_target.py` | target-exposure orchestration built on the primitives |
| `gateway/base.py` | shared attributes and the cross-layer method signatures, for the type checker |

`market_agent/exchange.py` is a compatibility module: it re-exports these names
so existing imports keep working. Assigning
`market_agent.exchange._PROCESS_STARTED_EPOCH` still sets the epoch startup
reconciliation uses.

## Signer and lease

With `HL_SIGNER=remote` the trading process never loads the key: the gateway's
exchange client (`signer/client.py`) asks the signer daemon
(`python -m market_agent.execution.signer`, unit
`deploy/systemd/agent-trader-signer.service`) to sign each action at the SDK's
`Exchange._post_action` boundary. The same hook runs the lease fencing check
(`lease.check_action`) before every signed action, in both signer modes.
Live trading in a production-like environment requires the remote signer and a
trader that cannot read the key file.

## Related splits

- `market_agent/risk_engine/`: I/O-free risk-session decisions (stops,
  targets, sizing, trailing candidates, state codec); `market_agent/risk_session/`
  executes what it decides (persistence, exit actions, resting orders), and
  `agent_risk_session.py`
  is the orchestration layer.
- `market_agent/execution_loop/` and `market_agent/materialization/`: the
  execution loop and plan materialization, split by responsibility.

`test_eng07_module_layout.py` fails when a split module exceeds 1500 lines or
an orchestration module grows back.
