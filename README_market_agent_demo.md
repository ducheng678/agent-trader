# Event-driven trader: quick start

The event-driven trader is `unified_market_agent.py`. It tails the
`events.jsonl` file written by the watcher stack, asks the model for a
playbook through the live engine (`market_agent/agent_runtime.py`), and,
only when live trading is switched on, places orders on Hyperliquid through
the pre-trade risk guard. An earlier standalone demo script
(`event_driven_hyperliquid_demo.py`, with `watch_free_sources_modular_v2.py`
and `.env.market_agent.example`) no longer exists; this page describes the
code that replaced it.

## What it does

- Reads `data/free_sources_watch/events.jsonl` by default (`EVENTS_JSONL_PATH`).
- Passive trigger events and the news-context event tape pass the Ingest
  Sentinel (`market_agent/security/ingest_sentinel.py`) before they reach a
  prompt, and enter it inside a data-only block (`market_agent/security/framing.py`).
- The decision model comes from `config/model_policy.json` (`live.active_model`
  and `live.passive_model`, currently `gpt-5.4`); `OPENAI_ACTIVE_MODEL` and
  `OPENAI_PASSIVE_MODEL` override it. The prompt text is the versioned release
  in `prompts/live/`.
- Web search mode (`OPENAI_SEARCH_MODE`, per path `OPENAI_ACTIVE_SEARCH_MODE` /
  `OPENAI_PASSIVE_SEARCH_MODE`) is one of `off`, `context_only` (default) or
  `always`.
- `ENABLE_LIVE_TRADING=false` is the default: decisions are printed, not traded.

## Install

Python 3.11, from the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
cp .env.example .env   # every variable the code reads, with its default
```

## Run

First terminal (watchers):

```bash
python watch_free_sources_modular.py
```

Second terminal (trader):

```bash
python unified_market_agent.py
```

For supervised deployment (Docker compose or systemd units with restart and
health checks) see [deploy/README.md](deploy/README.md).

## Before trading real money

- Keep `ENABLE_LIVE_TRADING=false` until the whole pipeline has run dry.
- Live trading requires `HYPERLIQUID_NETWORK` set explicitly; start on `testnet`.
- Hard limits live in code, not in the prompt: the pre-trade guard
  (`market_agent/execution/risk_guard.py`, `RISK_*` variables) checks every
  exposure-increasing order, and `python -m market_agent.execution halt|resume|status|cancel-all|flatten`
  is the kill switch.
- The trader uses market orders with a client order ID, and records each one
  in the order journal (`market_agent/execution/order_journal.py`).

The production plan, including shadow and canary for the governed workflow,
is in [docs/PRODUCTION_BLUEPRINT.md](docs/PRODUCTION_BLUEPRINT.md).
