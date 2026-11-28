# Security policy

agent-trader is an LLM-driven trading system that can place real-money orders
on Hyperliquid. Security problems here can cost money directly, so please
report them privately.

## Reporting a vulnerability

- **Do not open a public issue or pull request** for a vulnerability.
- Use GitHub's private vulnerability reporting for this repository
  (*Security* tab, *Report a vulnerability*). If that is unavailable, contact
  the repository owner directly and ask for a private channel.
- Include: what an attacker can do, the affected component and commit, steps
  to reproduce (a failing test is ideal), and whether you believe it is being
  exploited.
- Never include real keys, cookies or account data. If you found an exposed
  secret, say where, not what.

What to expect:

| Step | Target |
|---|---|
| Acknowledgement | 2 business days |
| Triage and severity (rules in `ops/runbooks/incident-playbook.md`) | 5 business days |
| Fix for critical | 24 hours after triage |
| Fix for high | 7 days after triage |
| Disclosure | Coordinated with the reporter after the fix is deployed |

Prompt-injection findings (content in a watched source, search result or
memory that changes a trading decision) are in scope and welcome; they become
permanent red-team cases.

## Supported versions

Only the `main` branch, as deployed, receives security fixes. There are no
released versions; pin to a commit and update to `main` to get fixes.

| Version | Supported |
|---|---|
| `main` (latest commit) | Yes |
| Older commits, forks | No |

## Threat model

- Overview and controls: [`docs/PRODUCTION_BLUEPRINT.md`](docs/PRODUCTION_BLUEPRINT.md),
  section 6 (6.1 threat model, 6.2 "agents detect, code enforces", 6.4
  deterministic controls).
- Continuous threat modelling, red-team, incident and supply-chain automation:
  [`docs/security-maintenance-automation.md`](docs/security-maintenance-automation.md).
- Accepted risks with expiry: [`security/accepted-risks.yaml`](security/accepted-risks.yaml).

Key controls a reporter may want to know about:

- The pre-trade risk guard and halt switch (`market_agent/execution/risk_guard.py`)
  are code, not prompts; security agents can only remove authority.
- Every intent, risk decision, order, cancel and close is written to a
  hash-chained, optionally HMAC-signed order journal
  (`market_agent/execution/order_journal.py`), verified on a schedule and
  shipped off-host.
- Orders whose trace is a registered security drill are refused at the
  gateway.
- The backend API uses per-principal scoped tokens, rate limits, body limits
  and single-use nonce-bound admin capabilities (`market_agent/backend/api_security.py`).
- Logs and API responses pass one redaction filter
  (`market_agent/ops/structured_logging.py`).

## Operational runbooks

- [`ops/runbooks/incident-playbook.md`](ops/runbooks/incident-playbook.md): classification,
  containment, communication, review template.
- [`ops/runbooks/key-rotation.md`](ops/runbooks/key-rotation.md): emergency rotation of
  every secret the system uses.

## Review calendar

Automated jobs run continuously (nightly red team, weekly scorecard, weekly
dependency scan, 15-minute incident sync). People own the following, at the
latest by the dates below each year. Each produces a dated file under
`security/reviews/` and, for findings, an incident or accepted-risk entry.

| When | Review | Owner | Output |
|---|---|---|---|
| Weekly (Monday) | Security scorecard and open incidents past 50% of deadline | On-call operator | Scorecard sign-off |
| Monthly (first Monday) | Accepted risks near expiry; API principals and scopes still needed; journal off-host copy verified against the host copy | Owner | Notes in `security/reviews/<yyyy-mm>.md` |
| Quarterly: 15 Jan, 15 Apr, 15 Jul, 15 Oct | Threat-model review (STRIDE points, new surfaces); human red-team exercise; incident-playbook tabletop exercise; key rotation of long-lived secrets (OpenAI, Anthropic, journal HMAC key, admin capability secret, web_trade token) | Owner + second reviewer | `security/reviews/<yyyy>-Q<n>.md`, tabletop record |
| Yearly (January) | This policy, supported versions, retention of journal and audit records (finance: 1-7 years), and the go-live security gate | Owner | Updated `SECURITY.md` |
| After every incident | Post-incident review | Incident owner | `security/incidents/<id>.md` |
