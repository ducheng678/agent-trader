# Emergency key rotation

**Use when:** a secret may have been exposed (secret-scan hit, a key in a log or
response, a lost laptop, a compromised host, an unexplained order), or on the
scheduled rotation date. An exposure is a **critical** incident: the halt is
tripped automatically; open an incident record if one is not open yet.

Rule of thumb: **revoke first, then replace, then verify, then investigate.**
Never wait for the investigation before revoking a key that can move money.

## 0. Contain (every case)

```bash
python -m market_agent.execution halt --reason "key exposure: <which key>"
python -m market_agent.execution status
python - <<'PY'
from market_agent.security import incidents
print(incidents.open_incident("secret_exposure", "critical", title="<which key> exposed",
                              components=["<component>"]).id)
PY
```

The halt blocks risk-increasing orders in every process. Existing stops keep
protecting open positions. Do not `flatten` unless the exposed key can trade
and you cannot revoke it within minutes.

## 1. Hyperliquid API wallet (agent wallet) key

The signing key (`HL_SECRET_KEY_FILE`) is an **agent wallet**, never the
account's main wallet (`verify_signer_is_not_account` refuses that).

1. On app.hyperliquid.xyz (main wallet, from a clean machine): *API* page,
   **revoke** the exposed agent wallet. Revocation takes effect at once; orders
   it signed earlier stay on the book.
2. `python -m market_agent.execution cancel-all --yes` with the old key still
   loaded is no longer possible after revocation: cancel resting orders from the
   UI with the main wallet, or after step 3.
3. Create a new agent wallet in the UI. Write its private key to the key file
   with owner-only permissions; never into `.env` or a shell history:
   ```bash
   install -m 600 /dev/null /etc/agent-trader/hl_agent.key
   $EDITOR /etc/agent-trader/hl_agent.key        # paste, save
   ```
   With systemd, use `LoadCredential=` (see `deploy/systemd/`).
4. Restart the trader; check `python -m market_agent.execution status` and the
   startup log line naming the signer address (it must be the new agent
   address, not the account address).
5. Review fills since the earliest possible exposure time:
   `python -m market_agent.execution journal tail -n 200` and the exchange's
   fill history. Any fill without a matching journal entry is an attacker
   order: escalate.

## 2. OpenAI and Anthropic API keys

1. Provider console: **revoke** the exposed key (OpenAI: *API keys*; Anthropic:
   *Console > API keys*). Check usage graphs for spend you do not recognise.
2. Create a replacement key with the smallest project/workspace scope; set a
   spend limit.
3. Update the secret store (or the key file / `.env` on the host), restart the
   trader and backend.
4. Verify: the next decision workflow succeeds (`llm_calls_total{outcome="ok"}`
   rises), and `security_verdicts_total` shows no new failures.

## 3. Truth Social session cookie (`TRUTHSOCIAL_COOKIE`)

1. Log out of all sessions on the account (Settings > Security), which
   invalidates the cookie, then change the password.
2. Log in from a clean browser, copy the new session cookie into the watcher's
   secret, restart the watchers.
3. Verify: `watcher_last_success_timestamp_seconds{source="truth_social"}`
   advances.

## 4. web_trade admin token (`WEB_ADMIN_TOKEN`)

1. Generate: `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
2. Replace the value in the web_trade service secret and restart it; the old
   token stops working immediately.
3. If the quick tunnel was in use, restart it so the public URL changes too.

## 5. Backend API tokens and admin capability secret

- Per-principal tokens (`MARKET_AGENT_API_TOKENS_FILE`): remove the exposed
  token's `sha256:` entry, add a new one
  (`echo -n "$NEW" | python -m market_agent.backend.api_security hash-token`),
  restart the backend. Only that principal is affected.
- `MARKET_AGENT_ADMIN_CAPABILITY_SECRET`: replace it (>= 32 bytes) and restart.
  Every outstanding admin capability becomes invalid; they live at most 5
  minutes anyway.

## 6. Journal and event signing keys

- **Order journal HMAC key** (`ORDER_JOURNAL_KEY_FILE`). Rotating the key does
  not rewrite history. Procedure:
  1. `python -m market_agent.execution journal verify` with the **old** key and
     record the last `seq` and `last_hash`.
  2. `python -m market_agent.execution journal ship` so the off-host copy is
     current.
  3. Move the journal aside (`orders.jsonl` to `orders.<date>.jsonl`, read-only),
     install the new key, restart. The new journal starts at `seq` 1; write the
     old journal's last hash into the incident record so the two segments are
     linked.
  4. Keep the old key (offline) for as long as the old segment is retained.
- **Event bus signing key** (SEC-01) and **drill signing key** (SEC-18): replace
  the key, restart every producer and the trader together; unsigned or
  wrongly signed events are rejected, so a partial rollout drops events rather
  than accepting forged ones.

## 7. Verify and close

- `python -m market_agent.execution journal verify` passes.
- `python -m market_agent.security.watchtower run --once` reports no new
  detections.
- Search logs and the security audit stream for the old value's prefix to
  confirm it is gone (the redaction filter masks known shapes; a search is
  still required).
- Two operators clear the halt: `python -m market_agent.execution resume --request ...`, then `resume --approve <request_id>` by a second person (see [trading-halted.md](trading-halted.md#when-to-resume)).
- Fill in the post-incident review (`incident-playbook.md`), including how the
  key leaked and the regression test or scan rule that would have caught it.
