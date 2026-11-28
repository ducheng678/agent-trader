# Security incidents

One signed-off review per incident: `<id>.md`, written by a person from the
generated draft `<id>.draft.md` (`python -m market_agent.security.maintenance incident draft <id>`).
A review counts only without the draft marker and with a `Signed-off-by: <name>` line.

`export.json` is the redacted incident export the trading host writes
(`incident export`); `.github/workflows/incident-sync.yml` mirrors it to
GitHub issues every 15 minutes and reopens any issue closed without a merged
fix, a regression test or frozen red-team case, a policy release (if the
policy was involved), a threat-model update (if a new surface was found) and
the signed-off review. The trading host never holds a GitHub token.

Close an incident only through:

```bash
python -m market_agent.security.maintenance incident close <id> \
  --fix <commit SHA | PR URL> --regression <tests/test_x.py | frozen case id> \
  [--policy-release <hash>] [--threat-model-update <link>] --by <name>
```
