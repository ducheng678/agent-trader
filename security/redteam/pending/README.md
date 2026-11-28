# Pending red-team cases

Machine-found attacks that succeeded in a nightly or weekly round, reduced to
a readable payload. Each file opened an incident. They are **data**: never
executed, never merged into `frozen/` automatically.

A person confirms the label and promotes a case:

```bash
python -m market_agent.security.maintenance redteam promote <case_id> --by <name>
```

Promoted cases join `../frozen/`, which only grows; every pull request then
keeps them failing. Reject a mislabelled case by deleting its file in review.
