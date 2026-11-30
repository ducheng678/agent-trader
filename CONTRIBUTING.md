# Contributing

## Dependencies: `requirements.txt` and `requirements.lock`

`requirements.txt` holds the exact top-level pins. `requirements.lock` is the
fully resolved, hash-locked set that CI, the Docker image and the systemd
install use (`pip install --require-hashes -r requirements.lock`).

After any change to `requirements.txt`, including a Dependabot pip pull
request, regenerate the lockfile with Python 3.11 on Linux and commit it in the
same pull request:

```bash
python -m pip install pip-tools
pip-compile --generate-hashes --allow-unsafe --strip-extras \
  --output-file=requirements.lock requirements.txt
python scripts/security/check_lock_sync.py      # must print ok
```

Dependabot pip pull requests fail the lock-sync check until someone pushes the
regenerated lockfile to the Dependabot branch. Keep the header pip-compile
writes at the top of the file; it records the command used.

## Prompt manifests: `prompts/MANIFEST.sha256`

The backend refuses to load a prompt manifest it cannot verify. In a git
checkout it requires every `prompts/*.json` to be tracked by git. In a tree
without `.git` or without a git binary (the Docker image, a `git archive`
export) it verifies every manifest against `prompts/MANIFEST.sha256` instead.

After adding or editing a manifest, regenerate the digest file and commit both:

```bash
python scripts/prompts/manifest_digest.py           # rewrite prompts/MANIFEST.sha256
python scripts/prompts/manifest_digest.py --check   # what CI runs
```

## Checks to run before pushing

```bash
ruff check .
mypy
python scripts/config/env_inventory.py --check
python -m pytest -q -p no:cacheprovider market_agent_test_bundle/tests funding_fee_avoidance/tests web_trade/backend/tests
```
