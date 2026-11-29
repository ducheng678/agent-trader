"""AGT-11: documentation matches the code and links only to files that exist."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "docs" / "check_links.py"


def _checker():
    spec = importlib.util.spec_from_file_location("agt11_check_links", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_every_tracked_markdown_link_resolves():
    completed = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def test_the_checker_reports_missing_files_and_skips_urls_anchors_and_code(tmp_path):
    checker = _checker()
    page = ROOT / "docs" / "_agt11_probe.md"
    page.write_text(
        "[ok](PRODUCTION_BLUEPRINT.md#phase-4) [web](https://example.com/x.md) [anchor](#top)\n"
        "[gone](missing-file.md) ![img](../nowhere.png)\n"
        "`[not a link](inline-code.md)`\n"
        "```\n[fenced](fenced.md)\n```\n"
        "[ref]: ./also-missing.md\n",
        encoding="utf-8",
    )
    try:
        problems = checker.broken_links(page)
    finally:
        page.unlink()
    targets = sorted(re.search(r"missing file (\S+)$", item).group(1) for item in problems)
    assert targets == ["../nowhere.png", "./also-missing.md", "missing-file.md"]


def test_the_ci_lint_job_runs_the_docs_and_prompt_checks():
    workflow = (ROOT / ".github" / "workflows" / "offline-evaluation.yml").read_text(encoding="utf-8")
    lint = workflow.split("\n  alert-rules:", 1)[0]
    for command in ("python scripts/docs/check_links.py", "python scripts/prompts/manifest_digest.py --check",
                    "python scripts/prompts/seal_bundle.py --check"):
        assert command in lint


def test_architecture_describes_the_legacy_playbook_task_as_the_code_wires_it():
    text = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "Lazily adapts `DiscretionaryLLMEngine.get_playbook`" not in text
    row = next(line for line in text.splitlines() if "market_agent/backend/agent_service.py" in line)
    assert "ProductionWorkflowApplication.get_playbook" in row
    container = (ROOT / "market_agent" / "backend" / "container.py").read_text(encoding="utf-8")
    assert "register_agent_tasks(" in container and "application_factory=application_factory" in container


def test_demo_readme_names_only_entry_points_that_exist():
    text = (ROOT / "README_market_agent_demo.md").read_text(encoding="utf-8")
    for name in ("unified_market_agent.py", "watch_free_sources_modular.py", "requirements.lock", ".env.example"):
        assert name in text and (ROOT / name).exists()
    commands = re.findall(r"^python (\S+\.py)", text, flags=re.MULTILINE)
    assert commands and all((ROOT / command).exists() for command in commands)


def test_readmes_describe_the_live_path_safeguards_and_their_limits():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for module in ("market_agent/execution/risk_guard.py", "market_agent/execution/order_journal.py",
                   "market_agent/security/ingest_sentinel.py", "market_agent/security/action_guardian.py",
                   "market_agent/approvals.py", "market_agent/convergence/", "config/model_policy.json"):
        assert module in readme and (ROOT / module).exists(), module
    assert "remains OpenAI-only" not in readme
    assert "shadow** (logs only) on the live path" in readme
    assert "approval step" in readme
    testing = (ROOT / "market_agent_test_bundle" / "README_TESTING.md").read_text(encoding="utf-8")
    assert "/mnt/data" not in testing and "51 个" not in testing
    for name in re.findall(r"`(test_[a-z0-9_]+\.py)`", testing):
        assert (ROOT / "market_agent_test_bundle" / "tests" / name).exists(), name
