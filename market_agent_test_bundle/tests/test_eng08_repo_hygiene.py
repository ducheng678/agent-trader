"""ENG-08: repository hygiene (security policy, code owners, one-off scripts under tools/)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MOVED = (
    "check_hyperliquid_all_positions_fixed",
    "hyperliquid_account_debug",
    "probe_protected_sources",
    "soak_all_watchers",
    "soak_protected_sources",
    "watch_truth_print",
    "gate_then_run_live_watchers",
)
# Started by deploy/ (systemd units, Dockerfile, Compose): stay at the top level.
ENTRY_POINTS = ("unified_market_agent.py", "watch_free_sources_modular.py")


def _tracked_files() -> list[str]:
    output = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [item for item in output.decode("utf-8").split("\0") if item]


def test_security_policy_and_code_owners_exist():
    assert (ROOT / "SECURITY.md").is_file()
    assert (ROOT / ".github" / "CODEOWNERS").is_file()


def test_one_off_scripts_live_in_tools_and_entry_points_stay():
    for name in MOVED:
        assert not (ROOT / f"{name}.py").exists(), f"{name}.py is still at the top level"
        assert (ROOT / "tools" / f"{name}.py").is_file(), name
    for name in ENTRY_POINTS:
        assert (ROOT / name).is_file(), name
    readme = (ROOT / "tools" / "README.md").read_text(encoding="utf-8")
    for name in MOVED:
        assert f"`{name}.py`" in readme, f"tools/README.md does not list {name}.py"
    top_level_scripts = {path.name for path in ROOT.glob("*.py")}
    assert top_level_scripts == set(ENTRY_POINTS), top_level_scripts


def test_entry_points_are_the_ones_deploy_starts():
    deploy_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in (ROOT / "deploy").rglob("*") if path.is_file()
    )
    for name in ENTRY_POINTS:
        assert name in deploy_text, name
    for name in MOVED:
        assert f"{name}.py" not in deploy_text, name


def test_no_reference_to_the_old_top_level_paths():
    """Every mention of a moved script names it under tools/ (or is inside tools/ itself)."""
    offenders = []
    skip = {"security/surface.lock.json", ".env.example", "security/bandit-baseline.json"}
    for rel in _tracked_files():
        if rel.startswith(("tools/", "docs/superpowers/")) or rel in skip:
            continue
        if rel == "market_agent_test_bundle/tests/test_eng08_repo_hygiene.py":
            continue
        path = ROOT / rel
        if path.suffix not in {".py", ".md", ".yml", ".yaml", ".sh", ".toml", ".json", ".txt", ".cfg", ".ini", ""}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for name in MOVED:
            for match in re.finditer(rf"(?<![\w/.]){name}\b", text):
                offenders.append(f"{rel}: {text[max(0, match.start() - 20):match.end() + 5]!r}")
    assert offenders == []


def test_tools_run_as_module_and_as_file():
    for argv in ([sys.executable, "-m", "tools.soak_all_watchers", "--help"],
                 [sys.executable, str(ROOT / "tools" / "soak_protected_sources.py"), "--help"]):
        result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr[-2000:]
        assert "usage" in result.stdout.lower()


def test_gate_tool_starts_the_watcher_from_the_repository_root():
    text = (ROOT / "tools" / "gate_then_run_live_watchers.py").read_text(encoding="utf-8")
    assert '"watch_free_sources_modular.py"' in text
    assert "cwd=Path(__file__).resolve().parents[1]" in text
