"""Prompt manifests are verified by git, or by prompts/MANIFEST.sha256 where git is absent."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from market_agent.workflow_prompt_config import (
    MANIFEST_DIGEST_FILENAME,
    PromptConfigurationError,
    default_prompt_manager,
    load_git_tracked_releases,
    render_manifest_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def exported_tree(tmp_path, monkeypatch):
    """A copy of prompts/ with no .git, and no git binary on PATH."""
    root = tmp_path / "export"
    shutil.copytree(REPO_ROOT / "prompts", root / "prompts")
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    assert shutil.which("git") is None
    return root


def test_committed_digest_matches_manifests():
    expected = render_manifest_digest(prompts_root=REPO_ROOT / "prompts", git_root=REPO_ROOT)
    assert (REPO_ROOT / "prompts" / MANIFEST_DIGEST_FILENAME).read_text(encoding="utf-8") == expected


@pytest.mark.skipif(shutil.which("git") is None or not (REPO_ROOT / ".git").exists(), reason="needs a git checkout")
def test_ci_digest_check_passes_in_checkout():
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prompts" / "manifest_digest.py"), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_export_without_git_loads_via_digest(exported_tree, tmp_path):
    manifests = load_git_tracked_releases(prompts_root=exported_tree / "prompts", git_root=exported_tree)
    assert [item.release.release_id for item in manifests] == ["default-v1"]
    manager = default_prompt_manager(registry_path=tmp_path / "registry.sqlite3", git_root=exported_tree)
    assert manager.current().release_id == "default-v1"


def test_export_without_git_refuses_tampered_manifest(exported_tree):
    manifest = exported_tree / "prompts" / "default-v1.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(PromptConfigurationError, match="does not match the committed digest"):
        load_git_tracked_releases(prompts_root=exported_tree / "prompts", git_root=exported_tree)


def test_export_without_git_refuses_missing_digest(exported_tree):
    (exported_tree / "prompts" / MANIFEST_DIGEST_FILENAME).unlink()
    with pytest.raises(PromptConfigurationError, match="digest file is missing"):
        load_git_tracked_releases(prompts_root=exported_tree / "prompts", git_root=exported_tree)


def test_export_without_git_refuses_unlisted_manifest(exported_tree):
    shutil.copy(exported_tree / "prompts" / "default-v1.json", exported_tree / "prompts" / "extra.json")
    with pytest.raises(PromptConfigurationError, match="not listed in the committed digest"):
        load_git_tracked_releases(prompts_root=exported_tree / "prompts", git_root=exported_tree)


def test_export_without_git_refuses_listed_but_missing_manifest(exported_tree):
    digest = exported_tree / "prompts" / MANIFEST_DIGEST_FILENAME
    digest.write_text(digest.read_text(encoding="utf-8") + "0" * 64 + "  prompts/gone.json\n", encoding="utf-8")
    with pytest.raises(PromptConfigurationError, match="missing"):
        load_git_tracked_releases(prompts_root=exported_tree / "prompts", git_root=exported_tree)


def test_export_without_git_refuses_malformed_digest(exported_tree):
    (exported_tree / "prompts" / MANIFEST_DIGEST_FILENAME).write_text("not a digest line\n", encoding="utf-8")
    with pytest.raises(PromptConfigurationError, match="malformed"):
        load_git_tracked_releases(prompts_root=exported_tree / "prompts", git_root=exported_tree)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_checkout_still_requires_tracked_manifests(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "prompts", root / "prompts")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    # The digest file alone does not satisfy the git check: nothing is tracked.
    with pytest.raises(PromptConfigurationError, match="not git tracked"):
        load_git_tracked_releases(prompts_root=root / "prompts", git_root=root)
    subprocess.run(["git", "-C", str(root), "add", "prompts"], check=True)
    assert load_git_tracked_releases(prompts_root=root / "prompts", git_root=root)
