#!/usr/bin/env python3
"""Write or verify the release manifest (blueprint ENG-09).

    python scripts/release/make_release.py                 # write deploy/releases/<version>/
    python scripts/release/make_release.py --check         # CI: every release valid, newest matches the tree
    python scripts/release/make_release.py --print         # the manifest the tree would produce

The version is ``[project] version`` in pyproject.toml. A version that has
been promoted (deploy/promotions.jsonl) is immutable: bump the version and add
a CHANGELOG.md entry instead. ``--image-digest`` records the built image
(CI); without it the manifest carries the placeholder ``sha256:pending``.
See docs/release-process.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent.backend import release_manifest as manifests  # noqa: E402
from market_agent.backend.release_promotion import promoted_versions  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the committed releases; exit 1 on a problem")
    mode.add_argument("--print", action="store_true", help="print the manifest for the tree, write nothing")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--git-sha", help="commit the release is cut from (default: HEAD)")
    parser.add_argument("--image-digest", help="sha256:<64 hex> of the built container image")
    parser.add_argument("--force", action="store_true", help="rewrite an existing, never-promoted manifest")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.check:
        problems = manifests.check_releases(root)
        for problem in problems:
            print(f"release check: {problem}", file=sys.stderr)
        if problems:
            return 1
        versions = manifests.list_versions(root=root)
        print(f"release ok: {len(versions)} release(s), {manifests.project_version(root)} matches the tree")
        return 0

    try:
        manifest = manifests.build_manifest(root, commit=args.git_sha, image_digest=args.image_digest)
    except manifests.ReleaseError as error:
        print(f"make_release: {error}", file=sys.stderr)
        return 1
    if args.print:
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    version = manifest["version"]
    existing = manifests.manifest_path(version, root=root)
    if existing.is_file():
        if version in promoted_versions(root):
            print(f"make_release: release {version} was promoted and is immutable; bump the version",
                  file=sys.stderr)
            return 1
        if not args.force:
            print(f"make_release: {existing.relative_to(root)} exists; pass --force to rewrite it", file=sys.stderr)
            return 1
    if version not in manifests.changelog_versions(root):
        print(f"make_release: add a '## [{version}] - YYYY-MM-DD' entry to CHANGELOG.md first", file=sys.stderr)
        return 1
    target = manifests.write_release(manifest, root=root)
    print(f"wrote {target.relative_to(root)}/ (config version {manifest['config_version']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
