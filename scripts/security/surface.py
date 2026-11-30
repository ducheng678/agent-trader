#!/usr/bin/env python3
"""Attack-surface inventory (blueprint SEC-16, automation design 4.1).

    python scripts/security/surface.py --write    # regenerate security/surface.lock.json
    python scripts/security/surface.py --check    # CI: stale lock or unmodeled surface fails
    python scripts/security/surface.py --print    # the inventory as JSON on stdout

Every element an attacker can reach or that holds authority gets an id:

==========  ===========================================================
route:      HTTP routes of both FastAPI apps, by introspection
watcher:    watcher sources from ``watchers.free_sources.build_watchers()``
egress:     hosts the watchers fetch, plus exchange and model endpoints
env:        environment variables the code reads (``env_inventory.py``)
secret:     the subset of those that hold credentials
model:      pinned model ids (routing table, judge, ``*_MODEL`` defaults)
tool:       tool types passed to a model provider
authority:  reserved capability authorities (``workflow_capabilities``)
order:      methods that call the exchange client
dep:        locked dependencies (requirements.lock, npm package-lock)
binary:     downloaded binaries (security/checksums.txt)
cron:       installed scheduled jobs
==========  ===========================================================

The inventory is collected in a child process with a fixed, minimal
environment (``.env`` loading disabled, placeholder Truth Social handle and
token) so the lock file does not depend on the machine that builds it.

``--check`` fails when the regenerated inventory differs from the committed
lock (commit the regenerated file with the change) and when any element is
matched by no threat's ``surfaces`` selector in security/threat-model.yaml.
High-impact elements (watcher, egress, model, tool, order, secret,
authority) must be named exactly by a threat: a wildcard never models them,
so new high-impact drift fails until a threat names it. Catch-all selectors
(``watcher:*``, ``*``) fail the check.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "security" / "surface.lock.json"
THREAT_MODEL_PATH = ROOT / "security" / "threat-model.yaml"
CHILD_FLAG = "--collect-in-child"
CODE_ROOTS = ("market_agent", "funding_fee_avoidance", "web_trade/backend/web_trade", "cross_asset", "watchers")
EXCHANGE_CLIENT_METHODS = frozenset(
    {
        "order", "bulk_orders", "market_open", "market_close", "cancel", "cancel_by_cloid", "bulk_cancel",
        "bulk_cancel_by_cloid", "modify_order", "bulk_modify_orders_new", "update_leverage",
        "update_isolated_margin", "usd_transfer", "usd_class_transfer", "spot_transfer", "withdraw_from_bridge",
        "vault_usd_transfer", "approve_agent", "schedule_cancel",
    }
)
# Hosts the trading and evaluation code talks to that no watcher reveals.
# Each is checked against the code below, so a stale entry fails the build.
KNOWN_SERVICE_EGRESS: Mapping[str, str] = {
    "api.hyperliquid.xyz": "hyperliquid",
    "api.hyperliquid-testnet.xyz": "hyperliquid",
    "api.openai.com": "openai",
    "api.anthropic.com": "anthropic",
}
_MODEL_ID = re.compile(r"^(gpt-|o[0-9]|claude-|text-embedding-)[A-Za-z0-9.\-]+$")


def _git_files(pattern: str) -> List[Path]:
    output = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", pattern], capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [ROOT / item for item in output.split("\0") if item]


def _python_sources() -> List[Path]:
    files: List[Path] = []
    for root in CODE_ROOTS:
        files.extend(path for path in _git_files(f"{root}/*.py") if "/tests/" not in path.as_posix())
    return sorted(set(files))


def _parse(path: Path) -> Optional[ast.Module]:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def _rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------- collectors


class _IntrospectionContainer:
    """Just enough of a BackendContainer to build the app and list its routes.

    No route handler is ever called; the security layer only reads settings.
    """

    def __init__(self) -> None:
        import dataclasses

        from market_agent.backend.settings import BackendSettings

        settings = BackendSettings.from_env()
        # Introspection is environment-independent: always the development
        # shape with no external services, whatever the host's env says.
        replacements = {name: value for name, value in (
            ("environment", "development"), ("api_tokens_file", ""), ("redis_url", ""), ("postgres_dsn", ""),
        ) if hasattr(settings, name)}
        self.settings = dataclasses.replace(settings, **replacements) if dataclasses.is_dataclass(settings) else settings


def collect_routes() -> List[Tuple[str, str]]:
    from market_agent.backend.api import create_app as create_backend
    from web_trade.backend.web_trade.api import create_app as create_web_trade

    elements: List[Tuple[str, str]] = []
    for app_name, app, source in (
        ("backend", create_backend(container=_IntrospectionContainer()), "market_agent/backend/api.py"),  # type: ignore[arg-type]
        ("web_trade", create_web_trade(service=object(), token_auth=object()), "web_trade/backend/web_trade/api.py"),  # type: ignore[arg-type]
    ):
        for route in app.routes:
            methods = sorted(getattr(route, "methods", None) or ["WS"])
            for method in methods:
                if method == "HEAD":
                    continue
                elements.append((f"route:{app_name}:{method} {route.path}", source))  # type: ignore[attr-defined]
    return elements


def collect_watchers() -> List[Tuple[str, str]]:
    from watchers.free_sources import build_watchers
    from watchers.watcher_proxy_config import extract_watcher_urls, source_base

    elements: List[Tuple[str, str]] = []
    for watcher in build_watchers():
        base = source_base(getattr(watcher, "source_name", "")) or type(watcher).__name__
        module = type(watcher).__module__.replace(".", "/") + ".py"
        elements.append((f"watcher:{base}", module))
        urls = list(extract_watcher_urls(watcher))
        for attr in ("base_url", "api_base_url"):
            value = getattr(watcher, attr, None) or getattr(getattr(watcher, "client", None), attr, None)
            if isinstance(value, str):
                urls.append(value)
        for url in urls:
            host = (urlsplit(url).hostname or "").lower()
            if host:
                elements.append((f"egress:{host}", f"watcher:{base}"))
    for source, hosts in _policy_media_hosts().items():
        for host in hosts:
            elements.append((f"egress:{host}", f"media:{source}"))
    return elements


def _policy_media_hosts() -> Mapping[str, Sequence[str]]:
    from market_agent.security.policy import build_policy_data

    return build_policy_data("live")["watcher_fetch"]["media_hosts"]


def collect_service_egress(sources: Sequence[Path]) -> List[Tuple[str, str]]:
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in sources)
    try:
        import hyperliquid.utils.constants as hl_constants

        text += f"\n{hl_constants.MAINNET_API_URL}\n{hl_constants.TESTNET_API_URL}\n"
    except Exception:  # SDK missing: only the repository code counts
        pass
    elements = []
    for host, service in KNOWN_SERVICE_EGRESS.items():
        imported = re.search(rf"^\s*(?:from|import)\s+{service}\b", text, re.MULTILINE) is not None
        if host in text or (service in {"openai", "anthropic"} and imported):
            elements.append((f"egress:{host}", f"service:{service}"))
    return elements


def collect_env() -> List[Tuple[str, str]]:
    sys.path.insert(0, str(ROOT / "scripts" / "config"))
    import env_inventory

    inventory = env_inventory.scan(env_inventory.tracked_python_files())
    elements = []
    for name, reads in inventory.by_name().items():
        kind = "secret" if env_inventory.is_secret(name) else "env"
        elements.append((f"{kind}:{name}", reads[0].file))
    return elements


def _env_model_defaults() -> List[Tuple[str, str]]:
    sys.path.insert(0, str(ROOT / "scripts" / "config"))
    import env_inventory

    inventory = env_inventory.scan(env_inventory.tracked_python_files())
    found = []
    for name, reads in inventory.by_name().items():
        if not re.search(r"_MODEL(_ID)?$", name):
            continue
        for read in reads:
            if read.default and _MODEL_ID.match(read.default):
                found.append((read.default, f"{read.file} ({name})"))
    return found


def pinned_models() -> List[Tuple[str, str]]:
    """``[(model_id, where), ...]`` for every pinned model id (also used by model_supply_chain.py)."""
    from market_agent.workflow_model_routing import policies

    found: List[Tuple[str, str]] = []
    # AGT-10: config/model_policy.json is the single source of model IDs.
    try:
        policy_file = ROOT / "config" / "model_policy.json"
        for model_id in json.loads(policy_file.read_text(encoding="utf-8")).get("models", {}):
            found.append((model_id, "config/model_policy.json"))
    except (OSError, ValueError):
        pass
    for policy in policies().values():
        for tier in policy.tiers:
            found.append((tier.model, "market_agent/workflow_model_routing.py"))
    try:
        from market_agent.evaluation.judge import DEFAULT_JUDGE_MODEL

        found.append((DEFAULT_JUDGE_MODEL, "market_agent/evaluation/judge.py"))
    except Exception:
        pass
    found.extend(_env_model_defaults())
    for manifest in _git_files("prompts/*.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for tier in (data.get("release") or {}).get("supported_model_tiers") or []:
            found.append((f"gpt-5.6-{tier}", _rel(manifest)))
    return found


def collect_models() -> List[Tuple[str, str]]:
    return [(f"model:{model}", where) for model, where in pinned_models()]


def _tool_types(node: ast.AST) -> Iterable[str]:
    if isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            if isinstance(item, ast.Dict):
                for key, value in zip(item.keys, item.values):
                    if isinstance(key, ast.Constant) and key.value == "type" and isinstance(value, ast.Constant):
                        yield str(value.value)


def collect_tools(sources: Sequence[Path]) -> List[Tuple[str, str]]:
    elements = []
    for path in sources:
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            values: List[ast.AST] = []
            if isinstance(node, ast.Call):
                values.extend(keyword.value for keyword in node.keywords if keyword.arg == "tools")
            if isinstance(node, ast.Dict):
                values.extend(
                    value for key, value in zip(node.keys, node.values)
                    if isinstance(key, ast.Constant) and key.value == "tools"
                )
            for value in values:
                for tool in _tool_types(value):
                    elements.append((f"tool:{tool}", _rel(path)))
    return elements


def collect_authorities() -> List[Tuple[str, str]]:
    from market_agent import workflow_capabilities

    return [(f"authority:{name}", "market_agent/workflow_capabilities.py") for name in sorted(workflow_capabilities._RESERVED_AUTHORITY)]


def _calls_exchange(func: ast.AST) -> bool:
    for node in ast.walk(func):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in EXCHANGE_CLIENT_METHODS:
            continue
        receiver = node.func.value
        name = receiver.attr if isinstance(receiver, ast.Attribute) else getattr(receiver, "id", "")
        if "exchange" in str(name).lower():
            return True
    return False


def collect_order_paths(sources: Sequence[Path]) -> List[Tuple[str, str]]:
    elements = []
    for path in sources:
        tree = _parse(path)
        if tree is None:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and _calls_exchange(item):
                        elements.append((f"order:{node.name}.{item.name}", _rel(path)))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _calls_exchange(node):
                elements.append((f"order:{Path(path).stem}.{node.name}", _rel(path)))
    return elements


_LOCK_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)")


def collect_dependencies() -> List[Tuple[str, str]]:
    elements = []
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        match = _LOCK_LINE.match(line)
        if match:
            name = re.sub(r"[-_.]+", "-", match[1]).lower()
            elements.append((f"dep:{name}=={match[2]}", "requirements.lock"))
    package_json = ROOT / "web_trade" / "frontend" / "package.json"
    package_lock = ROOT / "web_trade" / "frontend" / "package-lock.json"
    if package_json.exists() and package_lock.exists():
        direct = json.loads(package_json.read_text(encoding="utf-8"))
        locked = json.loads(package_lock.read_text(encoding="utf-8")).get("packages", {})
        for section in ("dependencies", "devDependencies"):
            for name in sorted(direct.get(section, {}) or {}):
                version = (locked.get(f"node_modules/{name}") or {}).get("version", "unlocked")
                elements.append((f"dep:npm:{name}=={version}", "web_trade/frontend/package-lock.json"))
    return elements


def collect_binaries_and_jobs() -> List[Tuple[str, str]]:
    elements = []
    checksums = ROOT / "security" / "checksums.txt"
    if checksums.exists():
        for line in checksums.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.lstrip().startswith("#"):
                elements.append((f"binary:{parts[-1]}", "security/checksums.txt"))
    for path in _git_files("*.sh"):
        if re.search(r"install_.*cron.*\.sh$", path.name):
            elements.append((f"cron:{_rel(path)}", _rel(path)))
    return elements


def collect() -> Dict[str, List[str]]:
    sources = _python_sources()
    pairs: List[Tuple[str, str]] = []
    with contextlib.redirect_stdout(sys.stderr):
        pairs += collect_routes()
        pairs += collect_watchers()
        pairs += collect_service_egress(sources)
        pairs += collect_env()
        pairs += collect_models()
        pairs += collect_tools(sources)
        pairs += collect_authorities()
        pairs += collect_order_paths(sources)
        pairs += collect_dependencies()
        pairs += collect_binaries_and_jobs()
    inventory: Dict[str, Set[str]] = {}
    for element, where in pairs:
        inventory.setdefault(element, set()).add(where)
    return {element: sorted(where) for element, where in sorted(inventory.items())}


# --------------------------------------------------------------------------- child process


def _child_env() -> Dict[str, str]:
    keep = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "SYSTEMROOT") if name in os.environ}
    return {
        **keep,
        "PYTHONPATH": str(ROOT),
        "PYTHONHASHSEED": "0",
        "PYTHON_DOTENV_DISABLED": "1",
        # Introspection runs relaxed; an unset environment is strict (security/environment.py).
        "MARKET_AGENT_ENVIRONMENT": "development",
        # Placeholders so the env-gated Truth Social watcher is part of the surface.
        "TRUTHSOCIAL_HANDLE": "realDonaldTrump",
        "TRUTHSOCIAL_TOKEN": "surface-inventory-placeholder",
    }


def build_inventory() -> Dict[str, List[str]]:
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), CHILD_FLAG],
        cwd=str(ROOT), env=_child_env(), capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"surface inventory failed:\n{result.stderr[-4000:]}")
    return json.loads(result.stdout)


def render_lock(inventory: Mapping[str, Sequence[str]]) -> str:
    kinds: Dict[str, int] = {}
    for element in inventory:
        kind = element.split(":", 1)[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    document = {
        "schema_version": 1,
        "generated_by": "scripts/security/surface.py --write",
        "counts": dict(sorted(kinds.items())),
        "elements": {element: list(where) for element, where in inventory.items()},
    }
    return json.dumps(document, indent=1, sort_keys=False, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------- threat matching


def load_selectors(path: Path = THREAT_MODEL_PATH) -> Dict[str, List[str]]:
    import yaml

    model = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(threat.get("id")): [str(item) for item in threat.get("surfaces") or []] for threat in model.get("threats") or []}


def matches(element: str, selector: str) -> bool:
    return fnmatch.fnmatchcase(element, selector)


HIGH_IMPACT_KINDS = frozenset({"watcher", "tool", "model", "egress", "order", "secret", "authority"})
_CATCH_ALL = re.compile(r"^(?:[*?]+|[a-z]+:[*?]+)$")


def catch_all_selectors(selectors: Mapping[str, Sequence[str]]) -> List[str]:
    """Selectors such as ``watcher:*`` or ``*`` that would model every element of a kind."""
    return sorted({f"{threat}: {pattern}" for threat, group in selectors.items() for pattern in group
                   if _CATCH_ALL.match(pattern)})


def unmodeled(elements: Iterable[str], selectors: Mapping[str, Sequence[str]]) -> List[str]:
    """Elements no threat models. A high-impact element counts only when a
    threat names it exactly; other kinds may be matched by a narrow pattern."""
    patterns = [pattern for group in selectors.values() for pattern in group if not _CATCH_ALL.match(pattern)]
    exact = set(patterns)
    out = []
    for element in elements:
        if element.split(":", 1)[0] in HIGH_IMPACT_KINDS:
            if element not in exact:
                out.append(element)
        elif not any(matches(element, pattern) for pattern in patterns):
            out.append(element)
    return sorted(out)


def high_impact(elements: Iterable[str]) -> List[str]:
    """New watcher sources, tools, models, egress hosts, order paths, secrets and authorities."""
    return sorted(element for element in elements if element.split(":", 1)[0] in HIGH_IMPACT_KINDS)


def diff(old: Iterable[str], new: Iterable[str]) -> Tuple[List[str], List[str]]:
    before, after = set(old), set(new)
    return sorted(after - before), sorted(before - after)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if CHILD_FLAG in args_list:
        sys.path.insert(0, str(ROOT))
        print(json.dumps(collect()))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--print", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK_PATH)
    parser.add_argument("--threat-model", type=Path, default=THREAT_MODEL_PATH)
    args = parser.parse_args(args_list)
    inventory = build_inventory()
    if args.print:
        print(json.dumps(inventory, indent=1))
        return 0
    if args.write:
        args.lock.write_text(render_lock(inventory), encoding="utf-8")
        print(f"wrote {args.lock} ({len(inventory)} elements)")
    problems: List[str] = []
    if args.check:
        try:
            committed = json.loads(args.lock.read_text(encoding="utf-8")).get("elements", {})
        except (OSError, ValueError) as exc:
            committed = {}
            problems.append(f"cannot read {args.lock}: {exc}")
        added, removed = diff(committed, inventory)
        for element in high_impact(added):
            # Not a failure by itself: the workflow turns these into a focused review issue.
            print(f"high-impact surface drift: {element}")
        if added or removed:
            problems.append(
                "stale lock file: regenerate with `python scripts/security/surface.py --write` and commit it"
            )
            problems += [f"  new surface: {item}" for item in added]
            problems += [f"  removed surface: {item}" for item in removed]
    selectors = load_selectors(args.threat_model)
    for selector in catch_all_selectors(selectors):
        problems.append(f"catch-all selector {selector} models nothing; name elements or use a narrow pattern")
    for element in unmodeled(inventory, selectors):
        how = "name it exactly" if element.split(":", 1)[0] in HIGH_IMPACT_KINDS else "add it"
        problems.append(f"unmodeled surface: {element} ({how} in a threat's surfaces in {args.threat_model.name})")
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"surface ok: {len(inventory)} elements, all modeled")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
