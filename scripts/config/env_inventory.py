#!/usr/bin/env python3
"""Inventory every environment variable the tracked Python code reads.

The scan parses each file with ``ast`` (never regex) and records:

* ``os.getenv(NAME, default)`` and a bare ``getenv(...)`` imported from ``os``
* ``os.environ.get(NAME, default)``, ``os.environ.setdefault(...)``,
  ``os.environ[NAME]`` and ``NAME in os.environ``
* the same calls on a local alias of the environment, e.g.
  ``source = os.environ if env is None else env`` followed by
  ``source.get("RISK_MAX_LEVERAGE")`` or ``_env_float(source, "RISK_X", 1.0)``
* calls to small wrapper helpers whose body forwards one of their parameters to
  one of the reads above, e.g. ``_environment_value("MARKET_AGENT_API_PORT", "8080")``.
  Wrappers are found to a fixed point, so wrappers of wrappers count too.

Only string-literal names are recorded; reads with a computed name are counted
and listed with ``--dynamic``.

Usage::

    python scripts/config/env_inventory.py              # table: name, default, file:line
    python scripts/config/env_inventory.py --json       # machine-readable inventory
    python scripts/config/env_inventory.py --write      # regenerate .env.example
    python scripts/config/env_inventory.py --check      # exit 1 if code reads a name
                                                        # that .env.example does not list

``--check`` is meant for CI. It only compares names, so line numbers and
defaults drifting do not fail it; regenerate with ``--write`` when they do.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = REPO_ROOT / ".env.example"

ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
ENV_PARAM_NAMES = {"env", "environ"}

# Readers of a secret and its owner-only file variant (market_agent/execution/key_custody.py).
SECRET_PAIR_READERS = {"secret_from_environment"}

# Directories / files that are not part of the runtime configuration surface.
EXCLUDED_PARTS = {"tests", "node_modules", ".git", "venv", ".venv"}
EXCLUDED_PREFIXES = ("scripts/config/",)

# Variables owned by the OS, the interpreter or the test runner. Reading them is
# not configuration, so they never need to be in .env.example.
IGNORED_NAMES = {
    "HOME",
    "PATH",
    "USER",
    "USERNAME",
    "SHELL",
    "TERM",
    "TMPDIR",
    "PWD",
    "LANG",
    "TZ",
    "CI",
    "PYTHONPATH",
    "PYTEST_CURRENT_TEST",
    "VIRTUAL_ENV",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "INVOCATION_ID",
    "CREDENTIALS_DIRECTORY",
}

# A name is secret when one of its underscore-separated words is a secret word,
# unless it names a path, a flag or a prefix (HL_SECRET_KEY_FILE, HL_REQUIRE_KEY_FILE).
SECRET_WORDS = {"KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "COOKIE", "COOKIES", "CREDENTIAL", "CREDENTIALS", "DSN"}
NOT_SECRET_LAST_WORDS = {"FILE", "PATH", "DIR", "PREFIX", "ENABLED", "SECONDS"}


@dataclass
class EnvRead:
    name: str
    default: Optional[str]
    file: str
    line: int
    kind: str

    def location(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass
class Inventory:
    reads: List[EnvRead] = field(default_factory=list)
    dynamic: List[str] = field(default_factory=list)

    def names(self) -> Set[str]:
        return {read.name for read in self.reads}

    def by_name(self) -> Dict[str, List[EnvRead]]:
        grouped: Dict[str, List[EnvRead]] = {}
        for read in sorted(self.reads, key=lambda r: (r.name, r.file, r.line)):
            grouped.setdefault(read.name, []).append(read)
        return grouped


# --------------------------------------------------------------------------- file discovery


def tracked_python_files(root: Path = REPO_ROOT) -> List[Path]:
    try:
        output = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--", "*.py"],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
        candidates = [root / item for item in output.split("\0") if item]
    except (OSError, subprocess.CalledProcessError):
        candidates = sorted(root.rglob("*.py"))
    files = []
    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if any(part in EXCLUDED_PARTS for part in Path(rel).parts):
            continue
        if Path(rel).name.startswith("test_") or rel.startswith(EXCLUDED_PREFIXES):
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


# --------------------------------------------------------------------------- AST helpers


def _is_os_environ(node: ast.AST, environ_names: Set[str]) -> bool:
    """``os.environ`` or a bare ``environ`` imported from os."""

    if isinstance(node, ast.Attribute) and node.attr == "environ":
        return isinstance(node.value, ast.Name) and node.value.id == "os"
    return isinstance(node, ast.Name) and node.id in environ_names


def _mentions_os_environ(node: ast.AST, environ_names: Set[str]) -> bool:
    return any(_is_os_environ(child, environ_names) for child in ast.walk(node))


def _literal(node: Optional[ast.AST]) -> Optional[str]:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if node.value is None:
            return None
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        return str(node.value)
    try:
        return "<" + ast.unparse(node) + ">"
    except Exception:  # pragma: no cover - unparse handles every expression in 3.9+
        return "<expr>"


def _call_name(func: ast.AST) -> Optional[str]:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _arg(call: ast.Call, index: int, keyword: Optional[str] = None) -> Optional[ast.AST]:
    if index < len(call.args) and not any(isinstance(a, ast.Starred) for a in call.args[: index + 1]):
        return call.args[index]
    if keyword:
        for kw in call.keywords:
            if kw.arg == keyword:
                return kw.value
    return None


@dataclass(frozen=True)
class Wrapper:
    name_index: int
    name_param: str
    default_index: Optional[int]
    default_param: Optional[str]


class _ModuleScanner(ast.NodeVisitor):
    """Finds env reads in one module. ``wrappers`` is shared across modules."""

    def __init__(self, rel_path: str, wrappers: Dict[str, Wrapper], local_wrappers: Optional[Dict[str, Wrapper]] = None, local_defs: Optional[Set[str]] = None):
        self.rel_path = rel_path
        self.wrappers = wrappers
        self.local_wrappers = local_wrappers or {}
        self.local_defs = local_defs or set()
        # loop variable -> literal names, for ``for key in ("A", "B"): os.getenv(key)``
        self.loop_literals: Dict[str, List[str]] = {}
        self.environ_names: Set[str] = set()
        self.getenv_names: Set[str] = set()
        self.alias_stack: List[Set[str]] = [set()]
        self.reads: List[EnvRead] = []
        self.dynamic: List[str] = []
        # (function name, param name, param index) for wrapper discovery
        self.param_stack: List[Tuple[str, List[str]]] = []
        self.found_wrappers: Dict[str, Wrapper] = {}

    # --- imports -----------------------------------------------------------------
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "os":
            for alias in node.names:
                if alias.name == "environ":
                    self.environ_names.add(alias.asname or "environ")
                elif alias.name == "getenv":
                    self.getenv_names.add(alias.asname or "getenv")
        self.generic_visit(node)

    # --- scopes ------------------------------------------------------------------
    def _visit_function(self, node: ast.AST) -> None:
        params = [a.arg for a in node.args.posonlyargs + node.args.args]
        if params and params[0] in {"self", "cls"}:
            params = params[1:]
        self.param_stack.append((node.name, params))
        # A parameter called ``env``/``environ`` is the injectable environment mapping
        # (``def from_env(cls, env=None)``, ``def _symbols_env(env: Mapping[str, str])``).
        all_params = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        self.alias_stack.append({a.arg for a in all_params if a.arg in ENV_PARAM_NAMES})
        self.generic_visit(node)
        self.alias_stack.pop()
        self.param_stack.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_For(self, node: ast.For) -> None:
        values = None
        if isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List, ast.Set)):
            elts = node.iter.elts
            if elts and all(isinstance(e, ast.Constant) and isinstance(e.value, str) and ENV_NAME_RE.match(e.value) for e in elts):
                values = [e.value for e in elts]
        if values is None:
            self.generic_visit(node)
            return
        previous = self.loop_literals.get(node.target.id)
        self.loop_literals[node.target.id] = values
        self.generic_visit(node)
        if previous is None:
            self.loop_literals.pop(node.target.id, None)
        else:
            self.loop_literals[node.target.id] = previous

    def _aliases(self) -> Set[str]:
        merged: Set[str] = set()
        for scope in self.alias_stack:
            merged |= scope
        return merged

    def _is_env_mapping(self, node: ast.AST) -> bool:
        if _is_os_environ(node, self.environ_names):
            return True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            return f"self.{node.attr}" in self._aliases()
        return isinstance(node, ast.Name) and node.id in self._aliases()

    def visit_Assign(self, node: ast.Assign) -> None:
        self._record_alias(node.targets, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._record_alias([node.target], node.value)
        self.generic_visit(node)

    def _record_alias(self, targets: Sequence[ast.AST], value: ast.AST) -> None:
        # ``source = os.environ if env is None else env``, ``env = dict(os.environ)``,
        # ``env = os.environ.copy()``. A plain read such as ``x = os.getenv(...)`` is not an alias.
        if isinstance(value, ast.Call) and self._env_read_call(value) is not None:
            return
        if isinstance(value, ast.Subscript):
            return
        if not _mentions_os_environ(value, self.environ_names):
            return
        for target in targets:
            if isinstance(target, ast.Name):
                self.alias_stack[-1].add(target.id)
            elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                self.alias_stack[0].add(f"self.{target.attr}")

    # --- reads -------------------------------------------------------------------
    def _env_read_call(self, node: ast.Call) -> Optional[Tuple[str, Optional[ast.AST], Optional[ast.AST]]]:
        """Return (kind, name_node, default_node) when ``node`` reads the environment."""

        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "getenv" and isinstance(func.value, ast.Name) and func.value.id == "os":
            return "getenv", _arg(node, 0, "key"), _arg(node, 1, "default")
        if isinstance(func, ast.Name) and func.id in self.getenv_names:
            return "getenv", _arg(node, 0, "key"), _arg(node, 1, "default")
        if isinstance(func, ast.Attribute) and func.attr in {"get", "setdefault", "pop"} and self._is_env_mapping(func.value):
            return f"environ.{func.attr}", _arg(node, 0, "key"), _arg(node, 1, "default")
        return None

    def _record(self, kind: str, name_node: Optional[ast.AST], default_node: Optional[ast.AST], lineno: int) -> None:
        if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
            if ENV_NAME_RE.match(name_node.value):
                self.reads.append(EnvRead(name_node.value, _literal(default_node), self.rel_path, lineno, kind))
            return
        if isinstance(name_node, ast.Name) and name_node.id in self.loop_literals:
            for value in self.loop_literals[name_node.id]:
                self.reads.append(EnvRead(value, _literal(default_node), self.rel_path, lineno, kind + ":loop"))
            return
        # ``os.getenv(name, str(default))`` inside a wrapper: unwrap the str().
        if (
            isinstance(default_node, ast.Call)
            and isinstance(default_node.func, ast.Name)
            and default_node.func.id == "str"
            and len(default_node.args) == 1
            and isinstance(default_node.args[0], ast.Name)
        ):
            default_node = default_node.args[0]
        # Non-literal name: maybe this function is a wrapper around the read.
        if isinstance(name_node, ast.Name) and self.param_stack:
            fn_name, params = self.param_stack[-1]
            if name_node.id in params:
                default_param = default_node.id if isinstance(default_node, ast.Name) and default_node.id in params else None
                self.found_wrappers.setdefault(
                    fn_name,
                    Wrapper(
                        params.index(name_node.id),
                        name_node.id,
                        params.index(default_param) if default_param else None,
                        default_param,
                    ),
                )
                return
        try:
            expr = ast.unparse(name_node) if name_node is not None else "<missing>"
        except Exception:  # pragma: no cover
            expr = "<expr>"
        self.dynamic.append(f"{self.rel_path}:{lineno} {kind}({expr})")

    def visit_Call(self, node: ast.Call) -> None:
        read = self._env_read_call(node)
        if read is not None:
            self._record(read[0], read[1], read[2], node.lineno)
        elif (_call_name(node.func) or "") in SECRET_PAIR_READERS:
            # ``secret_from_environment(source, "NAME", "NAME_FILE")`` reads both names.
            for name_node in node.args[1:3]:
                self._record("secret-pair", name_node, None, node.lineno)
        else:
            self._visit_wrapper_call(node)
        self.generic_visit(node)

    def _visit_wrapper_call(self, node: ast.Call) -> None:
        name = _call_name(node.func) or ""
        if name in self.local_wrappers:
            wrapper = self.local_wrappers[name]
        elif name in self.local_defs:
            wrapper = None  # a local helper with the same name as a wrapper elsewhere
        else:
            wrapper = self.wrappers.get(name)
        if wrapper is not None:
            name_node = _arg(node, wrapper.name_index, wrapper.name_param)
            default_node = (
                _arg(node, wrapper.default_index, wrapper.default_param) if wrapper.default_index is not None else None
            )
            # A method wrapper called on an instance shifts nothing (self was dropped).
            if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                self._record(f"wrapper:{name}", name_node, default_node, node.lineno)
                return
            if isinstance(name_node, ast.Name):
                self._record(f"wrapper:{name}", name_node, default_node, node.lineno)
                return
        # ``_env_float(source, "RISK_X", 1.0)``: an env mapping passed next to a literal name.
        args = node.args
        for index, value in enumerate(args[:-1]):
            if self._is_env_mapping(value):
                candidate = args[index + 1]
                if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str) and ENV_NAME_RE.match(candidate.value):
                    default = args[index + 2] if index + 2 < len(args) else None
                    self._record(f"mapping-arg:{name}", candidate, default, node.lineno)
                break

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load) and self._is_env_mapping(node.value):
            self._record("environ[]", node.slice, None, node.lineno)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and self._is_env_mapping(node.comparators[0])
            and isinstance(node.left, ast.Constant)
        ):
            self._record("in-environ", node.left, None, node.lineno)
        self.generic_visit(node)


def _parse(path: Path) -> Optional[ast.Module]:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError) as exc:
        print(f"[env_inventory] skipping {path}: {exc}", file=sys.stderr)
        return None


def scan(files: Iterable[Path], root: Path = REPO_ROOT) -> Inventory:
    modules = []
    for path in files:
        tree = _parse(path)
        if tree is not None:
            try:
                rel = path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                rel = path.as_posix()
            modules.append((rel, tree))

    local_defs = {
        rel: {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for rel, tree in modules
    }
    local_wrappers: Dict[str, Dict[str, Wrapper]] = {rel: {} for rel, _ in modules}
    wrappers: Dict[str, Wrapper] = {}
    # Fixed point: each pass can discover wrappers of the wrappers found so far.
    for _ in range(6):
        before = (dict(wrappers), {k: dict(v) for k, v in local_wrappers.items()})
        for rel, tree in modules:
            scanner = _ModuleScanner(rel, wrappers, local_wrappers[rel], local_defs[rel])
            scanner.visit(tree)
            for key, value in scanner.found_wrappers.items():
                local_wrappers[rel].setdefault(key, value)
                wrappers.setdefault(key, value)
        if (wrappers, local_wrappers) == before:
            break

    inventory = Inventory()
    for rel, tree in modules:
        scanner = _ModuleScanner(rel, wrappers, local_wrappers[rel], local_defs[rel])
        scanner.visit(tree)
        inventory.reads.extend(r for r in scanner.reads if r.name not in IGNORED_NAMES)
        inventory.dynamic.extend(scanner.dynamic)
    return inventory


# --------------------------------------------------------------------------- grouping and docs

GROUPS: List[Tuple[str, str]] = [
    ("exchange", "Exchange and execution (Hyperliquid)"),
    ("risk", "Risk guard, loss limits and position management"),
    ("openai", "OpenAI / Anthropic model routing"),
    ("trader", "Trader loop, events and logs (unified_market_agent.py)"),
    ("watchers", "Watchers (watch_free_sources_modular.py and watchers/)"),
    ("proxy", "Proxy"),
    ("backend", "Backend API and governed workflow (python -m market_agent.backend)"),
    ("web_trade", "web_trade"),
    ("funding", "Funding fee avoidance bot"),
    ("evaluation", "Evaluation"),
    ("cross_asset", "Cross-asset trend fetcher"),
    ("deploy", "Deployment and supervision"),
    ("other", "Other"),
]


def classify(name: str, files: Sequence[str]) -> str:
    first = files[0] if files else ""
    in_files = lambda *prefixes: any(f.startswith(prefixes) for f in files)  # noqa: E731
    if name.startswith(("FUNDING_", "FFA_")) or in_files("funding_fee_avoidance/") and not in_files("market_agent/", "unified_market_agent.py"):
        return "funding"
    if name.startswith("WEB_TRADE_") or (in_files("web_trade/") and not in_files("market_agent/", "unified_market_agent.py")):
        return "web_trade"
    if name.startswith(("TRADER_STATUS", "WATCHER_STATUS", "TRADER_LOCK")):
        return "deploy"
    if name.startswith(("RISK_", "TRADING_HALT", "MAX_PLANNED_LOSS", "MAX_TRADE_LOSS", "PLANNED_MAX_LOSS", "LOCAL_RISK", "LOCAL_SIZE", "LOCAL_NO_CHANGE")):
        return "risk"
    if name.startswith(("OPENAI_", "LLM_")) and not name.startswith("OPENAI_API_KEY_FILE"):
        return "openai"
    if name in {"LIVE_LLM_PROVIDER", "WORKFLOW_LLM_PROVIDER", "ANTHROPIC_WEB_SEARCH_TOOL_PRICE_PER_1K_USD"}:
        return "openai"
    if name.startswith(("HL_", "HYPERLIQUID_")) or name in {"ENABLE_LIVE_TRADING", "TRADE_SYMBOL"} or first.startswith(("market_agent/exchange.py", "market_agent/execution/")):
        return "exchange"
    if "PROXY" in name or name.startswith(("MIHOMO_", "CLASH_")) or in_files("scripts/proxy/"):
        return "proxy"
    if name.startswith("EVAL") or "_EVAL_" in name or first.startswith(("evaluation/", "evals/", "market_agent/evaluation", "market_agent/workflow_eval")):
        return "evaluation"
    if name.startswith("MARKET_AGENT_") or first.startswith(("market_agent/backend/", "market_agent/workflow_")):
        return "backend"
    if name.startswith(("OPENAI_", "LLM_")):
        return "openai"
    if in_files("watchers/", "watch_", "soak_", "probe_", "gate_then_run") and not in_files("market_agent/", "unified_market_agent.py"):
        return "watchers"
    if name.startswith(("WATCH_", "TRUTH")):
        return "watchers"
    if in_files("cross_asset/"):
        return "cross_asset"
    if in_files("market_agent/", "unified_market_agent.py"):
        return "trader"
    return "other"


def is_secret(name: str) -> bool:
    if name in KNOWN_NOT_SECRET:
        return False
    if name in KNOWN_SECRET:
        return True
    words = name.split("_")
    if words[-1] in NOT_SECRET_LAST_WORDS:
        return False
    return any(word in SECRET_WORDS for word in words) or name.startswith("TROJANFLARE_SUBSCRIPTION_URL")


KNOWN_SECRET = {
    "HL_SECRET_KEY",
    "OPENAI_API_KEY",
    "MARKET_AGENT_API_TOKEN",
    "MARKET_AGENT_ADMIN_CAPABILITY_SECRET",
    "MARKET_AGENT_POSTGRES_DSN",
    "FUNDING_HEDGE_SECRET_KEY",
    "TRUTHSOCIAL_TOKEN",
}
KNOWN_NOT_SECRET = {"HL_SECRET_KEY_FILE", "HL_REQUIRE_KEY_FILE", "OPENAI_PROMPT_CACHE_KEY_PREFIX"}
# Subscription URLs embed an account token, so they are treated as secrets too.

# One-line purposes. Anything not listed falls back to a short hint derived from the name.
PURPOSES: Dict[str, str] = {
    "ENABLE_LIVE_TRADING": "Master switch. false = every order is a dry run. Leave false outside production.",
    "SECURITY_POLICY_PRESET": "Security policy preset: dev (default), testnet, shadow or live (security/policy/). Live trading needs a non-dev preset.",
    "HYPERLIQUID_NETWORK": "mainnet or testnet. Live trading refuses to start unless set explicitly.",
    "HL_ACCOUNT_ADDRESS": "0x address of the trading account (read-only data and the account orders act on).",
    "HL_SECRET_KEY_FILE": "Path to an owner-only (chmod 600) file holding the API-wallet signing key. Preferred over HL_SECRET_KEY.",
    "HL_SECRET_KEY": "Signing key in the environment. Discouraged: every watcher loads .env. Use HL_SECRET_KEY_FILE.",
    "HL_REQUIRE_KEY_FILE": "true refuses the HL_SECRET_KEY fallback and requires HL_SECRET_KEY_FILE.",
    "HL_SIGNER": "local (default, development): the trader loads the key. remote: the signer daemon holds it (SAFE-03); required for live trading in production.",
    "HL_SIGNER_SOCKET": "Unix socket of the signer daemon (python -m market_agent.execution.signer).",
    "HL_SIGNER_SOCKET_MODE": "Signer socket mode: 0600 (same user) or 0660 with HL_SIGNER_SOCKET_GROUP.",
    "HL_SIGNER_SOCKET_GROUP": "Group of the signer socket when its mode is 0660 (the trader user is a member).",
    "HL_SIGNER_ALLOWED_UIDS": "Comma-separated peer uids (SO_PEERCRED) the signer accepts besides its own.",
    "HL_SIGNER_PERP_DEXS": "Builder perp dexes whose asset ids the signer names; a risk increase on an asset it cannot name is refused.",
    "HL_SIGNER_RATE_MULTIPLIER": "Signer backstop: risk-increasing signatures per minute = RISK orders/min cap x this.",
    "HL_SIGNER_MAX_NONCE_SKEW_MS": "The signer refuses actions whose nonce is further than this from its clock.",
    "HL_SIGNER_TIMEOUT_SECONDS": "Trader-side timeout of one request to the signer daemon.",
    "HL_SIGNER_MAX_VALIDITY_SECONDS": "Signed expiresAfter window for risk increases (default 5); same value on trader and signer.",
    "HL_SIGNER_EXIT_VALIDITY_SECONDS": "Signed expiresAfter window for exits, stops and cancels (default 60); same on trader and signer.",
    "HL_SIGNER_MAX_CONNECTIONS": "Signer: concurrent socket connections; extra ones are refused at once (default 8).",
    "HL_SIGNER_REQUEST_DEADLINE_SECONDS": "Signer: deadline for reading one whole request (default 2).",
    "HL_SIGNER_MAX_REQUEST_BYTES": "Signer: largest request accepted (default 65536).",
    "HL_SIGNER_ALLOW_DEADMAN_REMOVAL": "Signer: true allows scheduleCancel without a time (removing the dead man's switch) in strict mode.",
    "HL_ALLOW_MAIN_WALLET_SIGNER": "true allows signing with the account's own key instead of an API wallet (not recommended).",
    "HL_USER_FILLS_ADDRESS": "Address whose fills the websocket follows (defaults to HL_ACCOUNT_ADDRESS).",
    "HYPERLIQUID_SLIPPAGE": "Max slippage fraction for market orders (0.01 = 1%).",
    "HYPERLIQUID_EXCHANGE_TIMEOUT_SECONDS": "HTTP timeout for exchange calls.",
    "TRADE_SYMBOL": "Configured trade symbol for the trader.",
    "MAX_PLANNED_LOSS_RATIO": "Max planned loss per trade as a fraction of equity (0.01 = 1%). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "MAX_PLANNED_LOSS_FRACTION": "Legacy alias for MAX_PLANNED_LOSS_RATIO.",
    "MAX_PLANNED_LOSS_USD": "Fallback per-trade planned loss cap in USD when equity is unknown.",
    "MAX_TRADE_LOSS_USD": "Legacy alias for MAX_PLANNED_LOSS_USD.",
    "PLANNED_MAX_LOSS_USD": "Legacy alias for MAX_PLANNED_LOSS_USD.",
    "RISK_MAX_LEVERAGE": "Hard leverage cap applied to every risk-increasing order (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_POSITION_NOTIONAL_TO_EQUITY": "Max position notional as a multiple of equity (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_ORDER_NOTIONAL_USD": "Max notional of one order in USD (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_POSITION_NOTIONAL_USD": "Max position notional in USD (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_DAILY_LOSS_LIMIT_RATIO": "Halt new risk after this daily loss as a fraction of start-of-day equity. Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_DRAWDOWN_RATIO": "Halt new risk after this drawdown from peak equity. Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_RISK_ORDERS_PER_MINUTE": "Rate cap on risk-increasing orders. Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_SYMBOL_ALLOWLIST": "Comma-separated symbols the guard allows (empty = all). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_TOTAL_NOTIONAL_USD": "Max total notional across all symbols after an order, in USD (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_TOTAL_NOTIONAL_TO_EQUITY": "Max total notional across all symbols as a multiple of equity (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_ENTRY_DEVIATION_FROM_MARK": "Max |entry - mark| / mark for a risk-increasing order (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_MARK_AGE_SECONDS": "Max age of the mark price read the price band uses (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_EVENT_AGE_SECONDS": "Max age of the event behind an event-triggered decision (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_MAX_PLANNED_LOSS_TO_EQUITY": "Guard ceiling on an order's planned loss to its stop as a fraction of equity; strict mode then requires a stop (0 disables). Override of security/policy; honoured only with SECURITY_POLICY_PRESET=dev.",
    "RISK_FLATTEN_ON_STOP_FAILURE": "Close the position and halt when a protective stop cannot be placed.",
    "RISK_ALLOW_UNSAFE_LIMITS": "Explicit override for runtime_config soft bounds (loss ratio > 5%, caps disabled while live).",
    "TRADING_HALT_PATH": "Halt file shared by every process; python -m market_agent.execution halt writes it.",
    "TRADING_HALTED": "true halts all risk-increasing orders regardless of the halt file.",
    "RISK_GUARD_STATE_PATH": "Persisted guard state (daily start equity, peak equity, order timestamps).",
    "RISK_SESSION_STATE_PATH": "Persisted TP/SL risk session state for restart recovery.",
    "TRADER_LOCK_DIR": "Directory of the per-account flock that keeps a single active trader.",
    "TRADER_LEASE_BACKEND": "redis: cross-host leader lease with a fencing token (SAFE-07); empty: local flock only.",
    "TRADER_LEASE_REDIS_URL": "Redis URL of the trader lease (falls back to MARKET_AGENT_REDIS_URL).",
    "TRADER_LEASE_TTL_MS": "Trader lease time-to-live; renewed every third of it. A standby takes over after it expires.",
    "TRADER_LEASE_WAIT_POLL_SECONDS": "How often a standby trader retries the lease.",
    "TRADER_REQUIRE_LEASE": "true: live trading in production refuses to start without a lease backend.",
    "RISK_LOOP_TICK_SECONDS": "Tick of the risk thread that steps the risk session during model calls (SAFE-04); default RISK_POLL_SECONDS.",
    "RISK_LOOP_THREAD_ENABLED": "false turns the SAFE-04 risk thread off (the risk step then pauses during model calls).",
    "TRADER_STATUS_PORT": "Port of the trader's GET /healthz endpoint.",
    "WATCHER_STATUS_PORT": "Port of the watchers' GET /healthz endpoint.",
    "OPENAI_API_KEY": "OpenAI API key.",
    "LLM_PROVIDER": "Model provider of every LLM path: openai (default) or anthropic (same-level Claude models, config/model_policy.json claude_equivalents). Any other value fails at startup.",
    "LIVE_LLM_PROVIDER": "Overrides LLM_PROVIDER for the trader's live engine: openai or anthropic.",
    "WORKFLOW_LLM_PROVIDER": "Overrides LLM_PROVIDER for the governed workflow: openai or anthropic (Anthropic has no embeddings: local hashing embedding).",
    "ANTHROPIC_API_KEY": "Anthropic API key (Claude: LLM_PROVIDER=anthropic, evaluation judge, security reviewers). Write it yourself; never commit it.",
    "ANTHROPIC_AUTH_TOKEN": "Anthropic OAuth bearer token, an alternative to ANTHROPIC_API_KEY in the SDK credential chain.",
    "ANTHROPIC_PROFILE": "Anthropic SDK credential profile name (alternative to ANTHROPIC_API_KEY).",
    "ANTHROPIC_IDENTITY_TOKEN": "Anthropic workload identity federation token (alternative to ANTHROPIC_API_KEY).",
    "ANTHROPIC_IDENTITY_TOKEN_FILE": "File with the Anthropic workload identity federation token.",
    "ANTHROPIC_WEB_SEARCH_TOOL_PRICE_PER_1K_USD": "Overrides the Anthropic web search price per 1,000 searches (model policy tools.anthropic_web_search).",
    "OPENAI_ACTIVE_MODEL": "Model for active (scheduled) planning queries. With LLM_PROVIDER=anthropic it is mapped to its Claude equivalent (or name a Claude model).",
    "OPENAI_PASSIVE_MODEL": "Model for passive (event-driven) queries. With LLM_PROVIDER=anthropic it is mapped to its Claude equivalent.",
    "OPENAI_FALLBACK_MODEL": "Cheaper model for non-decision phases only (empty disables it). With LLM_PROVIDER=anthropic it is mapped to its Claude equivalent.",
    "OPENAI_REQUEST_TIMEOUT_SECONDS": "Default request timeout for model calls.",
    "OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS": "Request timeout for active model calls.",
    "OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS": "Request timeout for passive model calls.",
    "OPENAI_MAX_ATTEMPTS": "Attempts per model call before giving up.",
    "OPENAI_RETRY_DELAY_SECONDS": "Delay between model call attempts.",
    "MAIN_LOOP_SLEEP_SECONDS": "Trader main loop sleep.",
    "PLAYBOOK_POLL_SECONDS": "How often the active playbook is re-evaluated.",
    "RISK_POLL_SECONDS": "How often the risk session polls position and stops.",
    "ACTIVE_QUERY_INTERVAL_SECONDS": "Interval between active planning queries.",
    "ACTIVE_MANAGEMENT_QUERY_INTERVAL_SECONDS": "Interval between active queries while managing a position.",
    "LLM_QUERY_INTERVAL_SECONDS": "Legacy alias for ACTIVE_QUERY_INTERVAL_SECONDS.",
    "EVENTS_JSONL_PATH": "Event file the trader tails (written by the watchers).",
    "WATCH_EVENTS_PATH": "Legacy alias for EVENTS_JSONL_PATH.",
    "WATCH_POLL_ISOLATION": "process (each poll in a child killed at its timeout) or thread (REL-06).",
    "WATCH_RESTART_BACKOFF_BASE_SECONDS": "First backoff after a failed or hung poll; doubles per consecutive failure.",
    "WATCH_RESTART_BACKOFF_MAX_SECONDS": "Cap on the per-source restart backoff.",
    "WATCH_HEARTBEAT_PATH": "Per-source heartbeat JSON (default <WATCH_OUTPUT_DIR>/heartbeat.json).",
    "WATCH_HEARTBEAT_WRITE_SECONDS": "Minimum time between heartbeat file rewrites.",
    "WATCH_DEDUP_MAX_KEYS": "Size cap of the event-log deduplication index (oldest evicted first).",
    "WATCH_DEDUP_WINDOW_SECONDS": "Forget event-log dedup keys older than this; 0 keeps them until the size cap.",
    "WATCH_LOG_FILE": "Also write watcher logs to this rotated file; empty leaves rotation to journald or Docker.",
    "WATCH_LOG_MAX_BYTES": "Rotate WATCH_LOG_FILE at this size.",
    "WATCH_LOG_BACKUP_COUNT": "Rotated WATCH_LOG_FILE copies kept.",
    "MARKET_AGENT_ENVIRONMENT": "development, staging or production. Production enables the governed app and strict checks.",
    "MARKET_AGENT_API_TOKEN": "Bearer token for the backend API.",
    "MARKET_AGENT_API_HOST": "Bind address of the backend API.",
    "MARKET_AGENT_API_PORT": "Port of the backend API.",
    "MARKET_AGENT_REDIS_URL": "Redis URL for the message bus and cache.",
    "MARKET_AGENT_POSTGRES_DSN": "Postgres DSN (contains credentials).",
    "MARKET_AGENT_ADMIN_CAPABILITY_SECRET": "HMAC secret for admin capabilities (>= 32 bytes).",
    "SAFETY_STATE_KEY_FILE": "Owner-only file (>= 32 random bytes, the same on every host of the account) whose key HMAC-signs the shared halt and guard state in Redis; required in strict mode.",
    "SAFETY_STATE_KEY": "The shared-safety HMAC key itself (prefer SAFETY_STATE_KEY_FILE; never both).",
    "HALT_CONTROL_KEY_FILE": "Owner-only file (>= 32 random bytes) whose key signs resume requests and approvals; read only by the halt helper (market_agent/execution/halt_helper.py), required in strict mode.",
    "HALT_CONTROL_KEY": "The halt-control HMAC key itself (prefer HALT_CONTROL_KEY_FILE; never both).",
    "REDIS_USERNAME": "This process's Redis ACL user, added to TRADER_LEASE_REDIS_URL (deploy/docker/redis/users.acl.example).",
    "REDIS_PASSWORD_FILE": "Owner-only file holding this process's Redis ACL password (added to TRADER_LEASE_REDIS_URL).",
    "REDIS_PASSWORD": "The Redis ACL password itself (prefer REDIS_PASSWORD_FILE; never both).",
    "MARKET_AGENT_POSTGRES_DSN_FILE": "Owner-only file holding the Postgres DSN (instead of MARKET_AGENT_POSTGRES_DSN).",
    "MARKET_AGENT_ADMIN_CAPABILITY_SECRET_FILE": "Owner-only file holding MARKET_AGENT_ADMIN_CAPABILITY_SECRET.",
    "WORKFLOW_APPROVAL_WEBHOOK_SECRET_FILE": "Owner-only file holding WORKFLOW_APPROVAL_WEBHOOK_SECRET.",
}


def purpose_for(name: str) -> str:
    if name in PURPOSES:
        return PURPOSES[name]
    hints = [
        ("_ENABLED", "Toggle (true/false)."),
        ("ENABLE_", "Toggle (true/false)."),
        ("_PATH", "File path."),
        ("_DIR", "Directory."),
        ("_SECONDS", "Duration in seconds."),
        ("_URL", "URL."),
        ("_MODEL", "Model name."),
        ("_PORT", "Port."),
    ]
    for marker, hint in hints:
        if marker in name:
            return hint
    return ""


# Values written uncommented into .env.example: safe, explicit choices that match
# config/production.env.example. Every other variable is written commented out,
# so copying .env.example to .env changes nothing until a line is uncommented.
EXPLICIT_VALUES: Dict[str, str] = {
    "ENABLE_LIVE_TRADING": "false",
    "HYPERLIQUID_NETWORK": "testnet",
    "HL_REQUIRE_KEY_FILE": "true",
}


# Documented even though no tracked Python file reads them (shell scripts, deploy
# files, or endpoints another change adds). (default, purpose, where)
EXTRA_DOCUMENTED: Dict[str, Tuple[str, str, str]] = {
    "TRADER_STATUS_PORT": ("9310", PURPOSES["TRADER_STATUS_PORT"], "deploy/"),
    "WATCHER_STATUS_PORT": ("9311", PURPOSES["WATCHER_STATUS_PORT"], "deploy/"),
    # Read by market_agent/runtime_config.py through its field table, which the AST scan cannot see.
    "RISK_ALLOW_UNSAFE_LIMITS": ("false", PURPOSES["RISK_ALLOW_UNSAFE_LIMITS"], "market_agent/runtime_config.py"),
    "WEB_TRADE_ALLOW_PUBLIC_TUNNEL": ("false", "true allows web_trade's public quick tunnel.", "web_trade/scripts/run_with_quick_tunnel.sh"),
    # Risk-limit overrides read through market_agent/security/policy.py RISK_ENV_OVERRIDES
    # (dev preset only); the limits themselves live in security/policy/*.yaml.
    **{
        name: ("", PURPOSES.get(name, "Legacy alias for MAX_PLANNED_LOSS_RATIO (dev preset only)."), "market_agent/security/policy.py")
        for name in (
            "RISK_MAX_LEVERAGE", "RISK_MAX_POSITION_NOTIONAL_TO_EQUITY", "RISK_MAX_ORDER_NOTIONAL_USD",
            "RISK_MAX_POSITION_NOTIONAL_USD", "RISK_DAILY_LOSS_LIMIT_RATIO", "RISK_MAX_DRAWDOWN_RATIO",
            "RISK_MAX_RISK_ORDERS_PER_MINUTE", "RISK_SYMBOL_ALLOWLIST", "MAX_PLANNED_LOSS_RATIO",
            "MAX_PLANNED_LOSS_FRACTION", "RISK_MAX_TOTAL_NOTIONAL_USD", "RISK_MAX_TOTAL_NOTIONAL_TO_EQUITY",
            "RISK_MAX_ENTRY_DEVIATION_FROM_MARK", "RISK_MAX_MARK_AGE_SECONDS", "RISK_MAX_EVENT_AGE_SECONDS",
            "RISK_MAX_PLANNED_LOSS_TO_EQUITY",
        )
    },
}


def _format_default(reads: Sequence[EnvRead]) -> Tuple[str, List[str]]:
    defaults: List[str] = []
    for read in reads:
        value = read.default if read.default is not None else ""
        if value not in defaults:
            defaults.append(value)
    literal = [d for d in defaults if not d.startswith("<")]
    chosen = literal[0] if literal else ""
    return chosen, defaults


def render_env_example(inventory: Inventory) -> str:
    grouped = inventory.by_name()
    for name, (default, _purpose, where) in EXTRA_DOCUMENTED.items():
        if name not in grouped:
            grouped[name] = [EnvRead(name, default, where, 0, "documented")]
    sections: Dict[str, List[str]] = {key: [] for key, _ in GROUPS}
    for name, reads in grouped.items():
        files = list(dict.fromkeys(r.file for r in reads))
        sections[classify(name, files)].append(name)

    lines = [
        "# agent-trader environment reference. GENERATED by scripts/config/env_inventory.py --write.",
        "# Do not hand-edit variable lines; edit PURPOSES/EXPLICIT_VALUES in the script and regenerate.",
        "# CI runs `python scripts/config/env_inventory.py --check`, which fails when code reads a",
        "# variable that is not listed here.",
        "#",
        "# Every line is commented out except a few explicit safe choices, so copying this file to",
        "# .env changes no behaviour until you uncomment a line. The value shown is the default in code.",
        "# `defaults differ` means two call sites use different defaults: set the variable explicitly.",
        "# Secrets have empty values. Never commit real secrets; the signing key belongs in the file",
        "# named by HL_SECRET_KEY_FILE (or a systemd/compose secret), not in this file.",
        "# Safety-critical trader settings are validated at start-up by market_agent/runtime_config.py.",
        "",
    ]
    for key, title in GROUPS:
        names = sorted(sections[key])
        if not names:
            continue
        lines.append("#" * 78)
        lines.append(f"# {title}")
        lines.append("#" * 78)
        lines.append("")
        for name in names:
            reads = grouped[name]
            files = list(dict.fromkeys(r.file for r in reads))
            where = ", ".join(files[:3]) + (f" (+{len(files) - 3} more)" if len(files) > 3 else "")
            purpose = purpose_for(name) or EXTRA_DOCUMENTED.get(name, ("", "", ""))[1]
            secret = is_secret(name)
            chosen, defaults = _format_default(reads)
            comment = f"# {purpose} " if purpose else "# "
            comment += f"[{where}]"
            lines.append(comment.rstrip())
            if secret:
                lines.append("# SECRET: leave empty here; provide it from a secret store or an owner-only file.")
                lines.append(f"# {name}=")
            else:
                literal = [d for d in defaults if not d.startswith("<")]
                computed = [d[1:-1] for d in defaults if d.startswith("<")]
                if len(literal) > 1:
                    lines.append("# defaults differ by call site: " + ", ".join(repr(d) for d in literal))
                if computed:
                    lines.append("# default computed in code: " + " | ".join(computed))
                if name in EXPLICIT_VALUES:
                    lines.append(f"{name}={EXPLICIT_VALUES[name]}")
                else:
                    lines.append(f"# {name}={chosen}")
            lines.append("")
    if inventory.dynamic:
        lines.append("#" * 78)
        lines.append("# Names built at run time (per source or per symbol). --check cannot verify these.")
        lines.append("#" * 78)
        for item in sorted(set(inventory.dynamic)):
            lines.append(f"#   {item}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


ENV_LINE_RE = re.compile(r"^\s*#?\s*(?:export\s+)?([A-Z][A-Z0-9_]*)=")


def documented_names(path: Path = ENV_EXAMPLE) -> Set[str]:
    if not path.exists():
        return set()
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ENV_LINE_RE.match(line)
        if match:
            names.add(match.group(1))
    return names


# --------------------------------------------------------------------------- CLI


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="print the inventory as JSON")
    mode.add_argument("--write", action="store_true", help="regenerate .env.example")
    mode.add_argument("--check", action="store_true", help="fail if code reads a variable missing from .env.example")
    mode.add_argument("--dynamic", action="store_true", help="list reads whose name is not a literal")
    parser.add_argument("--env-example", type=Path, default=ENV_EXAMPLE)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    inventory = scan(tracked_python_files(args.root), args.root)

    if args.json:
        payload = {
            name: [{"default": r.default, "location": r.location(), "kind": r.kind} for r in reads]
            for name, reads in inventory.by_name().items()
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if args.dynamic:
        print("\n".join(inventory.dynamic))
        return 0
    if args.write:
        args.env_example.write_text(render_env_example(inventory), encoding="utf-8")
        print(f"wrote {args.env_example} ({len(inventory.names())} variables)")
        return 0
    if args.check:
        documented = documented_names(args.env_example)
        missing = sorted(inventory.names() - documented)
        if missing:
            grouped = inventory.by_name()
            print(f"{len(missing)} variable(s) read in code but missing from {args.env_example.name}:", file=sys.stderr)
            for name in missing:
                print(f"  {name}  ({grouped[name][0].location()})", file=sys.stderr)
            print("Run: python scripts/config/env_inventory.py --write", file=sys.stderr)
            return 1
        stale = sorted(documented - inventory.names() - set(EXTRA_DOCUMENTED))
        print(f"ok: {len(inventory.names())} variables documented", end="")
        print(f"; {len(stale)} listed but no longer read by Python: {', '.join(stale)}" if stale else "")
        return 0

    for name, reads in inventory.by_name().items():
        for read in reads:
            default = "" if read.default is None else read.default
            print(f"{name}\t{default}\t{read.location()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
