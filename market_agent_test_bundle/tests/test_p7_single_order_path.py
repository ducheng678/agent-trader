"""Phase 7, blueprint 3.1 #2 (one order path): only the execution gateway builds an SDK exchange client.

An AST scan of every tracked Python file fails on an import of
``hyperliquid.exchange`` (``import``, ``from ... import`` or
``importlib.import_module``/``__import__`` with that name) outside
``market_agent/execution/``. ``tools/`` scripts need no exception today, so
the allowlist is empty; add a path to ``ALLOWLIST`` only with a reason.
"""

from __future__ import annotations

import ast
import os
import subprocess
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
GATEWAY_PREFIX = "market_agent/execution/"
SDK_MODULE = "hyperliquid.exchange"
# Paths (relative to the repository root) allowed to import the SDK exchange
# module outside the gateway. Empty: no tools/ script needs it.
ALLOWLIST: frozenset[str] = frozenset()


def _tracked_python_files() -> List[str]:
    try:
        output = subprocess.run(
            ["git", "ls-files", "*.py"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout
        files = [line for line in output.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        files = [str(path.relative_to(ROOT)) for path in ROOT.rglob("*.py") if ".git" not in path.parts]
    return sorted(files)


def _sdk_exchange_imports(tree: ast.AST) -> List[int]:
    lines: List[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == SDK_MODULE or alias.name.startswith(SDK_MODULE + ".") for alias in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == SDK_MODULE or module.startswith(SDK_MODULE + "."):
                lines.append(node.lineno)
            elif module == "hyperliquid" and any(alias.name == "exchange" for alias in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            if name in {"import_module", "__import__"} and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str) and (
                    first.value == SDK_MODULE or first.value.startswith(SDK_MODULE + ".")
                ):
                    lines.append(node.lineno)
    return lines


def test_scanner_detects_every_import_form():
    source = (
        "import hyperliquid.exchange\n"
        "from hyperliquid.exchange import Exchange\n"
        "from hyperliquid import exchange\n"
        "import importlib\nimportlib.import_module('hyperliquid.exchange')\n"
        "from hyperliquid.utils.types import Cloid\n"
    )
    assert _sdk_exchange_imports(ast.parse(source)) == [1, 2, 3, 5]


def test_no_sdk_exchange_import_outside_the_execution_gateway():
    offenders = []
    for relative in _tracked_python_files():
        if relative.startswith(GATEWAY_PREFIX) or relative in ALLOWLIST:
            continue
        path = ROOT / relative
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        except (SyntaxError, UnicodeDecodeError):
            continue
        offenders.extend(f"{relative}:{line}" for line in _sdk_exchange_imports(tree))
    assert offenders == [], f"SDK Exchange imported outside {GATEWAY_PREFIX}: {offenders}"


def test_allowlist_entries_still_exist():
    for relative in ALLOWLIST:
        assert (ROOT / relative).is_file(), f"stale allowlist entry {relative}"


def test_funding_bot_has_no_exchange_client_or_signing_code_of_its_own():
    package = ROOT / "funding_fee_avoidance"
    for path in sorted(package.rglob("*.py")):
        if "tests" in path.relative_to(package).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.level:
                    continue  # relative import inside the package
                modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for module in modules:
                    top = module.split(".")[0]
                    assert top not in {"hyperliquid", "eth_account"}, f"{path.name} imports {module}"
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
                assert name not in {"Exchange", "gateway_exchange_class", "from_key"}, (
                    f"{path.name}:{node.lineno} builds an exchange client or wallet itself"
                )


def test_funding_executor_default_client_is_the_gateway_exchange(monkeypatch):
    """With no injected factory the hedge executor gets the gateway's exchange class (fenced, lane-limited)."""
    from funding_fee_avoidance.config import StrategyConfig
    from funding_fee_avoidance.executor import HyperliquidHedgeExecutor
    from funding_fee_avoidance.state_machine import stable_cloid
    from market_agent.execution import lease
    from market_agent.execution.gateway.exchange_lanes import LaneLimitedExchange
    from market_agent.execution.signer import client as signer_client

    primary = "0x1111111111111111111111111111111111111111"
    hedge = "0x2222222222222222222222222222222222222222"
    built: Dict[str, Any] = {}

    class RecordingGatewayExchange:
        def __init__(self, wallet: Any, base_url: Any = None, *, action_check: Any = None, **kwargs: Any) -> None:
            built.update({"action_check": action_check, **kwargs})
            self.orders: List[tuple] = []

        def set_expires_after(self, value: int) -> None:
            pass

        def update_leverage(self, leverage: int, symbol: str, is_cross: bool = True) -> Dict[str, Any]:
            return {"status": "ok"}

        def _slippage_price(self, *args: Any) -> float:
            return 100.0

        def order(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.orders.append((args, kwargs))
            return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1"}}]}}}

    monkeypatch.setattr(signer_client, "gateway_exchange_class", lambda: RecordingGatewayExchange)

    class Reader:
        account_address = primary
        base = "https://example.test"

        def post_info(self, payload: Dict[str, Any]) -> Any:
            if payload["type"] == "clearinghouseState":
                return {"marginSummary": {"accountValue": "1000"}, "assetPositions": []}
            return [{"universe": [{"name": "xyz:SKHX"}]}, [{"markPx": "100"}]]

    class Wallet:
        address = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

    config = StrategyConfig(symbols=("xyz:SKHX",), primary_account_address=primary, hedge_account_address=hedge,
                            hip3_extra_fee_rate_known=True, execution_enabled=True)
    executor = HyperliquidHedgeExecutor(config, Reader(), wallet_factory=lambda secret: Wallet(),
                                        env={**os.environ, "FUNDING_HEDGE_SECRET_KEY": "secret"})
    result = executor.open_hedge("xyz:SKHX", Decimal("-1"), stable_cloid("c", "open:1"),
                                 submit_deadline=datetime(2099, 1, 1, tzinfo=timezone.utc))
    assert result.accepted is True
    assert built["action_check"] is lease.check_action
    exchange = executor.gateway._exchange
    assert isinstance(exchange, LaneLimitedExchange)
    assert isinstance(exchange.inner, RecordingGatewayExchange)
