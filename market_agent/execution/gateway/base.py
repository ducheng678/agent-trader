"""Shared state of the executor's gateway layers.

``HyperliquidExecutor`` is assembled from one mixin per gateway concern
(journal, guard, idempotency, reconciliation, sizing, position targeting)
plus the order primitives in :mod:`market_agent.execution.gateway.orders`.
This base only declares the attributes they share and, for the type
checker, the methods one layer calls on another; at runtime it adds nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    from market_agent.execution.order_journal import OrderJournal
    from market_agent.execution.risk_guard import HaltSwitch, PreTradeGuard


class ExecutorBase:
    reader: Any
    symbol: str
    enabled: bool
    slippage: float
    _exchange: Any
    _wallet: Any
    _risk_order_nonce: int
    risk_guard: Optional[PreTradeGuard]
    intent_id: str = ""  # TradeIntent of the order being placed; the execution loop sets it around each call

    if TYPE_CHECKING:
        # Methods one gateway layer calls on another (defined in the mixins).
        def _journal_write(
            self,
            kind: str,
            payload: Dict[str, Any],
            *,
            client_order_id: str = "",
            exchange_response: Any = None,
        ) -> bool: ...

        def _get_order_journal(self) -> Optional[OrderJournal]: ...

        def _position_result(self, snapshot: dict, plan_name: Optional[str], reason: str) -> Dict[str, Any]: ...

        def _allocate_cloid(self) -> str: ...

        def _halt_switch(self) -> HaltSwitch: ...

        def reconcile_on_startup(self, *, force: bool = False, before_epoch: Optional[float] = None) -> Any: ...

        def _guard_risk_increase(
            self,
            result: Dict[str, Any],
            *,
            snapshot: Optional[dict],
            side: str,
            order_notional_usd: float,
            requested_leverage: int,
            entry_price: Optional[float] = None,
        ) -> bool: ...

        def _ensure_exchange(self) -> None: ...

        def usd_to_size(self, notional_usd: float, mid_price: float) -> float: ...

        def _is_partial_fill(self, requested_qty: float, filled_qty: float) -> bool: ...

        def _snapshot_side_notional(self, snapshot: dict) -> Tuple[str, float, float]: ...

        @staticmethod
        def _order_outcome(result: Any) -> str: ...

        @staticmethod
        def _record_exchange_order(kind: str, outcome: str, started_monotonic: Optional[float] = None) -> None: ...

        def _market_open_with_qty_backoff(self, *, is_buy: bool, qty: float) -> Dict[str, Any]: ...

        def apply_requested_leverage(self, requested_leverage: int) -> Dict[str, Any]: ...

        def reduce_position(
            self,
            side: str,
            close_size: float,
            reason: str,
            plan_name: Optional[str] = None,
            position_before: Optional[dict] = None,
        ) -> Dict[str, Any]: ...

        def close_position(
            self,
            side: str,
            reason: str,
            plan_name: Optional[str] = None,
            position_before: Optional[dict] = None,
        ) -> Dict[str, Any]: ...
