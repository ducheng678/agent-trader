"""Position snapshots the loop reads before deciding and before executing."""

import inspect
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class PositionContextMixin:
    """Position snapshots the loop reads before deciding and before executing."""

    @staticmethod
    def _call_with_optional_position_before(
        method: Any,
        *args: Any,
        position_before: Optional[dict] = None,
        execution_mid_price: Optional[float] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            parameters = inspect.signature(method).parameters
            supports_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        except (TypeError, ValueError):
            parameters = {}
            supports_var_kwargs = False
        if position_before is not None and ("position_before" in parameters or supports_var_kwargs):
            kwargs["position_before"] = position_before
        if execution_mid_price is not None and ("execution_mid_price" in parameters or supports_var_kwargs):
            kwargs["execution_mid_price"] = execution_mid_price
        return method(*args, **kwargs)

    def _fetch_position_context(
        self,
        symbol: Optional[str] = None,
        *,
        thread_name_prefix: str = "position-context",
    ) -> Tuple[Dict[str, Any], dict, Optional[float]]:
        target_symbol = canonicalize_execution_symbol(symbol or self.symbol or "")
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix=thread_name_prefix) as executor:
            positions_future = executor.submit(self.reader.get_all_positions)
            mid_future = executor.submit(self.reader.get_mid_price, target_symbol) if target_symbol else None
            all_positions = positions_future.result()
            execution_mid_price = safe_float(mid_future.result(), None) if mid_future is not None else None
        position_before = self.reader.get_position_snapshot(
            target_symbol,
            all_positions=all_positions,
            current_price=execution_mid_price,
        ) if target_symbol else self._empty_runtime_snapshot(all_positions)
        return all_positions, position_before, execution_mid_price

    def _fetch_execution_position_context(self) -> Tuple[dict, Optional[float]]:
        _, position_before, execution_mid_price = self._fetch_selected_symbol_position_context(self.symbol)
        return position_before, execution_mid_price

    def _fetch_selected_symbol_position_context(
        self,
        symbol: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], dict, Optional[float]]:
        target_symbol = canonicalize_execution_symbol(symbol or self.symbol or "")
        if target_symbol and hasattr(self.reader, "get_selected_symbol_position_context"):
            context = self.reader.get_selected_symbol_position_context(target_symbol)
            if not isinstance(context, dict):
                raise RuntimeError("selected symbol position context did not return a dict")
            all_positions = context.get("all_positions") if isinstance(context.get("all_positions"), dict) else {}
            position_snapshot = context.get("position_snapshot") if isinstance(context.get("position_snapshot"), dict) else {}
            execution_mid_price = safe_float(context.get("mid_price"), None)
            if not position_snapshot:
                position_snapshot = self.reader.get_position_snapshot(
                    target_symbol,
                    all_positions=all_positions,
                    current_price=execution_mid_price,
                )
            return all_positions, position_snapshot, execution_mid_price
        return self._fetch_position_context(
            target_symbol,
            thread_name_prefix="selected-symbol-context-fallback",
        )

    def _fetch_pre_execution_position_context(
        self,
        symbol: Optional[str] = None,
        *,
        reason: str = "",
    ) -> Tuple[Dict[str, Any], dict, Optional[float]]:
        target_symbol = canonicalize_execution_symbol(symbol or self.symbol or "")
        use_selected_context = (
            reason == "passive_event_trigger"
            and target_symbol
            and hasattr(self.reader, "get_selected_symbol_position_context")
        )
        if not use_selected_context:
            return self._fetch_position_context(
                target_symbol,
                thread_name_prefix="pre-execution-context",
        )
        return self._fetch_selected_symbol_position_context(target_symbol)
