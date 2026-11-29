"""Resting TP/SL orders on the exchange: sync, resync, stop-placement failure, fill reconciliation and user fills."""

import json
import os
import time
from typing import Any, Dict, List, Optional

from market_agent.models import (
    RiskSession,
)
from market_agent.utils import safe_float


class RiskRestingOrdersMixin:
    """Resting TP/SL orders on the exchange: sync, resync, stop-placement failure, fill reconciliation and user fills."""

    def _cancel_risk_session_resting_orders(self, session: Optional[RiskSession]) -> None:
        if session is None:
            return
        order_refs = [dict(item) for item in list(getattr(session, "resting_exit_orders", []) or []) if isinstance(item, dict)]
        session.resting_exit_orders = []
        session.use_resting_exit_orders = False
        if not order_refs or not hasattr(self.executor, "cancel_reduce_only_tpsl_orders"):
            return
        cancel_result = self.executor.cancel_reduce_only_tpsl_orders(order_refs, plan_name=session.plan_name)
        self._audit_event(
            "risk_session_tpsl_orders_cancelled",
            {
                "plan_name": session.plan_name,
                "result": cancel_result,
            },
        )

    def _resync_risk_session_counterpart_orders(self, session: RiskSession, hit_leg_type: str) -> None:
        counterpart_leg_type = "stop_loss" if hit_leg_type == "take_profit" else "take_profit" if hit_leg_type == "stop_loss" else ""
        if counterpart_leg_type not in {"take_profit", "stop_loss"}:
            session.use_resting_exit_orders = bool(session.resting_exit_orders)
            return

        specs = self._iter_risk_session_exit_order_specs(session, leg_type_filter=counterpart_leg_type)
        if not specs:
            counterpart_refs = [
                dict(item)
                for item in list(session.resting_exit_orders or [])
                if str(item.get("leg_type", "") or "") == counterpart_leg_type
            ]
            if counterpart_refs and hasattr(self.executor, "cancel_reduce_only_tpsl_orders"):
                self.executor.cancel_reduce_only_tpsl_orders(counterpart_refs, plan_name=session.plan_name)
                remove_keys = {str(item.get("key", "") or "") for item in counterpart_refs}
                session.resting_exit_orders = [
                    ref
                    for ref in list(session.resting_exit_orders or [])
                    if str(ref.get("key", "") or "") not in remove_keys
                ]
            session.use_resting_exit_orders = bool(session.resting_exit_orders)
            return

        counterpart_refs = [
            dict(item)
            for item in list(session.resting_exit_orders or [])
            if str(item.get("leg_type", "") or "") == counterpart_leg_type
        ]
        spec_by_key = {str(item.get("key", "") or ""): item for item in specs}
        ref_by_key = {str(item.get("key", "") or ""): item for item in counterpart_refs}
        keys_match = set(spec_by_key.keys()) == set(ref_by_key.keys())
        single_order_replacement = len(specs) == 1 and len(counterpart_refs) == 1
        counterpart_refs_have_limit = any(str(item.get("order_kind", "") or "").lower() == "limit" for item in counterpart_refs)

        can_modify_existing_orders = (
            counterpart_refs
            and not counterpart_refs_have_limit
            and hasattr(self.executor, "modify_reduce_only_tpsl_orders")
            and (keys_match or single_order_replacement)
        )
        if can_modify_existing_orders:
            order_updates = []
            if keys_match:
                spec_ref_pairs = [
                    (spec_by_key[key], ref_by_key[key])
                    for key in spec_by_key.keys()
                ]
            else:
                spec_ref_pairs = list(zip(specs, counterpart_refs))
            for spec, current_ref in spec_ref_pairs:
                order_updates.append(
                    {
                        "key": str(spec.get("key", "") or current_ref.get("key", "") or ""),
                        "name": str(spec.get("name", "") or current_ref.get("name", "") or ""),
                        "leg_type": counterpart_leg_type,
                        "tpsl": str(spec.get("tpsl", "") or current_ref.get("tpsl", "") or ""),
                        "trigger_price": float(spec.get("trigger_price", 0.0) or current_ref.get("trigger_price", 0.0) or 0.0),
                        "close_size": float(spec.get("close_size", 0.0) or 0.0),
                        "oid": current_ref.get("oid"),
                        "cloid": current_ref.get("cloid"),
                        "order_kind": str(current_ref.get("order_kind", "") or "trigger"),
                        "is_trigger": bool(current_ref.get("is_trigger", True)),
                    }
                )
            modify_result = self.executor.modify_reduce_only_tpsl_orders(
                order_updates,
                side=session.side,
                plan_name=session.plan_name,
            )
            self._audit_event(
                "risk_session_tpsl_counterpart_orders_modified",
                {
                    "plan_name": session.plan_name,
                    "hit_leg_type": hit_leg_type,
                    "counterpart_leg_type": counterpart_leg_type,
                    "result": modify_result,
                },
            )
            if modify_result.get("accepted", False):
                updated_ref_map = {
                    str(item.get("key", "") or ""): dict(item)
                    for item in list(modify_result.get("updated_refs") or [])
                    if isinstance(item, dict)
                }
                refreshed_refs: List[Dict[str, Any]] = []
                counterpart_ref_keys = {
                    str(item.get("key", "") or "")
                    for item in counterpart_refs
                    if isinstance(item, dict)
                }
                for ref in list(session.resting_exit_orders or []):
                    key = str(ref.get("key", "") or "")
                    if key in counterpart_ref_keys:
                        desired_key = None
                        if len(spec_ref_pairs) == 1:
                            desired_key = str(spec_ref_pairs[0][0].get("key", "") or "")
                        replacement = updated_ref_map.get(desired_key or key, None)
                        refreshed_refs.append(replacement or ref)
                    else:
                        refreshed_refs.append(ref)
                session.resting_exit_orders = refreshed_refs
                session.use_resting_exit_orders = bool(session.resting_exit_orders)
                return

        session.use_resting_exit_orders = bool(session.resting_exit_orders)
        if counterpart_refs_have_limit:
            self._audit_event(
                "risk_session_tpsl_counterpart_orders_rebuild_required",
                {
                    "plan_name": session.plan_name,
                    "hit_leg_type": hit_leg_type,
                    "counterpart_leg_type": counterpart_leg_type,
                    "reason": "limit_counterpart_requires_rebuild",
                    "spec_keys": sorted(spec_by_key.keys()),
                    "ref_keys": sorted(ref_by_key.keys()),
                },
            )
            if (
                bool(getattr(self.executor, "enabled", False))
                and hasattr(self.executor, "cancel_reduce_only_tpsl_orders")
                and hasattr(self.executor, "place_reduce_only_tpsl_order")
            ):
                self._sync_risk_session_resting_orders(session)
                return
        if counterpart_refs and not keys_match and not single_order_replacement:
            self._audit_event(
                "risk_session_tpsl_counterpart_orders_rebuild_required",
                {
                    "plan_name": session.plan_name,
                    "hit_leg_type": hit_leg_type,
                    "counterpart_leg_type": counterpart_leg_type,
                    "reason": "multi_order_key_mismatch",
                    "spec_keys": sorted(spec_by_key.keys()),
                    "ref_keys": sorted(ref_by_key.keys()),
                },
            )
            if (
                bool(getattr(self.executor, "enabled", False))
                and hasattr(self.executor, "cancel_reduce_only_tpsl_orders")
                and hasattr(self.executor, "place_reduce_only_tpsl_order")
            ):
                self._sync_risk_session_resting_orders(session)
                return
        self._audit_event(
            "risk_session_tpsl_counterpart_orders_modify_skipped",
            {
                "plan_name": session.plan_name,
                "hit_leg_type": hit_leg_type,
                "counterpart_leg_type": counterpart_leg_type,
                "reason": "modify_unavailable_or_key_mismatch_or_rejected",
                "spec_keys": sorted(spec_by_key.keys()),
                "ref_keys": sorted(ref_by_key.keys()),
                "has_modify": bool(hasattr(self.executor, "modify_reduce_only_tpsl_orders")),
            },
        )

    def _handle_stop_placement_failure(self, session: RiskSession, *, spec: Dict[str, Any], placement: Dict[str, Any]) -> None:
        """A position must never stay open without a stop on the exchange.

        Software-managed exits only run while the main loop is not blocked by
        a model call, so they are not enough on their own. Retry the whole
        exit set once after a short pause; if the stop still cannot be placed,
        close the position and halt trading. Set RISK_FLATTEN_ON_STOP_FAILURE
        to false to keep the older behaviour (software-managed exits only).
        """
        if str(os.getenv("RISK_FLATTEN_ON_STOP_FAILURE", "true") or "").strip().lower() in {"0", "false", "no", "off"}:
            return
        retries = getattr(self, "_stop_placement_retries", None)
        if retries is None:
            retries = {}
            self._stop_placement_retries = retries
        key = str(session.plan_name or "")
        attempt = int(retries.get(key, 0))
        if attempt < 1:
            retries[key] = attempt + 1
            self._audit_event("risk_session_stop_placement_retry", {"plan_name": session.plan_name, "attempt": attempt + 1})
            time.sleep(max(0.0, float(os.getenv("RISK_STOP_PLACEMENT_RETRY_DELAY_SECONDS", "1.0") or 1.0)))
            self._sync_risk_session_resting_orders(session)
            return
        retries.pop(key, None)
        symbol = getattr(session, "symbol", "") or getattr(self.executor, "symbol", "") or getattr(self, "symbol", "")
        reason = f"stop order for {symbol} could not be placed after retry"
        close_result: Dict[str, Any] = {}
        try:
            close_result = self.executor.close_position(session.side, "stop_placement_failed_flatten", plan_name=session.plan_name)
        except Exception as exc:  # the halt below must still happen
            close_result = {"accepted": False, "error": str(exc)}
        halt_status: Dict[str, Any] = {}
        guard_getter = getattr(self.executor, "_get_risk_guard", None)
        if callable(guard_getter):
            halt_status = guard_getter().halt_switch.halt(reason, actor="risk_session")
        else:
            from market_agent.execution.risk_guard import HaltSwitch, halt_path_from_env

            halt_status = HaltSwitch(halt_path_from_env()).halt(reason, actor="risk_session")
        self._audit_event(
            "risk_session_stop_placement_failed_flattened",
            {
                "plan_name": session.plan_name,
                "spec": spec,
                "placement": placement,
                "close_result": close_result,
                "halt": halt_status,
            },
        )

    def _sync_risk_session_resting_orders(self, session: Optional[RiskSession]) -> None:
        if session is None:
            return
        self._cancel_risk_session_resting_orders(session)
        if not bool(getattr(self.executor, "enabled", False)):
            return
        if not hasattr(self.executor, "place_reduce_only_tpsl_order"):
            return
        specs = self._iter_risk_session_exit_order_specs(session)
        if not specs:
            return
        placed_refs: List[Dict[str, Any]] = []
        for spec in specs:
            leg_type = str(spec.get("leg_type", "") or "")
            if leg_type == "take_profit" and hasattr(self.executor, "place_reduce_only_limit_order"):
                placement = self.executor.place_reduce_only_limit_order(
                    side=session.side,
                    close_size=float(spec.get("close_size", 0.0) or 0.0),
                    limit_price=float(spec.get("trigger_price", 0.0) or 0.0),
                    plan_name=session.plan_name,
                    leg_name=str(spec.get("name", "") or ""),
                )
            else:
                placement = self.executor.place_reduce_only_tpsl_order(
                    side=session.side,
                    close_size=float(spec.get("close_size", 0.0) or 0.0),
                    trigger_price=float(spec.get("trigger_price", 0.0) or 0.0),
                    tpsl=str(spec.get("tpsl", "") or "sl"),
                    plan_name=session.plan_name,
                    leg_name=str(spec.get("name", "") or ""),
                )
            if not placement.get("accepted", False):
                if placed_refs and hasattr(self.executor, "cancel_reduce_only_tpsl_orders"):
                    self.executor.cancel_reduce_only_tpsl_orders(placed_refs, plan_name=session.plan_name)
                session.resting_exit_orders = []
                session.use_resting_exit_orders = False
                self._audit_event(
                    "risk_session_tpsl_orders_place_failed",
                    {
                        "plan_name": session.plan_name,
                        "spec": spec,
                        "result": placement,
                    },
                )
                if str(spec.get("tpsl", "") or "") == "sl":
                    self._handle_stop_placement_failure(session, spec=spec, placement=placement)
                return
            order_kind = str(placement.get("order_kind", "") or ("limit" if leg_type == "take_profit" and hasattr(self.executor, "place_reduce_only_limit_order") else "trigger"))
            trigger_price = float(placement.get("trigger_price", spec.get("trigger_price", 0.0)) or 0.0)
            placed_refs.append({
                "key": str(spec.get("key", "") or ""),
                "name": str(spec.get("name", "") or ""),
                "leg_type": leg_type,
                "tpsl": str(spec.get("tpsl", "") or ""),
                "trigger_price": trigger_price,
                "limit_price": float(placement.get("limit_price", trigger_price) or 0.0) if order_kind == "limit" else 0.0,
                "close_size": float(placement.get("close_size", spec.get("close_size", 0.0)) or 0.0),
                "cloid": str(placement.get("cloid", "") or ""),
                "oid": placement.get("oid"),
                "order_kind": order_kind,
                "is_trigger": bool(placement.get("is_trigger", order_kind != "limit")),
            })
        session.resting_exit_orders = placed_refs
        session.use_resting_exit_orders = bool(placed_refs)
        getattr(self, "_stop_placement_retries", {}).pop(str(session.plan_name or ""), None)
        if placed_refs:
            self._audit_event(
                "risk_session_tpsl_orders_placed",
                {
                    "plan_name": session.plan_name,
                    "orders": placed_refs,
                },
            )

    @staticmethod
    def _order_status_text(payload: Any) -> str:
        try:
            return json.dumps(payload, ensure_ascii=False, sort_keys=True).lower()
        except Exception:
            return str(payload).lower()

    def _reconcile_risk_session_exchange_fill(self, snapshot: dict, now: float) -> Optional[str]:
        if self.risk_session is None:
            return None
        rs = self.risk_session
        order_refs = [dict(item) for item in list(getattr(rs, "resting_exit_orders", []) or []) if isinstance(item, dict)]
        if not order_refs:
            return None

        try:
            open_orders = list(self.reader.get_frontend_open_orders(self.symbol) or [])
            info_client = self.reader.get_info_client()
        except Exception:
            return None

        open_oids: set = set()
        for item in open_orders:
            if not isinstance(item, dict):
                continue
            try:
                if item.get("oid") is not None:
                    open_oids.add(int(item.get("oid")))
            except Exception:
                continue

        user = str(getattr(self.reader, "account_address", "") or "").strip()
        synthetic_fills: List[Dict[str, Any]] = []
        matched_refs: List[Dict[str, Any]] = []
        status_summaries: List[Dict[str, Any]] = []
        for ref in order_refs:
            oid_value = ref.get("oid")
            try:
                oid_int = int(oid_value) if oid_value is not None else None
            except Exception:
                oid_int = None
            if oid_int is None or oid_int in open_oids:
                continue
            try:
                status_payload = info_client.query_order_by_oid(user, oid_int)
            except Exception:
                continue
            if not self._order_status_indicates_exchange_hit(status_payload):
                continue
            matched_refs.append(ref)
            synthetic_fills.append(
                {
                    "coin": self.symbol,
                    "oid": oid_int,
                    "cloid": ref.get("cloid"),
                    "sz": self._align_risk_close_size_for_session(rs, float(ref.get("close_size", 0.0) or 0.0)),
                    "px": snapshot.get("mid_price"),
                    "time": int(now * 1000),
                }
            )
            status_summaries.append(
                {
                    "key": str(ref.get("key", "") or ""),
                    "oid": oid_int,
                    "status": status_payload,
                }
            )

        if not synthetic_fills:
            return None

        self._audit_event(
            "risk_session_tpsl_exchange_reconciled",
            {
                "plan_name": rs.plan_name,
                "matched_refs": matched_refs,
                "statuses": status_summaries,
                "remaining_size": float(snapshot.get("size", 0.0) or 0.0),
                "at": now,
            },
        )
        return self._process_risk_session_user_fill_events(
            snapshot,
            synthetic_fills,
            now,
            source="exchange_reconcile",
        )

    def _process_risk_session_user_fill_events(
        self,
        snapshot: dict,
        fill_events: List[Dict[str, Any]],
        now: float,
        *,
        source: str = "user_fills_ws",
    ) -> Optional[str]:
        if self.risk_session is None or not fill_events:
            return None
        rs = self.risk_session
        qty_tol = self._risk_session_order_qty_tolerance()
        matched_by_key: Dict[str, Dict[str, Any]] = {}
        leg_type_sequence: List[str] = []
        for fill in list(fill_events or []):
            ref = self._find_resting_exit_order_ref_for_fill(rs, fill)
            if ref is None:
                continue
            fill_size = abs(float(safe_float(fill.get("sz"), 0.0) or 0.0))
            if fill_size <= 0.0:
                continue
            key = str(ref.get("key", "") or "")
            leg_type = str(ref.get("leg_type", "") or "")
            ref["filled_size"] = abs(float(ref.get("filled_size", 0.0) or 0.0)) + fill_size
            bucket = matched_by_key.setdefault(
                key,
                {
                    "ref": ref,
                    "leg_type": leg_type,
                    "leg_name": str(ref.get("name", "") or ""),
                    "fills": [],
                    "filled_size": 0.0,
                },
            )
            bucket["fills"].append(dict(fill))
            bucket["filled_size"] += fill_size
            if leg_type and leg_type not in leg_type_sequence:
                leg_type_sequence.append(leg_type)
        if not matched_by_key:
            return None

        size = float(snapshot.get("size", 0.0) or 0.0)
        price = safe_float(snapshot.get("mid_price"), None)
        completed_keys: set = set()
        matched_keys = list(matched_by_key.keys())
        leg_names: List[str] = []
        primary_leg_type = ""
        remaining_refs: List[Dict[str, Any]] = []
        for ref in list(rs.resting_exit_orders or []):
            key = str(ref.get("key", "") or "")
            if key not in matched_by_key:
                remaining_refs.append(ref)
                continue
            if not primary_leg_type:
                primary_leg_type = str(ref.get("leg_type", "") or "")
            leg_name = str(ref.get("name", "") or "")
            if leg_name:
                leg_names.append(leg_name)
            close_size = self._align_risk_close_size_for_session(rs, abs(float(ref.get("close_size", 0.0) or 0.0)))
            ref["close_size"] = close_size
            filled_size = abs(float(ref.get("filled_size", 0.0) or 0.0))
            if filled_size + qty_tol >= close_size:
                completed_keys.add(key)
            else:
                remaining_refs.append(ref)
        if completed_keys:
            rs.executed_leg_names.update(completed_keys)
        rs.resting_exit_orders = remaining_refs
        rs.expected_size = size
        rs.side = str(snapshot.get("side", rs.side))
        if price is not None:
            rs.prev_price = price
        print(f"[{primary_leg_type or leg_type_sequence[0]}_leg_hit] {rs.plan_name} legs={','.join(leg_names)} size={size:.8f}")
        self._audit_event(
            "management_exit_leg_hit",
            {
                "plan_name": rs.plan_name,
                "leg_type": primary_leg_type or (leg_type_sequence[0] if leg_type_sequence else ""),
                "leg_names": leg_names,
                "matched_keys": matched_keys,
                "completed_keys": list(completed_keys),
                "price": price,
                "at": now,
                "source": str(source or "user_fills_ws"),
                "remaining_size": size,
            },
        )
        if size == 0.0:
            print(f"[risk_monitor_done] {rs.plan_name} position already flat")
            self._emit_status_line("risk_monitor_done", f"持仓已平，结束风险监控: {rs.plan_name}")
            rs.pending_fill_reconcile_since = None
            clear_basis = getattr(self, "_clear_position_basis_state", None)
            if callable(clear_basis):
                clear_basis(reason="risk_session_fill_position_flat", position_snapshot=snapshot)
            self._replace_risk_session(None)
            return "position_flat"
        self._update_staged_risk_session_after_completed_keys(rs, list(completed_keys), now=now)
        for leg_type in leg_type_sequence:
            self._resync_risk_session_counterpart_orders(rs, leg_type)
        rs.pending_fill_reconcile_since = None
        rs.use_resting_exit_orders = bool(rs.resting_exit_orders)
        self._persist_risk_session_state()
        return f"{primary_leg_type or leg_type_sequence[0]}_hit"
