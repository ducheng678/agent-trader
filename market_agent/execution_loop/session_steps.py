"""Per-tick steps of the risk session and the position-management session."""

from typing import Any, Dict, List, Optional, Tuple

from market_agent.agent_risk_session import bound_origin_trace
from market_agent.conditions import evaluate_condition
from market_agent.risk_session.locking import holds_risk_state_lock
from market_agent.models import (
    SCENARIO_RUNTIME_KEY,
    observe_when_all_contains_price,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.runtime_views import (
    build_scenario_execution_view,
)
from market_agent.utils import format_display_price, safe_float


_NO_TOKEN = object()


def _snapshot_token(session: Any) -> Tuple[Any, float, str]:
    if session is None:
        return (None, 0.0, "")
    return (session, float(getattr(session, "expected_size", 0.0) or 0.0), str(getattr(session, "side", "") or ""))


def _session_newer_than_snapshot(token: Any, session: Any) -> bool:
    """True when ``session`` is not the session (with the size and side) that existed when the snapshot was read."""
    if session is None:
        return False  # nothing to drop
    if not isinstance(token, tuple) or len(token) != 3:
        return False
    return bool(token[0] is not session or _snapshot_token(session)[1:] != tuple(token[1:]))


class SessionStepsMixin:
    """Per-tick steps of the risk session and the position-management session."""

    def active_query_allowed_now(self) -> bool:
        if not self.enable_active_query or not self.enable_active_auto_requery:
            return False
        if not bool(getattr(self, "enable_active_playbook", True)):
            return False
        if self.risk_session is not None and self.risk_session.is_observing():
            return False
        if getattr(self, "position_management_session", None) is not None and self.position_management_session.is_observing():
            return False
        return True

    @holds_risk_state_lock
    def step_risk_session(self, snapshot: dict, now: float, fill_events: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
        """One risk-session tick, under the trace of the event that created the session (and the risk-state lock)."""
        note_step = getattr(self, "_note_risk_step", None)
        if callable(note_step):
            note_step(now)
        # AGT-04 / review 7 C1: approved exceptional actions are polled by the main
        # loop *before* it reads the snapshot (``_poll_live_approvals_before_snapshot``),
        # never here: an approval executed here would create a risk session the
        # snapshot passed in (read before the order) cannot see.
        token = self.__dict__.pop("_risk_snapshot_token", _NO_TOKEN)
        session = getattr(self, "risk_session", None)
        self._risk_tick_fill_events = None
        if token is not _NO_TOKEN and _session_newer_than_snapshot(token, session):
            # The session (or its expected size) changed after this snapshot was
            # read: acting on it could drop the new session and cancel its
            # resting stop. Skip; the next tick reads a fresh snapshot.
            self._audit_stale_risk_snapshot(token, session, now)
            return None
        with bound_origin_trace(session):
            status = self._step_risk_session(snapshot, now, fill_events=fill_events)
            if session is not None and getattr(self, "risk_session", None) is not session:
                self._notify_risk_session_ended(session, snapshot, now, status, self._outcome_fill_events(fill_events))
            return status

    def _capture_risk_snapshot_token(self) -> None:
        """Remember which risk session exists right before a snapshot is read (review 7 C1).

        Call it, under the risk-state lock, immediately before reading the
        snapshot handed to :meth:`step_risk_session`; the step refuses to act
        on a session that was created or resized after that point.
        """
        session = getattr(self, "risk_session", None)
        self._risk_snapshot_token = _snapshot_token(session)

    def _audit_stale_risk_snapshot(self, token: Tuple[Any, float, str], session: Any, now: float) -> None:
        payload = {
            "plan_name": str(getattr(session, "plan_name", "") or ""),
            "snapshot_had_session": token[0] is not None,
            "snapshot_expected_size": token[1],
            "session_expected_size": float(getattr(session, "expected_size", 0.0) or 0.0),
            "at": now,
        }
        print(f"[risk_step_skipped] stale snapshot for {payload['plan_name'] or 'risk session'}: "
              "the session changed after the snapshot was read")
        audit = getattr(self, "_audit_event", None)
        if callable(audit):
            try:
                audit("risk_step_skipped_stale_snapshot", payload)
            except Exception:  # noqa: BLE001,S110 - auditing never affects the risk step
                pass

    def _outcome_fill_events(self, fill_events: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """AGT-07: the fills this tick processed (passed in plus backfilled), for the outcome's exit price.

        A close the websocket missed is found by the user-fills backfill; its
        fill carries the real exit price, which the outcome must use instead
        of falling back to the last price.
        """
        tick_events = getattr(self, "_risk_tick_fill_events", None)
        if isinstance(tick_events, list):
            return list(tick_events)
        return list(fill_events or [])

    def _notify_risk_session_ended(self, session: Any, snapshot: Any, now: float, status: Optional[str],
                                   fill_events: Optional[List[Dict[str, Any]]]) -> None:
        """AGT-07 callback: record the realised outcome of a closed position. Read-only; never raises."""
        try:
            from market_agent.outcomes import notify_risk_session_ended

            notify_risk_session_ended(self, session, snapshot=snapshot, now=now, status=status,
                                      fill_events=list(fill_events or []))
        except Exception:  # noqa: BLE001 - outcome recording never affects trading
            pass

    def _step_risk_session(self, snapshot: dict, now: float, fill_events: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
        update_protection = getattr(self, "_update_position_protection_metrics", None)
        if callable(update_protection):
            update_protection(snapshot, now)
        self._update_daily_loss_metric(snapshot)
        if self.risk_session is None:
            return None
        if now - self.last_risk_tick_at < self.risk_poll_seconds:
            return None
        self.last_risk_tick_at = now
        self._maintain_user_fills_subscription(now)
        rs = self.risk_session
        size = float(snapshot.get("size", 0.0) or 0.0)
        price = safe_float(snapshot.get("mid_price"), None)
        expected_sign = 1 if rs.side == "long" else -1
        size_changed = abs(size - rs.expected_size) > self.position_size_change_tol
        ws_active = bool(rs.use_resting_exit_orders and self._user_fills_ws_is_active())
        self._maybe_audit_risk_session_market_context(snapshot, now)

        if rs.use_resting_exit_orders:
            pending_fill_events = list(fill_events or [])
            pending_fill_events.extend(
                self._backfill_recent_user_fills(
                    now,
                    force=(size_changed or not ws_active),
                )
            )
            # AGT-07 bookkeeping only: the outcome recorder reads these fills.
            self._risk_tick_fill_events = list(pending_fill_events)
            fill_status = self._process_risk_session_user_fill_events(snapshot, pending_fill_events, now)
            if fill_status is not None:
                return fill_status
            if size_changed:
                reconcile_status = self._reconcile_risk_session_exchange_fill(snapshot, now)
                if reconcile_status is not None:
                    return reconcile_status
            if ws_active:
                if not size_changed:
                    soft_stop_status = self._maybe_execute_risk_session_soft_stop(
                        rs,
                        snapshot,
                        price=price,
                        now=now,
                    )
                    if soft_stop_status is not None:
                        return soft_stop_status
                    basis_profit_lock_status = self._maybe_execute_risk_session_basis_profit_lock(
                        rs,
                        snapshot,
                        price=price,
                        now=now,
                    )
                    if basis_profit_lock_status is not None:
                        return basis_profit_lock_status
                    time_decay_status = self._maybe_execute_risk_session_time_decay_take_profit(
                        rs,
                        snapshot,
                        price=price,
                        now=now,
                    )
                    if time_decay_status is not None:
                        return time_decay_status
                    tp1_no_follow_status = self._maybe_execute_risk_session_tp1_no_follow_through(
                        rs,
                        snapshot,
                        price=price,
                        now=now,
                    )
                    if tp1_no_follow_status is not None:
                        return tp1_no_follow_status
                    tp2_no_continuation_status = self._maybe_execute_risk_session_tp2_no_continuation(
                        rs,
                        snapshot,
                        price=price,
                        now=now,
                    )
                    if tp2_no_continuation_status is not None:
                        return tp2_no_continuation_status
                rs.pending_fill_reconcile_since = None
                if price is not None:
                    rs.prev_price = price
                return None

        if size == 0:
            print(f"[risk_monitor_done] {rs.plan_name} position already flat")
            self._emit_status_line("risk_monitor_done", f"持仓已平，结束风险监控: {rs.plan_name}")
            rs.pending_fill_reconcile_since = None
            self._clear_position_basis_state(reason="risk_session_position_flat", position_snapshot=snapshot)
            self._replace_risk_session(None)
            return None
        if expected_sign > 0 and size < 0:
            self._record_loop_position_mismatch("risk_session_side_flipped", rs, size)
            rs.pending_fill_reconcile_since = None
            self._clear_position_basis_state(reason="risk_session_side_flipped", position_snapshot=snapshot)
            self._replace_risk_session(None)
            return None
        if expected_sign < 0 and size > 0:
            self._record_loop_position_mismatch("risk_session_side_flipped", rs, size)
            rs.pending_fill_reconcile_since = None
            self._clear_position_basis_state(reason="risk_session_side_flipped", position_snapshot=snapshot)
            self._replace_risk_session(None)
            return None

        if rs.use_resting_exit_orders and size_changed:
            matched = self._match_risk_session_reduction(rs, size)
            if matched is None:
                self._record_loop_position_mismatch("risk_session_unmatched_size_change", rs, size)
                rs.pending_fill_reconcile_since = None
                if size == 0.0:
                    self._clear_position_basis_state(reason="risk_session_unmatched_position_flat", position_snapshot=snapshot)
                self._replace_risk_session(None)
                return None
            leg_type, keys = matched
            key_set = set(keys)
            rs.executed_leg_names.update(key_set)
            leg_names = [key.split("::", 1)[1] if "::" in key else key for key in keys]
            print(f"[{leg_type}_leg_hit] {rs.plan_name} legs={','.join(leg_names)} size={size:.8f}")
            self._audit_event(
                "management_exit_leg_hit",
                {
                    "plan_name": rs.plan_name,
                    "leg_type": leg_type,
                    "leg_names": leg_names,
                    "matched_keys": list(keys),
                    "price": price,
                    "at": now,
                    "source": "resting_reduce_only_orders",
                    "remaining_size": size,
                },
            )
            rs.resting_exit_orders = [
                ref for ref in list(rs.resting_exit_orders or [])
                if str(ref.get("key", "") or "") not in key_set
            ]
            rs.expected_size = size
            rs.side = str(snapshot.get("side", rs.side))
            if price is not None:
                rs.prev_price = price
            rs.pending_fill_reconcile_since = None
            self._update_staged_risk_session_after_completed_keys(rs, list(keys), now=now)
            self._resync_risk_session_counterpart_orders(rs, leg_type)
            rs.use_resting_exit_orders = bool(rs.resting_exit_orders)
            self._persist_risk_session_state()
            return f"{leg_type}_hit"

        if size_changed:
            self._record_loop_position_mismatch("risk_session_unexplained_size_change", rs, size)
            rs.pending_fill_reconcile_since = None
            if size == 0.0:
                self._clear_position_basis_state(reason="risk_session_size_changed_flat", position_snapshot=snapshot)
            self._replace_risk_session(None)
            return None

        soft_stop_status = self._maybe_execute_risk_session_soft_stop(
            rs,
            snapshot,
            price=price,
            now=now,
        )
        if soft_stop_status is not None:
            return soft_stop_status

        basis_profit_lock_status = self._maybe_execute_risk_session_basis_profit_lock(
            rs,
            snapshot,
            price=price,
            now=now,
        )
        if basis_profit_lock_status is not None:
            return basis_profit_lock_status

        time_decay_status = self._maybe_execute_risk_session_time_decay_take_profit(
            rs,
            snapshot,
            price=price,
            now=now,
        )
        if time_decay_status is not None:
            return time_decay_status

        tp1_no_follow_status = self._maybe_execute_risk_session_tp1_no_follow_through(
            rs,
            snapshot,
            price=price,
            now=now,
        )
        if tp1_no_follow_status is not None:
            return tp1_no_follow_status

        tp2_no_continuation_status = self._maybe_execute_risk_session_tp2_no_continuation(
            rs,
            snapshot,
            price=price,
            now=now,
        )
        if tp2_no_continuation_status is not None:
            return tp2_no_continuation_status

        previous_trailing_soft_stop = float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0)
        previous_trailing_hard_stop = float(getattr(rs, "trailing_hard_stop_price", 0.0) or 0.0)
        previous_trailing_bar_ms = int(getattr(rs, "trailing_last_bar_ms", 0) or 0)
        trailing_updated = self._update_staged_risk_session_trailing_state(rs, now=now)
        if trailing_updated:
            if rs.use_resting_exit_orders:
                self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            trailing_payload = {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "timeframe": str(getattr(rs, "trailing_timeframe", "") or ""),
                "soft_stop_price": float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0),
                "hard_stop_price": float(getattr(rs, "trailing_hard_stop_price", 0.0) or 0.0),
                "previous_soft_stop_price": previous_trailing_soft_stop,
                "previous_hard_stop_price": previous_trailing_hard_stop,
                "trailing_last_bar_ms": int(getattr(rs, "trailing_last_bar_ms", 0) or 0),
                "previous_trailing_last_bar_ms": previous_trailing_bar_ms,
                "trailing_last_close_price": float(getattr(rs, "trailing_last_close_price", 0.0) or 0.0),
                "trailing_lowest_close": float(getattr(rs, "trailing_lowest_close", 0.0) or 0.0),
                "trailing_highest_close": float(getattr(rs, "trailing_highest_close", 0.0) or 0.0),
                "stop_loss_price": float(getattr(rs, "stop_loss_price", 0.0) or 0.0),
                "use_resting_exit_orders": bool(getattr(rs, "use_resting_exit_orders", False)),
            }
            self._audit_event("risk_session_trailing_stop_updated", trailing_payload)
            self._emit_status_line(
                "risk_session_trailing_stop_updated",
                (
                    f"风控更新 trailing soft SL: {rs.plan_name} | "
                    f"soft_sl {format_display_price(trailing_payload['soft_stop_price'])} | "
                    f"hard_sl {format_display_price(trailing_payload['hard_stop_price'])} | "
                    f"last_close {format_display_price(trailing_payload['trailing_last_close_price'])} | "
                    f"{trailing_payload['timeframe']} trailing"
                ),
                trailing_payload,
            )
        trailing_soft_stop_candidate = self._staged_risk_session_soft_stop_trigger_candidate(rs, now=now)
        if trailing_soft_stop_candidate is not None:
            close_result = self.executor.close_position(rs.side, "soft_trailing_stop", rs.plan_name)
            self._audit_event(
                "risk_session_soft_trailing_stop_triggered",
                {
                    "plan_name": rs.plan_name,
                    "side": rs.side,
                    **trailing_soft_stop_candidate,
                    "result": close_result,
                },
            )
            refreshed_snapshot = self.reader.get_position_snapshot(self.symbol)
            if snapshot_has_open_position(refreshed_snapshot):
                rs.expected_size = float(refreshed_snapshot.get("size", 0.0) or 0.0)
                rs.side = str(refreshed_snapshot.get("side", rs.side) or rs.side)
                rs.pending_fill_reconcile_since = now
            else:
                self._clear_position_basis_state(reason="soft_trailing_stop_flat", position_snapshot=refreshed_snapshot)
                self._replace_risk_session(None)
            return "soft_trailing_stop_hit"

        rs.pending_fill_reconcile_since = None
        if price is not None:
            rs.prev_price = price
        return None

    @holds_risk_state_lock
    def step_position_management_session(self, snapshot: dict, now: float) -> Optional[str]:
        """One position-management tick, under the trace of the plan's originating event."""
        session = getattr(self, "position_management_session", None)
        if session is None:
            return None
        with bound_origin_trace(session, getattr(self, "current_playbook", None)):
            return self._step_position_management_session(snapshot, now)

    def _step_position_management_session(self, snapshot: dict, now: float) -> Optional[str]:
        if self.position_management_session is None:
            return None
        last_pm_tick_at = float(getattr(self, "last_position_management_tick_at", 0.0) or 0.0)
        if now - last_pm_tick_at < self.risk_poll_seconds:
            return None
        self.last_position_management_tick_at = now
        session = self.position_management_session
        price = safe_float(snapshot.get("mid_price"), None)
        if price is None:
            return None

        session.update_price(price, now)

        scenario = session.position_management.scenario
        if scenario is None:
            if session.scenarios_completed():
                self.position_management_session = None
            return None
        state = session.runtimes[SCENARIO_RUNTIME_KEY]
        if not state.completed:
            if not state.observing:
                if observe_when_all_contains_price(scenario.observe_when_all, price):
                    state.observing = True
                    state.observing_at = now
                    print(f"[management_scenario_observing] price={format_display_price(price)}")
                    self._audit_event(
                        "management_scenario_observing",
                        {"scenario": build_scenario_execution_view(scenario), "price": price, "observing_at": now},
                    )
                else:
                    session.prev_price = price
                    return None
            timeout_anchor = state.observing_at
            if timeout_anchor and now - timeout_anchor > scenario.execute_when_all.timeout_seconds:
                state.completed = True
                print(f"[management_scenario_timeout] price={format_display_price(price)}")
                self._audit_event("management_scenario_timeout", {"price": price, "at": now})
                session.prev_price = price
                if session.scenarios_completed():
                    self.position_management_session = None
                return "management_scenario_timeout"
            if not state.armed:
                execute_condition = scenario.execute_when_all.condition
                if execute_condition is None or evaluate_condition(execute_condition, price, session.prev_price, session.history, now=now, since_ts=state.observing_at):
                    state.armed = True
                    state.armed_at = now
                    print(f"[management_scenario_armed] price={format_display_price(price)}")
                    self._audit_event(
                        "management_scenario_armed",
                        {"scenario": build_scenario_execution_view(scenario), "price": price, "armed_at": now},
                    )
                else:
                    session.prev_price = price
                    return None
            key = SCENARIO_RUNTIME_KEY + "::armed"
            if key not in session.executed_plan_names:
                session.executed_plan_names.add(key)
                state.completed = True
                print("[management_scenario_execute]")
                self._audit_event(
                    "management_scenario_execute",
                    {"price": price, "at": now},
                )
                management_exec = self.execute_management_decision(
                    session.position_management.action_decision,
                    key,
                    session.position_management,
                    trigger_confidence_raw=session.trigger_confidence_raw,
                )
                position_after = management_exec["position_after"]
                if not management_exec.get("accepted", False):
                    print(f"[management_scenario_execution_rejected] {key}")
                    self._audit_event(
                        "management_scenario_execution_rejected",
                        {"result": management_exec},
                    )
                    if session.scenarios_completed():
                        self.position_management_session = None
                    self._schedule_next_active_query(position_after)
                    return "management_action_rejected"
                if bool(management_exec.get("entry_order_pending", False)) and not snapshot_has_open_position(position_after):
                    self._set_pending_entry_order_session(
                        plan_name=key,
                        management_decision=session.position_management.action_decision,
                        position_management=session.position_management,
                        post_fill_risk_template=getattr(self.current_playbook, "post_fill_risk_template", None),
                        execution_result=management_exec,
                    )
                    self._replace_risk_session(None)
                    self.position_management_session = None
                    self._schedule_next_active_query(position_after)
                    return None
                self._set_risk_session_after_management_decision(
                    session.position_management.action_decision,
                    session.position_management,
                    getattr(self.current_playbook, "post_fill_risk_template", None),
                    position_after,
                    key,
                    add_fill_entry_price=self._extract_filled_avg_price_from_execution_result(management_exec),
                )
                self.position_management_session = None
                self._schedule_next_active_query(position_after)
                if snapshot_has_open_position(position_after):
                    return "management_action_executed"
                return None

        session.prev_price = price
        if session.scenarios_completed():
            self.position_management_session = None
        return None
