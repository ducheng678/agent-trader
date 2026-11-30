"""Hyperliquid REST reader: market data, account state and position snapshots (read only)."""

import base64
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, cast

import requests
from requests.adapters import HTTPAdapter

from market_agent.charting import (
    _build_chart_debug_record,
    _build_chart_image_timeframe_specs,
    _build_chart_summary_record,
    _sorted_candles,
    render_candles_chart_png,
)
from market_agent.constants import (
    DEFAULT_CHART_IMAGE_DETAIL,
    DEFAULT_CHART_IMAGE_HEIGHT_PX,
    DEFAULT_CHART_IMAGE_WIDTH_PX,
)
from market_agent.ops import rate_limit
from market_agent.positions import normalize_spot_user_state
from market_agent.symbols import (
    base_url,
    canonicalize_execution_symbol,
    normalize_candidate_key,
    split_execution_symbol,
)
from market_agent.utils import clamp_int, format_query_amount, safe_float


def active_chart_image_timeframe_specs() -> Tuple[Dict[str, Any], ...]:
    return _build_chart_image_timeframe_specs(
        os.getenv("OPENAI_ACTIVE_CHART_IMAGE_TIMEFRAMES", ""),
        ("1m", "5m", "15m"),
    )


def _cumulative_funding_fields(position: Dict[str, Any]) -> Dict[str, float]:
    raw = (position or {}).get("cumFunding")
    if not isinstance(raw, dict):
        return {}
    mapping = {
        "allTime": "funding_all_time_usd",
        "sinceOpen": "funding_since_open_usd",
        "sinceChange": "funding_since_change_usd",
    }
    return {
        output_key: safe_float(raw.get(input_key), 0.0) or 0.0
        for input_key, output_key in mapping.items()
        if input_key in raw
    }


def _position_size(position: Dict[str, Any], coin: str) -> float:
    """The signed size of an exchange position; raises when it is missing or not a finite number.

    An unreadable size must never read as a flat position (callers would skip
    it when flattening and leave it out of the exposure caps).
    """
    size = safe_float(position.get("szi"), None)
    if size is None or not math.isfinite(size):
        raise ValueError(f"Hyperliquid position {coin} has a malformed size: {position.get('szi')!r}")
    return size


class HyperliquidRestReader:
    def __init__(self) -> None:
        self.network = (os.getenv("HYPERLIQUID_NETWORK", "mainnet") or "").strip().lower()
        self.account_address = (os.getenv("HL_ACCOUNT_ADDRESS", "") or "").strip()
        if not self.account_address:
            raise RuntimeError("HL_ACCOUNT_ADDRESS 未设置")
        self.base = base_url(self.network)
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        pool_connections = max(10, int(os.getenv("HYPERLIQUID_HTTP_POOL_CONNECTIONS", "16")))
        pool_maxsize = max(pool_connections, int(os.getenv("HYPERLIQUID_HTTP_POOL_MAXSIZE", "64")))
        http_adapter = HTTPAdapter(pool_connections=pool_connections, pool_maxsize=pool_maxsize)
        self.session.mount("https://", http_adapter)
        self.session.mount("http://", http_adapter)
        self.info_timeout_seconds = max(1.0, float(os.getenv("HYPERLIQUID_INFO_TIMEOUT_SECONDS", "15")))
        self.info_max_retries = max(0, int(os.getenv("HYPERLIQUID_INFO_MAX_RETRIES", "3")))
        self.info_retry_delay_seconds = max(0.1, float(os.getenv("HYPERLIQUID_INFO_RETRY_DELAY_SECONDS", "1.5")))
        self._meta_cache_by_dex: Dict[str, dict] = {}
        self._perp_dexs_cache: Optional[List[dict]] = None
        self._meta_asset_context_cache_by_dex: Dict[str, Tuple[dict, List[dict]]] = {}
        self._spot_meta_cache: Optional[dict] = None
        self._safe_spot_meta_cache: Optional[dict] = None
        self._mids_cache_by_dex: Dict[str, Tuple[float, Dict[str, str]]] = {}
        self._market_catalog_cache: Optional[Dict[str, dict]] = None
        self._market_alias_index_cache: Optional[Dict[str, str]] = None
        self._info_client: Any = None
        self._ws_info_client: Any = None
        self._market_chart_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._user_fee_rates_cache: Tuple[float, Dict[str, Any]] = (0.0, {})

    @staticmethod
    def _payload_with_dex(payload_type: str, dex: str = "", **extra: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"type": payload_type, **extra}
        if str(dex or "").strip():
            payload["dex"] = str(dex).strip().lower()
        return payload

    def post_info(self, payload: dict) -> Any:
        attempts = max(1, self.info_max_retries + 1)
        payload_type = str(payload.get("type", "unknown"))
        last_error: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            # REL-07: info polling has its own lane; it never draws the shared
            # exchange bucket into the order or protective reserve. Inside an
            # exit (rate_limit.protective_scope) the read rides the protective lane.
            rate_limit.acquire_exchange(rate_limit.INFO, weight=rate_limit.info_weight(payload_type),
                                        label=payload_type)
            try:
                resp = self.session.post(
                    self.base.rstrip("/") + "/info",
                    json=payload,
                    timeout=self.info_timeout_seconds,
                )
                resp.raise_for_status()
                return resp.json()
            except KeyboardInterrupt:
                raise
            except requests.exceptions.HTTPError as exc:
                last_error = exc
                status_code = exc.response.status_code if exc.response is not None else None
                should_retry = status_code is None or status_code >= 500 or status_code == 429
            except (requests.exceptions.RequestException, ValueError) as exc:
                last_error = exc
                should_retry = True
            if not should_retry or attempt >= attempts:
                raise last_error if last_error is not None else RuntimeError(f"Hyperliquid info request failed: {payload_type}")
            delay = self.info_retry_delay_seconds * attempt
            print(
                f"[warn] Hyperliquid /info retry attempt={attempt}/{attempts - 1} "
                f"type={payload_type} delay={format_query_amount(delay)}s error={last_error}"
            )
            time.sleep(delay)
        raise RuntimeError(f"Hyperliquid info request exhausted retries: {payload_type}")

    def get_perp_dexs(self) -> List[dict]:
        if self._perp_dexs_cache is None:
            raw = self.post_info({"type": "perpDexs"})
            self._perp_dexs_cache = [item for item in (raw or []) if isinstance(item, dict) and str(item.get("name", "")).strip()]
        return list(self._perp_dexs_cache)

    def list_perp_dex_names(self) -> List[str]:
        return [str(item.get("name", "")).strip().lower() for item in self.get_perp_dexs() if str(item.get("name", "")).strip()]

    def get_meta(self) -> dict:
        return self.get_perp_meta("")

    def get_perp_meta(self, dex: str = "") -> dict:
        key = str(dex or "").strip().lower()
        if key not in self._meta_cache_by_dex:
            self._meta_cache_by_dex[key] = self.post_info(self._payload_with_dex("meta", key))
        return self._meta_cache_by_dex[key]

    def get_perp_meta_and_asset_contexts(self, dex: str = "") -> Tuple[dict, List[dict]]:
        key = str(dex or "").strip().lower()
        cache: Optional[Dict[str, Tuple[dict, List[dict]]]] = getattr(self, "_meta_asset_context_cache_by_dex", None)
        if cache is None:
            cache = {}
            self._meta_asset_context_cache_by_dex = cache
        if key not in cache:
            response = self.post_info(self._payload_with_dex("metaAndAssetCtxs", key))
            meta = response[0] if isinstance(response, list) and len(response) >= 1 and isinstance(response[0], dict) else {}
            contexts = response[1] if isinstance(response, list) and len(response) >= 2 and isinstance(response[1], list) else []
            if not meta:
                meta = self.get_perp_meta(key)
            cache[key] = (meta, [ctx for ctx in contexts if isinstance(ctx, dict)])
        return cache[key]

    def _iter_market_specs(self) -> List[dict]:
        items: List[dict] = []
        for dex_name in [""] + self.list_perp_dex_names():  # noqa: RUF005 (kept verbatim from exchange.py)
            try:
                meta, contexts = self.get_perp_meta_and_asset_contexts(dex_name)
            except Exception:
                meta, contexts = self.get_perp_meta(dex_name), []
            for idx, entry in enumerate(meta.get("universe", []) or []):
                raw_name = canonicalize_execution_symbol(str(entry.get("name", "") or "").strip())
                if not raw_name:
                    continue
                dex, market_name = split_execution_symbol(raw_name)
                if dex_name and not dex:
                    dex = dex_name
                    raw_name = canonicalize_execution_symbol(f"{dex}:{market_name}")
                market_name = market_name or raw_name
                items.append(
                    {
                        "execution_symbol": raw_name,
                        "dex": dex,
                        "market_name": market_name,
                        "display_name": f"{raw_name}-USDC",
                        "symbol": raw_name,
                        "sz_decimals": int(entry.get("szDecimals", 0) or 0),
                        "max_leverage": int(entry.get("maxLeverage", 0) or 0),
                        "only_isolated": bool(entry.get("onlyIsolated", False)),
                    }
                )
                ctx = contexts[idx] if idx < len(contexts) and isinstance(contexts[idx], dict) else {}
                if ctx:
                    items[-1].update(
                        {
                            "mid_price": safe_float(ctx.get("midPx"), 0.0) or 0.0,
                            "mark_price": safe_float(ctx.get("markPx"), 0.0) or 0.0,
                            "prev_day_price": safe_float(ctx.get("prevDayPx"), 0.0) or 0.0,
                            "day_volume_usd": safe_float(ctx.get("dayNtlVlm"), 0.0) or 0.0,
                        }
                    )
        return items

    def get_market_catalog(self) -> Dict[str, dict]:
        if self._market_catalog_cache is None:
            self._market_catalog_cache = {
                canonicalize_execution_symbol(str(item.get("execution_symbol", "") or "")): item
                for item in self._iter_market_specs()
            }
        return dict(self._market_catalog_cache)

    def _build_market_alias_index(self) -> Dict[str, str]:
        counts: Dict[str, int] = {}
        alias_targets: Dict[str, str] = {}
        for item in self.get_market_catalog().values():
            execution_symbol = canonicalize_execution_symbol(str(item.get("execution_symbol", "") or "").strip())
            if not execution_symbol:
                continue
            aliases = {
                execution_symbol,
                normalize_candidate_key(execution_symbol),
                str(item.get("market_name", "") or "").strip().upper(),
                normalize_candidate_key(item.get("market_name", "")),
                str(item.get("display_name", "") or "").strip().upper(),
                normalize_candidate_key(item.get("display_name", "")),
            }
            for alias in {alias for alias in aliases if alias}:
                counts[alias] = counts.get(alias, 0) + 1
                alias_targets.setdefault(alias, execution_symbol)
        return {alias: alias_targets[alias] for alias, count in counts.items() if count == 1}

    def resolve_execution_symbol(self, raw_symbol: str) -> str:
        token = str(raw_symbol or "").strip()
        if not token:
            return ""
        if self._market_alias_index_cache is None:
            self._market_alias_index_cache = self._build_market_alias_index()
        exact = canonicalize_execution_symbol(token)
        resolved = self._market_alias_index_cache.get(exact) or self._market_alias_index_cache.get(exact.upper())
        if resolved:
            return resolved
        normalized = normalize_candidate_key(token)
        return self._market_alias_index_cache.get(normalized, "")

    def get_mids(self, ttl_seconds: float = 2.0, dex: str = "") -> Dict[str, str]:
        key = str(dex or "").strip().lower()
        cache_by_dex = getattr(self, "_mids_cache_by_dex", None)
        if cache_by_dex is None:
            cache_by_dex = {}
            legacy_ts, legacy_mids = getattr(self, "_mids_cache", (0.0, {}))
            if legacy_mids:
                cache_by_dex[""] = (legacy_ts, legacy_mids)
            self._mids_cache_by_dex = cache_by_dex
        ts, mids = cache_by_dex.get(key, (0.0, {}))
        now = time.time()
        if now - ts > ttl_seconds or not mids:
            try:
                mids = self.post_info(self._payload_with_dex("allMids", key))
                normalized_mids = {}
                for name, value in (mids or {}).items():
                    symbol = canonicalize_execution_symbol(str(name or "").strip())
                    if not symbol:
                        continue
                    dex, market_name = split_execution_symbol(symbol)
                    if key and not dex:
                        symbol = canonicalize_execution_symbol(f"{key}:{market_name}")
                    normalized_mids[symbol] = value
                mids = normalized_mids
                self._mids_cache_by_dex[key] = (now, mids)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if mids:
                    age = max(0.0, now - ts)
                    print(
                        f"[warn] allMids refresh failed; using stale cache age={format_query_amount(age)}s error={exc}"
                    )
                    return cast(Dict[str, str], mids)
                raise
        return cast(Dict[str, str], mids)

    def get_spot_meta(self) -> dict:
        if self._spot_meta_cache is None:
            self._spot_meta_cache = self.post_info({"type": "spotMeta"})
        return self._spot_meta_cache

    def get_safe_spot_meta(self) -> dict:
        if self._safe_spot_meta_cache is not None:
            return self._safe_spot_meta_cache
        raw = self.get_spot_meta()
        tokens = list(raw.get("tokens", []) or [])
        max_index = len(tokens) - 1
        safe_universe: List[dict] = []
        dropped = 0
        for item in raw.get("universe", []) or []:
            pair = item.get("tokens", []) or []
            if len(pair) != 2:
                dropped += 1
                continue
            base_idx, quote_idx = pair
            if not isinstance(base_idx, int) or not isinstance(quote_idx, int):
                dropped += 1
                continue
            if base_idx < 0 or quote_idx < 0 or base_idx > max_index or quote_idx > max_index:
                dropped += 1
                continue
            safe_universe.append(item)
        self._safe_spot_meta_cache = {"tokens": tokens, "universe": safe_universe}
        if dropped > 0:
            self._safe_spot_meta_cache["_dropped_invalid_universe_entries"] = dropped
        return self._safe_spot_meta_cache

    def get_mid_price(self, symbol: str) -> Optional[float]:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        dex, _ = split_execution_symbol(execution_symbol)
        return safe_float(self.get_mids(dex=dex).get(execution_symbol), None)

    def get_ws_symbol(self, symbol: str) -> str:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        execution_symbol = canonicalize_execution_symbol(execution_symbol)
        if not execution_symbol:
            return ""
        try:
            return str(self.get_info_client().name_to_coin.get(execution_symbol, execution_symbol) or execution_symbol)
        except Exception:
            return execution_symbol

    def get_market_asset_context(self, symbol: str) -> Dict[str, Any]:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        execution_symbol = canonicalize_execution_symbol(execution_symbol)
        if not execution_symbol:
            return {}
        dex, market_name = split_execution_symbol(execution_symbol)
        meta, ctxs = self.get_perp_meta_and_asset_contexts(dex)
        universe = list(meta.get("universe", []) or [])
        targets = {
            execution_symbol,
            canonicalize_execution_symbol(market_name or execution_symbol),
            canonicalize_execution_symbol(f"{dex}:{market_name}") if dex and market_name else "",
        }
        for idx, asset in enumerate(universe):
            if idx >= len(ctxs) or not isinstance(asset, dict) or not isinstance(ctxs[idx], dict):
                continue
            asset_name = canonicalize_execution_symbol(str(asset.get("name", "") or "").strip())
            if asset_name not in targets:
                continue
            payload = dict(ctxs[idx])
            payload.update(
                {
                    "source": "metaAndAssetCtxs",
                    "execution_symbol": execution_symbol,
                    "dex": dex,
                    "market_name": market_name,
                    "asset_name": asset_name,
                    "asset_index": idx,
                }
            )
            return payload
        return {}

    def align_price_to_wire(self, symbol: str, price: float) -> float:
        raw = float(price or 0.0)
        if raw <= 0.0:
            return 0.0
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        is_spot = False
        sz_decimals = 0
        try:
            info = self.get_info_client()
            coin = str(info.name_to_coin.get(execution_symbol, execution_symbol) or execution_symbol)
            asset = int(info.coin_to_asset[coin])
            sz_decimals = int(info.asset_to_sz_decimals[asset] or 0)
            is_spot = 10000 <= asset < 110000
        except Exception:
            sz_decimals = int(self.get_market_spec(execution_symbol).get("sz_decimals", 0) or 0)
        decimals = max(0, (8 if is_spot else 6) - sz_decimals)
        from hyperliquid.utils.signing import float_to_wire

        base = round(float(f"{raw:.5g}"), decimals)
        for places in range(decimals, -1, -1):
            candidate = round(base, places)
            try:
                float_to_wire(candidate)
                return candidate
            except ValueError:
                continue
        raise ValueError("Could not align price to Hyperliquid wire format", execution_symbol, raw)

    def get_sz_decimals(self, symbol: str) -> int:
        return int(self.get_market_spec(symbol).get("sz_decimals", 0) or 0)

    def list_perp_symbols(self) -> List[str]:
        return sorted(self.get_market_catalog().keys())

    def get_market_spec(self, symbol: str) -> dict:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        execution_symbol = canonicalize_execution_symbol(execution_symbol)
        spec = self.get_market_catalog().get(execution_symbol)
        if spec is None:
            raise KeyError(f"Could not find {symbol} in Hyperliquid perp meta universe")
        return dict(spec)

    def get_info_client(self) -> Any:
        if self._info_client is None:
            from hyperliquid.info import Info

            self._info_client = Info(
                base_url=self.base,
                skip_ws=True,
                meta=self.get_meta(),
                spot_meta=self.get_safe_spot_meta(),
                perp_dexs=[""] + self.list_perp_dex_names(),  # noqa: RUF005 (kept verbatim from exchange.py)
                timeout=self.info_timeout_seconds,
            )
        return self._info_client

    def get_ws_info_client(self) -> Any:
        if self._ws_info_client is None:
            from hyperliquid.info import Info

            self._ws_info_client = Info(
                base_url=self.base,
                skip_ws=False,
                meta=self.get_meta(),
                spot_meta=self.get_safe_spot_meta(),
                perp_dexs=[""] + self.list_perp_dex_names(),  # noqa: RUF005 (kept verbatim from exchange.py)
                timeout=self.info_timeout_seconds,
            )
        return self._ws_info_client

    def subscribe_user_fills(self, address: str, callback: Any) -> int:
        user = str(address or self.account_address or "").strip()
        if not user:
            raise RuntimeError("No user address configured for userFills websocket subscription")
        return int(self.get_ws_info_client().subscribe({"type": "userFills", "user": user}, callback))

    def unsubscribe_user_fills(self, address: str, subscription_id: int) -> bool:
        if self._ws_info_client is None:
            return False
        user = str(address or self.account_address or "").strip()
        if not user:
            return False
        return bool(self.get_ws_info_client().unsubscribe({"type": "userFills", "user": user}, int(subscription_id)))

    def disconnect_ws(self) -> None:
        client = self._ws_info_client
        self._ws_info_client = None
        if client is None:
            return
        try:
            client.disconnect_websocket()
        except Exception:  # noqa: S110 (best effort, kept from exchange.py)
            pass

    def user_fills_ws_is_healthy(self) -> bool:
        client = self._ws_info_client
        manager = getattr(client, "ws_manager", None) if client is not None else None
        if manager is None:
            return False
        ws = getattr(manager, "ws", None)
        return bool(
            getattr(manager, "ws_ready", False)
            and manager.is_alive()
            and bool(getattr(ws, "keep_running", False))
        )

    def get_user_fills_by_time(
        self,
        address: str,
        start_time_ms: int,
        end_time_ms: Optional[int] = None,
        *,
        aggregate_by_time: bool = False,
    ) -> List[dict]:
        user = str(address or self.account_address or "").strip()
        if not user:
            raise RuntimeError("No user address configured for userFillsByTime query")
        return list(
            self.get_info_client().user_fills_by_time(
                user,
                int(start_time_ms),
                int(end_time_ms) if end_time_ms is not None else None,
                bool(aggregate_by_time),
            )
            or []
        )

    def get_user_funding_history(
        self,
        address: str,
        start_time_ms: int,
        end_time_ms: Optional[int] = None,
    ) -> List[dict]:
        user = str(address or self.account_address or "").strip()
        if not user:
            raise RuntimeError("No user address configured for userFunding query")
        return list(
            self.get_info_client().user_funding_history(
                user,
                int(start_time_ms),
                int(end_time_ms) if end_time_ms is not None else None,
            )
            or []
        )

    def get_historical_orders(self, address: Optional[str] = None) -> List[dict]:
        user = str(address or self.account_address or "").strip()
        if not user:
            raise RuntimeError("No user address configured for historicalOrders query")
        return list(self.get_info_client().historical_orders(user) or [])

    def get_frontend_open_orders(self, symbol: Optional[str] = None) -> List[dict]:
        orders: List[dict] = []
        target_symbol = canonicalize_execution_symbol(symbol or "") if symbol else ""
        for dex_name in [""] + self.list_perp_dex_names():  # noqa: RUF005 (kept verbatim from exchange.py)
            raw = self.get_info_client().frontend_open_orders(self.account_address, dex=dex_name)
            for item in list(raw or []):
                if not isinstance(item, dict):
                    continue
                coin = canonicalize_execution_symbol(item.get("coin") or "")
                if target_symbol and coin != target_symbol:
                    continue
                orders.append(dict(item))
        return orders

    def get_user_fee_rates(self, ttl_seconds: float = 300.0) -> Dict[str, Any]:
        now = time.time()
        cached_ts, cached_payload = self._user_fee_rates_cache
        if cached_payload and now - cached_ts <= ttl_seconds:
            return dict(cached_payload)
        try:
            raw = self.post_info({"type": "userFees", "user": self.account_address})
            taker_fee_rate = max(0.0, safe_float((raw or {}).get("userCrossRate"), 0.0) or 0.0)
            maker_fee_rate = max(0.0, safe_float((raw or {}).get("userAddRate"), 0.0) or 0.0)
            payload = {
                "known": bool(taker_fee_rate > 0 or maker_fee_rate > 0),
                "taker_fee_rate": taker_fee_rate,
                "maker_fee_rate": maker_fee_rate,
                "source": "hyperliquid_userFees",
            }
            self._user_fee_rates_cache = (now, payload)
            return dict(payload)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            if cached_payload:
                age = max(0.0, now - cached_ts)
                print(
                    f"[warn] userFees refresh failed; using stale cache age={format_query_amount(age)}s error={exc}"
                )
                return dict(cached_payload)
            return {
                "known": False,
                "taker_fee_rate": 0.0,
                "maker_fee_rate": 0.0,
                "source": "unavailable",
                "error": str(exc),
            }

    def get_candles_snapshot(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> List[dict]:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        try:
            data = self.get_info_client().candles_snapshot(execution_symbol, interval, int(start_ms), int(end_ms))
        except Exception:
            return []
        return [item for item in (data or []) if isinstance(item, dict)]

    def get_l2_book_snapshot(self, symbol: str) -> dict:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        execution_symbol = canonicalize_execution_symbol(execution_symbol)
        dex, market_name = split_execution_symbol(execution_symbol)
        coin = market_name or execution_symbol
        try:
            data = self.post_info(self._payload_with_dex("l2Book", dex, coin=coin))
        except Exception:
            return {}
        return dict(data) if isinstance(data, dict) else {}

    def get_funding_history(self, symbol: str, start_ms: int, end_ms: int) -> List[dict]:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        try:
            data = self.get_info_client().funding_history(execution_symbol, int(start_ms), int(end_ms))
        except Exception:
            return []
        return [item for item in (data or []) if isinstance(item, dict)]

    def get_market_chart_context(
        self,
        symbol: str,
        display_name: str = "",
        ttl_seconds: float = 120.0,
        timeframe_specs: Optional[Tuple[Dict[str, Any], ...]] = None,
    ) -> Dict[str, Any]:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        resolved_specs: List[Tuple[str, float]] = []
        default_timeframe_specs = active_chart_image_timeframe_specs()
        for spec in list(timeframe_specs or default_timeframe_specs):
            if not isinstance(spec, dict):
                continue
            timeframe = str(spec.get("timeframe", "") or "").strip()
            window_hours = safe_float(spec.get("window_hours"), None)
            if timeframe and window_hours and window_hours > 0:
                resolved_specs.append((timeframe, float(window_hours)))
        if not resolved_specs:
            resolved_specs = [(str(item["timeframe"]), float(item["window_hours"])) for item in default_timeframe_specs]
        specs_key = tuple(resolved_specs)
        cache_key = (execution_symbol, specs_key)
        cache = getattr(self, "_market_chart_cache", {})
        now = time.time()
        cached_ts, cached_payload = cache.get(cache_key, (0.0, {}))
        if cached_payload and now - cached_ts <= ttl_seconds:
            payload = dict(cached_payload)
            payload["input_images"] = [dict(item) for item in (cached_payload.get("input_images") or []) if isinstance(item, dict)]
            payload["debug_images"] = [dict(item) for item in (cached_payload.get("debug_images") or []) if isinstance(item, dict)]
            payload["chart_summaries"] = [dict(item) for item in (cached_payload.get("chart_summaries") or []) if isinstance(item, dict)]
            return payload

        width_px = clamp_int(os.getenv("OPENAI_CHART_IMAGE_WIDTH_PX", str(DEFAULT_CHART_IMAGE_WIDTH_PX)), 320, 1400, DEFAULT_CHART_IMAGE_WIDTH_PX)
        height_px = clamp_int(os.getenv("OPENAI_CHART_IMAGE_HEIGHT_PX", str(DEFAULT_CHART_IMAGE_HEIGHT_PX)), 240, 900, DEFAULT_CHART_IMAGE_HEIGHT_PX)
        detail = str(os.getenv("OPENAI_CHART_IMAGE_DETAIL", DEFAULT_CHART_IMAGE_DETAIL) or DEFAULT_CHART_IMAGE_DETAIL).strip().lower()
        if detail not in {"low", "high", "auto", "original"}:
            detail = DEFAULT_CHART_IMAGE_DETAIL
        input_images: List[Dict[str, Any]] = []
        debug_images: List[Dict[str, Any]] = []
        chart_summaries: List[Dict[str, Any]] = []
        now_ms = int(now * 1000)
        for timeframe, window_hours in specs_key:
            start_ms = now_ms - int(window_hours * 60 * 60 * 1000)
            candles = self.get_candles_snapshot(execution_symbol, timeframe, start_ms, now_ms)
            sorted_candles = _sorted_candles(candles)
            current_price = safe_float(sorted_candles[-1].get("c"), None) if sorted_candles else None
            png_bytes = render_candles_chart_png(
                candles=sorted_candles,
                symbol_label=str(display_name or execution_symbol),
                timeframe=timeframe,
                window_hours=window_hours,
                width_px=width_px,
                height_px=height_px,
                current_price=current_price,
            )
            if not png_bytes:
                continue
            data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
            input_images.append({"type": "input_image", "detail": detail, "image_url": data_url})
            debug_images.append(
                _build_chart_debug_record(
                    timeframe=timeframe,
                    window_hours=window_hours,
                    width_px=width_px,
                    height_px=height_px,
                    detail=detail,
                    candle_count=len(sorted_candles),
                    image_bytes=len(png_bytes),
                    data_url_chars=len(data_url),
                )
            )
            chart_summaries.append(
                _build_chart_summary_record(
                    candles=sorted_candles,
                    timeframe=timeframe,
                    window_hours=window_hours,
                    current_price=current_price,
                )
            )
        payload = {
            "display_name": str(display_name or execution_symbol),
            "execution_symbol": execution_symbol,
            "detail": detail,
            "input_images": input_images,
            "debug_images": debug_images,
            "chart_summaries": chart_summaries,
            "image_count": len(debug_images),
            "note": (
                "这些图表截图只用于让模型理解结构和形态；精确价格、资金费率、杠杆和风控约束仍以本地数值上下文为准。"  # noqa: RUF001 (user-facing text kept verbatim)
            ),
        }
        cache[cache_key] = (now, payload)
        self._market_chart_cache = cache
        return {
            **payload,
            "input_images": [dict(item) for item in input_images],
            "debug_images": [dict(item) for item in debug_images],
            "chart_summaries": [dict(item) for item in chart_summaries],
        }

    def get_all_positions(self) -> dict:
        spot_user_state = self.post_info({"type": "spotClearinghouseState", "user": self.account_address})
        spot_summary = normalize_spot_user_state(spot_user_state)
        try:
            user_abstraction_raw = self.post_info({"type": "userAbstraction", "user": self.account_address})
        except Exception:
            user_abstraction_raw = None
        user_abstraction = str(user_abstraction_raw or "").strip()
        user_states: List[Tuple[str, dict]] = []
        for dex_name in [""] + self.list_perp_dex_names():  # noqa: RUF005 (kept verbatim from exchange.py)
            state = self.post_info(self._payload_with_dex("clearinghouseState", dex_name, user=self.account_address))
            user_states.append((dex_name, state if isinstance(state, dict) else {}))
        withdrawable_usd = sum(safe_float(state.get("withdrawable"), 0.0) or 0.0 for _, state in user_states)
        spot_usdc_total = float(spot_summary.get("spot_usdc_total", 0.0) or 0.0)
        spot_available_usdc = float(spot_summary.get("spot_available_usdc", 0.0) or 0.0)
        universe_specs = self.get_market_catalog()
        mids_by_dex = {dex_name: self.get_mids(dex=dex_name) for dex_name in [""] + self.list_perp_dex_names()}  # noqa: RUF005 (kept verbatim from exchange.py)
        positions: List[dict] = []
        total_notional = 0.0
        total_margin_used_usd = 0.0
        for dex_name, user_state in user_states:
            mids = mids_by_dex.get(dex_name, {})
            for entry in user_state.get("assetPositions", []) or []:
                position = entry.get("position", {}) or {}
                coin = canonicalize_execution_symbol(position.get("coin") or "")
                if not coin:
                    continue
                szi = _position_size(position, coin)
                entry_px = safe_float(position.get("entryPx", 0.0), 0.0) or 0.0
                mid = safe_float(mids.get(coin), None)
                side = "flat"
                if szi > 0:
                    side = "long"
                elif szi < 0:
                    side = "short"
                price = mid if mid is not None and mid > 0 else (entry_px if entry_px > 0 else None)
                # An open position that cannot be priced is unknown, never 0:
                # the pre-trade guard's total-notional caps then fail closed.
                notional: Optional[float] = abs(szi) * price if price is not None else (0.0 if szi == 0 else None)
                if notional is not None:
                    total_notional += notional
                spec = universe_specs.get(coin, {})
                margin_used = safe_float(position.get("marginUsed", 0.0), 0.0) or 0.0
                total_margin_used_usd += margin_used
                positions.append(
                    {
                        "symbol": coin,
                        "side": side,
                        "size": szi,
                        "entry_price": entry_px,
                        "mid_price": mid,
                        "notional_usd": notional,
                        "unrealized_pnl": safe_float(position.get("unrealizedPnl", 0.0), 0.0) or 0.0,
                        "return_on_equity": safe_float(position.get("returnOnEquity", 0.0), 0.0) or 0.0,
                        "leverage": safe_float((position.get("leverage") or {}).get("value"), 0.0) or 0.0,
                        "max_leverage": int(spec.get("max_leverage", 0) or 0),
                        "only_isolated": bool(spec.get("only_isolated", False)),
                        "liquidation_price": safe_float(position.get("liquidationPx", 0.0), 0.0) or 0.0,
                        "margin_used": margin_used,
                        **_cumulative_funding_fields(position),
                    }
                )
        positions.sort(key=lambda x: abs(float(x.get("notional_usd", 0.0) or 0.0)), reverse=True)
        if user_abstraction in {"unifiedAccount", "portfolioMargin"}:
            perp_account_equity_usd = spot_usdc_total
            isolated_margin_basis_usd = spot_usdc_total
            cross_margin_basis_usd = spot_usdc_total
            isolated_available_margin_usd = 0.0
            cross_available_margin_usd = 0.0
            account_equity_usd = spot_usdc_total
        else:
            perp_account_equity_usd = total_margin_used_usd + max(0.0, withdrawable_usd)
            isolated_margin_basis_usd = perp_account_equity_usd
            cross_margin_basis_usd = perp_account_equity_usd
            isolated_available_margin_usd = 0.0
            cross_available_margin_usd = max(0.0, withdrawable_usd)
            account_equity_usd = perp_account_equity_usd + spot_usdc_total
        available_margin_usd = cross_available_margin_usd + spot_available_usdc
        withdrawable_total_usd = withdrawable_usd + spot_available_usdc
        if spot_available_usdc > 0 and withdrawable_usd > 0:
            remaining_capital_source = "spot_available_plus_perp_withdrawable"
        elif spot_available_usdc > 0:
            remaining_capital_source = "spot_available_after_maintenance"
        elif withdrawable_usd > 0:
            remaining_capital_source = "withdrawable"
        else:
            remaining_capital_source = "used_plus_available"
        remaining_capital_usd = (
            withdrawable_total_usd if withdrawable_total_usd > 0 else available_margin_usd
        )
        result = {
            "known": True,
            "account_address": self.account_address,
            "network": self.network,
            "user_abstraction": user_abstraction,
            "spot_summary": spot_summary,
            "perp_account_equity_usd": perp_account_equity_usd,
            "isolated_margin_basis_usd": isolated_margin_basis_usd,
            "cross_margin_basis_usd": cross_margin_basis_usd,
            "spot_usdc_total": spot_usdc_total,
            "spot_usdc_hold": float(spot_summary.get("spot_usdc_hold", 0.0) or 0.0),
            "spot_available_usdc": spot_available_usdc,
            "account_equity_usd": account_equity_usd,
            "total_margin_used_usd": float(total_margin_used_usd or 0.0),
            "available_margin_usd": available_margin_usd,
            "withdrawable_usd": withdrawable_total_usd,
            "remaining_capital_usd": float(remaining_capital_usd or 0.0),
            "remaining_capital_source": remaining_capital_source,
            "positions": positions,
            "positions_count": len(positions),
            "total_notional_usd": total_notional,
        }
        if user_abstraction not in {"unifiedAccount", "portfolioMargin"}:
            result.update(
                {
                    "isolated_available_margin_usd": isolated_available_margin_usd,
                    "cross_available_margin_usd": cross_available_margin_usd,
                    "perp_withdrawable_usd": withdrawable_usd,
                }
            )
        return result

    def get_selected_symbol_position_context(self, symbol: str) -> dict:
        execution_symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        execution_symbol = canonicalize_execution_symbol(execution_symbol)
        if not execution_symbol:
            raise ValueError("symbol is required for selected symbol position context")
        dex, market_name = split_execution_symbol(execution_symbol)
        dex_names = [""] + self.list_perp_dex_names()  # noqa: RUF005 (kept verbatim from exchange.py)
        spec = self.get_market_spec(execution_symbol)

        def _get_user_abstraction() -> str:
            try:
                return str(self.post_info({"type": "userAbstraction", "user": self.account_address}) or "").strip()
            except Exception:
                return ""

        with ThreadPoolExecutor(max_workers=max(4, len(dex_names) + 3), thread_name_prefix="selected-position-context") as executor:
            spot_future = executor.submit(self.post_info, {"type": "spotClearinghouseState", "user": self.account_address})
            user_abstraction_future = executor.submit(_get_user_abstraction)
            state_futures = {
                dex_name: executor.submit(
                    self.post_info,
                    self._payload_with_dex("clearinghouseState", dex_name, user=self.account_address),
                )
                for dex_name in dex_names
            }
            mids_future = executor.submit(self.get_mids, dex=dex)

            spot_user_state = spot_future.result()
            user_abstraction = user_abstraction_future.result()
            user_states: List[Tuple[str, dict]] = []
            for dex_name, future in state_futures.items():
                state = future.result()
                user_states.append((dex_name, state if isinstance(state, dict) else {}))
            mids = mids_future.result()

        spot_summary = normalize_spot_user_state(spot_user_state)
        withdrawable_usd = sum(safe_float(state.get("withdrawable"), 0.0) or 0.0 for _, state in user_states)
        spot_usdc_total = float(spot_summary.get("spot_usdc_total", 0.0) or 0.0)
        spot_available_usdc = float(spot_summary.get("spot_available_usdc", 0.0) or 0.0)
        total_margin_used_usd = 0.0
        selected_position: Optional[dict] = None
        selected_mid = safe_float(
            mids.get(execution_symbol)
            or mids.get(canonicalize_execution_symbol(market_name))
            or mids.get(canonicalize_execution_symbol(f"{dex}:{market_name}") if dex and market_name else ""),
            None,
        )
        targets = {
            execution_symbol,
            canonicalize_execution_symbol(market_name),
            canonicalize_execution_symbol(f"{dex}:{market_name}") if dex and market_name else "",
        }
        for dex_name, user_state in user_states:
            for entry in user_state.get("assetPositions", []) or []:
                position = entry.get("position", {}) or {}
                coin = canonicalize_execution_symbol(position.get("coin") or "")
                if not coin:
                    continue
                margin_used = safe_float(position.get("marginUsed", 0.0), 0.0) or 0.0
                total_margin_used_usd += margin_used
                dex_coin = canonicalize_execution_symbol(f"{dex_name}:{coin}") if dex_name and ":" not in coin else coin
                if selected_position is not None:
                    continue
                if coin not in targets and dex_coin not in targets:
                    continue
                szi = _position_size(position, coin)
                entry_px = safe_float(position.get("entryPx", 0.0), 0.0) or 0.0
                side = "long" if szi > 0 else "short" if szi < 0 else "flat"
                notional = abs(szi) * (selected_mid if selected_mid is not None else entry_px)
                selected_position = {
                    "symbol": execution_symbol,
                    "side": side,
                    "size": szi,
                    "entry_price": entry_px,
                    "mid_price": selected_mid,
                    "notional_usd": notional,
                    "unrealized_pnl": safe_float(position.get("unrealizedPnl", 0.0), 0.0) or 0.0,
                    "return_on_equity": safe_float(position.get("returnOnEquity", 0.0), 0.0) or 0.0,
                    "leverage": safe_float((position.get("leverage") or {}).get("value"), 0.0) or 0.0,
                    "max_leverage": int(spec.get("max_leverage", 0) or 0),
                    "only_isolated": bool(spec.get("only_isolated", False)),
                    "liquidation_price": safe_float(position.get("liquidationPx", 0.0), 0.0) or 0.0,
                    "margin_used": margin_used,
                    **_cumulative_funding_fields(position),
                }

        if user_abstraction in {"unifiedAccount", "portfolioMargin"}:
            perp_account_equity_usd = spot_usdc_total
            isolated_margin_basis_usd = spot_usdc_total
            cross_margin_basis_usd = spot_usdc_total
            isolated_available_margin_usd = 0.0
            cross_available_margin_usd = 0.0
            account_equity_usd = spot_usdc_total
        else:
            perp_account_equity_usd = total_margin_used_usd + max(0.0, withdrawable_usd)
            isolated_margin_basis_usd = perp_account_equity_usd
            cross_margin_basis_usd = perp_account_equity_usd
            isolated_available_margin_usd = 0.0
            cross_available_margin_usd = max(0.0, withdrawable_usd)
            account_equity_usd = perp_account_equity_usd + spot_usdc_total
        available_margin_usd = cross_available_margin_usd + spot_available_usdc
        withdrawable_total_usd = withdrawable_usd + spot_available_usdc
        if spot_available_usdc > 0 and withdrawable_usd > 0:
            remaining_capital_source = "spot_available_plus_perp_withdrawable"
        elif spot_available_usdc > 0:
            remaining_capital_source = "spot_available_after_maintenance"
        elif withdrawable_usd > 0:
            remaining_capital_source = "withdrawable"
        else:
            remaining_capital_source = "used_plus_available"
        remaining_capital_usd = withdrawable_total_usd if withdrawable_total_usd > 0 else available_margin_usd
        all_positions = {
            "known": True,
            "partial": True,
            "partial_scope": "selected_symbol_position_context",
            "account_address": self.account_address,
            "network": self.network,
            "user_abstraction": user_abstraction,
            "spot_summary": spot_summary,
            "perp_account_equity_usd": perp_account_equity_usd,
            "isolated_margin_basis_usd": isolated_margin_basis_usd,
            "cross_margin_basis_usd": cross_margin_basis_usd,
            "spot_usdc_total": spot_usdc_total,
            "spot_usdc_hold": float(spot_summary.get("spot_usdc_hold", 0.0) or 0.0),
            "spot_available_usdc": spot_available_usdc,
            "account_equity_usd": account_equity_usd,
            "total_margin_used_usd": float(total_margin_used_usd or 0.0),
            "available_margin_usd": available_margin_usd,
            "withdrawable_usd": withdrawable_total_usd,
            "remaining_capital_usd": float(remaining_capital_usd or 0.0),
            "remaining_capital_source": remaining_capital_source,
            "positions": [selected_position] if selected_position is not None else [],
            "positions_count": 1 if selected_position is not None else 0,
            "total_notional_usd": float((selected_position or {}).get("notional_usd", 0.0) or 0.0),
        }
        if user_abstraction not in {"unifiedAccount", "portfolioMargin"}:
            all_positions.update(
                {
                    "isolated_available_margin_usd": isolated_available_margin_usd,
                    "cross_available_margin_usd": cross_available_margin_usd,
                    "perp_withdrawable_usd": withdrawable_usd,
                }
            )
        position_snapshot = self.get_position_snapshot(
            execution_symbol,
            all_positions=all_positions,
            current_price=selected_mid,
        )
        return {
            "all_positions": all_positions,
            "position_snapshot": position_snapshot,
            "mid_price": selected_mid,
        }

    def get_position_snapshot(
        self,
        symbol: str,
        all_positions: Optional[dict] = None,
        current_price: Optional[float] = None,
    ) -> dict:
        symbol = self.resolve_execution_symbol(symbol) or canonicalize_execution_symbol(symbol)
        all_positions = all_positions or self.get_all_positions()
        spec = self.get_market_spec(symbol)
        snapshot = {
            "known": True,
            "account_address": self.account_address,
            "network": self.network,
            "user_abstraction": all_positions.get("user_abstraction", ""),
            "symbol": symbol,
            "side": "flat",
            "size": 0.0,
            "entry_price": 0.0,
            "mid_price": current_price if current_price is not None else self.get_mid_price(symbol),
            "notional_usd": 0.0,
            "leverage": 0.0,
            "max_leverage": int(spec.get("max_leverage", 0) or 0),
            "only_isolated": bool(spec.get("only_isolated", False)),
            "account_equity_usd": float(all_positions.get("account_equity_usd", 0.0) or 0.0),
            "perp_account_equity_usd": float(all_positions.get("perp_account_equity_usd", 0.0) or 0.0),
            "isolated_margin_basis_usd": float(all_positions.get("isolated_margin_basis_usd", 0.0) or 0.0),
            "cross_margin_basis_usd": float(all_positions.get("cross_margin_basis_usd", 0.0) or 0.0),
            "available_margin_usd": float(all_positions.get("available_margin_usd", 0.0) or 0.0),
            "withdrawable_usd": float(all_positions.get("withdrawable_usd", 0.0) or 0.0),
            "remaining_capital_usd": float(all_positions.get("remaining_capital_usd", 0.0) or 0.0),
        }
        if "isolated_available_margin_usd" in all_positions:
            snapshot["isolated_available_margin_usd"] = float(all_positions.get("isolated_available_margin_usd", 0.0) or 0.0)
        if "cross_available_margin_usd" in all_positions:
            snapshot["cross_available_margin_usd"] = float(all_positions.get("cross_available_margin_usd", 0.0) or 0.0)
        if "perp_withdrawable_usd" in all_positions:
            snapshot["perp_withdrawable_usd"] = float(all_positions.get("perp_withdrawable_usd", 0.0) or 0.0)
        for pos in all_positions.get("positions", []):
            if pos.get("symbol") == symbol:
                snapshot.update(pos)
                return snapshot
        return snapshot

    @staticmethod
    def format_all_positions(snapshot: dict) -> str:
        lines = [
            f"address={snapshot.get('account_address')}",
            f"network={snapshot.get('network')}",
            f"account_equity_usd≈{float(snapshot.get('account_equity_usd', 0.0) or 0.0):.2f}",
            f"withdrawable_usd≈{float(snapshot.get('withdrawable_usd', 0.0) or 0.0):.2f}",
            f"available_margin_usd≈{float(snapshot.get('available_margin_usd', 0.0) or 0.0):.2f}",
            f"remaining_capital_usd≈{float(snapshot.get('remaining_capital_usd', 0.0) or 0.0):.2f}",
            f"remaining_capital_source={snapshot.get('remaining_capital_source')}",
            f"perp_account_equity_usd≈{float(snapshot.get('perp_account_equity_usd', 0.0) or 0.0):.2f}",
            f"spot_usdc_total≈{float(snapshot.get('spot_usdc_total', 0.0) or 0.0):.2f}",
            f"spot_usdc_hold≈{float(snapshot.get('spot_usdc_hold', 0.0) or 0.0):.2f}",
            f"spot_available_usdc≈{float(snapshot.get('spot_available_usdc', 0.0) or 0.0):.2f}",
            f"total_margin_used_usd≈{float(snapshot.get('total_margin_used_usd', 0.0) or 0.0):.2f}",
            f"positions_count={snapshot.get('positions_count', 0)}",
            f"total_notional_usd≈{float(snapshot.get('total_notional_usd', 0.0) or 0.0):.2f}",
        ]
        if "cross_available_margin_usd" in snapshot:
            lines.append(f"cross_available_margin_usd≈{float(snapshot.get('cross_available_margin_usd', 0.0) or 0.0):.2f}")
        if "perp_withdrawable_usd" in snapshot:
            lines.append(f"perp_withdrawable_usd≈{float(snapshot.get('perp_withdrawable_usd', 0.0) or 0.0):.2f}")
        positions = snapshot.get("positions", []) or []
        if not positions:
            lines.append("positions=<empty>")
            return "\n".join(lines)
        lines.append("positions=")
        for i, pos in enumerate(positions, start=1):
            mid = pos.get("mid_price")
            mid_txt = "null" if mid is None else f"{float(mid):.6f}"
            lines.append(
                "  "
                + f"[{i}] {pos.get('symbol')} side={pos.get('side')} "
                + f"size={float(pos.get('size', 0.0) or 0.0):.8f} "
                + f"entry={float(pos.get('entry_price', 0.0) or 0.0):.6f} "
                + f"mid={mid_txt} "
                + f"notional≈{float(pos.get('notional_usd', 0.0) or 0.0):.2f} "
                + f"upnl={float(pos.get('unrealized_pnl', 0.0) or 0.0):.6f} "
                + f"lev={float(pos.get('leverage', 0.0) or 0.0):.2f} "
                + f"max_lev={int(pos.get('max_leverage', 0) or 0)}"
            )
        return "\n".join(lines)

    @staticmethod
    def format_symbol_position(snapshot: dict) -> str:
        mid = snapshot.get("mid_price")
        mid_txt = "null" if mid is None else f"{float(mid):.6f}"
        return "\n".join(
            [
                f"address={snapshot.get('account_address')}",
                f"network={snapshot.get('network')}",
                f"symbol={snapshot.get('symbol')}",
                f"side={snapshot.get('side')}",
                f"size={float(snapshot.get('size', 0.0) or 0.0):.8f}",
                f"entry_price={float(snapshot.get('entry_price', 0.0) or 0.0):.6f}",
                f"mid_price={mid_txt}",
                f"notional_usd≈{float(snapshot.get('notional_usd', 0.0) or 0.0):.2f}",
                f"leverage={float(snapshot.get('leverage', 0.0) or 0.0):.2f}",
                f"max_leverage={int(snapshot.get('max_leverage', 0) or 0)}",
                f"only_isolated={bool(snapshot.get('only_isolated', False))}",
                f"remaining_capital_usd≈{float(snapshot.get('remaining_capital_usd', 0.0) or 0.0):.2f}",
                f"available_margin_usd≈{float(snapshot.get('available_margin_usd', 0.0) or 0.0):.2f}",
            ]
        )
