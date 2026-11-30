"""HyperliquidRestReader: response parsing, retries, rate-limit lanes and the readers built on /info.

Every test runs offline: the HTTP session, the SDK ``Info`` client and the
rate limiter are replaced by fakes. Malformed exchange data must fail closed
(raise, or ``None``), never turn into a made-up zero.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pytest
import requests

from market_agent.execution.gateway import rest_reader as rr
from market_agent.execution.gateway.rest_reader import HyperliquidRestReader, _cumulative_funding_fields
from market_agent.ops import rate_limit

ACCOUNT = "0x" + "12" * 20


class _Resp:
    def __init__(self, body: Any = None, *, status: int = 200, bad_json: bool = False, no_response: bool = False):
        self.body = body
        self.status_code = status
        self.bad_json = bad_json
        self.no_response = no_response

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}", response=None if self.no_response else self)

    def json(self) -> Any:
        if self.bad_json:
            raise ValueError("not json")
        return self.body


class _Session:
    """Answers POST /info per payload type: a value, a list of answers in turn, or a callable."""

    def __init__(self, routes: Optional[Dict[str, Any]] = None):
        self.routes: Dict[str, Any] = dict(routes or {})
        self.calls: List[Dict[str, Any]] = []
        self.urls: List[str] = []

    def post(self, url: str, json: Dict[str, Any], timeout: float) -> Any:
        self.calls.append(dict(json))
        self.urls.append(url)
        route = self.routes[json["type"]]
        if isinstance(route, list):
            answer = route.pop(0) if len(route) > 1 else route[0]
        else:
            answer = route
        if callable(answer) and not isinstance(answer, _Resp):
            answer = answer(json)
        if isinstance(answer, BaseException):
            raise answer
        return answer if isinstance(answer, _Resp) else _Resp(answer)

    def types(self) -> List[str]:
        return [call["type"] for call in self.calls]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("HL_ACCOUNT_ADDRESS", ACCOUNT)
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "testnet")
    monkeypatch.setenv("HYPERLIQUID_INFO_MAX_RETRIES", "2")
    monkeypatch.setenv("HYPERLIQUID_INFO_RETRY_DELAY_SECONDS", "0.5")
    lanes: List[Any] = []
    sleeps: List[float] = []
    monkeypatch.setattr(rate_limit, "acquire_exchange", lambda lane, **kw: lanes.append((lane, kw)) or 0.0)
    monkeypatch.setattr(rr.time, "sleep", sleeps.append)
    return {"lanes": lanes, "sleeps": sleeps}


def _reader(routes: Optional[Dict[str, Any]] = None) -> HyperliquidRestReader:
    reader = HyperliquidRestReader()
    reader.session = _Session(routes)  # type: ignore[assignment]
    return reader


META = {"universe": [{"name": "BTC", "szDecimals": 4, "maxLeverage": 40},
                     {"name": "ETH", "szDecimals": 3, "maxLeverage": 25, "onlyIsolated": True}]}
CTXS = [{"midPx": "100000.5", "markPx": "100001", "prevDayPx": "99000", "dayNtlVlm": "123"},
        {"midPx": "3000", "markPx": "3001", "prevDayPx": "2900", "dayNtlVlm": "45"}]
DEX_META = {"universe": [{"name": "FOO", "szDecimals": 1, "maxLeverage": 10}]}


def _market_routes(**extra: Any) -> Dict[str, Any]:
    def meta_and_ctxs(payload: Dict[str, Any]) -> Any:
        if payload.get("dex") == "xyz":
            return [DEX_META, []]
        return [META, CTXS]

    def meta(payload: Dict[str, Any]) -> Any:
        return DEX_META if payload.get("dex") == "xyz" else META

    routes = {"perpDexs": [[None, {"name": "xyz"}, {"name": ""}, "junk"]], "metaAndAssetCtxs": meta_and_ctxs,
              "meta": meta}
    routes.update(extra)
    return routes


# --------------------------------------------------------------------------- construction and post_info


def test_reader_refuses_to_start_without_an_account_address(monkeypatch):
    monkeypatch.delenv("HL_ACCOUNT_ADDRESS", raising=False)
    with pytest.raises(RuntimeError):
        HyperliquidRestReader()


def test_reader_refuses_an_unknown_network(monkeypatch):
    monkeypatch.setenv("HL_ACCOUNT_ADDRESS", ACCOUNT)
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "devnet")
    with pytest.raises(ValueError):
        HyperliquidRestReader()


def test_post_info_uses_the_info_lane_with_the_payload_weight(env):
    reader = _reader({"meta": META})
    assert reader.post_info({"type": "meta"}) == META
    assert reader.session.urls == ["https://api.hyperliquid-testnet.xyz/info"]
    lane, kwargs = env["lanes"][0]
    assert lane == rate_limit.INFO
    assert kwargs["label"] == "meta"
    assert kwargs["weight"] == rate_limit.info_weight("meta")


@pytest.mark.parametrize("status", [500, 502, 429])
def test_post_info_retries_server_errors_and_rate_limits(env, status):
    reader = _reader({"meta": [_Resp(status=status), META]})
    assert reader.post_info({"type": "meta"}) == META
    assert len(reader.session.calls) == 2
    assert env["sleeps"] == [0.5]
    # Each attempt is admitted by the limiter on its own.
    assert len(env["lanes"]) == 2


def test_post_info_does_not_retry_a_client_error(env):
    reader = _reader({"meta": _Resp(status=400)})
    with pytest.raises(requests.exceptions.HTTPError):
        reader.post_info({"type": "meta"})
    assert len(reader.session.calls) == 1
    assert env["sleeps"] == []


def test_post_info_retries_an_http_error_without_a_response(env):
    reader = _reader({"meta": [_Resp(status=503, no_response=True), META]})
    assert reader.post_info({"type": "meta"}) == META


def test_post_info_raises_the_last_error_once_retries_are_exhausted(env):
    reader = _reader({"meta": requests.exceptions.ConnectionError("down")})
    with pytest.raises(requests.exceptions.ConnectionError):
        reader.post_info({"type": "meta"})
    assert len(reader.session.calls) == 3
    # Linear backoff: delay * attempt.
    assert env["sleeps"] == [0.5, 1.0]


def test_post_info_treats_an_undecodable_body_as_retryable_then_raises(env):
    reader = _reader({"meta": _Resp(bad_json=True)})
    with pytest.raises(ValueError):
        reader.post_info({"type": "meta"})
    assert len(reader.session.calls) == 3


def test_post_info_never_swallows_keyboard_interrupt(env):
    reader = _reader({"meta": KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        reader.post_info({"type": "meta"})
    assert len(reader.session.calls) == 1


def test_payload_with_dex_lowercases_and_omits_an_empty_dex():
    assert HyperliquidRestReader._payload_with_dex("meta", "") == {"type": "meta"}
    assert HyperliquidRestReader._payload_with_dex("meta", " XYZ ", user="u") == {"type": "meta", "dex": "xyz", "user": "u"}


# --------------------------------------------------------------------------- market metadata


def test_perp_dexs_drop_malformed_entries_and_are_cached(env):
    reader = _reader({"perpDexs": [[None, {"name": "xyz"}, {"name": " "}, "junk", {"name": "ABC"}]]})
    assert reader.list_perp_dex_names() == ["xyz", "abc"]
    assert reader.get_perp_dexs() == [{"name": "xyz"}, {"name": "ABC"}]
    assert reader.session.types() == ["perpDexs"]


def test_meta_and_contexts_fall_back_to_meta_when_the_answer_is_malformed(env):
    reader = _reader({"metaAndAssetCtxs": {"not": "a list"}, "meta": META})
    meta, contexts = reader.get_perp_meta_and_asset_contexts("")
    assert meta == META
    assert contexts == []
    reader2 = _reader({"metaAndAssetCtxs": [[META, [CTXS[0], "junk", None]]]})
    assert reader2.get_perp_meta_and_asset_contexts()[1] == [CTXS[0]]
    # Cached per dex.
    reader2.get_perp_meta_and_asset_contexts()
    assert reader2.session.types() == ["metaAndAssetCtxs"]


def test_market_catalog_merges_builder_dexes_and_never_invents_prices(env):
    reader = _reader(_market_routes())
    catalog = reader.get_market_catalog()
    assert set(catalog) == {"BTC", "ETH", "xyz:FOO"}
    btc = catalog["BTC"]
    assert btc["sz_decimals"] == 4 and btc["max_leverage"] == 40 and btc["only_isolated"] is False
    assert btc["mid_price"] == 100000.5 and btc["mark_price"] == 100001.0
    assert catalog["ETH"]["only_isolated"] is True
    foo = catalog["xyz:FOO"]
    assert foo["dex"] == "xyz" and foo["market_name"] == "FOO" and foo["display_name"] == "xyz:FOO-USDC"
    # No asset context for the builder market: no price at all, not a zero price.
    assert "mid_price" not in foo and "mark_price" not in foo
    assert reader.list_perp_symbols() == ["BTC", "ETH", "xyz:FOO"]
    assert reader.get_sz_decimals("eth") == 3


def test_market_catalog_survives_a_failing_context_read(env):
    def boom(payload: Dict[str, Any]) -> Any:
        raise requests.exceptions.HTTPError("400", response=_Resp(status=400))

    reader = _reader({"perpDexs": [[]], "metaAndAssetCtxs": boom, "meta": {"universe": [{"name": "SOL"}, {"name": ""}]}})
    catalog = reader.get_market_catalog()
    assert list(catalog) == ["SOL"]
    assert "mid_price" not in catalog["SOL"]


def test_market_spec_of_an_unknown_symbol_raises(env):
    reader = _reader(_market_routes())
    with pytest.raises(KeyError):
        reader.get_market_spec("DOGE")
    assert reader.get_market_spec("btc")["execution_symbol"] == "BTC"


def test_symbol_aliases_resolve_and_ambiguous_ones_do_not(env):
    reader = _reader(_market_routes())
    assert reader.resolve_execution_symbol("") == ""
    assert reader.resolve_execution_symbol("btc") == "BTC"
    assert reader.resolve_execution_symbol("BTC-USDC") == "BTC"
    assert reader.resolve_execution_symbol("foo") == "xyz:FOO"
    assert reader.resolve_execution_symbol("xyz:foo") == "xyz:FOO"
    assert reader.resolve_execution_symbol("DOGE") == ""
    # Two markets share an alias: it names neither.
    reader._market_catalog_cache = {
        "A:X": {"execution_symbol": "a:X", "market_name": "X", "display_name": "a:X-USDC"},
        "B:X": {"execution_symbol": "b:X", "market_name": "X", "display_name": "b:X-USDC"},
    }
    reader._market_alias_index_cache = None
    assert reader.resolve_execution_symbol("X") == ""
    assert reader.resolve_execution_symbol("a:x") == "a:X"


def test_safe_spot_meta_drops_entries_with_bad_token_indexes(env):
    spot = {"tokens": [{"name": "USDC"}, {"name": "HYPE"}],
            "universe": [{"tokens": [1, 0]}, {"tokens": [1]}, {"tokens": ["1", 0]}, {"tokens": [5, 0]},
                         {"tokens": [-1, 0]}]}
    reader = _reader({"spotMeta": spot})
    safe = reader.get_safe_spot_meta()
    assert safe["universe"] == [{"tokens": [1, 0]}]
    assert safe["_dropped_invalid_universe_entries"] == 4
    assert reader.get_safe_spot_meta() is safe
    clean = _reader({"spotMeta": {"tokens": [{}], "universe": [{"tokens": [0, 0]}]}}).get_safe_spot_meta()
    assert "_dropped_invalid_universe_entries" not in clean


# --------------------------------------------------------------------------- mids and mark prices


def test_mids_are_canonicalized_per_dex_and_cached(env):
    reader = _reader(_market_routes(allMids=lambda p: {"FOO": "1.5", "": "9"} if p.get("dex") else
                                    {"BTC": "100000", "eth": "3000"}))
    assert reader.get_mids() == {"BTC": "100000", "ETH": "3000"}
    assert reader.get_mids(dex="xyz") == {"xyz:FOO": "1.5"}
    reader.get_mids()
    assert reader.session.types().count("allMids") == 2


def test_mid_price_is_none_when_missing_or_malformed(env):
    reader = _reader(_market_routes(allMids={"BTC": "100000", "ETH": "garbage"}))
    assert reader.get_mid_price("btc") == 100000.0
    assert reader.get_mid_price("ETH") is None
    assert reader.get_mid_price("SOL") is None


def test_mids_serve_a_stale_cache_on_failure_but_raise_without_one(env):
    reader = _reader({"allMids": [{"BTC": "1"}, requests.exceptions.ConnectionError("x")]})
    reader.info_max_retries = 0
    assert reader.get_mids() == {"BTC": "1"}
    assert reader.get_mids(ttl_seconds=-1) == {"BTC": "1"}
    empty = _reader({"allMids": requests.exceptions.ConnectionError("x")})
    empty.info_max_retries = 0
    with pytest.raises(requests.exceptions.ConnectionError):
        empty.get_mids()


def test_mids_never_swallow_keyboard_interrupt(env):
    reader = _reader({"allMids": KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        reader.get_mids()


def test_legacy_mids_cache_attribute_is_migrated(env):
    reader = _reader({"allMids": requests.exceptions.ConnectionError("x")})
    reader.info_max_retries = 0
    del reader._mids_cache_by_dex
    reader._mids_cache = (0.0, {"BTC": "7"})
    assert reader.get_mids() == {"BTC": "7"}


def test_asset_context_matches_by_name_and_returns_empty_when_unknown(env):
    reader = _reader(_market_routes())
    ctx = reader.get_market_asset_context("eth")
    assert ctx["markPx"] == "3001" and ctx["asset_index"] == 1 and ctx["source"] == "metaAndAssetCtxs"
    assert reader.get_market_asset_context("") == {}
    assert reader.get_market_asset_context("xyz:FOO") == {}  # no context for it: nothing, not zeros


# --------------------------------------------------------------------------- SDK Info client


class _Info:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.name_to_coin = {"BTC": "BTC", "xyz:FOO": "xyz:FOO", "PURR": "PURR/USDC"}
        self.coin_to_asset = {"BTC": 0, "xyz:FOO": 110000, "PURR/USDC": 10000}
        self.asset_to_sz_decimals = {0: 4, 110000: 1, 10000: 0}
        self.calls: List[Any] = []
        self.ws_manager: Any = None
        self.disconnected = False

    def subscribe(self, sub: Any, cb: Any) -> int:
        self.calls.append(("subscribe", sub))
        return 7

    def unsubscribe(self, sub: Any, sid: int) -> bool:
        self.calls.append(("unsubscribe", sub, sid))
        return True

    def disconnect_websocket(self) -> None:
        self.disconnected = True

    def user_fills_by_time(self, *args: Any) -> Any:
        self.calls.append(("fills", args))
        return [{"tid": 1}]

    def user_funding_history(self, *args: Any) -> Any:
        self.calls.append(("funding", args))
        return None

    def historical_orders(self, user: str) -> Any:
        return [{"oid": 1}]

    def frontend_open_orders(self, user: str, dex: str = "") -> Any:
        if dex == "xyz":
            return [{"coin": "xyz:FOO", "oid": 3}, "junk"]
        return [{"coin": "BTC", "oid": 1}, {"coin": "eth", "oid": 2}]

    def candles_snapshot(self, *args: Any) -> Any:
        self.calls.append(("candles", args))
        return [{"t": 1, "c": "100"}, "junk"]

    def funding_history(self, *args: Any) -> Any:
        return [{"fundingRate": "0.0001"}, 5]


def test_info_client_is_built_once_with_the_reader_metadata(env, monkeypatch):
    import hyperliquid.info

    built: List[_Info] = []
    monkeypatch.setattr(hyperliquid.info, "Info", lambda **kw: built.append(_Info(**kw)) or built[-1])
    reader = _reader(_market_routes(spotMeta={"tokens": [], "universe": []}))
    client = reader.get_info_client()
    assert reader.get_info_client() is client
    assert client.kwargs["skip_ws"] is True
    assert client.kwargs["perp_dexs"] == ["", "xyz"]
    assert client.kwargs["meta"] == META
    ws = reader.get_ws_info_client()
    assert ws.kwargs["skip_ws"] is False and reader.get_ws_info_client() is ws
    assert len(built) == 2


def test_wire_price_alignment_uses_asset_precision(env):
    reader = _reader(_market_routes())
    reader._info_client = _Info()
    assert reader.align_price_to_wire("BTC", 0) == 0.0
    # Perp with szDecimals 4: at most 2 decimals and 5 significant figures.
    assert reader.align_price_to_wire("BTC", 100123.456) == 100120.0
    assert reader.align_price_to_wire("BTC", 1.234567) == 1.23
    # Spot asset (id 10000..109999): 8 - szDecimals decimals.
    assert reader.align_price_to_wire("PURR", 0.000123456) == 0.00012346


def test_wire_price_alignment_falls_back_to_the_market_spec(env):
    reader = _reader(_market_routes())

    class Broken:
        name_to_coin: Dict[str, str] = {}
        coin_to_asset: Dict[str, int] = {}

    reader._info_client = Broken()
    # ETH szDecimals 3 -> 3 decimals.
    assert reader.align_price_to_wire("ETH", 3000.12345) == 3000.1


def test_ws_symbol_maps_through_the_info_client(env):
    reader = _reader(_market_routes())
    reader._info_client = _Info()
    assert reader.get_ws_symbol("btc") == "BTC"
    assert reader.get_ws_symbol("") == ""

    class Broken:
        @property
        def name_to_coin(self) -> Any:
            raise RuntimeError("no meta")

    reader._info_client = Broken()
    assert reader.get_ws_symbol("eth") == "ETH"


def test_user_fills_subscription_lifecycle(env):
    reader = _reader(_market_routes())
    assert reader.unsubscribe_user_fills("", 1) is False  # never subscribed
    assert reader.user_fills_ws_is_healthy() is False
    reader.disconnect_ws()  # no client: nothing to do
    client = _Info()
    reader._ws_info_client = client
    assert reader.subscribe_user_fills("", lambda m: None) == 7
    assert client.calls[0] == ("subscribe", {"type": "userFills", "user": ACCOUNT})
    assert reader.unsubscribe_user_fills("0xother", 7) is True
    assert client.calls[1] == ("unsubscribe", {"type": "userFills", "user": "0xother"}, 7)

    class Manager:
        ws_ready = True
        ws = type("WS", (), {"keep_running": True})()

        def __init__(self, alive: bool) -> None:
            self.alive = alive

        def is_alive(self) -> bool:
            return self.alive

    client.ws_manager = Manager(True)
    assert reader.user_fills_ws_is_healthy() is True
    client.ws_manager = Manager(False)
    assert reader.user_fills_ws_is_healthy() is False
    reader.disconnect_ws()
    assert client.disconnected and reader._ws_info_client is None


def test_disconnect_ws_is_best_effort(env):
    reader = _reader(_market_routes())

    class Failing:
        def disconnect_websocket(self) -> None:
            raise OSError("gone")

    reader._ws_info_client = Failing()
    reader.disconnect_ws()
    assert reader._ws_info_client is None


def test_user_queries_need_an_address(env):
    reader = _reader(_market_routes())
    reader.account_address = ""
    with pytest.raises(RuntimeError):
        reader.subscribe_user_fills("", lambda m: None)
    with pytest.raises(RuntimeError):
        reader.get_user_fills_by_time("", 0)
    with pytest.raises(RuntimeError):
        reader.get_user_funding_history("", 0)
    with pytest.raises(RuntimeError):
        reader.get_historical_orders()
    reader._ws_info_client = _Info()
    assert reader.unsubscribe_user_fills("", 1) is False


def test_user_history_queries_pass_their_window_through(env):
    reader = _reader(_market_routes())
    client = _Info()
    reader._info_client = client
    assert reader.get_user_fills_by_time("", 10, 20, aggregate_by_time=True) == [{"tid": 1}]
    assert client.calls[-1] == ("fills", (ACCOUNT, 10, 20, True))
    assert reader.get_user_funding_history("0xabc", 5) == []
    assert client.calls[-1] == ("funding", ("0xabc", 5, None))
    assert reader.get_historical_orders() == [{"oid": 1}]


def test_frontend_open_orders_cover_every_dex_and_filter_by_symbol(env):
    reader = _reader(_market_routes())
    reader._info_client = _Info()
    assert [o["oid"] for o in reader.get_frontend_open_orders()] == [1, 2, 3]
    assert [o["oid"] for o in reader.get_frontend_open_orders("eth")] == [2]
    assert [o["oid"] for o in reader.get_frontend_open_orders("xyz:foo")] == [3]


def test_candles_and_funding_history_drop_junk_and_fail_to_empty(env):
    reader = _reader(_market_routes())
    reader._info_client = _Info()
    assert reader.get_candles_snapshot("btc", "1m", 1, 2) == [{"t": 1, "c": "100"}]
    assert reader.get_funding_history("btc", 1, 2) == [{"fundingRate": "0.0001"}]

    class Broken:
        def candles_snapshot(self, *a: Any) -> Any:
            raise RuntimeError("x")

        def funding_history(self, *a: Any) -> Any:
            raise RuntimeError("x")

    reader._info_client = Broken()
    assert reader.get_candles_snapshot("btc", "1m", 1, 2) == []
    assert reader.get_funding_history("btc", 1, 2) == []


def test_l2_book_reads_the_coin_on_its_dex_and_fails_to_empty(env):
    reader = _reader(_market_routes(l2Book=lambda p: {"coin": p["coin"], "dex": p.get("dex"), "levels": [[], []]}))
    book = reader.get_l2_book_snapshot("xyz:foo")
    assert book["coin"] == "FOO" and book["dex"] == "xyz"
    assert _reader(_market_routes(l2Book=["junk"])).get_l2_book_snapshot("BTC") == {}
    failing = _reader(_market_routes(l2Book=_Resp(status=400)))
    assert failing.get_l2_book_snapshot("BTC") == {}


# --------------------------------------------------------------------------- fees


def test_user_fee_rates_parse_cache_and_degrade(env):
    reader = _reader({"userFees": [{"userCrossRate": "0.00035", "userAddRate": "-0.0001"},
                                   requests.exceptions.ConnectionError("x")]})
    reader.info_max_retries = 0
    fees = reader.get_user_fee_rates()
    assert fees == {"known": True, "taker_fee_rate": 0.00035, "maker_fee_rate": 0.0, "source": "hyperliquid_userFees"}
    assert reader.get_user_fee_rates() == fees
    assert reader.session.types() == ["userFees"]
    # Refresh fails: the stale value is served.
    assert reader.get_user_fee_rates(ttl_seconds=-1) == fees


def test_user_fee_rates_are_unknown_without_any_answer(env):
    reader = _reader({"userFees": requests.exceptions.ConnectionError("x")})
    reader.info_max_retries = 0
    fees = reader.get_user_fee_rates()
    assert fees["known"] is False and fees["source"] == "unavailable" and "x" in fees["error"]
    zero = _reader({"userFees": {"userCrossRate": "junk"}}).get_user_fee_rates()
    assert zero["known"] is False


def test_user_fee_rates_never_swallow_keyboard_interrupt(env):
    with pytest.raises(KeyboardInterrupt):
        _reader({"userFees": KeyboardInterrupt()}).get_user_fee_rates()


# --------------------------------------------------------------------------- charts


def test_chart_context_renders_each_timeframe_and_caches(env, monkeypatch):
    reader = _reader(_market_routes())
    client = _Info()
    reader._info_client = client
    rendered: List[Dict[str, Any]] = []

    def render(**kwargs: Any) -> bytes:
        rendered.append(kwargs)
        return b"" if kwargs["timeframe"] == "5m" else b"png"

    monkeypatch.setattr(rr, "render_candles_chart_png", render)
    monkeypatch.setenv("OPENAI_CHART_IMAGE_DETAIL", "bogus")
    specs = ({"timeframe": "1m", "window_hours": 1}, {"timeframe": "5m", "window_hours": 2}, "junk",
             {"timeframe": "", "window_hours": 1})
    payload = reader.get_market_chart_context("btc", display_name="Bitcoin", timeframe_specs=specs)  # type: ignore[arg-type]
    assert payload["execution_symbol"] == "BTC" and payload["display_name"] == "Bitcoin"
    # The 5m render produced nothing, so only one image is attached.
    assert payload["image_count"] == 1
    assert payload["input_images"][0]["image_url"] == "data:image/png;base64,cG5n"
    assert payload["detail"] == rr.DEFAULT_CHART_IMAGE_DETAIL
    assert rendered[0]["current_price"] == 100.0
    again = reader.get_market_chart_context("btc", display_name="Bitcoin", timeframe_specs=specs)  # type: ignore[arg-type]
    assert again["input_images"] == payload["input_images"] and len(rendered) == 2
    # A copy: mutating the answer does not touch the cache.
    again["input_images"].clear()
    assert reader.get_market_chart_context("btc", timeframe_specs=specs)["image_count"] == 1  # type: ignore[arg-type]


def test_chart_context_uses_default_timeframes_when_none_are_valid(env, monkeypatch):
    reader = _reader(_market_routes())
    reader._info_client = _Info()
    monkeypatch.setattr(rr, "render_candles_chart_png", lambda **kw: b"")
    payload = reader.get_market_chart_context("btc", timeframe_specs=({"timeframe": "1m", "window_hours": 0},))
    assert payload["image_count"] == 0
    assert len(reader._info_client.calls) == len(rr.active_chart_image_timeframe_specs())


# --------------------------------------------------------------------------- positions


def _clearinghouse(positions: List[Dict[str, Any]], withdrawable: str = "50") -> Dict[str, Any]:
    return {"withdrawable": withdrawable, "assetPositions": [{"position": p} for p in positions]}


BTC_LONG = {"coin": "BTC", "szi": "0.5", "entryPx": "90000", "marginUsed": "1000", "unrealizedPnl": "12",
            "returnOnEquity": "0.1", "leverage": {"value": "5"}, "liquidationPx": "70000",
            "cumFunding": {"allTime": "1.5", "sinceOpen": "0.5"}}
ETH_SHORT = {"coin": "ETH", "szi": "-2", "entryPx": "3100", "marginUsed": "200"}


def _position_routes(perp_state: Any, *, abstraction: Any = "default", dex_state: Any = None, **extra: Any) -> Dict[str, Any]:
    def clearinghouse(payload: Dict[str, Any]) -> Any:
        if payload.get("dex") == "xyz":
            return dex_state if dex_state is not None else _clearinghouse([], "0")
        return perp_state

    return _market_routes(
        spotClearinghouseState={"balances": [{"coin": "USDC", "total": "100", "hold": "10"}]},
        userAbstraction=abstraction,
        clearinghouseState=clearinghouse,
        allMids=lambda p: {"FOO": "2"} if p.get("dex") else {"BTC": "100000"},
        **extra,
    )


def test_all_positions_for_a_standard_account(env):
    reader = _reader(_position_routes(_clearinghouse([ETH_SHORT, BTC_LONG, {"coin": ""}]),
                                      dex_state=_clearinghouse([{"coin": "xyz:FOO", "szi": "10", "entryPx": "1"}], "5")))
    data = reader.get_all_positions()
    assert data["known"] is True
    symbols = [p["symbol"] for p in data["positions"]]
    assert symbols == ["BTC", "ETH", "xyz:FOO"]  # largest notional first
    btc, eth, foo = data["positions"]
    assert btc["side"] == "long" and btc["notional_usd"] == 50000.0 and btc["mid_price"] == 100000.0
    assert btc["funding_all_time_usd"] == 1.5 and btc["funding_since_open_usd"] == 0.5
    assert "funding_since_change_usd" not in btc
    assert btc["max_leverage"] == 40 and btc["leverage"] == 5.0
    # No mid for ETH: valued at its entry price, never at zero.
    assert eth["side"] == "short" and eth["mid_price"] is None and eth["notional_usd"] == 6200.0
    assert foo["mid_price"] == 2.0 and foo["notional_usd"] == 20.0
    assert data["total_margin_used_usd"] == 1200.0
    assert data["perp_account_equity_usd"] == 1255.0  # margin used + withdrawable (50 + 5)
    assert data["account_equity_usd"] == 1355.0
    assert data["spot_available_usdc"] == 90.0
    assert data["remaining_capital_source"] == "spot_available_plus_perp_withdrawable"
    assert data["perp_withdrawable_usd"] == 55.0
    assert data["positions_count"] == 3


def test_all_positions_for_a_unified_account(env):
    reader = _reader(_position_routes(_clearinghouse([], "0"), abstraction="unifiedAccount"))
    data = reader.get_all_positions()
    assert data["account_equity_usd"] == 100.0 and data["perp_account_equity_usd"] == 100.0
    assert data["remaining_capital_source"] == "spot_available_after_maintenance"
    assert "perp_withdrawable_usd" not in data
    assert data["positions"] == [] and data["positions_count"] == 0


def test_all_positions_tolerates_a_failing_abstraction_read(env):
    routes = _position_routes(_clearinghouse([], "5"), abstraction=_Resp(status=400))
    routes["spotClearinghouseState"] = {"balances": []}
    reader = _reader(routes)
    data = reader.get_all_positions()
    assert data["user_abstraction"] == ""
    assert data["remaining_capital_source"] == "withdrawable"
    empty = _reader({**routes, "clearinghouseState": "junk"}).get_all_positions()
    assert empty["remaining_capital_source"] == "used_plus_available" and empty["positions"] == []


def test_an_open_position_that_cannot_be_priced_is_unknown_not_zero(env):
    # No mid and no entry price: its notional is unknown (None), so the
    # pre-trade guard's total-notional caps fail closed instead of counting $0.
    unpriced = {"coin": "ETH", "szi": "-2", "entryPx": "0", "marginUsed": "200"}
    reader = _reader(_position_routes(_clearinghouse([unpriced, BTC_LONG])))
    data = reader.get_all_positions()
    eth = next(p for p in data["positions"] if p["symbol"] == "ETH")
    assert eth["notional_usd"] is None and eth["side"] == "short"

    from market_agent.execution.gateway.guards import PreTradeGuardMixin

    guard = PreTradeGuardMixin.__new__(PreTradeGuardMixin)
    guard.reader, guard.symbol = reader, "BTC"
    total, why = guard._total_notional_after(100.0)
    assert total is None and why == "position notional malformed"


@pytest.mark.parametrize("szi", ["garbage", None, "nan"])
def test_all_positions_refuse_a_position_with_a_malformed_size(env, szi):
    position = {**BTC_LONG, "szi": szi}
    if szi is None:
        position.pop("szi")
    reader = _reader(_position_routes(_clearinghouse([position])))
    # An unreadable size is not "flat": the read fails instead of hiding the position.
    with pytest.raises(ValueError):
        reader.get_all_positions()


def test_all_positions_fail_when_the_account_state_cannot_be_read(env):
    routes = _position_routes(_clearinghouse([]))
    routes["spotClearinghouseState"] = _Resp(status=400)
    with pytest.raises(requests.exceptions.HTTPError):
        _reader(routes).get_all_positions()


def test_position_snapshot_of_a_flat_symbol_carries_account_fields(env):
    reader = _reader(_position_routes(_clearinghouse([BTC_LONG])))
    snap = reader.get_position_snapshot("eth")
    assert snap["symbol"] == "ETH" and snap["side"] == "flat" and snap["size"] == 0.0
    assert snap["mid_price"] is None  # no ETH mid: unknown, not zero
    assert snap["max_leverage"] == 25 and snap["only_isolated"] is True
    assert snap["cross_available_margin_usd"] == 50.0
    held = reader.get_position_snapshot("btc", current_price=123.0)
    assert held["side"] == "long" and held["size"] == 0.5 and held["mid_price"] == 100000.0


def test_selected_symbol_context_reads_only_that_position(env):
    reader = _reader(_position_routes(_clearinghouse([ETH_SHORT, BTC_LONG]),
                                      dex_state=_clearinghouse([{"coin": "FOO", "szi": "1", "marginUsed": "3"}], "0")))
    ctx = reader.get_selected_symbol_position_context("btc")
    all_positions = ctx["all_positions"]
    assert ctx["mid_price"] == 100000.0
    assert all_positions["partial"] is True and all_positions["positions_count"] == 1
    assert all_positions["positions"][0]["symbol"] == "BTC"
    assert all_positions["total_margin_used_usd"] == 1203.0  # every position's margin counts
    assert all_positions["total_notional_usd"] == 50000.0
    assert ctx["position_snapshot"]["side"] == "long" and ctx["position_snapshot"]["size"] == 0.5


def test_selected_symbol_context_on_a_builder_dex_and_unified_account(env):
    reader = _reader(_position_routes(_clearinghouse([], "0"), abstraction="portfolioMargin",
                                      dex_state=_clearinghouse([{"coin": "FOO", "szi": "-4", "entryPx": "1.5"}], "0")))
    ctx = reader.get_selected_symbol_position_context("xyz:foo")
    position = ctx["position_snapshot"]
    assert position["symbol"] == "xyz:FOO" and position["side"] == "short" and position["notional_usd"] == 8.0
    assert "perp_withdrawable_usd" not in ctx["all_positions"]
    assert ctx["all_positions"]["account_equity_usd"] == 100.0


def test_selected_symbol_context_flat_symbol_and_bad_inputs(env):
    routes = _position_routes(_clearinghouse([BTC_LONG]), abstraction=_Resp(status=400))
    reader = _reader(routes)
    ctx = reader.get_selected_symbol_position_context("eth")
    assert ctx["all_positions"]["positions"] == [] and ctx["position_snapshot"]["side"] == "flat"
    assert ctx["all_positions"]["user_abstraction"] == ""
    with pytest.raises(ValueError):
        reader.get_selected_symbol_position_context("")
    bad = _reader(_position_routes(_clearinghouse([{**BTC_LONG, "szi": "x"}])))
    with pytest.raises(ValueError):
        bad.get_selected_symbol_position_context("btc")


@pytest.mark.parametrize(
    "spot,withdrawable,source",
    [("0", "5", "withdrawable"), ("0", "0", "used_plus_available"), ("10", "0", "spot_available_after_maintenance")],
)
def test_selected_symbol_context_capital_source(env, spot, withdrawable, source):
    routes = _position_routes(_clearinghouse([], withdrawable))
    routes["spotClearinghouseState"] = {"balances": [{"coin": "USDC", "total": spot, "hold": "0"}]}
    ctx = _reader(routes).get_selected_symbol_position_context("btc")
    assert ctx["all_positions"]["remaining_capital_source"] == source


def test_position_formatters(env):
    snapshot = {"account_address": ACCOUNT, "network": "testnet", "positions": [], "cross_available_margin_usd": 1,
                "perp_withdrawable_usd": 2}
    text = HyperliquidRestReader.format_all_positions(snapshot)
    assert "positions=<empty>" in text and "cross_available_margin_usd≈1.00" in text
    assert "perp_withdrawable_usd≈2.00" in text
    snapshot["positions"] = [{"symbol": "BTC", "side": "long", "size": 0.5, "mid_price": None},
                             {"symbol": "ETH", "side": "short", "size": -1, "mid_price": 3000}]
    text = HyperliquidRestReader.format_all_positions(snapshot)
    assert "[1] BTC side=long size=0.50000000" in text and "mid=null" in text and "mid=3000.000000" in text
    single = HyperliquidRestReader.format_symbol_position({"symbol": "BTC", "mid_price": None, "size": 1})
    assert "mid_price=null" in single and "size=1.00000000" in single
    assert "mid_price=2.000000" in HyperliquidRestReader.format_symbol_position({"mid_price": 2})


def test_cumulative_funding_fields_ignore_malformed_blocks():
    assert _cumulative_funding_fields({}) == {}
    assert _cumulative_funding_fields({"cumFunding": "junk"}) == {}
    assert _cumulative_funding_fields({"cumFunding": {"sinceChange": "-2"}}) == {"funding_since_change_usd": -2.0}


def test_active_chart_timeframes_follow_the_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_ACTIVE_CHART_IMAGE_TIMEFRAMES", "")
    specs = rr.active_chart_image_timeframe_specs()
    assert [s["timeframe"] for s in specs] == ["1m", "5m", "15m"]
    assert all(math.isfinite(float(s["window_hours"])) for s in specs)

