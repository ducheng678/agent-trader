"""Reference prices the signer fetches itself (SAFE-03).

The order notional the signer caps must not depend on the limit price the
trader chose: a sell priced far below the market fills at the market. The
signer therefore reads mid prices from the public info endpoint
(``allMids``, no key) and computes notional against them. A price older
than ``max_age_seconds`` is never used; when none can be fetched, risk
increases are refused (exits never need one).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

_logger = logging.getLogger("market_agent.execution.signer")

DEFAULT_MAX_AGE_SECONDS = 2.0


class ReferencePrices:
    """``price(asset)``: a cached mid price, or None. ``fetch_all`` returns asset id -> price."""

    def __init__(
        self,
        fetch_all: Callable[[], Mapping[int, float]],
        *,
        max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetch_all = fetch_all
        self.max_age_seconds = max(0.0, float(max_age_seconds))
        self._monotonic = monotonic
        self._prices: Dict[int, float] = {}
        self._fetched_at: Optional[float] = None
        self._lock = threading.Lock()

    def _fresh(self) -> bool:
        return self._fetched_at is not None and self._monotonic() - self._fetched_at <= self.max_age_seconds

    def price(self, asset: int) -> Optional[float]:
        with self._lock:
            if not self._fresh():
                self._prices, self._fetched_at = {}, None
                try:
                    fetched = self._fetch_all()
                except Exception as exc:
                    _logger.error("signer could not fetch reference prices: %s", type(exc).__name__)
                    return None
                prices: Dict[int, float] = {}
                for key, value in dict(fetched).items():
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(number) and number > 0.0:
                        prices[int(key)] = number
                self._prices, self._fetched_at = prices, self._monotonic()
            return self._prices.get(int(asset))


class InfoMids:
    """``allMids`` per dex from the public info endpoint, keyed by asset id (built lazily, read-only)."""

    def __init__(self, base_url: str, dexes: List[str], *, timeout: float = 2.0) -> None:
        self.base_url = base_url
        self.dexes = [""] + [dex for dex in dexes if dex]
        self.timeout = timeout
        self._info: Any = None

    def info(self) -> Any:
        if self._info is None:
            from hyperliquid.info import Info

            self._info = Info(self.base_url, True, perp_dexs=self.dexes if len(self.dexes) > 1 else None,
                              timeout=self.timeout)
        return self._info

    def asset_names(self) -> Dict[int, str]:
        return {int(asset): str(coin) for coin, asset in dict(self.info().coin_to_asset).items()}

    def __call__(self) -> Dict[int, float]:
        info = self.info()
        coin_to_asset = dict(info.coin_to_asset)
        name_to_coin = dict(info.name_to_coin)
        prices: Dict[int, float] = {}
        for dex in self.dexes:
            mids = info.all_mids(dex) if dex else info.all_mids()
            for name, value in dict(mids or {}).items():
                asset = coin_to_asset.get(name_to_coin.get(name, name))
                if asset is None:
                    continue
                try:
                    prices[int(asset)] = float(value)
                except (TypeError, ValueError):
                    continue
        return prices


__all__ = ["DEFAULT_MAX_AGE_SECONDS", "InfoMids", "ReferencePrices"]
