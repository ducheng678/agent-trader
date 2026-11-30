"""Volatility math for the Risk Engine: completed candles, Wilder ATR and basis slope (pure)."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


class RiskVolatilityMixin:
    """Volatility math for the Risk Engine: completed candles, Wilder ATR and basis slope (pure)."""

    @staticmethod
    def _timeframe_to_seconds(timeframe: str) -> int:
        key = str(timeframe or "").strip().lower()
        mapping = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
        return mapping.get(key, 0)

    @staticmethod
    def _atr_from_completed_candles(candles: List[Dict[str, Any]], period: int) -> Optional[float]:
        usable = sorted(
            [dict(item) for item in list(candles or []) if isinstance(item, dict)],
            key=lambda item: int(item.get("close_ms", 0) or 0),
        )
        if len(usable) < max(2, int(period or 0) + 1):
            return None
        trs: List[float] = []
        prev_close: Optional[float] = None
        for candle in usable:
            high = float(candle.get("high", 0.0) or 0.0)
            low = float(candle.get("low", 0.0) or 0.0)
            close = float(candle.get("close", 0.0) or 0.0)
            if high <= 0.0 or low <= 0.0 or close <= 0.0:
                prev_close = close if close > 0.0 else prev_close
                continue
            if prev_close is None:
                tr = high - low
            else:
                tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(max(0.0, tr))
            prev_close = close
        period_value = max(1, int(period or 0))
        if len(trs) < period_value:
            return None
        atr = sum(trs[:period_value]) / period_value
        for tr in trs[period_value:]:
            atr = ((atr * (period_value - 1)) + tr) / period_value
        return atr

    @staticmethod
    def _completed_bar_close_ms(now_utc: datetime, timeframe: str) -> int:
        interval_seconds = RiskVolatilityMixin._timeframe_to_seconds(timeframe)
        if interval_seconds <= 0:
            return 0
        now_ms = int(now_utc.timestamp() * 1000)
        interval_ms = interval_seconds * 1000
        return (now_ms // interval_ms) * interval_ms

    @staticmethod
    def _normalize_completed_candle_rows(
        rows: List[Dict[str, Any]],
        *,
        interval_seconds: int,
        now_ms: int,
    ) -> List[Dict[str, Any]]:
        completed: List[Dict[str, Any]] = []
        for row in list(rows or []):
            try:
                open_ms = int(row.get("t", 0) or 0)
                close_ms = open_ms + (interval_seconds * 1000)
                if close_ms > now_ms:
                    continue
                high = float(row.get("h", 0.0) or 0.0)
                low = float(row.get("l", 0.0) or 0.0)
                close = float(row.get("c", 0.0) or 0.0)
                if high <= 0.0 or low <= 0.0 or close <= 0.0:
                    continue
                completed.append(
                    {
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "high": high,
                        "low": low,
                        "close": close,
                    }
                )
            except Exception:
                continue
        return sorted(completed, key=lambda item: int(item.get("close_ms", 0) or 0))

    @staticmethod
    def _wilder_atr_rows(candles: List[Dict[str, Any]], period: int) -> List[Dict[str, Any]]:
        usable = sorted(
            [dict(item) for item in list(candles or []) if isinstance(item, dict)],
            key=lambda item: int(item.get("close_ms", 0) or 0),
        )
        rows: List[Dict[str, Any]] = []
        trs: List[float] = []
        prev_close: Optional[float] = None
        period_value = max(1, int(period or 0))
        for candle in usable:
            high = float(candle.get("high", 0.0) or 0.0)
            low = float(candle.get("low", 0.0) or 0.0)
            close = float(candle.get("close", 0.0) or 0.0)
            if high <= 0.0 or low <= 0.0 or close <= 0.0:
                continue
            if prev_close is None:
                tr = high - low
            else:
                tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(max(0.0, tr))
            prev_close = close
            atr: Optional[float]
            if len(trs) < period_value:
                atr = None
            elif len(trs) == period_value:
                atr = sum(trs[:period_value]) / period_value
            else:
                prev_atr = float(rows[-1].get("atr", 0.0) or 0.0)
                atr = ((prev_atr * (period_value - 1)) + tr) / period_value
            rows.append({**candle, "tr": tr, "atr": atr})
        return rows

    @staticmethod
    def _basis_history_slope_usd_per_min(
        samples: List[Tuple[float, float]],
        *,
        now: float,
        lookback_seconds: float,
    ) -> Optional[Dict[str, Any]]:
        lookback = max(1.0, float(lookback_seconds or 0.0))
        usable = [
            (float(ts), float(value))
            for ts, value in list(samples or [])
            if float(ts or 0.0) >= float(now or 0.0) - lookback
        ]
        if len(usable) < 3:
            return None
        usable = sorted(usable, key=lambda item: item[0])
        duration_seconds = max(0.0, usable[-1][0] - usable[0][0])
        if duration_seconds < min(60.0, lookback * 0.5):
            return None
        xs = [(ts - usable[0][0]) / 60.0 for ts, _ in usable]
        ys = [value for _, value in usable]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom <= 0.0:
            return None
        slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
        return {
            "slope_usd_per_min": slope,
            "sample_count": len(usable),
            "duration_seconds": duration_seconds,
            "first_basis": usable[0][1],
            "last_basis": usable[-1][1],
            "max_basis": max(ys),
            "min_basis": min(ys),
        }
