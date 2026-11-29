"""Offline parser for provider usage and cost exports (OBS-05 reconciliation).

Supported shapes (OpenAI organization usage/costs exports):

JSON
    * the Costs API page, ``GET /v1/organization/costs`` (``bucket_width=1d``,
      optionally ``group_by=line_item``)::

        {"object": "page", "data": [{"object": "bucket", "start_time": 1730419200,
          "end_time": 1730505600, "results": [{"object": "organization.costs.result",
          "amount": {"value": 0.06, "currency": "usd"}, "line_item": "gpt-5.4, input",
          "project_id": "proj_..."}]}], "has_more": false, "next_page": null}

    * the Usage API completions page, ``GET /v1/organization/usage/completions``
      (``group_by=model``): results ``organization.usage.completions.result`` with
      ``model``, ``input_tokens``, ``output_tokens``, ``input_cached_tokens`` and
      ``num_model_requests`` (tokens only, no cost);
    * a list of such pages, or ``{"pages": [...]}`` (several pages saved together).

CSV
    One row per day and line item. Column names are matched case-insensitively:
    the day from ``date``/``day``/``start_time``/``timestamp`` (ISO date or Unix
    seconds), the model from ``model``/``line_item``/``model_name``, the cost from
    ``cost``/``cost_usd``/``amount``/``amount_value``/``usd``, and optional
    ``input_tokens``/``output_tokens``/``currency``.

A line item such as ``"gpt-5.4-2026-03-05, cached input"`` is attributed to the
model ``gpt-5.4``: the text after the comma is dropped, and so is a dated
snapshot suffix. Line items that name no model are kept under ``(other)``.
Every amount must be in USD.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OTHER_MODEL = "(other)"
_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_MODEL_LIKE = re.compile(r"^(gpt-|o\d|chatgpt-|text-embedding-|claude-|dall-e|whisper|tts-)")


class InvoiceFormatError(ValueError):
    """The export is not in a supported shape."""


@dataclass(frozen=True)
class InvoiceLine:
    day: str
    model: str
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    has_cost: bool = True


def normalize_model(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.split(",", 1)[0].strip()
    text = _SNAPSHOT_SUFFIX.sub("", text)
    if not text or not _MODEL_LIKE.match(text):
        return OTHER_MODEL
    return text


def _day(value: Any) -> str:
    if value is None or value == "":
        raise InvoiceFormatError("row has no date")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%Y-%m-%d")
    text = str(value).strip()
    try:
        return datetime.fromtimestamp(float(text), tz=timezone.utc).strftime("%Y-%m-%d")
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InvoiceFormatError(f"unrecognised date {text!r}") from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%Y-%m-%d")


def _number(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    try:
        return float(str(value).replace("$", "").replace(",", "").strip())
    except ValueError as exc:
        raise InvoiceFormatError(f"unrecognised amount {value!r}") from exc


def _currency_ok(value: Any) -> None:
    if value not in (None, "") and str(value).strip().lower() != "usd":
        raise InvoiceFormatError(f"only USD exports are supported, got {value!r}")


def _pages(document: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(document, list):
        for item in document:
            yield from _pages(item)
        return
    if not isinstance(document, Mapping):
        raise InvoiceFormatError("JSON export must be a page object or a list of pages")
    if "pages" in document:
        yield from _pages(document["pages"])
        return
    if document.get("object") == "page" or "data" in document:
        yield document
        return
    raise InvoiceFormatError("JSON export has no 'data' buckets")


def _from_json(document: Any) -> list[InvoiceLine]:
    lines: list[InvoiceLine] = []
    for page in _pages(document):
        for bucket in page.get("data") or []:
            if not isinstance(bucket, Mapping):
                continue
            day = _day(bucket.get("start_time"))
            for result in bucket.get("results") or []:
                if not isinstance(result, Mapping):
                    continue
                kind = str(result.get("object", ""))
                if "costs" in kind or "amount" in result:
                    amount = result.get("amount") or {}
                    if isinstance(amount, Mapping):
                        _currency_ok(amount.get("currency"))
                        value = _number(amount.get("value"))
                    else:
                        value = _number(amount)
                    lines.append(InvoiceLine(day, normalize_model(result.get("line_item")), value))
                elif "usage" in kind or "input_tokens" in result:
                    lines.append(InvoiceLine(
                        day, normalize_model(result.get("model")), 0.0,
                        int(result.get("input_tokens") or 0), int(result.get("output_tokens") or 0), has_cost=False,
                    ))
    return lines


_CSV_COLUMNS = {
    "day": ("date", "day", "start_time", "timestamp", "usage_date"),
    "model": ("model", "line_item", "model_name", "line item"),
    "cost": ("cost", "cost_usd", "amount", "amount_value", "usd", "cost (usd)"),
    "input_tokens": ("input_tokens", "n_context_tokens_total", "context_tokens"),
    "output_tokens": ("output_tokens", "n_generated_tokens_total", "generated_tokens"),
    "currency": ("currency", "amount_currency"),
}


def _from_csv(text: str) -> list[InvoiceLine]:
    reader = csv.DictReader(line for line in text.splitlines() if line.strip() and not line.startswith("#"))
    if not reader.fieldnames:
        raise InvoiceFormatError("CSV export has no header row")
    names = {name.strip().lower(): name for name in reader.fieldnames}

    def column(key: str) -> str | None:
        for alias in _CSV_COLUMNS[key]:
            if alias in names:
                return names[alias]
        return None

    day_col, model_col, cost_col = column("day"), column("model"), column("cost")
    if day_col is None or model_col is None or (cost_col is None and column("input_tokens") is None):
        raise InvoiceFormatError("CSV export needs a date, a model or line item, and a cost or token column")
    in_col, out_col, currency_col = column("input_tokens"), column("output_tokens"), column("currency")
    lines = []
    for row in reader:
        if currency_col:
            _currency_ok(row.get(currency_col))
        lines.append(InvoiceLine(
            _day(row.get(day_col)), normalize_model(row.get(model_col)),
            _number(row.get(cost_col)) if cost_col else 0.0,
            int(_number(row.get(in_col))) if in_col else 0, int(_number(row.get(out_col))) if out_col else 0,
            has_cost=cost_col is not None,
        ))
    return lines


def parse_invoice(path: str | Path) -> list[InvoiceLine]:
    """Parse a CSV or JSON export into invoice lines (one per day, model and line item)."""
    target = Path(path)
    text = target.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if target.suffix.lower() == ".json" or stripped.startswith(("{", "[")):
        try:
            document = json.loads(text)
        except ValueError as exc:
            raise InvoiceFormatError(f"invalid JSON export: {exc}") from exc
        lines = _from_json(document)
    else:
        lines = _from_csv(text)
    if not lines:
        raise InvoiceFormatError("the export holds no usage or cost rows")
    return lines


def totals_by_day_model(lines: Iterable[InvoiceLine]) -> dict[tuple[str, str], dict[str, Any]]:
    totals: dict[tuple[str, str], dict[str, Any]] = {}
    for line in lines:
        entry = totals.setdefault((line.day, line.model), {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                                                           "has_cost": False})
        entry["cost_usd"] += line.cost_usd
        entry["input_tokens"] += line.input_tokens
        entry["output_tokens"] += line.output_tokens
        entry["has_cost"] = entry["has_cost"] or line.has_cost
    return totals
