"""Compare the spend ledger with a provider usage/cost export, per day and model (OBS-05)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from market_agent.ops.cost.invoice import InvoiceLine, normalize_model, totals_by_day_model

DEFAULT_TOLERANCE_USD = 0.01
DEFAULT_TOLERANCE_PCT = 2.0
# A (day, model) pair the export reports without a cost (a tokens-only usage
# export): nothing to compare in dollars, so the reconciliation is not ok
# unless the caller accepts that explicitly.
UNVERIFIABLE = "unverifiable"


@dataclass
class Reconciliation:
    rows: list[dict[str, Any]] = field(default_factory=list)
    tolerance_usd: float = DEFAULT_TOLERANCE_USD
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT
    days: tuple[str, str] = ("", "")
    allow_unverifiable: bool = False

    @property
    def discrepancies(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if row["status"] not in ("ok", UNVERIFIABLE)]

    @property
    def unverifiable(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if row["status"] == UNVERIFIABLE]

    @property
    def ok(self) -> bool:
        """No discrepancy, and every row was compared in dollars (unless ``allow_unverifiable``)."""
        return not self.discrepancies and (self.allow_unverifiable or not self.unverifiable)

    def as_dict(self) -> dict[str, Any]:
        return {
            "report_format": "llm-cost-reconciliation-v1",
            "from_day": self.days[0], "to_day": self.days[1],
            "tolerance_usd": self.tolerance_usd, "tolerance_pct": self.tolerance_pct,
            "ledger_total_usd": round(sum(row["ledger_usd"] for row in self.rows), 6),
            "invoice_total_usd": round(sum(row["invoice_usd"] or 0.0 for row in self.rows), 6),
            "ok": self.ok, "discrepancies": len(self.discrepancies), "unverifiable": len(self.unverifiable),
            "allow_unverifiable": self.allow_unverifiable, "rows": self.rows,
        }


def reconcile(ledger_rows: Iterable[Mapping[str, Any]], invoice_lines: Iterable[InvoiceLine], *,
              tolerance_usd: float = DEFAULT_TOLERANCE_USD, tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
              from_day: str | None = None, to_day: str | None = None,
              allow_unverifiable: bool = False) -> Reconciliation:
    """``ledger_rows`` from :meth:`SpendLedger.daily_totals`; invoice lines from :func:`parse_invoice`.

    A (day, model) pair is a discrepancy when the cost difference exceeds
    ``max(tolerance_usd, tolerance_pct% of the larger side)``, including a
    pair present on one side only. Token counts are reported, not judged
    (providers count cached and reasoning tokens differently). A pair the
    export reports without a cost is ``unverifiable``; the result is then
    not ok unless ``allow_unverifiable``.
    """
    invoice = totals_by_day_model(invoice_lines)
    days = sorted({day for day, _ in invoice})
    start = from_day or (days[0] if days else "")
    end = to_day or (days[-1] if days else "")

    def in_window(day: str) -> bool:
        return (not start or day >= start) and (not end or day <= end)

    ledger: dict[tuple[str, str], dict[str, Any]] = {}
    for source_row in ledger_rows:
        day = str(source_row["day"])
        if not in_window(day):
            continue
        key = (day, normalize_model(source_row["model"]))
        entry = ledger.setdefault(key, {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "calls": 0})
        entry["cost_usd"] += float(source_row.get("cost_usd") or 0.0)
        entry["input_tokens"] += int(source_row.get("input_tokens") or 0)
        entry["output_tokens"] += int(source_row.get("output_tokens") or 0)
        entry["calls"] += int(source_row.get("calls") or 0)
    result = Reconciliation(tolerance_usd=tolerance_usd, tolerance_pct=tolerance_pct, days=(start, end),
                            allow_unverifiable=allow_unverifiable)
    for key in sorted(set(ledger) | {key for key in invoice if in_window(key[0])}):
        mine, theirs = ledger.get(key), invoice.get(key)
        ledger_usd = round(mine["cost_usd"], 6) if mine else 0.0
        if theirs is None:
            invoice_usd: float | None = 0.0
        else:
            invoice_usd = round(theirs["cost_usd"], 6) if theirs["has_cost"] else None
        row: dict[str, Any] = {
            "day": key[0], "model": key[1], "ledger_usd": ledger_usd, "invoice_usd": invoice_usd,
            "ledger_input_tokens": mine["input_tokens"] if mine else 0,
            "ledger_output_tokens": mine["output_tokens"] if mine else 0,
            "invoice_input_tokens": theirs["input_tokens"] if theirs else None,
            "invoice_output_tokens": theirs["output_tokens"] if theirs else None,
            "ledger_calls": mine["calls"] if mine else 0,
        }
        if invoice_usd is None:
            # A tokens-only export (usage API): nothing to compare in dollars.
            row.update(diff_usd=None, diff_pct=None, status=UNVERIFIABLE)
        else:
            diff = round(ledger_usd - invoice_usd, 6)
            larger = max(abs(ledger_usd), abs(invoice_usd))
            allowed = max(tolerance_usd, tolerance_pct / 100.0 * larger)
            row["diff_usd"] = diff
            row["diff_pct"] = round(100.0 * diff / invoice_usd, 3) if invoice_usd else None
            if abs(diff) <= allowed:
                row["status"] = "ok"
            elif mine is None:
                row["status"] = "missing_in_ledger"
            elif theirs is None:
                row["status"] = "missing_in_invoice"
            else:
                row["status"] = "mismatch"
        result.rows.append(row)
    return result


def render_markdown(result: Reconciliation) -> str:
    data = result.as_dict()
    lines = [
        "# Model cost reconciliation", "",
        f"Window {data['from_day']} to {data['to_day']}; tolerance ${data['tolerance_usd']} or "
        f"{data['tolerance_pct']}% per day and model.", "",
        f"- Ledger total: ${data['ledger_total_usd']}",
        f"- Invoice total: ${data['invoice_total_usd']}",
        f"- Result: **{'OK' if data['ok'] else 'MISMATCH'}** ({data['discrepancies']} discrepancies, "
        f"{data['unverifiable']} without an invoice cost"
        f"{', accepted' if data['allow_unverifiable'] and data['unverifiable'] else ''})", "",
        "| Day | Model | Ledger USD | Invoice USD | Diff USD | Diff % | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in data["rows"]:
        lines.append(f"| {row['day']} | {row['model']} | {row['ledger_usd']} | "
                     f"{'' if row['invoice_usd'] is None else row['invoice_usd']} | "
                     f"{'' if row['diff_usd'] is None else row['diff_usd']} | "
                     f"{'' if row['diff_pct'] is None else row['diff_pct']} | {row['status']} |")
    return "\n".join(lines) + "\n"
