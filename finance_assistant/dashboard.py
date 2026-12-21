"""Indicadores, gráficos y alertas sobre las fotografías mensuales importadas."""
from __future__ import annotations

from collections import defaultdict

from .analysis import is_corrected
from .model import UNKNOWN
from .data import is_income


def cashflow(rows: list[dict]) -> dict:
    """Los CSV antiguos de egresos no permiten inferir los ingresos ni el saldo."""
    expenses = sum(row["cents"] for row in rows if not is_income(row))
    income = sum(row["cents"] for row in rows if is_income(row))
    known = any(row.get("kind_explicit") or is_income(row) for row in rows)
    balance = income - expenses if known else None
    return {"expenses": expenses, "income": income if known else None, "balance": balance, "savings_capacity": max(0, balance) if known else None, "savings_rate": 100 * max(0, balance) / income if known and income > 0 else None}


def monthly_overview(snapshots: dict[str, dict], selected: str | None = None) -> dict:
    months = sorted(snapshots)
    if selected not in snapshots:
        selected = months[-1] if months else None
    trend = [{"month": month, "total": sum(row["cents"] for row in snapshots[month]["rows"] if not is_income(row))} for month in months[-12:]]
    maximum = max(1, max((row["total"] for row in trend), default=0))
    for point in trend:
        point["height"] = 100 * point["total"] / maximum
    rows = snapshots[selected]["rows"] if selected else []
    totals = defaultdict(int)
    for row in rows:
        if not is_income(row):
            totals[row["category"]] += row["cents"]
    total = sum(totals.values())
    distribution = [{"category": category, "cents": cents, "share": 100 * cents / total} for category, cents in sorted(totals.items(), key=lambda item: (-item[1], item[0]))]
    return {"months": months, "month": selected, "total": total, "count": len(rows), "unknown_count": sum(row["category"] == UNKNOWN for row in rows), "corrected_count": sum(is_corrected(row) for row in rows), "distribution": distribution, "trend": trend, "batch": snapshots[selected]["batch"] if selected else None, "cashflow": cashflow(rows)}


def track_limits(snapshots: dict[str, dict], limits: list[dict]) -> list[dict]:
    """Evalúa cada límite usando únicamente el historial vigente de su mes."""
    totals = defaultdict(int)
    for month, snapshot in snapshots.items():
        for row in snapshot["rows"]:
            if not is_income(row):
                totals[(month, row["category"])] += row["cents"]
    result = []
    for limit in limits:
        month, category, ceiling = limit["month"], limit["category"], limit["cents"]
        if month not in snapshots:
            result.append({**limit, "spent": None, "remaining": None, "percent": None, "status": "no-data"})
            continue
        spent = totals[month, category]
        if spent > ceiling:
            status = "exceeded"
        elif spent == ceiling:
            status = "reached"
        elif spent * 5 >= ceiling * 4:
            status = "near"
        else:
            status = "ok"
        result.append({**limit, "spent": spent, "remaining": ceiling - spent, "percent": 100 * spent / ceiling, "status": status})
    return result
