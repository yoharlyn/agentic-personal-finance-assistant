"""Consultas y simulación sobre movimientos importados, con importes en centavos."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from .dashboard import cashflow
from .data import CATEGORIES, INCOME_CATEGORY, is_income, parse_positive_cents
from .model import UNKNOWN


def money(cents: int | None) -> str:
    if cents is None:
        return "Sin datos"
    sign = "−" if cents < 0 else ""
    whole, fraction = divmod(abs(cents), 100)
    return f"{sign}$ {whole:,}".replace(",", ".") + f",{fraction:02d}"


def normalize(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(char))


def validate_month(value: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}", value):
        raise ValueError("Seleccioná un mes válido.")
    date.fromisoformat(value + "-01")
    return value


def selected_month(snapshots: dict, requested: str | None = None) -> str | None:
    return requested if requested in snapshots else max(snapshots, default=None)


def parse_percent(value: str) -> Decimal:
    if not re.fullmatch(r"\d{1,3}(?:[.,]\d{1,2})?", value):
        raise ValueError("Ingresá porcentajes entre 0 y 100.")
    number = Decimal(value.replace(",", "."))
    if not 0 <= number <= 100:
        raise ValueError("Ingresá porcentajes entre 0 y 100.")
    return number


def simulate(rows: list[dict], reductions: dict[str, Decimal]) -> dict:
    """Aplica reducciones hipotéticas por categoría, sin modificar transacciones."""
    totals = defaultdict(int)
    for row in rows:
        if not is_income(row):
            totals[row["category"]] += row["cents"]
    items = []
    for category, amount in sorted(totals.items(), key=lambda item: (-item[1], item[0])):
        percent = reductions.get(category, Decimal(0))
        saved = int((Decimal(amount) * percent / 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))
        items.append({"category": category, "original": amount, "percent": float(percent), "saved": saved, "simulated": amount - saved})
    base = cashflow(rows)
    saved = sum(item["saved"] for item in items)
    return {"items": items, "original": base["expenses"], "simulated": base["expenses"] - saved, "saved": saved, "income": base["income"], "balance_before": base["balance"], "balance_after": base["balance"] + saved if base["balance"] is not None else None}


def filter_movements(snapshots: dict, filters: dict) -> list[dict]:
    start = filters.get("start", "")
    end = filters.get("end", "")
    if start:
        date.fromisoformat(start)
    if end:
        date.fromisoformat(end)
    if start and end and start > end:
        raise ValueError("La fecha inicial debe ser anterior o igual a la final.")
    category = filters.get("category", "")
    kind = filters.get("kind", "")
    if category and category not in (*CATEGORIES, UNKNOWN, INCOME_CATEGORY):
        raise ValueError("Categoría inválida.")
    if kind not in {"", "ingreso", "egreso"}:
        raise ValueError("Tipo de movimiento inválido.")
    text = normalize(filters.get("q", "").strip())
    minimum = parse_positive_cents(filters["minimum"]) if filters.get("minimum") and filters["minimum"] not in {"0", "0.0", "0.00"} else 0
    maximum = parse_positive_cents(filters["maximum"]) if filters.get("maximum") else None
    if maximum is not None and maximum < minimum:
        raise ValueError("El importe mínimo supera al máximo.")
    results = []
    for snapshot in snapshots.values():
        for row in snapshot["rows"]:
            if (start and row["day"] < start) or (end and row["day"] > end):
                continue
            if category and row["category"] != category or kind and row.get("kind", "egreso") != kind:
                continue
            if text and text not in normalize(row["description"]):
                continue
            if row["cents"] < minimum or (maximum is not None and row["cents"] > maximum):
                continue
            results.append({**row, "batch": snapshot["batch"]})
    return sorted(results, key=lambda row: (row["day"], row.get("row_index", 0)), reverse=True)
