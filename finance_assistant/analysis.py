"""Análisis determinista de gastos y generación de propuestas presupuestarias."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from .data import INCOME_CATEGORY, Movement, is_income
from .model import UNKNOWN, classify

MIN_GROWTH = Decimal("0.20")
MIN_INCREASE_CENTS = 100000  # ARS 1.000 ficticios


@dataclass(frozen=True)
class ClassifiedMovement:
    movement: Movement
    category: str
    confidence: float | None


def next_month(month: str) -> str:
    year, number = map(int, month.split("-"))
    return f"{year + (number == 12):04d}-{number % 12 + 1:02d}"


def is_corrected(row: dict) -> bool:
    return row["category"] != row.get("model_category", row["category"])


def summarize_rows(rows: list[dict]) -> dict:
    """Recalcula agregados y propuestas usando las categorías vigentes."""
    months = sorted({row["day"][:7] for row in rows})
    totals = defaultdict(int)
    confidence = defaultdict(list)
    manual = defaultdict(int)
    expenses = [row for row in rows if not is_income(row)]
    for row in expenses:
        key = (row["day"][:7], row["category"])
        totals[key] += row["cents"]
        if is_corrected(row):
            manual[key] += 1
        else:
            confidence[key].append(row["confidence"])
    comparison = []
    proposals = []
    if len(months) >= 2:
        previous, current = months[-2:]
        categories = sorted({category for month, category in totals if month in (previous, current)})
        for category in categories:
            past = totals[previous, category]
            present = totals[current, category]
            delta = present - past
            growth = Decimal(delta) / Decimal(past) if past else None
            comparison.append({"category": category, "previous": past, "current": present, "delta": delta, "growth": float(growth * 100) if growth is not None else None})
            if category == UNKNOWN or next_month(previous) != current or growth is None or growth < MIN_GROWTH or delta < MIN_INCREASE_CENTS:
                continue
            target = max(past, int((Decimal(present) * Decimal("0.80")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
            scores = confidence[current, category] + confidence[previous, category]
            proposals.append({"category": category, "previous_month": previous, "current_month": current, "target_month": next_month(current), "previous": past, "current": present, "target": target, "savings": present - target, "growth": float(growth * 100), "confidence": sum(scores) / len(scores) if scores else None, "manual_count": manual[current, category] + manual[previous, category]})
        proposals.sort(key=lambda x: (-x["savings"], x["category"]))
    return {"months": months, "comparison": comparison, "proposals": proposals, "total": sum(row["cents"] for row in expenses), "income": sum(row["cents"] for row in rows if is_income(row)), "income_known": any(row.get("kind_explicit") or is_income(row) for row in rows), "unknown_count": sum(row["category"] == UNKNOWN for row in expenses), "corrected_count": sum(is_corrected(row) for row in expenses)}


def analyze(model, movements: list[Movement]) -> dict:
    expense_labels = iter(classify(model, [item.description for item in movements if item.kind == "egreso"]))
    classified = []
    for item in movements:
        category, confidence = next(expense_labels) if item.kind == "egreso" else (INCOME_CATEGORY, None)
        classified.append(ClassifiedMovement(item, category, confidence))
    rows = [{"day": item.movement.day.isoformat(), "description": item.movement.description, "cents": item.movement.cents, "kind": item.movement.kind, "kind_explicit": item.movement.kind_explicit, "category": item.category, "model_category": item.category, "confidence": item.confidence} for item in classified]
    return {**summarize_rows(rows), "rows": rows, "classified": classified, "revision": 0}
