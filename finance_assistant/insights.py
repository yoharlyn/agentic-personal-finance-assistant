"""Detección de anomalías, pronóstico mensual y asesoramiento contextual."""
from __future__ import annotations

import calendar
import math
from collections import defaultdict
from datetime import date
from statistics import median

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

from .model import UNKNOWN
from .data import is_income

MIN_HISTORY_PER_CATEGORY = 8
MIN_FORECAST_DAYS = 7


def detect_anomalies(snapshots: dict[str, dict], month: str | None) -> dict:
    """Entrena con meses anteriores y usa importes relativos a cada categoría.

    Las alertas buscan egresos altos para revisión presupuestaria, sin inferir fraude.
    Una regla de respaldo señala importes de al menos tres veces la mediana histórica.
    """
    past = defaultdict(list)
    previous_months = sorted(period for period in snapshots if month and period < month)[-6:]
    for period in previous_months:
        for row in snapshots[period]["rows"]:
            if row["category"] != UNKNOWN and not is_income(row):
                past[row["category"]].append(row["cents"])
    reference = {category: median(values) for category, values in past.items() if len(values) >= MIN_HISTORY_PER_CATEGORY}
    training = [[math.log(value / reference[category])] for category in reference for value in past[category]]
    rows = snapshots[month]["rows"] if month else []
    candidates = [row for row in rows if not is_income(row) and row["category"] in reference]
    flags = []
    if training and candidates:
        model = IsolationForest(n_estimators=64, contamination=0.10, random_state=42, n_jobs=1)
        model.fit(training)
        scores = model.decision_function([[math.log(row["cents"] / reference[row["category"]])] for row in candidates])
        for row, score in zip(candidates, scores):
            typical = reference[row["category"]]
            ratio = row["cents"] / typical
            model_flag = score < 0 and ratio >= 1.5
            if model_flag or ratio >= 3:
                flags.append({"day": row["day"], "description": row["description"], "category": row["category"], "cents": row["cents"], "typical": round(typical), "ratio": ratio, "score": float(score), "method": "Isolation Forest" if model_flag else "Regla de 3× la mediana"})
    flags.sort(key=lambda row: (-row["ratio"], row["day"], row["description"]))
    return {"flags": flags, "eligible": len(candidates), "total": sum(not is_income(row) for row in rows), "reference_count": len(training), "categories": len(reference)}


def forecast_month(snapshots: dict[str, dict], month: str | None, cutoff: str | None = None) -> dict:
    """Proyecta la tendencia acumulada después del corte, mediante regresión lineal."""
    if not month:
        return {"available": False, "reason": "Importá movimientos para realizar una proyección."}
    rows = snapshots[month]["rows"]
    year, number = map(int, month.split("-"))
    end_day = calendar.monthrange(year, number)[1]
    last = max(date.fromisoformat(row["day"]) for row in rows)
    end = date(year, number, end_day)
    try:
        selected = date.fromisoformat(cutoff) if cutoff else last
        if not last <= selected <= end:
            selected = last
    except ValueError:
        selected = last
    expenses = [row for row in rows if not is_income(row)]
    observed = sum(row["cents"] for row in expenses)
    result = {"month": month, "cutoff": selected.isoformat(), "minimum": last.isoformat(), "maximum": end.isoformat(), "elapsed": selected.day, "days": end_day, "observed": observed, "available": False, "categories": []}
    if selected == end:
        totals = defaultdict(int)
        for row in expenses:
            totals[row["category"]] += row["cents"]
        result.update(available=True, complete=True, projected=observed, remaining=0, categories=[{"category": category, "observed": amount, "projected": amount} for category, amount in sorted(totals.items(), key=lambda item: -item[1])])
        return result
    if selected.day < MIN_FORECAST_DAYS or len({row["day"] for row in expenses}) < 3:
        result["reason"] = "Se requieren al menos 7 días transcurridos y movimientos en 3 fechas distintas."
        return result
    daily = defaultdict(lambda: np.zeros(selected.day, dtype=np.int64))
    for row in expenses:
        daily[row["category"]][date.fromisoformat(row["day"]).day - 1] += row["cents"]
    days = np.arange(1, selected.day + 1).reshape(-1, 1)
    categories = []
    for category, amounts in daily.items():
        actual = int(amounts.sum())
        regression = LinearRegression().fit(days, amounts.cumsum())
        extra = max(0, round(float(regression.coef_[0]) * (end_day - selected.day)))
        categories.append({"category": category, "observed": actual, "projected": actual + extra})
    projected = sum(item["projected"] for item in categories)
    categories.sort(key=lambda item: (-item["projected"], item["category"]))
    result.update(available=True, complete=False, projected=projected, remaining=projected - observed, categories=categories)
    return result


def personalized_recommendations(snapshots: dict[str, dict], month: str | None, tracking: list[dict], audit: list[dict], forecast: dict) -> list[dict]:
    """Prioriza según los límites, las decisiones y los importes de meses anteriores."""
    if not month:
        return []
    latest_decision = {}
    for item in audit:  # historial en orden descendente de registro
        if item["proposal"]["current_month"] <= month:
            latest_decision.setdefault(item["category"], item)
    tracked = {item["category"]: item for item in tracking if item["month"] == month}
    prior_months = sorted(period for period in snapshots if period < month)[-3:]
    previous_totals = defaultdict(int)
    for period in prior_months:
        for row in snapshots[period]["rows"]:
            if not is_income(row):
                previous_totals[row["category"]] += row["cents"]
    current = defaultdict(int)
    for row in snapshots[month]["rows"]:
        if row["category"] != UNKNOWN and not is_income(row):
            current[row["category"]] += row["cents"]
    projected = {row["category"]: row["projected"] for row in forecast.get("categories", [])}
    recommendations = []
    for category, spent in current.items():
        limit = tracked.get(category)
        estimate = projected.get(category)
        decision = latest_decision.get(category)
        baseline = round(previous_totals[category] / len(prior_months)) if prior_months else 0
        if limit and (spent >= limit["cents"] or (estimate is not None and estimate > limit["cents"])):
            recommendations.append({"category": category, "kind": "budget", "priority": 0, "heading": "Revisar el presupuesto aprobado", "spent": spent, "limit": limit["cents"], "projected": estimate, "excess": max(0, (estimate if estimate is not None else spent) - limit["cents"])})
        elif decision and decision["decision"] == "rejected" and not limit:
            recommendations.append({"category": category, "kind": "preference", "priority": 3, "heading": "Respetar tu preferencia de presupuesto", "spent": spent, "previous_target": decision["proposal"]["target"], "decision_month": decision["proposal"]["target_month"]})
        elif estimate is not None and baseline > 0 and estimate * 5 >= baseline * 6 and estimate - baseline >= 100000:
            recommendations.append({"category": category, "kind": "history", "priority": 1 if limit or (decision and decision["decision"] == "accepted") else 2, "heading": "Revisar el aumento previsto", "spent": spent, "projected": estimate, "baseline": baseline, "periods": len(prior_months), "accepted_before": bool(decision and decision["decision"] == "accepted")})
        elif limit:
            recommendations.append({"category": category, "kind": "progress", "priority": 4, "heading": "Seguir controlando el límite", "spent": spent, "limit": limit["cents"], "projected": estimate})
    return sorted(recommendations, key=lambda item: (item["priority"], -item["spent"], item["category"]))[:6]
