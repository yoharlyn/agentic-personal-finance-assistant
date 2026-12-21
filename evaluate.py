"""Mide el modelo y el análisis del ejemplo, con salida JSON reproducible."""
from __future__ import annotations

import json
import platform
import statistics
import time
from decimal import Decimal
from pathlib import Path

import sklearn

from finance_assistant.analysis import analyze
from finance_assistant.data import parse_movements
from finance_assistant.dashboard import cashflow, monthly_overview, track_limits
from finance_assistant.conversation import answer_question
from finance_assistant.finance import simulate
from finance_assistant.insights import detect_anomalies, forecast_month, personalized_recommendations
from finance_assistant.model import evaluate, train_model

ROOT = Path(__file__).resolve().parent


def run_evaluation() -> dict:
    data = ROOT / "data"
    started = time.perf_counter()
    model = train_model(data)
    training_ms = (time.perf_counter() - started) * 1000
    movement_bytes = (data / "movimientos_demo.csv").read_bytes()
    result = analyze(model, parse_movements(movement_bytes))
    samples = []
    for _ in range(30):
        started = time.perf_counter()
        analyze(model, parse_movements(movement_bytes))
        samples.append((time.perf_counter() - started) * 1000)
    followup = analyze(model, parse_movements((data / "movimientos_seguimiento.csv").read_bytes()))
    snapshots = {month: {"batch": "demo", "rows": [row for row in result["rows"] if row["day"][:7] == month]} for month in result["months"]}
    snapshots["2026-12"] = {"batch": "followup", "rows": followup["rows"]}
    # Simula la aceptación explícita de las dos recomendaciones para demostrar las alertas.
    limits = [{"category": proposal["category"], "month": proposal["target_month"], "cents": proposal["target"]} for proposal in result["proposals"]]
    december_forecast = forecast_month(snapshots, "2026-12")
    # Demuestra la personalización con una preferencia explícita diferente para cada categoría.
    audit = [{"category": p["category"], "decision": "accepted" if p["category"] == "Delivery" else "rejected", "proposal": p} for p in result["proposals"]]
    personalized = personalized_recommendations(snapshots, "2026-12", track_limits(snapshots, [limit for limit in limits if limit["category"] == "Delivery"]), audit, december_forecast)
    followup_demo = {"dashboard": monthly_overview(snapshots), "tracking": track_limits(snapshots, limits)}
    # Evaluación retrospectiva: se ocultan las operaciones posteriores al día 17 de noviembre.
    complete = snapshots["2026-11"]["rows"]
    partial = {"2026-11": {"batch": "held-out", "rows": [row for row in complete if row["day"] <= "2026-11-17"]}}
    november_forecast = forecast_month(partial, "2026-11")
    actual = sum(row["cents"] for row in complete)
    error = abs(november_forecast["projected"] - actual)
    naive = round(november_forecast["observed"] * november_forecast["days"] / november_forecast["elapsed"])
    january = analyze(model, parse_movements((data / "movimientos_enero.csv").read_bytes()))
    snapshots["2027-01"] = {"batch": "advanced", "rows": january["rows"]}
    anomalous = detect_anomalies(snapshots, "2027-01")
    expected_flag = any(row["day"] == "2027-01-16" and row["cents"] == 15000000 for row in anomalous["flags"])
    february = analyze(model, parse_movements((data / "movimientos_balance.csv").read_bytes()))
    snapshots["2027-02"] = {"batch": "balance", "rows": february["rows"]}
    scenario = simulate(february["rows"], {"Delivery": Decimal(20), "Ocio": Decimal(10)})
    answer, _ = answer_question("¿Cuál es mi balance en febrero?", snapshots, limits, [], "2027-02")
    return {
        "finance_demo": {"balance": cashflow(february["rows"]), "scenario": scenario, "assistant_answer": answer},
        "python": platform.python_version(), "scikit_learn": sklearn.__version__, "platform": platform.machine(),
        "model": evaluate(model, data), "training_ms": round(training_ms, 2),
        "latency_ms": {"repetitions": len(samples), "median": round(statistics.median(samples), 2), "p95": round(sorted(samples)[28], 2)},
        "followup_demo": followup_demo,
        "advanced_demo": {"december_forecast": december_forecast, "january_forecast": forecast_month(snapshots, "2027-01"), "anomalies": anomalous, "expected_anomaly_detected": expected_flag, "false_alerts_in_demo": len(anomalous["flags"]) - int(expected_flag), "personalized": personalized, "forecast_validation": {"cutoff": november_forecast["cutoff"], "observed": november_forecast["observed"], "predicted": november_forecast["projected"], "actual": actual, "absolute_error": error, "relative_error_percent": 100 * error / actual, "daily_rate_baseline": naive, "daily_rate_relative_error_percent": 100 * abs(naive - actual) / actual}},
        "demo": {"movements": len(result["classified"]), "unknown_count": result["unknown_count"], "total_cents": result["total"], "proposals": result["proposals"], "comparison": result["comparison"]},
    }


if __name__ == "__main__":
    result = run_evaluation()
    output = ROOT / "docs" / "resultados.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
