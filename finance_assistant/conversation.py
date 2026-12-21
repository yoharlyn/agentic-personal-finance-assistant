"""Asistente conversacional local de solo lectura y respuestas verificables."""
from __future__ import annotations

import re

from .dashboard import monthly_overview, track_limits
from .finance import money, normalize, parse_percent, simulate
from .insights import detect_anomalies, forecast_month

MONTHS = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre")
CATEGORY_WORDS = {"Delivery": ("delivery", "comida a domicilio", "pedido"), "Supermercado": ("supermercado", "super", "almacen"), "Transporte": ("transporte", "taxi", "colectivo"), "Servicios": ("servicios", "facturas"), "Ocio": ("ocio", "entretenimiento", "cine"), "Salud": ("salud", "farmacia", "medicamentos")}
HELP = "Puedo consultar gastos por categoría y mes, ingresos, saldo, presupuesto, proyección, anomalías y metas de ahorro. También puedo simular una reducción de gastos, por ejemplo: ¿Cuánto ahorraría si reduzco delivery un 20 %?"


def resolve_month(text: str, snapshots: dict, default: str | None) -> str | None:
    match = re.search(r"\b(\d{4}-(?:0[1-9]|1[0-2]))\b", text)
    if match:
        return match.group(1)
    if "mes pasado" in text or "mes anterior" in text:
        if default:
            year, month = map(int, default.split("-"))
            return f"{year - (month == 1):04d}-{12 if month == 1 else month - 1:02d}"
    for number, name in enumerate(MONTHS, 1):
        if re.search(rf"\b{name}\b", text):
            year_match = re.search(r"\b(\d{4})\b", text)
            if year_match:
                return f"{year_match.group(1)}-{number:02d}"
            matching = [month for month in snapshots if month.endswith(f"-{number:02d}")]
            return max(matching) if matching else (f"{default[:4]}-{number:02d}" if default else None)
    return default


def answer_question(question: str, snapshots: dict, limits: list[dict], goals: list[dict], selected: str | None, previous: dict | None = None) -> tuple[str, dict]:
    text = normalize(question)
    previous = previous or {}
    followup = bool(re.match(r"\s*(?:y\b|¿\s*y\b)", text))
    base = previous.get("month") if followup and previous.get("month") and "este mes" not in text else selected
    month = resolve_month(text, snapshots, base)
    category = next((name for name, words in CATEGORY_WORDS.items() if any(re.search(rf"\b{re.escape(word)}\b", text) for word in words)), None)
    if followup and category is None:
        category = previous.get("category")
    intent = None
    if re.search(r"\b(crea|crear|elimina|eliminar|modifica|modificar|transfiere|transferir|paga|pagar)\b", text):
        return "Puedo consultar y simular. Para crear o modificar un presupuesto o registrar un aporte, usá el formulario correspondiente.", {}
    if re.search(r"\breduc|\bahorraria|\bsimul|\brecort", text):
        intent = "simulation"
    elif any(word in text for word in ("capacidad de ahorro", "saldo", "balance", "resultado neto")):
        intent = "balance"
    elif re.search(r"\b(ingresos?|sueldo|cobre|cobro)\b", text):
        intent = "income"
    elif any(word in text for word in ("proyecc", "predic", "fin de mes", "cierre del mes", "estimar")):
        intent = "forecast"
    elif any(word in text for word in ("anomali", "inusual", "atipic", "raro")):
        intent = "anomalies"
    elif any(word in text for word in ("presupuesto", "limite", "disponible")):
        intent = "budget"
    elif re.search(r"\b(meta|metas|ahorro|ahorros)\b", text):
        intent = "goals"
    elif any(word in text for word in ("mayor gasto", "mas gaste", "mas gasto", "donde gasto", "donde gaste", "principal gasto", "gaste mas", "gasto mas", "categoria mas alta")):
        intent = "largest"
    elif re.search(r"\b(gastos?|gaste|gasto|egresos?|consumo|consumi)\b", text) or category and not followup:
        intent = "expenses"
    elif followup:
        intent = previous.get("intent")
    if intent is None:
        return HELP, {}
    context = {"intent": intent, "month": month, "category": category}
    if intent == "goals":
        if not goals:
            return "Todavía no registraste metas de ahorro. Podés crearlas en la sección correspondiente.", context
        return "Tus metas registradas:\n" + "\n".join(f"• {item['title']}: {money(item['saved'])} de {money(item['target_cents'])} ({item['percent']:.1f} %). Faltan {money(item['remaining'])}." for item in goals), context
    if not month:
        return "Todavía no hay movimientos importados. Cargá un CSV para consultar tus finanzas.", context
    if intent == "budget":
        relevant = [item for item in track_limits(snapshots, limits) if item["month"] == month and (not category or item["category"] == category)]
        if not relevant:
            return f"No hay límites registrados para {category or 'las categorías'} en {month}.", context
        return f"Presupuestos de {month}:\n" + "\n".join(f"• {item['category']}: límite {money(item['cents'])}, gasto {money(item['spent'])}, disponible {money(item['remaining'])}." for item in relevant), context
    if month not in snapshots:
        return f"Todavía no hay movimientos importados para {month}.", context
    dashboard = monthly_overview(snapshots, month)
    flow = dashboard["cashflow"]
    amounts = {row["category"]: row["cents"] for row in dashboard["distribution"]}
    if intent == "expenses":
        value = amounts.get(category, 0) if category else flow["expenses"]
        suffix = f" en {category}" if category else ""
        share = f" Representa {100 * value / flow['expenses']:.1f} % del gasto mensual." if category and flow["expenses"] else ""
        return f"En {month} registraste {money(value)} de egresos{suffix}.{share}", context
    if intent == "largest":
        if not dashboard["distribution"]:
            return f"No hay egresos registrados en {month}.", context
        item = dashboard["distribution"][0]
        return f"En {month}, la categoría de mayor gasto fue {item['category']}, con {money(item['cents'])} ({item['share']:.1f} %).", context
    if intent in {"balance", "income"}:
        if flow["income"] is None:
            return f"En {month} hay {money(flow['expenses'])} de egresos. Importá un CSV con ingresos y egresos explícitos para conocer el balance.", context
        return f"En {month}, tus ingresos fueron {money(flow['income'])}, tus egresos {money(flow['expenses'])}, tu balance {money(flow['balance'])} y tu capacidad potencial de ahorro {money(flow['savings_capacity'])}.", context
    if intent == "simulation":
        match = re.search(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*(?:%|por ciento)", text)
        try:
            value = match.group(1) if match else previous.get("reduction") if followup and previous.get("intent") == "simulation" else None
            if not value or not category:
                raise ValueError
            reduction = parse_percent(value)
            context["reduction"] = str(reduction)
        except ValueError:
            return "Indicá una categoría y un porcentaje entre 0 y 100, por ejemplo: ¿Cuánto ahorraría si reduzco delivery un 20 %?", context
        result = simulate(snapshots[month]["rows"], {category: reduction})
        answer = f"En {month} gastaste {money(amounts.get(category, 0))} en {category}. Al reducirlo {reduction} %, ahorrarías potencialmente {money(result['saved'])}. Los egresos del mes bajarían a {money(result['simulated'])}."
        if result["balance_after"] is not None:
            answer += f" El saldo simulado pasaría a {money(result['balance_after'])}."
        return answer + " Es una simulación sobre los movimientos registrados.", context
    if intent == "forecast":
        prediction = forecast_month(snapshots, month)
        if not prediction["available"]:
            return prediction["reason"], context
        value = next((item["projected"] for item in prediction["categories"] if item["category"] == category), 0) if category else prediction["projected"]
        return f"Proyección de {month}{f' para {category}' if category else ''}: {money(value)} al cierre, con datos hasta {prediction['cutoff']}. Es una estimación basada en los egresos importados.", context
    anomalies = detect_anomalies(snapshots, month)
    relevant = [item for item in anomalies["flags"] if not category or item["category"] == category]
    if not anomalies["eligible"]:
        return f"Todavía no hay suficientes gastos históricos para evaluar anomalías en {month}.", context
    return f"En {month} detecté {len(relevant)} gastos inusuales{f' en {category}' if category else ''}." + ("\n" + "\n".join(f"• {item['description']}: {money(item['cents'])}, {item['ratio']:.1f} veces la mediana histórica." for item in relevant[:8]) if relevant else ""), context
