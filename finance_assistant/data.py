"""Lectura, validación y generación reproducible de datos ficticios."""
from __future__ import annotations

import csv
import io
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

CATEGORIES = ("Delivery", "Supermercado", "Transporte", "Servicios", "Ocio", "Salud")
# Los comercios de evaluación son diferentes a los de entrenamiento.
MERCHANTS = {
    "Delivery": (["Pizza delivery La Plaza", "Pedido hamburguesa a domicilio", "Sushi delivery Norte", "Envío comida rápida"], ["Delivery empanadas Sur", "Pedido pizza a domicilio", "Comida envío restaurante"]),
    "Supermercado": (["Supermercado Los Pinos", "Compra almacén Central", "Mercado verduras y frutas", "Supermercado alimentos"], ["Supermercado El Sol", "Compra verduras almacén", "Mercado alimentos del barrio"]),
    "Transporte": (["Viaje taxi Centro", "Recarga tarjeta transporte", "Pasaje colectivo urbano", "Viaje tren Sur"], ["Recarga transporte urbano", "Taxi viaje Norte", "Pasaje tren regional"]),
    "Servicios": (["Factura electricidad hogar", "Pago internet Fibra", "Factura gas mensual", "Servicio agua potable"], ["Pago factura internet", "Factura agua hogar", "Servicio electricidad mensual"]),
    "Ocio": (["Entrada cine Plaza", "Suscripción streaming video", "Entrada teatro", "Compra entradas concierto"], ["Cine entrada Norte", "Suscripción streaming música", "Entrada concierto cultural"]),
    "Salud": (["Farmacia medicamento", "Consulta médica clínica", "Análisis laboratorio salud", "Farmacia remedios"], ["Compra medicamento farmacia", "Consulta médica Centro", "Laboratorio análisis clínico"]),
}
MAX_ROWS = 5000
MAX_AMOUNT = Decimal("100000000")
FIELDS = ("fecha", "descripcion", "importe")
TYPED_FIELDS = (*FIELDS, "tipo")
INCOME_CATEGORY = "Ingreso"


def is_income(row: dict) -> bool:
    return row.get("kind", "egreso") == "ingreso"


@dataclass(frozen=True)
class Movement:
    day: date
    description: str
    cents: int
    kind: str = "egreso"
    kind_explicit: bool = False

    @property
    def month(self) -> str:
        return self.day.strftime("%Y-%m")


def parse_positive_cents(text: str) -> int:
    """Valida un importe positivo con hasta dos decimales y lo expresa en centavos."""
    amount_text = text.strip()
    if not re.fullmatch(r"\d{1,9}(\.\d{1,2})?", amount_text):
        raise ValueError("Importe inválido")
    amount = Decimal(amount_text)
    if not 0 < amount <= MAX_AMOUNT:
        raise ValueError("Importe fuera de rango")
    return int(amount * 100)


def parse_movements(raw: bytes) -> list[Movement]:
    """Interpreta CSV históricos de egresos o ingresos y egresos con tipo explícito."""
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or set(columns) not in (set(FIELDS), set(TYPED_FIELDS)):
            raise ValueError("El CSV debe tener exactamente fecha, descripcion e importe, con tipo opcional.")
        typed = "tipo" in columns
        movements = []
        for number, row in enumerate(reader, start=2):
            if len(movements) >= MAX_ROWS:
                raise ValueError(f"Máximo {MAX_ROWS} movimientos por archivo.")
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError
                description = row["descripcion"].strip()
                if not description or len(description) > 200 or any(ord(c) < 32 for c in description):
                    raise ValueError
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["fecha"]):
                    raise ValueError
                day = date.fromisoformat(row["fecha"])
                cents = parse_positive_cents(row["importe"])
                kind = row["tipo"].strip().lower() if typed else "egreso"
                if kind not in {"ingreso", "egreso"}:
                    raise ValueError
            except (ValueError, InvalidOperation, AttributeError) as exc:
                raise ValueError(f"Fila {number}: fecha ISO, descripción válida, importe positivo con hasta dos decimales y tipo ingreso/egreso (si se incluye) requeridos.") from exc
            movements.append(Movement(day, description, cents, kind, typed))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Archivo CSV inválido. Debe estar en UTF-8 y separado por comas.") from exc
    if not movements:
        raise ValueError("El archivo está vacío.")
    return movements


def labeled_examples(split: str, seed: int = 42) -> list[dict[str, str]]:
    """Ejemplos con etiquetas de verdad sintéticas, comercios separados por conjunto."""
    if split not in {"train", "test"}:
        raise ValueError("Conjunto desconocido")
    rng = random.Random(seed + (1 if split == "test" else 0))
    index = 0 if split == "train" else 1
    rows = []
    for category, groups in MERCHANTS.items():
        for merchant in groups[index]:
            for _ in range(12 if split == "train" else 8):
                ref = rng.randint(1000, 9999)
                prefix = rng.choice(("Pago", "Compra", "Operación", ""))
                rows.append({"descripcion": f"{prefix} {merchant} REF {ref}".strip(), "categoria": category, "comercio": merchant})
    rng.shuffle(rows)
    return rows


def create_data(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        with (directory / f"{split}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=("descripcion", "categoria", "comercio"))
            writer.writeheader()
            writer.writerows(labeled_examples(split))
    # Totales por categoría elegidos para mostrar incrementos y reducciones.
    totals = {"Delivery": (60000, 96000), "Supermercado": (180000, 185000), "Transporte": (40000, 36000), "Servicios": (80000, 88000), "Ocio": (42000, 56000), "Salud": (24000, 24000)}
    with (directory / "movimientos_demo.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for month_index, month in enumerate((10, 11)):
            for category, amounts in totals.items():
                for index, merchant in enumerate(MERCHANTS[category][0]):
                    writer.writerow({"fecha": (date(2026, month, 3) + timedelta(days=index * 7)).isoformat(), "descripcion": merchant, "importe": f"{amounts[month_index] / 4:.2f}"})

    # Una segunda fotografía permite probar el seguimiento de diciembre.
    followup = {"Delivery": 65000, "Supermercado": 172000, "Transporte": 38000, "Servicios": 88000, "Ocio": 52000, "Salud": 22000}
    with (directory / "movimientos_seguimiento.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for category, total in followup.items():
            for index, merchant in enumerate(MERCHANTS[category][0]):
                writer.writerow({"fecha": (date(2026, 12, 3) + timedelta(days=index * 5)).isoformat(), "descripcion": merchant, "importe": f"{total / 4:.2f}"})

    # Enero es un período adicional para probar una compra de ocio atípica.
    advanced = {"Delivery": 68000, "Supermercado": 176000, "Transporte": 36000, "Servicios": 90000, "Ocio": 48000, "Salud": 24000}
    with (directory / "movimientos_enero.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for category, total in advanced.items():
            for index, merchant in enumerate(MERCHANTS[category][0]):
                writer.writerow({"fecha": (date(2027, 1, 2) + timedelta(days=index * 4)).isoformat(), "descripcion": merchant, "importe": f"{total / 4:.2f}"})
        writer.writerow({"fecha": "2027-01-16", "descripcion": "Compra entradas concierto", "importe": "150000.00"})

    # Febrero combina ingresos y gastos sin modificar los ejemplos históricos.
    with (directory / "movimientos_balance.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=TYPED_FIELDS)
        writer.writeheader()
        writer.writerow({"fecha": "2027-02-01", "descripcion": "Sueldo mensual", "importe": "600000.00", "tipo": "ingreso"})
        writer.writerow({"fecha": "2027-02-10", "descripcion": "Ingreso adicional", "importe": "50000.00", "tipo": "ingreso"})
        february = {"Delivery": 80000, "Supermercado": 160000, "Transporte": 40000, "Servicios": 85000, "Ocio": 35000, "Salud": 20000}
        for category, total in february.items():
            for index, merchant in enumerate(MERCHANTS[category][0]):
                writer.writerow({"fecha": (date(2027, 2, 3) + timedelta(days=index * 5)).isoformat(), "descripcion": merchant, "importe": f"{total / 4:.2f}", "tipo": "egreso"})
