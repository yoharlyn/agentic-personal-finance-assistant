"""Exportación local de reportes financieros mensuales a PDF y Excel."""
from __future__ import annotations

from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .dashboard import monthly_overview, track_limits
from .data import is_income
from .finance import money


def report_data(snapshots: dict, month: str, limits: list[dict]) -> dict:
    return {"overview": monthly_overview(snapshots, month), "rows": snapshots[month]["rows"], "limits": [item for item in track_limits(snapshots, limits) if item["month"] == month]}


def monthly_pdf(snapshots: dict, month: str, limits: list[dict]) -> BytesIO:
    data = report_data(snapshots, month, limits)
    overview, flow = data["overview"], data["overview"]["cashflow"]
    result = BytesIO()
    document = SimpleDocTemplate(result, pagesize=A4, leftMargin=1.7*cm, rightMargin=1.7*cm, topMargin=1.7*cm, bottomMargin=1.7*cm, title=f"Informe financiero {month}")
    styles = getSampleStyleSheet()
    body = [Paragraph("INFORME FINANCIERO MENSUAL", styles["Title"]), Paragraph(f"Período {month} | Asistente Financiero Agéntico", styles["Normal"]), Spacer(1, 0.5*cm)]

    def add_table(headers, rows, widths):
        table = Table([headers, *rows], colWidths=[width*cm for width in widths], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#164C3B")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#EFF5F1")]), ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#D9E3DE")), ("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("TOPPADDING", (0,0), (-1,-1), 7), ("BOTTOMPADDING", (0,0), (-1,-1), 7), ("ALIGN", (1,1), (-1,-1), "RIGHT")]))
        body.extend([table, Spacer(1, 0.5*cm)])

    body.append(Paragraph("Balance sobre los movimientos importados", styles["Heading2"]))
    add_table(["Indicador", "Importe (ARS)"], [["Ingresos", money(flow["income"])], ["Egresos", money(flow["expenses"])], ["Balance", money(flow["balance"])], ["Capacidad potencial de ahorro", money(flow["savings_capacity"])]], [10,7])
    body.append(Paragraph("Distribución de egresos", styles["Heading2"]))
    add_table(["Categoría", "Gasto", "% del total"], [[row["category"], money(row["cents"]), f"{row['share']:.1f} %"] for row in overview["distribution"]] or [["Sin egresos", "—", "—"]], [8,5,4])
    body.append(Paragraph("Presupuestos vigentes", styles["Heading2"]))
    add_table(["Categoría", "Límite", "Gastado", "Disponible"], [[row["category"], money(row["cents"]), money(row["spent"]), money(row["remaining"])] for row in data["limits"]] or [["Sin presupuestos", "—", "—", "—"]], [4.5,4.2,4.2,4.1])
    body.append(Paragraph(f"Movimientos: {overview['count']}. Clasificaciones sin resolver: {overview['unknown_count']}. Datos simulados correspondientes a la última importación del período. Los saldos se calculan sólo si el archivo registra explícitamente tipos de movimiento.", styles["Normal"]))
    document.build(body)
    result.seek(0)
    return result


def monthly_excel(snapshots: dict, month: str, limits: list[dict]) -> BytesIO:
    data = report_data(snapshots, month, limits)
    overview, flow = data["overview"], data["overview"]["cashflow"]
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Resumen"
    summary.append(["Informe mensual (ARS)", month])
    summary.append(["Ingresos", flow["income"] / 100 if flow["income"] is not None else "Sin datos"])
    summary.append(["Egresos", flow["expenses"] / 100])
    summary.append(["Balance", flow["balance"] / 100 if flow["balance"] is not None else "Sin datos"])
    summary.append(["Capacidad potencial de ahorro", flow["savings_capacity"] / 100 if flow["savings_capacity"] is not None else "Sin datos"])
    summary.append(["Categoría", "Gasto (ARS)", "Participación"])
    for row in overview["distribution"]:
        summary.append([row["category"], row["cents"] / 100, row["share"] / 100])
        summary.cell(summary.max_row, 3).number_format = "0.0%"
    movements = workbook.create_sheet("Movimientos")
    movements.append(["Fecha", "Descripción", "Tipo", "Categoría", "Importe (ARS)"])
    for row in sorted(data["rows"], key=lambda item: item["day"]):
        movements.append([row["day"], row["description"], "Ingreso" if is_income(row) else "Egreso", row["category"], row["cents"] / 100])
        # Obliga a que descripciones de CSV se almacenen como texto, nunca como fórmula.
        movements.cell(movements.max_row, 2).data_type = "s"
    budgets = workbook.create_sheet("Presupuestos")
    budgets.append(["Categoría", "Límite (ARS)", "Gastado (ARS)", "Disponible (ARS)", "Consumo"])
    for row in data["limits"]:
        budgets.append([row["category"], row["cents"] / 100, None if row["spent"] is None else row["spent"] / 100, None if row["remaining"] is None else row["remaining"] / 100, None if row["percent"] is None else row["percent"] / 100])
        budgets.cell(budgets.max_row, 5).number_format = "0.0%"
    for sheet, widths in ((summary, [36,23,18]), (movements, [15,48,15,22,20]), (budgets, [22,20,20,20,15])):
        sheet.freeze_panes = "A2"
        for column, width in enumerate(widths, 1):
            sheet.column_dimensions[get_column_letter(column)].width = width
        for header in (1, 6) if sheet is summary else (1,):
            for cell in sheet[header]:
                cell.fill = PatternFill("solid", fgColor="164C3B")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(vertical="center")
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if cell.data_type == "n" and cell.value is not None and cell.number_format == "General":
                    cell.number_format = '#,##0.00;[Red](#,##0.00)'
    movements.auto_filter.ref = movements.dimensions
    result = BytesIO()
    workbook.save(result)
    result.seek(0)
    return result
