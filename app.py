"""Aplicación web local del MVP. Ejecutar con: python app.py."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from datetime import date
from pathlib import Path

from flask import Flask, abort, flash, redirect, render_template, request, send_file, session, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from finance_assistant import storage
from finance_assistant.analysis import analyze
from finance_assistant.data import CATEGORIES, INCOME_CATEGORY, parse_movements, parse_positive_cents
from finance_assistant.dashboard import monthly_overview, track_limits
from finance_assistant.insights import detect_anomalies, forecast_month, personalized_recommendations
from finance_assistant.model import CONFIDENCE_THRESHOLD, UNKNOWN, train_model
from finance_assistant.finance import filter_movements, money, parse_percent, selected_month, simulate, validate_month
from finance_assistant.conversation import answer_question
from finance_assistant.reports import monthly_excel, monthly_pdf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_mapping(MAX_CONTENT_LENGTH=2 * 1024 * 1024, DATABASE=Path(app.instance_path) / "finance.sqlite3", SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict")
    if config:
        app.config.update(config)
    if not app.config.get("SECRET_KEY"):
        secret = os.environ.get("FINANCE_SECRET_KEY")
        if not secret:
            key_path = Path(app.instance_path) / "secret.key"
            key_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as key:
                    key.write(secrets.token_hex(32))
            except FileExistsError:
                pass
            secret = key_path.read_text(encoding="utf-8").strip()
        app.config["SECRET_KEY"] = secret
    database = Path(app.config["DATABASE"])
    storage.initialize(database)
    model = train_model(DATA)

    @app.before_request
    def protect_session():
        session.setdefault("owner", secrets.token_hex(16))
        session.setdefault("csrf", secrets.token_hex(32))
        if request.method == "POST" and not hmac.compare_digest(request.form.get("csrf", "").encode(), session["csrf"].encode()):
            abort(400, description="Solicitud sin token de seguridad válido.")

    app.add_template_filter(money, "money")

    def overview_context():
        owner = session["owner"]
        limits, audit = storage.history(database, owner)
        snapshots = storage.monthly_snapshots(database, owner)
        tracking = track_limits(snapshots, limits)
        dashboard = monthly_overview(snapshots, request.args.get("month"))
        month = dashboard["month"]
        forecast = forecast_month(snapshots, month, request.args.get("cutoff"))
        goals = storage.savings_goals(database, owner)
        for goal in goals:
            goal["contribution_token"] = secrets.token_hex(16)
        return {
            "dashboard": dashboard,
            "forecast": forecast,
            "anomalies": detect_anomalies(snapshots, month),
            "personalized": personalized_recommendations(snapshots, month, tracking, audit, forecast),
            "savings_goals": goals,
            "goal_token": secrets.token_hex(16),
            "active_batches": {month: snapshot["batch"] for month, snapshot in snapshots.items()},
            "limits": tracking,
            "alerts": [limit for limit in tracking if limit["status"] in {"near", "reached", "exceeded"}],
            "audit": audit,
            "corrections": storage.correction_history(database, owner),
        }

    @app.get("/")
    def home():
        return render_template("index.html", **overview_context())

    @app.post("/analyze")
    def analyze_upload():
        demo = {"1": "movimientos_demo.csv", "followup": "movimientos_seguimiento.csv", "advanced": "movimientos_enero.csv", "balance": "movimientos_balance.csv"}.get(request.form.get("demo"))
        uploaded = request.files.get("csv")
        if not demo and not uploaded:
            flash("Seleccioná un archivo CSV o usá el ejemplo.", "error")
            return redirect(url_for("home"))
        raw = (DATA / demo).read_bytes() if demo else uploaded.read()
        try:
            movements = parse_movements(raw)
        except ValueError as error:
            flash(str(error), "error")
            return redirect(url_for("home"))
        result = analyze(model, movements)
        batch = hashlib.sha256(raw).hexdigest()
        # Se conserva un resumen local para consultar las decisiones tras recargar.
        # El CSV original no se conserva; el resumen contiene movimientos ficticios.
        summary = {key: value for key, value in result.items() if key != "classified"}
        storage.save_analysis(database, session["owner"], batch, summary)
        return redirect(url_for("show_analysis", batch=batch))

    @app.get("/analysis/<batch>")
    def show_analysis(batch):
        summary = storage.load_analysis(database, session["owner"], batch)
        if summary is None:
            abort(404)
        decision_status = storage.decisions(database, session["owner"], batch)
        overview = overview_context()
        inactive_months = [month for month in summary["months"] if overview["active_batches"].get(month) != batch]
        return render_template("analysis.html", batch=batch, result=summary, decisions=decision_status, threshold=CONFIDENCE_THRESHOLD, categories=(*CATEGORIES, UNKNOWN), inactive_months=inactive_months, **overview)

    @app.post("/analysis/<batch>/decision")
    def decision(batch):
        try:
            changed = storage.decide(database, session["owner"], batch, request.form.get("category", ""), request.form.get("decision", ""), int(request.form.get("revision", "0")))
        except storage.RevisionConflict:
            flash("El análisis cambió. Revisá la propuesta actual antes de decidir.", "error")
            return redirect(url_for("show_analysis", batch=batch))
        except LookupError:
            abort(404)
        except ValueError:
            abort(400)
        flash("Decisión registrada." if changed else "Esta propuesta ya tiene una decisión registrada.", "success")
        return redirect(url_for("show_analysis", batch=batch))

    @app.post("/analysis/<batch>/correction")
    def correction(batch):
        try:
            changed = storage.correct_category(database, session["owner"], batch, int(request.form.get("row_index", "-1")), request.form.get("category", ""), int(request.form.get("revision", "0")))
        except storage.RevisionConflict:
            flash("El análisis cambió. Revisá la categoría actual antes de corregir.", "error")
        except LookupError:
            abort(404)
        except ValueError:
            abort(400)
        else:
            flash("Categoría actualizada. Se recalcularon los gastos y recomendaciones." if changed else "La categoría ya estaba seleccionada.", "success")
        return redirect(url_for("show_analysis", batch=batch, _anchor="movimientos"))

    @app.post("/savings/goals")
    def create_goal():
        title = request.form.get("title", "").strip()
        goal_id = request.form.get("token", "")
        deadline = request.form.get("deadline", "").strip() or None
        try:
            target = parse_positive_cents(request.form.get("target", ""))
            if not 1 <= len(title) <= 80 or any(ord(char) < 32 for char in title):
                raise ValueError
            if not re.fullmatch(r"[a-f0-9]{32}", goal_id):
                raise ValueError
            if deadline:
                deadline = date.fromisoformat(deadline).isoformat()
        except ValueError:
            flash("Ingresá un nombre válido, importe positivo con hasta dos decimales y fecha válida si corresponde.", "error")
        else:
            changed = storage.create_savings_goal(database, session["owner"], goal_id, title, target, deadline)
            flash("Meta de ahorro creada." if changed else "Esta meta ya fue registrada.", "success")
        return redirect(url_for("home", _anchor="ahorros"))

    @app.post("/savings/<goal_id>/contribution")
    def contribute(goal_id):
        token = request.form.get("token", "")
        try:
            cents = parse_positive_cents(request.form.get("amount", ""))
            if not re.fullmatch(r"[a-f0-9]{32}", token):
                raise ValueError
            changed = storage.record_savings_contribution(database, session["owner"], goal_id, token, cents)
        except LookupError:
            abort(404)
        except ValueError:
            flash("Ingresá un aporte positivo con hasta dos decimales.", "error")
        else:
            flash("Aporte registrado en forma simulada." if changed else "Este aporte ya fue registrado.", "success")
        return redirect(url_for("home", _anchor="ahorros"))

    @app.get("/budgets")
    def budgets():
        owner = session["owner"]
        snapshots = storage.monthly_snapshots(database, owner)
        limits, _ = storage.history(database, owner)
        return render_template("budgets.html", budgets=track_limits(snapshots, limits), events=storage.budget_history(database, owner), categories=CATEGORIES, default_month=selected_month(snapshots) or date.today().strftime("%Y-%m"))

    @app.post("/budgets/manage")
    def budget_management():
        action = request.form.get("action", "")
        try:
            month = validate_month(request.form.get("month", ""))
            category = request.form.get("category", "")
            if action == "delete" and request.form.get("confirm") != "1":
                raise ValueError("Confirmá la eliminación del presupuesto.")
            cents = None if action == "delete" else parse_positive_cents(request.form.get("amount", ""))
            storage.manage_budget(database, session["owner"], month, category, action, cents, request.form.get("revision"))
        except storage.RevisionConflict:
            flash("Ya existe un presupuesto para esa categoría y mes o se modificó desde otra pantalla. Revisá la versión vigente.", "error")
        except LookupError:
            abort(404)
        except ValueError as error:
            flash(str(error), "error")
        else:
            flash({"create":"Presupuesto creado.", "edit":"Presupuesto actualizado.", "delete":"Presupuesto eliminado."}[action], "success")
        return redirect(url_for("budgets"))

    @app.get("/movements")
    def movements_page():
        snapshots = storage.monthly_snapshots(database, session["owner"])
        filters = {key: request.args.get(key, "") for key in ("start", "end", "category", "kind", "q", "minimum", "maximum")}
        try:
            rows = filter_movements(snapshots, filters)
        except ValueError as error:
            flash(str(error), "error")
            rows = []
        count = len(rows)
        pages = max(1, (count+49)//50)
        page = min(max(1, request.args.get("page", 1, type=int)), pages)
        return render_template("movements.html", rows=rows[(page-1)*50:page*50], filters=filters, categories=(*CATEGORIES, UNKNOWN, INCOME_CATEGORY), count=count, page=page, pages=pages, expenses=sum(row["cents"] for row in rows if row.get("kind", "egreso") == "egreso"), income=sum(row["cents"] for row in rows if row.get("kind") == "ingreso"))

    @app.get("/simulator")
    def simulator():
        snapshots = storage.monthly_snapshots(database, session["owner"])
        month = selected_month(snapshots, request.args.get("month"))
        months = sorted(snapshots, reverse=True)
        if not month:
            return render_template("simulator.html", months=months, month=None, simulation=None)
        reductions = {}
        try:
            for category in (*CATEGORIES, UNKNOWN):
                value = request.args.get(f"reduce_{category}", "0") or "0"
                reductions[category] = parse_percent(value)
        except ValueError as error:
            flash(str(error), "error")
            reductions = {}
        result = simulate(snapshots[month]["rows"], reductions)
        return render_template("simulator.html", months=months, month=month, simulation=result)

    @app.get("/assistant")
    def assistant():
        snapshots = storage.monthly_snapshots(database, session["owner"])
        month = selected_month(snapshots, request.args.get("month"))
        return render_template("assistant.html", months=sorted(snapshots, reverse=True), month=month, exchanges=storage.chat_history(database, session["owner"]), chat_token=secrets.token_hex(16))

    @app.post("/assistant")
    def ask_assistant():
        question = request.form.get("question", "").strip()
        token = request.form.get("token", "")
        if not 1 <= len(question) <= 400 or not re.fullmatch(r"[a-f0-9]{32}", token):
            flash("Ingresá una pregunta de hasta 400 caracteres.", "error")
            return redirect(url_for("assistant"))
        owner = session["owner"]
        snapshots = storage.monthly_snapshots(database, owner)
        month = selected_month(snapshots, request.form.get("month"))
        previous = storage.chat_history(database, owner)
        limits, _ = storage.history(database, owner)
        response, context = answer_question(question, snapshots, limits, storage.savings_goals(database, owner), month, previous[-1]["context"] if previous else None)
        storage.save_chat(database, owner, token, question, response, context)
        return redirect(url_for("assistant", month=month, _anchor="conversacion"))

    @app.get("/reports/<filetype>")
    def report(filetype):
        owner = session["owner"]
        snapshots = storage.monthly_snapshots(database, owner)
        month = request.args.get("month")
        if month not in snapshots or filetype not in {"pdf", "xlsx"}:
            abort(404)
        limits, _ = storage.history(database, owner)
        content = monthly_pdf(snapshots, month, limits) if filetype == "pdf" else monthly_excel(snapshots, month, limits)
        return send_file(content, mimetype="application/pdf" if filetype == "pdf" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", as_attachment=True, download_name=f"informe-financiero-{month}.{filetype}", max_age=0)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return render_template("error.html", message="El archivo supera el máximo de 2 MB."), 413

    @app.errorhandler(400)
    @app.errorhandler(404)
    def invalid(error):
        return render_template("error.html", message="Solicitud inválida." if error.code == 400 else "El recurso no está disponible en esta sesión."), error.code

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
