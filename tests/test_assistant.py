from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from openpyxl import load_workbook

from app import DATA, create_app
from finance_assistant import storage
from finance_assistant.analysis import analyze
from finance_assistant.data import parse_movements
from finance_assistant.dashboard import monthly_overview, track_limits, cashflow
from finance_assistant.finance import simulate, filter_movements
from finance_assistant.conversation import answer_question
from decimal import Decimal
from finance_assistant.insights import detect_anomalies, forecast_month, personalized_recommendations
from finance_assistant.model import UNKNOWN, classify, evaluate, train_model


class ModelAndAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_model(DATA)

    def test_reserved_merchants_and_accuracy(self):
        result = evaluate(self.model, DATA)
        self.assertGreaterEqual(result["accuracy"], .80)
        self.assertGreaterEqual(result["macro_f1"], .80)
        self.assertGreaterEqual(result["coverage"], .80)

    def test_unknown_description_abstains(self):
        self.assertEqual(classify(self.model, ["XYZQK"])[0][0], UNKNOWN)

    def test_demo_totals_and_explanations(self):
        result = analyze(self.model, parse_movements((DATA / "movimientos_demo.csv").read_bytes()))
        self.assertEqual(len(result["classified"]), 48)
        self.assertEqual(result["total"], 91100000)
        delivery = next(item for item in result["proposals"] if item["category"] == "Delivery")
        self.assertEqual(delivery["previous"], 6000000)
        self.assertEqual(delivery["current"], 9600000)
        self.assertEqual(delivery["growth"], 60.0)
        self.assertEqual(delivery["target"], 7680000)
        self.assertEqual(delivery["savings"], 1920000)
        self.assertEqual(delivery["target_month"], "2026-12")
        self.assertEqual({p["category"] for p in result["proposals"]}, {"Delivery", "Ocio"})
        leisure = next(p for p in result["proposals"] if p["category"] == "Ocio")
        self.assertEqual(leisure["target"], 4480000)
        for proposal in result["proposals"]:
            self.assertLess(proposal["target"], proposal["current"])
            self.assertEqual(proposal["savings"], proposal["current"] - proposal["target"])
        self.assertTrue(0 <= delivery["confidence"] <= 1)

    def test_one_month_has_no_proposals(self):
        result = analyze(self.model, parse_movements(b"fecha,descripcion,importe\n2026-11-01,Pizza delivery,10000\n"))
        self.assertEqual(result["proposals"], [])

    def test_non_consecutive_months_have_no_proposals(self):
        raw = b"fecha,descripcion,importe\n2026-09-01,Pizza delivery La Plaza,10000\n2026-11-01,Pizza delivery La Plaza,30000\n"
        self.assertEqual(analyze(self.model, parse_movements(raw))["proposals"], [])

    def test_new_category_without_baseline_has_no_proposal(self):
        raw = b"fecha,descripcion,importe\n2026-10-01,Factura electricidad hogar,10000\n2026-11-01,Pizza delivery La Plaza,30000\n"
        self.assertEqual(analyze(self.model, parse_movements(raw))["proposals"], [])

    def test_amounts_are_exact_cents(self):
        item = parse_movements(b"fecha,descripcion,importe\n2026-11-01,Cafe,10.27\n")[0]
        self.assertEqual(item.cents, 1027)

    def test_invalid_input(self):
        for row in (b"bad,Cafe,100", b"2026-11-31,Cafe,100", b"2026-11-01,Cafe,-2", b"2026-11-01,Cafe,NaN", b"2026-11-01,Cafe,5.123", b"2026-11-01,,100", b"2026-11-01,Cafe", b"2026-11-01,Cafe,1,2", b"2026-11-01,Cafe,0"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_movements(b"fecha,descripcion,importe\n" + row)
        with self.assertRaises(ValueError):
            parse_movements(b"date,amount\n2026-11-01,100")
        with self.assertRaises(ValueError):
            parse_movements(b"fecha,descripcion,importe\n")


    def test_anomaly_model_uses_past_and_detects_january_example(self):
        snapshots = {}
        for name in ("movimientos_demo.csv", "movimientos_seguimiento.csv", "movimientos_enero.csv"):
            result = analyze(self.model, parse_movements((DATA / name).read_bytes()))
            for month in result["months"]:
                snapshots[month] = {"rows": [row for row in result["rows"] if row["day"][:7] == month], "batch": name}
        self.assertEqual(detect_anomalies(snapshots, "2026-10")["eligible"], 0)
        december = detect_anomalies(snapshots, "2026-12")
        self.assertEqual(december["eligible"], 24)
        self.assertEqual(december["flags"], [])
        january = detect_anomalies(snapshots, "2027-01")
        self.assertEqual(january["reference_count"], 72)
        self.assertEqual(january["eligible"], 25)
        self.assertEqual(len(january["flags"]), 1)
        self.assertEqual(january["flags"][0]["cents"], 15000000)
        self.assertEqual(january["flags"][0]["method"], "Isolation Forest")
        self.assertLess(january["flags"][0]["score"], 0)

    def test_forecast_cutoff_and_insufficient_data(self):
        result = analyze(self.model, parse_movements((DATA / "movimientos_seguimiento.csv").read_bytes()))
        snapshots = {"2026-12": {"rows": result["rows"], "batch": "demo"}}
        projected = forecast_month(snapshots, "2026-12")
        self.assertEqual(projected["cutoff"], "2026-12-18")
        self.assertEqual(projected["observed"], 43700000)
        self.assertGreater(projected["projected"], projected["observed"])
        self.assertEqual(projected["projected"], sum(r["projected"] for r in projected["categories"]))
        self.assertEqual(forecast_month(snapshots, "2026-12", "2026-12-01")["cutoff"], "2026-12-18")
        closed = forecast_month(snapshots, "2026-12", "2026-12-31")
        self.assertTrue(closed["complete"])
        self.assertEqual(closed["projected"], closed["observed"])
        snapshots["2026-12"]["rows"] = result["rows"][:1]
        self.assertFalse(forecast_month(snapshots, "2026-12")["available"])
        self.assertFalse(forecast_month({}, None)["available"])


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "test.sqlite3"
        self.app = create_app({"TESTING": True, "SECRET_KEY": "test-key", "DATABASE": self.db})
        self.client = self.app.test_client()
        self.client.get("/")
        with self.client.session_transaction() as session:
            self.csrf = session["csrf"]
            self.owner = session["owner"]
        self.batch = hashlib.sha256((DATA / "movimientos_demo.csv").read_bytes()).hexdigest()
        self.url = f"/analysis/{self.batch}"

    def submit_demo(self):
        response = self.client.post("/analyze", data={"csrf": self.csrf, "demo": "1"}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Reducir el gasto de delivery", response.data)
        return response

    def decide(self, category, value):
        return self.client.post(self.url + "/decision", data={"csrf": self.csrf, "category": category, "decision": value}, follow_redirects=True)

    def test_end_to_end_and_idempotency(self):
        self.submit_demo()
        self.assertEqual(storage.history(self.db, self.owner), ([], []))
        result = self.decide("Delivery", "accepted")
        self.assertEqual(result.status_code, 200)
        self.assertIn("Límite guardado".encode(), result.data)
        self.decide("Delivery", "accepted")
        self.decide("Delivery", "rejected")
        self.decide("Ocio", "rejected")
        goals, audit = storage.history(self.db, self.owner)
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0]["cents"], 7680000)
        self.assertEqual({item["decision"] for item in audit}, {"accepted", "rejected"})
        self.assertEqual(len(audit), 2)
        # Al recargar persisten el análisis y las decisiones.
        self.assertIn("Límite guardado".encode(), self.client.get(self.url).data)

    def test_cross_session_and_forged_request(self):
        self.submit_demo()
        other = self.app.test_client()
        other.get("/")
        self.assertEqual(other.get(self.url).status_code, 404)
        with other.session_transaction() as session:
            other_csrf = session["csrf"]
        self.assertEqual(other.post(self.url + "/decision", data={"csrf": other_csrf, "category": "Delivery", "decision": "accepted"}).status_code, 404)
        self.assertEqual(self.client.post(self.url + "/decision", data={"category": "Delivery", "decision": "accepted"}).status_code, 400)
        self.assertEqual(self.decide("Supermercado", "accepted").status_code, 404)
        self.assertEqual(self.decide("Delivery", "arbitrary").status_code, 400)
        self.assertEqual(storage.history(self.db, self.owner), ([], []))

    def test_amount_cannot_be_overridden(self):
        self.submit_demo()
        self.client.post(self.url + "/decision", data={"csrf": self.csrf, "category": "Delivery", "decision": "accepted", "target": "999999999"})
        self.assertEqual(storage.history(self.db, self.owner)[0][0]["cents"], 7680000)

    def test_bad_upload_and_escaping(self):
        response = self.client.post("/analyze", data={"csrf": self.csrf, "csv": (io.BytesIO(b"broken"), "bad.csv")}, follow_redirects=True)
        self.assertIn(b"debe tener exactamente", response.data)
        raw = b"fecha,descripcion,importe\n2026-10-01,<script>alert(1)</script>,1\n"
        response = self.client.post("/analyze", data={"csrf": self.csrf, "csv": (io.BytesIO(raw), "data.csv")}, follow_redirects=True)
        self.assertNotIn(b"<script>alert(1)</script>", response.data)
        self.assertIn(b"&lt;script&gt;", response.data)


    def test_followup_alerts_dashboard_and_snapshot_replacement(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        self.decide("Ocio", "accepted")
        goals, _ = storage.history(self.db, self.owner)
        tracking = track_limits(storage.monthly_snapshots(self.db, self.owner), goals)
        self.assertTrue(all(item["status"] == "no-data" for item in tracking))
        followup = self.client.post("/analyze", data={"csrf": self.csrf, "demo": "followup"}, follow_redirects=True)
        self.assertEqual(followup.status_code, 200)
        self.assertIn("Cerca del límite".encode(), followup.data)
        self.assertIn("Límite superado".encode(), followup.data)
        snapshots = storage.monthly_snapshots(self.db, self.owner)
        self.assertEqual(sorted(snapshots), ["2026-10", "2026-11", "2026-12"])
        dashboard = monthly_overview(snapshots, "2026-10")
        self.assertEqual(dashboard["total"], 42600000)
        self.assertEqual(dashboard["count"], 24)
        tracking = {item["category"]: item for item in track_limits(snapshots, goals)}
        self.assertEqual(tracking["Delivery"]["spent"], 6500000)
        self.assertEqual(tracking["Delivery"]["remaining"], 1180000)
        self.assertEqual(tracking["Ocio"]["remaining"], -720000)
        self.assertIn('value="2026-10" selected'.encode(), self.client.get("/?month=2026-10").data)
        # Repetir un archivo conserva los totales en vez de sumar filas duplicadas.
        self.client.post("/analyze", data={"csrf": self.csrf, "demo": "followup"})
        self.assertEqual(monthly_overview(storage.monthly_snapshots(self.db, self.owner))["count"], 24)
        # Un CSV actualizado reemplaza diciembre y mantiene octubre/noviembre.
        raw = b"fecha,descripcion,importe\n2026-12-15,Pizza delivery La Plaza,76800\n"
        self.client.post("/analyze", data={"csrf": self.csrf, "csv": (io.BytesIO(raw), "nuevo.csv")})
        snapshots = storage.monthly_snapshots(self.db, self.owner)
        self.assertEqual(monthly_overview(snapshots)["count"], 1)
        self.assertEqual(monthly_overview(snapshots, "2026-11")["count"], 24)
        tracking = {item["category"]: item for item in track_limits(snapshots, goals)}
        self.assertEqual(tracking["Delivery"]["status"], "reached")
        self.assertEqual(tracking["Ocio"]["spent"], 0)

    def test_correction_recalculates_and_preserves_approved_limit(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        response = self.client.post(self.url + "/correction", data={"csrf": self.csrf, "revision": 0, "row_index": 0, "category": "Ocio"}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Manual", response.data)
        summary = storage.load_analysis(self.db, self.owner, self.batch)
        self.assertEqual(summary["revision"], 1)
        self.assertEqual(summary["corrected_count"], 1)
        self.assertEqual(summary["rows"][0]["category"], "Ocio")
        self.assertEqual(summary["rows"][0]["model_category"], "Delivery")
        self.assertEqual(summary["total"], 91100000)
        delivery = next(item for item in summary["proposals"] if item["category"] == "Delivery")
        self.assertEqual(delivery["previous"], 4500000)
        goals, audit = storage.history(self.db, self.owner)
        self.assertEqual(goals[0]["cents"], 7680000)
        self.assertEqual(audit[0]["proposal"]["previous"], 6000000)
        dashboard = monthly_overview(storage.monthly_snapshots(self.db, self.owner), "2026-10")
        self.assertEqual(dashboard["corrected_count"], 1)
        self.assertEqual(len(storage.correction_history(self.db, self.owner)), 1)
        # Una solicitud de la revisión anterior se rechaza y no altera el estado.
        stale = self.client.post(self.url + "/correction", data={"csrf": self.csrf, "revision": 0, "row_index": 1, "category": "Salud"}, follow_redirects=True)
        self.assertIn("El análisis cambió".encode(), stale.data)
        self.assertEqual(len(storage.correction_history(self.db, self.owner)), 1)
        self.client.post(self.url + "/correction", data={"csrf": self.csrf, "revision": 1, "row_index": 0, "category": "Delivery"})
        self.assertEqual(storage.load_analysis(self.db, self.owner, self.batch)["corrected_count"], 0)
        self.assertEqual(len(storage.correction_history(self.db, self.owner)), 2)
        self.submit_demo()
        self.assertEqual(storage.load_analysis(self.db, self.owner, self.batch)["revision"], 2)

    def test_correcting_followup_updates_alerts_and_rejects_invalid_requests(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        self.client.post("/analyze", data={"csrf": self.csrf, "demo": "followup"})
        batch = hashlib.sha256((DATA / "movimientos_seguimiento.csv").read_bytes()).hexdigest()
        url = f"/analysis/{batch}/correction"
        data = {"csrf": self.csrf, "revision": 0, "row_index": 0, "category": "Ocio"}
        self.assertEqual(self.client.post(url, data={**data, "category": "invalida"}).status_code, 400)
        self.assertEqual(self.client.post(url, data={**data, "row_index": -1}).status_code, 404)
        self.assertEqual(self.client.post(url, data={**data, "csrf": "incorrecto"}).status_code, 400)
        other = self.app.test_client()
        other.get("/")
        with other.session_transaction() as session:
            other_csrf = session["csrf"]
        self.assertEqual(other.post(url, data={**data, "csrf": other_csrf}).status_code, 404)
        self.client.post(url, data=data)
        goal = track_limits(storage.monthly_snapshots(self.db, self.owner), storage.history(self.db, self.owner)[0])[0]
        self.assertEqual(goal["spent"], 4875000)
        self.assertEqual(goal["status"], "ok")
        self.assertNotIn("Cerca del límite".encode(), self.client.get("/").data)

    def test_correction_blocks_stale_recommendation_decisions(self):
        self.submit_demo()
        self.client.post(self.url + "/correction", data={"csrf": self.csrf, "revision": 0, "row_index": 24, "category": "Ocio"})
        response = self.decide("Delivery", "accepted")
        self.assertIn("El análisis cambió".encode(), response.data)
        self.assertEqual(storage.history(self.db, self.owner), ([], []))
        response = self.client.post(self.url + "/decision", data={"csrf": self.csrf, "revision": 1, "category": "Delivery", "decision": "accepted"}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(storage.history(self.db, self.owner)[0][0]["cents"], 6000000)

    def test_legacy_analysis_migration(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        with storage.connection(self.db) as db:
            import json
            row = db.execute("SELECT summary FROM analyses WHERE owner=? AND batch=?", (self.owner, self.batch)).fetchone()
            summary = json.loads(row["summary"])
            summary.pop("revision")
            summary.pop("corrected_count")
            for item in summary["rows"]:
                item.pop("model_category")
            db.execute("UPDATE analyses SET summary=? WHERE owner=? AND batch=?", (json.dumps(summary), self.owner, self.batch))
            db.execute("DROP TABLE monthly_sources")
            db.execute("DROP TABLE corrections")
            db.execute("DROP TABLE migrations")
        storage.initialize(self.db)
        self.assertEqual(sorted(storage.monthly_snapshots(self.db, self.owner)), ["2026-10", "2026-11"])
        self.assertEqual(storage.history(self.db, self.owner)[0][0]["cents"], 7680000)
        self.assertEqual(self.client.get(self.url).status_code, 200)
        self.client.post(self.url + "/correction", data={"csrf": self.csrf, "revision": 0, "row_index": 0, "category": "Ocio"})
        storage.initialize(self.db)
        self.assertEqual(storage.load_analysis(self.db, self.owner, self.batch)["corrected_count"], 1)



    def test_predictive_and_personalized_sections(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        self.decide("Ocio", "rejected")
        response = self.client.post("/analyze", data={"csrf": self.csrf, "demo": "followup"}, follow_redirects=True)
        self.assertIn("Proyección al cierre del mes".encode(), response.data)
        self.assertIn("Revisar el presupuesto aprobado".encode(), response.data)
        self.assertIn("Respetar tu preferencia de presupuesto".encode(), response.data)
        snapshots = storage.monthly_snapshots(self.db, self.owner)
        goals, audit = storage.history(self.db, self.owner)
        tracking = track_limits(snapshots, goals)
        predictions = personalized_recommendations(snapshots, "2026-12", tracking, audit, forecast_month(snapshots, "2026-12"))
        by_category = {item["category"]: item for item in predictions}
        self.assertEqual(by_category["Delivery"]["kind"], "budget")
        self.assertEqual(by_category["Ocio"]["kind"], "preference")
        self.assertEqual(len(storage.history(self.db, self.owner)[0]), 1)
        response = self.client.post("/analyze", data={"csrf": self.csrf, "demo": "advanced"}, follow_redirects=True)
        self.assertIn("1 detectado".encode(), response.data)
        self.assertIn("11,5 veces".encode(), response.data)
        response = self.client.get("/?month=2026-12&cutoff=2026-12-31")
        self.assertIn("Total observado al cierre".encode(), response.data)

    def test_savings_goal_progress_and_repeated_requests(self):
        goal_id = "a" * 32
        form = {"csrf": self.csrf, "token": goal_id, "title": "Fondo de emergencia", "target": "100000.00", "deadline": "2027-06-30"}
        for _ in range(2):
            response = self.client.post("/savings/goals", data=form, follow_redirects=True)
            self.assertEqual(response.status_code, 200)
        self.assertEqual(len(storage.savings_goals(self.db, self.owner)), 1)
        path = f"/savings/{goal_id}/contribution"
        contribution = {"csrf": self.csrf, "token": "b" * 32, "amount": "25000.50"}
        for _ in range(2):
            response = self.client.post(path, data=contribution, follow_redirects=True)
            self.assertEqual(response.status_code, 200)
        goal = storage.savings_goals(self.db, self.owner)[0]
        self.assertEqual(goal["saved"], 2500050)
        self.assertEqual(goal["remaining"], 7499950)
        self.assertEqual(len(goal["contributions"]), 1)
        self.client.post(path, data={**contribution, "token": "c" * 32, "amount": "75000.00"})
        goal = storage.savings_goals(self.db, self.owner)[0]
        self.assertEqual(goal["saved"], 10000050)
        self.assertEqual(goal["remaining"], 0)
        self.assertIn("Meta alcanzada".encode(), self.client.get("/").data)

    def test_savings_validation_and_session_isolation(self):
        form = {"csrf": self.csrf, "token": "d" * 32, "title": "Viaje", "target": "50000", "deadline": ""}
        for value in ("-1", "NaN", "123.456", "0"):
            self.client.post("/savings/goals", data={**form, "target": value})
        self.client.post("/savings/goals", data={**form, "deadline": "2027-02-30"})
        self.assertEqual(storage.savings_goals(self.db, self.owner), [])
        self.client.post("/savings/goals", data=form)
        goal_id = storage.savings_goals(self.db, self.owner)[0]["goal_id"]
        path = f"/savings/{goal_id}/contribution"
        self.assertEqual(self.client.post(path, data={"amount": "1000"}).status_code, 400)
        self.client.post(path, data={"csrf": self.csrf, "token": "e" * 32, "amount": "-1"})
        other = self.app.test_client()
        other.get("/")
        with other.session_transaction() as session:
            other_csrf, other_owner = session["csrf"], session["owner"]
        self.assertEqual(other.post(path, data={"csrf": other_csrf, "token": "e" * 32, "amount": "1000"}).status_code, 404)
        self.assertEqual(storage.savings_goals(self.db, other_owner), [])
        self.assertEqual(storage.savings_goals(self.db, self.owner)[0]["saved"], 0)


    def import_balance(self):
        response = self.client.post("/analyze", data={"csrf": self.csrf, "demo": "balance"}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"650.000,00", response.data)
        self.assertIn(b"230.000,00", response.data)
        return hashlib.sha256((DATA / "movimientos_balance.csv").read_bytes()).hexdigest()

    def test_mixed_movements_balance_and_legacy_compatibility(self):
        self.submit_demo()
        old = monthly_overview(storage.monthly_snapshots(self.db, self.owner), "2026-11")
        self.assertIsNone(old["cashflow"]["income"])
        batch = self.import_balance()
        snapshots = storage.monthly_snapshots(self.db, self.owner)
        dashboard = monthly_overview(snapshots, "2027-02")
        self.assertEqual(dashboard["cashflow"]["income"], 65000000)
        self.assertEqual(dashboard["total"], 42000000)
        self.assertEqual(dashboard["cashflow"]["balance"], 23000000)
        self.assertEqual(dashboard["count"], 26)
        self.assertEqual(len(dashboard["distribution"]), 6)
        self.assertEqual(forecast_month(snapshots, "2027-02")["observed"], 42000000)
        self.assertEqual(storage.load_analysis(self.db, self.owner, batch)["rows"][0]["confidence"], None)
        self.assertEqual(self.client.post(f"/analysis/{batch}/correction", data={"csrf": self.csrf, "revision":0,"row_index":0,"category":"Ocio"}).status_code, 400)
        with self.assertRaises(ValueError):
            parse_movements(b"fecha,descripcion,importe,tipo\n2027-02-01,Sueldo,100,transferencia\n")

    def test_income_only_keeps_expense_forecast_and_dashboard_safe(self):
        raw = b"fecha,descripcion,importe,tipo\n2027-03-01,Sueldo,10000,ingreso\n"
        self.client.post("/analyze", data={"csrf": self.csrf, "csv": (io.BytesIO(raw), "ingresos.csv")}, follow_redirects=True)
        snapshots = storage.monthly_snapshots(self.db, self.owner)
        dashboard = monthly_overview(snapshots)
        self.assertEqual(dashboard["total"], 0)
        self.assertEqual(dashboard["cashflow"]["balance"], 1000000)
        self.assertEqual(dashboard["distribution"], [])
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_manual_budget_management_and_stale_deletion(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        form = {"csrf": self.csrf, "month": "2026-12", "category": "Delivery", "action": "edit", "amount": "70000"}
        original = storage.history(self.db, self.owner)[0][0]
        response = self.client.post("/budgets/manage", data={**form, "revision": original["revision"]}, follow_redirects=True)
        self.assertIn("Presupuesto actualizado".encode(), response.data)
        updated = storage.history(self.db, self.owner)[0][0]
        self.assertEqual(updated["cents"], 7000000)
        self.assertEqual(updated["source"], "manual")
        self.client.post("/budgets/manage", data={**form, "action": "delete", "revision": original["revision"], "confirm": "1"})
        self.assertEqual(len(storage.history(self.db, self.owner)[0]), 1)
        self.client.post("/budgets/manage", data={**form, "action": "delete", "revision": updated["revision"]})
        self.assertEqual(len(storage.history(self.db, self.owner)[0]), 1)
        self.client.post("/budgets/manage", data={**form, "action": "delete", "revision": updated["revision"], "confirm": "1"})
        goals, audit = storage.history(self.db, self.owner)
        self.assertEqual(goals, [])
        self.assertEqual(audit[0]["proposal"]["target"], 7680000)
        self.client.post("/budgets/manage", data={**form, "action": "create"})
        self.assertEqual(storage.history(self.db, self.owner)[0][0]["source"], "manual")
        self.assertEqual([event["action"] for event in storage.budget_history(self.db, self.owner)], ["create", "delete", "edit", "accepted"])
        other = self.app.test_client()
        other.get("/")
        with other.session_transaction() as session:
            other_csrf = session["csrf"]
        self.assertEqual(other.post("/budgets/manage", data={**form, "csrf": other_csrf, "action":"delete", "revision": updated["revision"], "confirm":"1"}).status_code, 404)

    def test_filter_simulation_and_conversation(self):
        self.submit_demo()
        self.import_balance()
        snapshots = storage.monthly_snapshots(self.db, self.owner)
        self.assertEqual(len(filter_movements(snapshots,{"kind":"ingreso","q":"sueldo"})), 1)
        rows = filter_movements(snapshots, {"category":"Delivery", "start":"2027-02-01","end":"2027-02-28","minimum":"19000"})
        self.assertEqual(len(rows), 4)
        self.assertEqual(self.client.get("/movements?kind=ingreso&minimum=1").status_code, 200)
        self.assertEqual(self.client.get("/movements?page=2").status_code, 200)
        result = simulate(snapshots["2027-02"]["rows"], {"Delivery":Decimal(20), "Ocio":Decimal(10)})
        self.assertEqual(result["saved"], 1950000)
        self.assertEqual(result["balance_after"], 24950000)
        self.assertIn(b"249.500,00", self.client.get("/simulator?month=2027-02&reduce_Delivery=20&reduce_Ocio=10").data)
        self.assertEqual(monthly_overview(snapshots, "2027-02")["total"], 42000000)
        questions = [("¿Cuánto gasté en delivery y cuánto ahorraría si lo reduzco un 20 %?", "16.000,00"), ("¿Y en noviembre?", "19.200,00")]
        for index, (question, expected) in enumerate(questions):
            response = self.client.post("/assistant", data={"csrf": self.csrf,"token": str(index+1)*32,"question":question,"month":"2027-02"}, follow_redirects=True)
            self.assertEqual(response.status_code, 200)
            self.assertIn(expected.encode(), response.data)
        self.assertEqual(len(storage.chat_history(self.db, self.owner)), 2)
        response = self.client.post("/assistant", data={"csrf": self.csrf,"token":"3"*32,"question":"¿Cuál es mi balance en febrero?","month":"2027-02"}, follow_redirects=True)
        self.assertIn(b"230.000,00", response.data)
        response = self.client.post("/assistant", data={"csrf": self.csrf,"token":"4"*32,"question":"Elimina mi presupuesto","month":"2027-02"}, follow_redirects=True)
        self.assertIn(b"Puedo consultar y simular", response.data)
        self.assertEqual(storage.history(self.db, self.owner)[0], [])

    def test_monthly_reports_pdf_excel_and_session_isolation(self):
        self.import_balance()
        pdf = self.client.get("/reports/pdf?month=2027-02")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        self.assertIn("informe-financiero-2027-02.pdf", pdf.headers["Content-Disposition"])
        workbook = load_workbook(io.BytesIO(self.client.get("/reports/xlsx?month=2027-02").data))
        self.assertEqual(workbook.sheetnames, ["Resumen", "Movimientos", "Presupuestos"])
        self.assertEqual(workbook["Resumen"]["B2"].value, 650000)
        self.assertEqual(workbook["Resumen"]["B4"].value, 230000)
        self.assertEqual(workbook["Movimientos"].max_row, 27)
        other = self.app.test_client()
        self.assertEqual(other.get("/reports/pdf?month=2027-02").status_code, 404)
        self.assertEqual(self.client.get("/reports/xlsx?month=2025-01").status_code, 404)
        raw = b"fecha,descripcion,importe,tipo\n2027-03-01,=1+1,10,egreso\n"
        self.client.post("/analyze", data={"csrf":self.csrf,"csv":(io.BytesIO(raw),"formula.csv")})
        workbook = load_workbook(io.BytesIO(self.client.get("/reports/xlsx?month=2027-03").data))
        self.assertEqual(workbook["Movimientos"]["B2"].data_type, "s")

    def test_existing_budget_schema_migrates(self):
        self.submit_demo()
        self.decide("Delivery", "accepted")
        with storage.connection(self.db) as db:
            db.execute("ALTER TABLE limits RENAME TO new_limits")
            db.execute("CREATE TABLE limits (owner TEXT NOT NULL,batch TEXT NOT NULL,month TEXT NOT NULL,category TEXT NOT NULL,cents INTEGER NOT NULL,updated_at TEXT NOT NULL,PRIMARY KEY(owner,month,category))")
            db.execute("INSERT INTO limits SELECT owner,batch,month,category,cents,updated_at FROM new_limits")
            db.execute("DROP TABLE new_limits")
        storage.initialize(self.db)
        limit = storage.history(self.db,self.owner)[0][0]
        self.assertEqual(limit["cents"],7680000)
        self.assertEqual(limit["source"],"accepted")
        self.assertTrue(limit["revision"])


if __name__ == "__main__":
    unittest.main()
