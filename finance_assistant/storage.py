"""Persistencia local de análisis, decisiones y límites con SQLite."""
from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .analysis import summarize_rows
from .data import CATEGORIES, is_income
from .model import UNKNOWN


class RevisionConflict(Exception):
    """El análisis cambió desde que se mostró el formulario."""


@contextmanager
def connection(path: Path):
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with connection(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS analyses (
                owner TEXT NOT NULL, batch TEXT NOT NULL, summary TEXT NOT NULL,
                PRIMARY KEY (owner, batch)
            );
            CREATE TABLE IF NOT EXISTS decisions (
                owner TEXT NOT NULL, batch TEXT NOT NULL, category TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('accepted', 'rejected')),
                proposal TEXT NOT NULL, decided_at TEXT NOT NULL,
                PRIMARY KEY (owner, batch, category),
                FOREIGN KEY (owner, batch) REFERENCES analyses(owner, batch)
            );
            CREATE TABLE IF NOT EXISTS limits (
                owner TEXT NOT NULL, month TEXT NOT NULL, category TEXT NOT NULL,
                cents INTEGER NOT NULL CHECK(cents > 0), batch TEXT, updated_at TEXT NOT NULL,
                source TEXT NOT NULL CHECK(source IN ('accepted', 'manual')), revision TEXT NOT NULL,
                PRIMARY KEY (owner, month, category),
                FOREIGN KEY (owner, batch, category) REFERENCES decisions(owner, batch, category)
            );
            CREATE TABLE IF NOT EXISTS budget_events (
                id INTEGER PRIMARY KEY, owner TEXT NOT NULL, month TEXT NOT NULL, category TEXT NOT NULL,
                action TEXT NOT NULL, old_cents INTEGER, new_cents INTEGER, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chat_exchanges (
                id INTEGER PRIMARY KEY, owner TEXT NOT NULL, token TEXT NOT NULL,
                question TEXT NOT NULL, answer TEXT NOT NULL, context TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(owner, token)
            );
            CREATE TABLE IF NOT EXISTS monthly_sources (
                owner TEXT NOT NULL, month TEXT NOT NULL, batch TEXT NOT NULL,
                PRIMARY KEY (owner, month),
                FOREIGN KEY (owner, batch) REFERENCES analyses(owner, batch)
            );
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY, owner TEXT NOT NULL, batch TEXT NOT NULL,
                row_index INTEGER NOT NULL, description TEXT NOT NULL,
                old_category TEXT NOT NULL, new_category TEXT NOT NULL, corrected_at TEXT NOT NULL,
                FOREIGN KEY (owner, batch) REFERENCES analyses(owner, batch)
            );
            CREATE TABLE IF NOT EXISTS savings_goals (
                owner TEXT NOT NULL, goal_id TEXT NOT NULL, title TEXT NOT NULL,
                target_cents INTEGER NOT NULL CHECK(target_cents > 0), deadline TEXT, created_at TEXT NOT NULL,
                PRIMARY KEY(owner, goal_id)
            );
            CREATE TABLE IF NOT EXISTS savings_contributions (
                owner TEXT NOT NULL, goal_id TEXT NOT NULL, contribution_id TEXT NOT NULL,
                cents INTEGER NOT NULL CHECK(cents > 0), recorded_at TEXT NOT NULL,
                PRIMARY KEY(owner, goal_id, contribution_id),
                FOREIGN KEY(owner, goal_id) REFERENCES savings_goals(owner, goal_id)
            );
            CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY);
        """)
        db.execute("BEGIN IMMEDIATE")
        # Amplía la tabla de presupuestos de versiones anteriores en una transacción.
        if "source" not in {row["name"] for row in db.execute("PRAGMA table_info(limits)")}:
            db.execute("ALTER TABLE limits RENAME TO previous_limits")
            db.execute("""CREATE TABLE limits (
                owner TEXT NOT NULL, month TEXT NOT NULL, category TEXT NOT NULL,
                cents INTEGER NOT NULL CHECK(cents > 0), batch TEXT, updated_at TEXT NOT NULL,
                source TEXT NOT NULL CHECK(source IN ('accepted', 'manual')), revision TEXT NOT NULL,
                PRIMARY KEY(owner, month, category),
                FOREIGN KEY(owner, batch, category) REFERENCES decisions(owner, batch, category)
            )""")
            db.execute("""INSERT INTO limits SELECT owner, month, category, cents, batch, updated_at,
                'accepted', lower(hex(randomblob(16))) FROM previous_limits""")
            db.execute("DROP TABLE previous_limits")
        # Reconstruye el historial mensual de las bases de la primera versión una única vez.
        if db.execute("INSERT OR IGNORE INTO migrations VALUES ('monthly_sources_v1')").rowcount:
            for row in db.execute("SELECT owner, batch, summary FROM analyses ORDER BY rowid"):
                _set_monthly_sources(db, row["owner"], row["batch"], json.loads(row["summary"])["months"])


def _set_monthly_sources(db, owner: str, batch: str, months: list[str]) -> None:
    db.executemany("""INSERT INTO monthly_sources VALUES (?, ?, ?)
        ON CONFLICT(owner, month) DO UPDATE SET batch=excluded.batch""", [(owner, month, batch) for month in months])


def save_analysis(path: Path, owner: str, batch: str, summary: dict) -> None:
    with connection(path) as db:
        db.execute("INSERT OR IGNORE INTO analyses VALUES (?, ?, ?)", (owner, batch, json.dumps(summary, ensure_ascii=False)))
        _set_monthly_sources(db, owner, batch, summary["months"])


def load_analysis(path: Path, owner: str, batch: str) -> dict | None:
    with connection(path) as db:
        row = db.execute("SELECT summary FROM analyses WHERE owner = ? AND batch = ?", (owner, batch)).fetchone()
        return json.loads(row["summary"]) if row else None


def decide(path: Path, owner: str, batch: str, category: str, decision: str, revision: int = 0) -> bool:
    if decision not in {"accepted", "rejected"}:
        raise ValueError("Decisión inválida")
    # Una transacción cubre la decisión y el cambio de límite. Las repeticiones son inocuas.
    with connection(path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT summary FROM analyses WHERE owner = ? AND batch = ?", (owner, batch)).fetchone()
        if row is None:
            raise LookupError("Análisis inexistente")
        summary = json.loads(row["summary"])
        if summary.get("revision", 0) != revision:
            raise RevisionConflict
        proposal = next((p for p in summary["proposals"] if p["category"] == category), None)
        if proposal is None:
            raise LookupError("Propuesta inexistente")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        change = db.execute("INSERT OR IGNORE INTO decisions VALUES (?, ?, ?, ?, ?, ?)", (owner, batch, category, decision, json.dumps(proposal, ensure_ascii=False), now))
        if change.rowcount == 0:
            return False
        if decision == "accepted":
            month = proposal["target_month"]
            previous = db.execute("SELECT cents FROM limits WHERE owner=? AND month=? AND category=?", (owner, month, category)).fetchone()
            db.execute("""INSERT INTO limits VALUES (?, ?, ?, ?, ?, ?, 'accepted', ?)
                ON CONFLICT(owner, month, category) DO UPDATE SET cents=excluded.cents,
                batch=excluded.batch, updated_at=excluded.updated_at, source=excluded.source, revision=excluded.revision""", (owner, month, category, proposal["target"], batch, now, secrets.token_hex(16)))
            _budget_event(db, owner, month, category, "accepted", previous["cents"] if previous else None, proposal["target"], now)
        return True


def decisions(path: Path, owner: str, batch: str) -> dict[str, dict]:
    with connection(path) as db:
        return {row["category"]: {"decision": row["decision"], "proposal": json.loads(row["proposal"])} for row in db.execute("SELECT category, decision, proposal FROM decisions WHERE owner=? AND batch=?", (owner, batch))}


def history(path: Path, owner: str) -> tuple[list[dict], list[dict]]:
    with connection(path) as db:
        limits = [dict(row) for row in db.execute("SELECT month, category, cents, updated_at, source, revision FROM limits WHERE owner=? ORDER BY month DESC, category", (owner,))]
        audit = [{**dict(row), "proposal": json.loads(row["proposal"])} for row in db.execute("SELECT category, decision, proposal, decided_at FROM decisions WHERE owner=? ORDER BY decided_at DESC, rowid DESC", (owner,))]
        return limits, audit


def monthly_snapshots(path: Path, owner: str) -> dict[str, dict]:
    with connection(path) as db:
        db.execute("BEGIN")
        sources = {row["month"]: row["batch"] for row in db.execute("SELECT month, batch FROM monthly_sources WHERE owner=? ORDER BY month", (owner,))}
        result = {month: {"batch": batch, "rows": []} for month, batch in sources.items()}
        records = db.execute("""SELECT batch, summary FROM analyses WHERE owner=? AND batch IN
            (SELECT DISTINCT batch FROM monthly_sources WHERE owner=?)""", (owner, owner))
        for record in records:
            for row_index, movement in enumerate(json.loads(record["summary"])["rows"]):
                month = movement["day"][:7]
                if sources.get(month) == record["batch"]:
                    result[month]["rows"].append({**movement, "row_index": row_index})
        return result


def correct_category(path: Path, owner: str, batch: str, row_index: int, category: str, revision: int) -> bool:
    if category not in (*CATEGORIES, UNKNOWN):
        raise ValueError("Categoría inválida")
    with connection(path) as db:
        db.execute("BEGIN IMMEDIATE")
        record = db.execute("SELECT summary FROM analyses WHERE owner=? AND batch=?", (owner, batch)).fetchone()
        if record is None:
            raise LookupError("Análisis inexistente")
        summary = json.loads(record["summary"])
        if summary.get("revision", 0) != revision:
            raise RevisionConflict
        rows = summary["rows"]
        if not 0 <= row_index < len(rows):
            raise LookupError("Movimiento inexistente")
        row = rows[row_index]
        if is_income(row):
            raise ValueError("La categoría de un ingreso permanece fija")
        previous = row["category"]
        if previous == category:
            return False
        row.setdefault("model_category", previous)
        row["category"] = category
        summary.update(summarize_rows(rows))
        summary["revision"] = revision + 1
        db.execute("UPDATE analyses SET summary=? WHERE owner=? AND batch=?", (json.dumps(summary, ensure_ascii=False), owner, batch))
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.execute("INSERT INTO corrections (owner, batch, row_index, description, old_category, new_category, corrected_at) VALUES (?, ?, ?, ?, ?, ?, ?)", (owner, batch, row_index, row["description"], previous, category, now))
        return True


def correction_history(path: Path, owner: str) -> list[dict]:
    with connection(path) as db:
        return [dict(row) for row in db.execute("SELECT batch, row_index, description, old_category, new_category, corrected_at FROM corrections WHERE owner=? ORDER BY id DESC", (owner,))]


def create_savings_goal(path: Path, owner: str, goal_id: str, title: str, target: int, deadline: str | None) -> bool:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connection(path) as db:
        change = db.execute("INSERT OR IGNORE INTO savings_goals VALUES (?, ?, ?, ?, ?, ?)", (owner, goal_id, title, target, deadline, now))
        return change.rowcount == 1


def record_savings_contribution(path: Path, owner: str, goal_id: str, token: str, cents: int) -> bool:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connection(path) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM savings_goals WHERE owner=? AND goal_id=?", (owner, goal_id)).fetchone() is None:
            raise LookupError("Meta inexistente")
        change = db.execute("INSERT OR IGNORE INTO savings_contributions VALUES (?, ?, ?, ?, ?)", (owner, goal_id, token, cents, now))
        return change.rowcount == 1


def savings_goals(path: Path, owner: str) -> list[dict]:
    with connection(path) as db:
        db.execute("BEGIN")
        goals = {row["goal_id"]: {**dict(row), "contributions": []} for row in db.execute("SELECT goal_id, title, target_cents, deadline FROM savings_goals WHERE owner=? ORDER BY created_at DESC, rowid DESC", (owner,))}
        for row in db.execute("SELECT goal_id, cents, recorded_at FROM savings_contributions WHERE owner=? ORDER BY recorded_at DESC, rowid DESC", (owner,)):
            goals[row["goal_id"]]["contributions"].append({"cents": row["cents"], "recorded_at": row["recorded_at"]})
        for goal in goals.values():
            saved = sum(item["cents"] for item in goal["contributions"])
            goal.update(saved=saved, remaining=max(0, goal["target_cents"] - saved), percent=100 * saved / goal["target_cents"])
        return list(goals.values())


def _budget_event(db, owner, month, category, action, old, new, now):
    db.execute("INSERT INTO budget_events (owner, month, category, action, old_cents, new_cents, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)", (owner, month, category, action, old, new, now))


def manage_budget(path: Path, owner: str, month: str, category: str, action: str, cents: int | None = None, revision: str | None = None) -> None:
    if category not in CATEGORIES or action not in {"create", "edit", "delete"} or (action != "delete" and (cents is None or cents <= 0)):
        raise ValueError("Presupuesto inválido")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connection(path) as db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT cents, revision FROM limits WHERE owner=? AND month=? AND category=?", (owner, month, category)).fetchone()
        if action == "create":
            if old:
                raise RevisionConflict
            db.execute("INSERT INTO limits VALUES (?, ?, ?, ?, NULL, ?, 'manual', ?)", (owner, month, category, cents, now, secrets.token_hex(16)))
        else:
            if old is None:
                raise LookupError("Presupuesto inexistente")
            if old["revision"] != revision:
                raise RevisionConflict
            if action == "edit":
                db.execute("UPDATE limits SET cents=?, batch=NULL, updated_at=?, source='manual', revision=? WHERE owner=? AND month=? AND category=?", (cents, now, secrets.token_hex(16), owner, month, category))
            else:
                db.execute("DELETE FROM limits WHERE owner=? AND month=? AND category=?", (owner, month, category))
        _budget_event(db, owner, month, category, action, old["cents"] if old else None, cents if action != "delete" else None, now)


def budget_history(path: Path, owner: str) -> list[dict]:
    with connection(path) as db:
        return [dict(row) for row in db.execute("SELECT month, category, action, old_cents, new_cents, created_at FROM budget_events WHERE owner=? ORDER BY id DESC", (owner,))]


def chat_history(path: Path, owner: str) -> list[dict]:
    with connection(path) as db:
        records = list(db.execute("SELECT question, answer, context FROM chat_exchanges WHERE owner=? ORDER BY id DESC LIMIT 20", (owner,)))
        return [{"question": row["question"], "answer": row["answer"], "context": json.loads(row["context"])} for row in reversed(records)]


def save_chat(path: Path, owner: str, token: str, question: str, answer: str, context: dict) -> None:
    with connection(path) as db:
        db.execute("INSERT OR IGNORE INTO chat_exchanges (owner, token, question, answer, context, created_at) VALUES (?, ?, ?, ?, ?, ?)", (owner, token, question, answer, json.dumps(context, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")))
