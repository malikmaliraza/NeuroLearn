"""
Subject workspace checks (phase 1): several subjects per student, teacher column, safe upgrades.
Run:  python -m pytest -q
"""
import sqlite3

import pytest

from src import config, database as db


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as c:
        yield c


def test_old_database_gets_teacher_column_and_keeps_data(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)          # a database from before the teacher column existed
    old.executescript("""
        CREATE TABLE subjects (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, name TEXT NOT NULL, code TEXT,
            credit_hours REAL, start_date TEXT NOT NULL, weeks INTEGER DEFAULT 16, exam_date TEXT,
            prev_attempts INTEGER DEFAULT 0, created_at TEXT);
        INSERT INTO subjects (user_id, name, code, credit_hours, start_date) VALUES (1, 'NLP', 'CS-1', 3, '2026-09-01');""")
    old.commit()
    old.close()
    monkeypatch.setattr(config, "DB_PATH", path)
    db.init_db()
    db.init_db()                         # running twice (every app start) is safe
    with db.connect() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(subjects)")}
        assert "teacher" in cols
        assert db.get_subjects(c, 1)["name"].tolist() == ["NLP"]


def test_many_subjects_with_teacher_and_no_duplicates(con):
    uid = db.create_user(con, "sara", "Sara", "student", "secret1")
    for name in ["Artificial Neural Networks", "NLP", "Operating Systems"]:
        db.add_subject(con, uid, name, "", 3, "2026-09-01", teacher="Dr. Khan")
    subs = db.get_subjects(con, uid)
    assert len(subs) == 3 and set(subs["teacher"]) == {"Dr. Khan"}
    with pytest.raises(ValueError):
        db.add_subject(con, uid, "  nlp ", "", 3, "2026-09-01")         # same name, any case/spaces
    other = db.create_user(con, "ali2", "Ali", "student", "secret1")
    db.add_subject(con, other, "NLP", "", 3, "2026-09-01")              # another student may use the name
    sid = int(subs["id"].iloc[0])
    db.update_subject(con, sid, uid, teacher="Dr. Ahmed")
    assert db.get_subject(con, sid)["teacher"] == "Dr. Ahmed"
