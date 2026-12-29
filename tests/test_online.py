"""Checks for the online version: SQL translation, sign-in tokens, demo seed."""
import sqlite3

import pytest

from src import config, database as db, pg


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as c:
        yield c


def test_translate():
    assert pg.translate("SELECT 1 FROM t WHERE a LIKE '%x' AND b = ?") == "SELECT 1 FROM t WHERE a LIKE '%%x' AND b = %s"
    assert pg.translate("INSERT OR IGNORE INTO t VALUES (?)").endswith("ON CONFLICT DO NOTHING")
    assert "ON CONFLICT (user_id) DO UPDATE" in pg.translate("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?, ?, ?, ?, ?)")
    assert "REAL" not in pg.translate_schema(db.SCHEMA) and "AUTOINCREMENT" not in pg.translate_schema(db.SCHEMA)


def test_replace_columns_match_schema(tmp_path):
    p = tmp_path / "s.db"
    with sqlite3.connect(p) as c:
        c.executescript(db.SCHEMA)
        assert [r[1] for r in c.execute("PRAGMA table_info(profiles)")] == pg._REPLACE_COLUMNS["profiles"]


def test_stay_signed_in(con):
    uid = db.create_user(con, "sara", "Sara", "student", "secret1")
    token = db.start_session(con, uid)
    assert db.session_user(con, token) == uid
    assert db.session_user(con, "wrong") is None and db.session_user(con, None) is None
    assert con.execute("SELECT 1 FROM login_sessions WHERE token_hash = ?", (token,)).fetchone() is None   # only a hash
    con.execute("UPDATE login_sessions SET expires_at = '2000-01-01 00:00:00'")
    assert db.session_user(con, token) is None
    token = db.start_session(con, uid)
    db.end_session(con, token)
    assert db.session_user(con, token) is None


def test_new_password_replaces_old(con):
    uid = db.create_user(con, "sara", "Sara", "student", "secret1")
    db.set_password(con, uid, "another-one")
    assert db.authenticate(con, "sara", "secret1") is None and db.authenticate(con, "sara", "another-one")["id"] == uid


def test_demo_seed_has_no_real_people():
    with sqlite3.connect(f"file:{config.DEMO_SEED_PATH}?mode=ro", uri=True) as c:
        assert c.execute("SELECT COUNT(*) FROM users WHERE is_demo = 0").fetchone()[0] == 0


def test_seed_online(monkeypatch):
    if not db.online():
        pytest.skip("needs PostgreSQL")
    db.init_db()
    assert db.seed_online_demo() is True and db.seed_online_demo() is False
    with db.connect() as c:
        u = db.authenticate(c, "student01", "demo123")
        subs = db.get_subjects(c, u["id"])
        assert len(subs) == 3 and len(db.get_assessments(c, u["id"])) > 0
        new = db.create_user(c, "new", "New", "student", "secret1")      # ids continue after the copied ones
        assert new > 13
        rls = c.execute("SELECT COUNT(*) FROM pg_tables WHERE schemaname = 'public' AND NOT rowsecurity").fetchone()[0]
        assert rls == 0
