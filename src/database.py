"""
Storage (requirement FR-06).
  * On a laptop: a local SQLite file, using only Python's built-in sqlite3 - no server.
  * Online: PostgreSQL (Supabase) when the environment variable DATABASE_URL is set (see src/pg.py).
The SQL below is shared by both.

Tables
  users                local accounts (salted PBKDF2 password hashes, never plain text)
  profiles             programme, semester, total semester credit hours, daily study time
  subjects             each course the student takes this semester
  topics               the syllabus of each subject (typed in by the student)
  assessments          every quiz / assignment / lab / mid-term / final / project with marks
  assessment_topics    which syllabus topics each assessment covered
  study_sessions       study log: date, subject, topic, hours, self-rated understanding
  quiz_*               optional Python practice quiz
  topic_questions      multiple-choice questions per syllabus topic (AI-generated or typed in)
  topic_quiz_*         topic quiz attempts and their answers (count toward topic preparation)
  prediction_log       history of model outputs per subject
  instructor_notes     human review notes written by the instructor
"""
import hashlib
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src import config, pg

CATEGORIES = ["Quiz", "Assignment", "Lab", "Mid-term", "Project", "Presentation", "Activity", "Final exam"]
# How each category maps onto the two OULAD assessment families the models learned from.
#   tutor-marked (OULAD TMA)      -> written, teacher-graded work
#   computer-marked (OULAD CMA)   -> short checks
# Final exams are NOT model inputs (in OULAD the final exam belongs to the outcome).
CHANNEL_OF = {"Assignment": "assignment", "Lab": "assignment", "Mid-term": "assignment",
              "Project": "assignment", "Presentation": "assignment",
              "Quiz": "quiz", "Activity": "quiz", "Final exam": None}
STATUSES = ["Submitted on time", "Submitted late", "Not submitted", "Upcoming"]
IMPORTANCE = {"Low": 1, "Medium": 2, "High": 3}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, display_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('student', 'instructor')),
    password_hash TEXT NOT NULL, salt TEXT NOT NULL,
    share_with_instructor INTEGER NOT NULL DEFAULT 1, is_demo INTEGER NOT NULL DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS profiles (
    user_id INTEGER PRIMARY KEY REFERENCES users(id), program TEXT, semester INTEGER,
    semester_credit_hours REAL, daily_study_hours REAL, grade_scale TEXT, theme TEXT);
CREATE TABLE IF NOT EXISTS subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id),
    name TEXT NOT NULL, code TEXT, credit_hours REAL, start_date TEXT NOT NULL,
    weeks INTEGER DEFAULT 16, exam_date TEXT, prev_attempts INTEGER DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER REFERENCES subjects(id),
    name TEXT NOT NULL, planned_hours REAL DEFAULT 4, importance TEXT DEFAULT 'Medium', position INTEGER);
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id),
    subject_id INTEGER REFERENCES subjects(id), category TEXT NOT NULL, title TEXT NOT NULL,
    date TEXT NOT NULL, total_marks REAL NOT NULL, obtained_marks REAL, expected_pct REAL,
    status TEXT NOT NULL, created_at TEXT);
CREATE TABLE IF NOT EXISTS assessment_topics (
    assessment_id INTEGER REFERENCES assessments(id), topic_id INTEGER REFERENCES topics(id),
    PRIMARY KEY (assessment_id, topic_id));
CREATE TABLE IF NOT EXISTS study_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id),
    subject_id INTEGER REFERENCES subjects(id), topic_id INTEGER REFERENCES topics(id),
    date TEXT NOT NULL, hours REAL NOT NULL, understanding INTEGER, note TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS quiz_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT, question TEXT, options TEXT,
    answer_index INTEGER, explanation TEXT);
CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id), topic TEXT,
    n_correct INTEGER, n_questions INTEGER, score REAL, confidence INTEGER, seconds REAL, created_at TEXT);
CREATE TABLE IF NOT EXISTS quiz_answers (
    attempt_id INTEGER REFERENCES quiz_attempts(id), question_id INTEGER, chosen_index INTEGER, correct INTEGER);
CREATE TABLE IF NOT EXISTS prediction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, subject_id INTEGER, created_at TEXT,
    pass_prob REAL, future_score REAL, recon_error REAL, flagged INTEGER, readiness REAL);
CREATE TABLE IF NOT EXISTS instructor_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER REFERENCES users(id),
    instructor_id INTEGER REFERENCES users(id), note TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS topic_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id INTEGER REFERENCES topics(id), question TEXT NOT NULL,
    options TEXT NOT NULL, answer_index INTEGER NOT NULL, explanation TEXT,
    source TEXT NOT NULL DEFAULT 'ai' CHECK (source IN ('ai', 'manual')), model TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS topic_quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id),
    subject_id INTEGER REFERENCES subjects(id), topic_id INTEGER REFERENCES topics(id),
    n_correct INTEGER, n_questions INTEGER, score REAL, confidence INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS topic_quiz_answers (
    attempt_id INTEGER REFERENCES topic_quiz_attempts(id), question_id INTEGER,
    chosen_index INTEGER, correct INTEGER);
CREATE TABLE IF NOT EXISTS lectures (
    id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER REFERENCES subjects(id), user_id INTEGER,
    number INTEGER, title TEXT NOT NULL, date TEXT, file_name TEXT, file_path TEXT, file_type TEXT,
    text TEXT, text_source TEXT, taught INTEGER NOT NULL DEFAULT 0, studied INTEGER NOT NULL DEFAULT 0,
    revised INTEGER NOT NULL DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS lecture_topics (
    lecture_id INTEGER REFERENCES lectures(id), topic_id INTEGER REFERENCES topics(id),
    PRIMARY KEY (lecture_id, topic_id));
CREATE TABLE IF NOT EXISTS lecture_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, lecture_id INTEGER REFERENCES lectures(id),
    style TEXT NOT NULL, language TEXT NOT NULL, content TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('ai', 'offline', 'edited')), model TEXT, created_at TEXT,
    UNIQUE (lecture_id, style, language));
CREATE TABLE IF NOT EXISTS ai_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, feature TEXT, provider TEXT, model TEXT,
    tokens INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS clos (
    id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER REFERENCES subjects(id), code TEXT NOT NULL,
    description TEXT NOT NULL, bloom TEXT, ga TEXT, sdg TEXT, weight_pct REAL, position INTEGER);
CREATE TABLE IF NOT EXISTS clo_topics (
    clo_id INTEGER REFERENCES clos(id), topic_id INTEGER REFERENCES topics(id), PRIMARY KEY (clo_id, topic_id));
CREATE TABLE IF NOT EXISTS exams (
    id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER REFERENCES subjects(id), user_id INTEGER,
    name TEXT NOT NULL, type TEXT NOT NULL, date TEXT NOT NULL, total_marks REAL, lecture_ids TEXT NOT NULL DEFAULT '[]',
    notes TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS exam_checklist (
    id INTEGER PRIMARY KEY AUTOINCREMENT, exam_id INTEGER REFERENCES exams(id), text TEXT NOT NULL,
    auto_key TEXT, done INTEGER NOT NULL DEFAULT 0, position INTEGER, UNIQUE (exam_id, auto_key));
CREATE TABLE IF NOT EXISTS login_sessions (
    token_hash TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id), expires_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_lectures_subject ON lectures(subject_id);
CREATE INDEX IF NOT EXISTS idx_topic_questions_topic ON topic_questions(topic_id);
CREATE INDEX IF NOT EXISTS idx_topic_attempts_topic ON topic_quiz_attempts(user_id, topic_id);
"""


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today():
    return date.today().isoformat()


ID_TABLES = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \(\s*id INTEGER PRIMARY KEY", SCHEMA))


def online():
    """True when the app uses the online PostgreSQL database instead of the local SQLite file."""
    return bool(pg.url())


@contextmanager
def connect(path=None):
    if path is None and online():
        with pg.pool().connection() as raw:       # commits at the end, rolls back on an error
            yield pg.PgConnection(raw, ID_TABLES)
        return
    con = sqlite3.connect(path or config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


# Columns added after the first release: (table, column, SQL type). Added only if missing, never dropped.
NEW_COLUMNS = [("subjects", "teacher", "TEXT"),
               ("subjects", "ai_lectures", "INTEGER NOT NULL DEFAULT 1"),    # "Allow AI to read my lectures"
               ("assessments", "exam_id", "INTEGER"),                       # assessment is part of an exam
               ("topic_questions", "lecture_id", "INTEGER"),                # tags: where the question comes from
               ("topic_questions", "clo_id", "INTEGER"),
               ("topic_questions", "bloom", "TEXT"),
               ("topic_quiz_attempts", "mode", "TEXT"),                     # topic / lecture / exam
               ("topic_quiz_attempts", "quiz_group", "TEXT"),               # one mixed quiz = one group
               ("topic_quiz_attempts", "exam_id", "INTEGER")]


def _ensure_column(con, table, column, sql_type):
    if column not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")


def init_db(path=None, reset=False):
    """Create missing tables and columns. Existing data is kept (unless reset=True, used only for demos)."""
    if path is None and online():
        if reset:
            raise ValueError("The online database is never reset by the app.")
        with connect() as con:
            pg.init(con, SCHEMA, NEW_COLUMNS)
        return
    p = path or config.DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    if reset and p.exists():
        p.unlink()
    with connect(p) as con:
        con.executescript(SCHEMA)
        for table, column, sql_type in NEW_COLUMNS:
            _ensure_column(con, table, column, sql_type)


def seed_online_demo():
    """First start of the online version: fill the empty database with the demo students."""
    if not online() or not config.DEMO_SEED_PATH.exists():
        return False
    with connect() as con:
        con._raw.execute("SELECT pg_advisory_xact_lock(736202)")
        if con.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            return False
        pg.copy_from_sqlite(con, config.DEMO_SEED_PATH, SCHEMA)
    return True


def _df(con, sql, params=()):
    if isinstance(con, pg.PgConnection):
        cur = con.execute(sql, params)
        return pd.DataFrame.from_records([tuple(r) for r in cur.fetchall()], columns=[d.name for d in cur.description],
                                         coerce_float=True)
    return pd.read_sql_query(sql, con, params=params)


# ============================================================ accounts
def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100_000).hex()


def create_user(con, username, display_name, role, password, share=1, is_demo=0):
    username = username.strip().lower()
    if not username or not display_name.strip():
        raise ValueError("Username and name are required.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    if con.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
        raise ValueError("That username is already taken.")
    salt = os.urandom(16).hex()
    cur = con.execute("INSERT INTO users (username, display_name, role, password_hash, salt, "
                      "share_with_instructor, is_demo, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                      (username, display_name.strip(), role, _hash(password, salt), salt, share, is_demo, now()))
    return cur.lastrowid


def authenticate(con, username, password):
    r = con.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
    return dict(r) if r and _hash(password, r["salt"]) == r["password_hash"] else None


SESSION_DAYS = 14


def set_password(con, user_id, password):
    salt = os.urandom(16).hex()
    con.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (_hash(password, salt), salt, user_id))


def _token_hash(token):
    return hashlib.sha256(str(token).encode()).hexdigest()


def start_session(con, user_id):
    """'Stay signed in' token for the browser cookie. Only its hash is stored."""
    token = secrets.token_urlsafe(32)
    con.execute("DELETE FROM login_sessions WHERE expires_at < ?", (now(),))
    con.execute("INSERT INTO login_sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (_token_hash(token), user_id, (datetime.now() + timedelta(days=SESSION_DAYS)).strftime("%Y-%m-%d %H:%M:%S")))
    return token


def session_user(con, token):
    if not token:
        return None
    r = con.execute("SELECT user_id FROM login_sessions WHERE token_hash = ? AND expires_at > ?",
                    (_token_hash(token), now())).fetchone()
    return r[0] if r else None


def end_session(con, token):
    if token:
        con.execute("DELETE FROM login_sessions WHERE token_hash = ?", (_token_hash(token),))


def get_user(con, user_id):
    r = con.execute("SELECT id, username, display_name, role, share_with_instructor, is_demo "
                    "FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(r) if r else None


def list_users(con, role=None):
    q = "SELECT id, username, display_name, role, share_with_instructor, is_demo FROM users"
    return _df(con, q + (" WHERE role = ?" if role else "") + " ORDER BY id", (role,) if role else ())


def set_sharing(con, user_id, share):
    con.execute("UPDATE users SET share_with_instructor = ? WHERE id = ?", (int(share), user_id))


def save_profile(con, user_id, program, semester, credit_hours, daily_hours, grade_scale=None, theme=None):
    old = get_profile(con, user_id)
    scale = grade_scale if grade_scale is not None else old["grade_scale"]
    con.execute("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, program, int(semester), float(credit_hours), float(daily_hours),
                 json.dumps(scale), theme or old.get("theme") or "light"))


def set_theme(con, user_id, theme):
    p = get_profile(con, user_id)
    save_profile(con, user_id, p["program"], p["semester"], p["semester_credit_hours"],
                 p["daily_study_hours"], p["grade_scale"], theme)


def get_profile(con, user_id):
    from src.grades import DEFAULT_SCALE
    r = con.execute("SELECT * FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
    if not r:
        return {"user_id": user_id, "program": "", "semester": 1, "semester_credit_hours": 17.0,
                "daily_study_hours": 3.0, "grade_scale": DEFAULT_SCALE, "theme": "light"}
    d = dict(r)
    d["grade_scale"] = json.loads(d["grade_scale"]) if d.get("grade_scale") else DEFAULT_SCALE
    d["theme"] = d.get("theme") or "light"
    return d


# ============================================================ subjects + syllabus
def add_subject(con, user_id, name, code, credit_hours, start_date, weeks=16, exam_date=None, prev_attempts=0,
                teacher=None):
    if not name.strip():
        raise ValueError("Subject name is required.")
    if con.execute("SELECT 1 FROM subjects WHERE user_id = ? AND LOWER(TRIM(name)) = LOWER(TRIM(?))",
                   (user_id, name)).fetchone():
        raise ValueError(f"You already have a subject called '{name.strip()}'.")
    cur = con.execute("INSERT INTO subjects (user_id, name, code, credit_hours, start_date, weeks, exam_date, "
                      "prev_attempts, created_at, teacher) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (user_id, name.strip(), (code or "").strip(), float(credit_hours), str(start_date), int(weeks),
                       str(exam_date) if exam_date else None, int(prev_attempts), now(),
                       (teacher or "").strip() or None))
    return cur.lastrowid


def update_subject(con, subject_id, user_id, **f):
    allowed = {"name", "code", "credit_hours", "start_date", "weeks", "exam_date", "prev_attempts", "teacher",
               "ai_lectures"}
    f = {k: (str(v) if k in ("start_date", "exam_date") and v else v) for k, v in f.items() if k in allowed}
    if f:
        con.execute(f"UPDATE subjects SET {', '.join(k + ' = ?' for k in f)} WHERE id = ? AND user_id = ?",
                    (*f.values(), subject_id, user_id))


def delete_subject(con, subject_id, user_id):
    if not con.execute("SELECT 1 FROM subjects WHERE id = ? AND user_id = ?", (subject_id, user_id)).fetchone():
        return
    ids = [r[0] for r in con.execute("SELECT id FROM assessments WHERE subject_id = ?", (subject_id,))]
    con.executemany("DELETE FROM assessment_topics WHERE assessment_id = ?", [(i,) for i in ids])
    for t in ["assessments", "study_sessions"]:
        con.execute(f"DELETE FROM {t} WHERE subject_id = ?", (subject_id,))
    con.execute("DELETE FROM prediction_log WHERE subject_id = ?", (subject_id,))
    for (lid,) in con.execute("SELECT id FROM lectures WHERE subject_id = ?", (subject_id,)).fetchall():
        delete_lecture(con, lid)
    con.execute("DELETE FROM clo_topics WHERE clo_id IN (SELECT id FROM clos WHERE subject_id = ?)", (subject_id,))
    con.execute("DELETE FROM clos WHERE subject_id = ?", (subject_id,))
    for (eid,) in con.execute("SELECT id FROM exams WHERE subject_id = ?", (subject_id,)).fetchall():
        delete_exam(con, eid)
    for (tid,) in con.execute("SELECT id FROM topics WHERE subject_id = ?", (subject_id,)).fetchall():
        delete_topic_quiz_data(con, tid)
    con.execute("DELETE FROM topics WHERE subject_id = ?", (subject_id,))
    con.execute("DELETE FROM subjects WHERE id = ?", (subject_id,))


def get_subjects(con, user_id):
    return _df(con, "SELECT * FROM subjects WHERE user_id = ? ORDER BY id", (user_id,))


def get_subject(con, subject_id):
    r = con.execute("SELECT * FROM subjects WHERE id = ?", (subject_id,)).fetchone()
    return dict(r) if r else None


def add_topics(con, subject_id, names, planned_hours=4.0, importance="Medium"):
    """Add one topic per non-empty line; duplicates (same name) are skipped."""
    existing = {r[0].lower() for r in con.execute("SELECT name FROM topics WHERE subject_id = ?", (subject_id,))}
    pos = con.execute("SELECT COALESCE(MAX(position), 0) FROM topics WHERE subject_id = ?", (subject_id,)).fetchone()[0]
    added = 0
    for raw in names:
        name = raw.strip().lstrip("-•*0123456789.) ").strip()
        if name and name.lower() not in existing:
            pos += 1
            con.execute("INSERT INTO topics (subject_id, name, planned_hours, importance, position) VALUES (?, ?, ?, ?, ?)",
                        (subject_id, name, float(planned_hours), importance, pos))
            existing.add(name.lower())
            added += 1
    return added


def save_topics(con, subject_id, df):
    """Apply an edited topics table (id, name, planned_hours, importance); rows without id are new."""
    keep = set()
    for i, r in df.reset_index(drop=True).iterrows():
        name = str(r.get("name") or "").strip()
        if not name:
            continue
        ph = float(r.get("planned_hours") or 4)
        imp = r.get("importance") if r.get("importance") in IMPORTANCE else "Medium"
        if pd.notna(r.get("id")):
            con.execute("UPDATE topics SET name = ?, planned_hours = ?, importance = ?, position = ? "
                        "WHERE id = ? AND subject_id = ?", (name, ph, imp, i + 1, int(r["id"]), subject_id))
            keep.add(int(r["id"]))
        else:
            cur = con.execute("INSERT INTO topics (subject_id, name, planned_hours, importance, position) "
                              "VALUES (?, ?, ?, ?, ?)", (subject_id, name, ph, imp, i + 1))
            keep.add(cur.lastrowid)
    for (tid,) in con.execute("SELECT id FROM topics WHERE subject_id = ?", (subject_id,)).fetchall():
        if tid not in keep:
            con.execute("DELETE FROM assessment_topics WHERE topic_id = ?", (tid,))
            con.execute("DELETE FROM lecture_topics WHERE topic_id = ?", (tid,))
            con.execute("DELETE FROM clo_topics WHERE topic_id = ?", (tid,))
            con.execute("UPDATE study_sessions SET topic_id = NULL WHERE topic_id = ?", (tid,))
            delete_topic_quiz_data(con, tid)
            con.execute("DELETE FROM topics WHERE id = ?", (tid,))


def get_topics(con, subject_id):
    return _df(con, "SELECT * FROM topics WHERE subject_id = ? ORDER BY position, id", (subject_id,))


# ============================================================ assessments
def add_assessment(con, user_id, subject_id, category, title, on_date, total_marks, status,
                   obtained_marks=None, expected_pct=None, topic_ids=(), exam_id=None):
    if category not in CATEGORIES:
        raise ValueError(f"Type must be one of {CATEGORIES}")
    if status not in STATUSES:
        raise ValueError(f"Status must be one of {STATUSES}")
    if float(total_marks) <= 0:
        raise ValueError("Total marks must be more than 0.")
    if obtained_marks is not None and not 0 <= float(obtained_marks) <= float(total_marks):
        raise ValueError("Obtained marks must be between 0 and the total marks.")
    if status in ("Not submitted", "Upcoming"):
        obtained_marks = None
        expected_pct = expected_pct if status == "Upcoming" else None
    cur = con.execute("INSERT INTO assessments (user_id, subject_id, category, title, date, total_marks, "
                      "obtained_marks, expected_pct, status, created_at, exam_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (user_id, subject_id, category, title.strip() or category, str(on_date), float(total_marks),
                       None if obtained_marks is None else float(obtained_marks),
                       None if expected_pct is None else float(expected_pct), status, now(),
                       None if exam_id is None else int(exam_id)))
    con.executemany("INSERT OR IGNORE INTO assessment_topics VALUES (?, ?)", [(cur.lastrowid, int(t)) for t in topic_ids])
    return cur.lastrowid


def update_assessment(con, assessment_id, user_id, topic_ids=None, **f):
    allowed = {"obtained_marks", "expected_pct", "status", "title", "total_marks", "date", "category", "exam_id"}
    f = {k: v for k, v in f.items() if k in allowed}
    if f:
        con.execute(f"UPDATE assessments SET {', '.join(k + ' = ?' for k in f)} WHERE id = ? AND user_id = ?",
                    (*f.values(), assessment_id, user_id))
    if topic_ids is not None:
        con.execute("DELETE FROM assessment_topics WHERE assessment_id = ?", (assessment_id,))
        con.executemany("INSERT OR IGNORE INTO assessment_topics VALUES (?, ?)", [(assessment_id, int(t)) for t in topic_ids])


def delete_assessment(con, assessment_id, user_id):
    if con.execute("SELECT 1 FROM assessments WHERE id = ? AND user_id = ?", (assessment_id, user_id)).fetchone():
        con.execute("DELETE FROM assessment_topics WHERE assessment_id = ?", (assessment_id,))
        con.execute("DELETE FROM assessments WHERE id = ?", (assessment_id,))


def get_assessments(con, user_id, subject_id=None):
    q = "SELECT * FROM assessments WHERE user_id = ?" + (" AND subject_id = ?" if subject_id else "")
    df = _df(con, q + " ORDER BY date, id", (user_id, subject_id) if subject_id else (user_id,))
    for c in ["obtained_marks", "expected_pct", "total_marks"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["mark_pct"] = 100 * df["obtained_marks"] / df["total_marks"]
    df["used_pct"] = df["mark_pct"].fillna(df["expected_pct"].where(df["status"] != "Upcoming"))
    df["is_estimate"] = df["mark_pct"].isna() & df["used_pct"].notna()
    links = _df(con, "SELECT at.assessment_id, at.topic_id, t.name FROM assessment_topics at "
                     "JOIN topics t ON t.id = at.topic_id JOIN assessments a ON a.id = at.assessment_id "
                     "WHERE a.user_id = ?", (user_id,))
    df["topic_ids"] = df["id"].map(links.groupby("assessment_id")["topic_id"].apply(list)).apply(
        lambda v: v if isinstance(v, list) else [])
    df["topics"] = df["id"].map(links.groupby("assessment_id")["name"].apply(", ".join)).astype(object).fillna("")
    return df


# ============================================================ study log
def add_session(con, user_id, subject_id, topic_id, on_date, hours, understanding=None, note=""):
    if not 0 < float(hours) <= 16:
        raise ValueError("Hours must be between 0 and 16.")
    con.execute("INSERT INTO study_sessions (user_id, subject_id, topic_id, date, hours, understanding, note, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, subject_id, topic_id, str(on_date), float(hours), understanding, note.strip(), now()))


def delete_session(con, session_id, user_id):
    con.execute("DELETE FROM study_sessions WHERE id = ? AND user_id = ?", (session_id, user_id))


def get_sessions(con, user_id, subject_id=None):
    q = ("SELECT s.*, t.name AS topic, sub.name AS subject FROM study_sessions s "
         "LEFT JOIN topics t ON t.id = s.topic_id JOIN subjects sub ON sub.id = s.subject_id WHERE s.user_id = ?")
    q += " AND s.subject_id = ?" if subject_id else ""
    return _df(con, q + " ORDER BY s.date, s.id", (user_id, subject_id) if subject_id else (user_id,))


# ============================================================ model inputs
def week_of(subject, on_date):
    start = pd.Timestamp(subject["start_date"])
    return int(max(0, (pd.Timestamp(on_date) - start).days) // 7)


def items_for_model(subject, assessments):
    """
    A subject's assessments -> the item format used by src.features.items_to_weekly.
    Only past work counts (no Upcoming), final exams are excluded, weeks after the
    10-week window are folded into the last week of the window.
    """
    cols = ["row", "channel", "week", "submitted", "late", "mark"]
    a = assessments[(assessments["status"] != "Upcoming") & assessments["category"].map(CHANNEL_OF).notna()]
    if a.empty:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame({
        "row": 0, "channel": a["category"].map(CHANNEL_OF),
        "week": a["date"].map(lambda d: week_of(subject, d)),
        "submitted": (a["status"] != "Not submitted").astype(int),
        "late": (a["status"] == "Submitted late").astype(int),
        "mark": a["used_pct"]})[cols]


def static_inputs(subject, profile, typical_registration):
    """
    The three enrolment inputs the models were trained with.
    OULAD 'studied_credits' (UK credits, 60 = half-time year) is approximated as
    4 x the student's semester credit hours (15 credit hours ~ 60 OU credits).
    Registration timing is not collected, so the training average is used (neutral).
    """
    return {"num_of_prev_attempts": float(subject.get("prev_attempts") or 0),
            "studied_credits": 4.0 * float(profile.get("semester_credit_hours") or 15),
            "date_registration": float(typical_registration)}


def weekly_for_subject(subject, assessments):
    from src.features import items_to_weekly
    w = items_to_weekly(items_for_model(subject, assessments), 1)[0]
    df = pd.DataFrame(w, columns=config.WEEKLY_FEATURES)
    df.insert(0, "week", range(config.CUTOFF_WEEKS))
    return df


# ============================================================ practice quiz
def load_questions(con, questions):
    con.execute("DELETE FROM quiz_questions")
    con.executemany("INSERT INTO quiz_questions (topic, question, options, answer_index, explanation) VALUES (?, ?, ?, ?, ?)",
                    [(t, q, json.dumps(o), a, e) for t, q, o, a, e in questions])


def get_questions(con, topic):
    rows = con.execute("SELECT * FROM quiz_questions WHERE topic = ? ORDER BY id", (topic,)).fetchall()
    return [{**dict(r), "options": json.loads(r["options"])} for r in rows]


def save_attempt(con, user_id, topic, answers, created_at=None, confidence=None, seconds=None):
    n_ok = sum(int(c) for _, _, c in answers)
    cur = con.execute("INSERT INTO quiz_attempts (user_id, topic, n_correct, n_questions, score, confidence, "
                      "seconds, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                      (user_id, topic, n_ok, len(answers), n_ok / len(answers), confidence, seconds, created_at or now()))
    con.executemany("INSERT INTO quiz_answers VALUES (?, ?, ?, ?)", [(cur.lastrowid, q, ch, int(c)) for q, ch, c in answers])
    return cur.lastrowid


def get_attempts(con, user_id=None):
    if user_id is None:
        return _df(con, "SELECT * FROM quiz_attempts ORDER BY created_at")
    return _df(con, "SELECT * FROM quiz_attempts WHERE user_id = ? ORDER BY created_at", (user_id,))


# ============================================================ topic quiz (syllabus questions)
def _norm(text):
    """Lower-case and collapse spaces, used to spot repeated questions."""
    return " ".join(str(text or "").lower().split())


def check_question(question, options, answer_index, explanation=""):
    """Raise ValueError unless this is a usable multiple-choice question (4 distinct options)."""
    if not str(question or "").strip():
        raise ValueError("The question text is empty.")
    opts = [str(o or "").strip() for o in options]
    if len(opts) != 4 or any(not o for o in opts):
        raise ValueError("A question needs exactly 4 non-empty options.")
    if len({_norm(o) for o in opts}) != 4:
        raise ValueError("The 4 options must all be different.")
    if int(answer_index) not in range(4):
        raise ValueError("The correct answer must be option 1-4.")
    return str(question).strip(), opts, int(answer_index), str(explanation or "").strip()


def add_topic_questions(con, topic_id, items, source="ai", model=None, lecture_id=None, clo_id=None, bloom=None):
    """
    Store questions for one topic. items: dicts with question, options, answer_index, explanation.
    Invalid items and repeats of questions the topic already has are skipped. Returns how many were added.
    """
    seen = {_norm(r[0]) for r in con.execute("SELECT question FROM topic_questions WHERE topic_id = ?", (topic_id,))}
    added = 0
    for it in items:
        try:
            q, opts, ans, expl = check_question(it.get("question"), it.get("options") or [], it.get("answer_index", -1),
                                                it.get("explanation"))
        except (ValueError, TypeError):
            continue
        if _norm(q) in seen:
            continue
        con.execute("INSERT INTO topic_questions (topic_id, question, options, answer_index, explanation, source, model, "
                    "created_at, lecture_id, clo_id, bloom) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (int(topic_id), q, json.dumps(opts), ans, expl, source, model, now(),
                     None if lecture_id is None else int(lecture_id), None if clo_id is None else int(clo_id), bloom))
        seen.add(_norm(q))
        added += 1
    return added


def get_topic_questions(con, topic_id):
    rows = con.execute("SELECT * FROM topic_questions WHERE topic_id = ? ORDER BY id", (int(topic_id),)).fetchall()
    return [{**dict(r), "options": json.loads(r["options"])} for r in rows]


def update_topic_question(con, question_id, question, options, answer_index, explanation=""):
    """Edit a question by hand; it then counts as 'manual' (checked by a person)."""
    q, opts, ans, expl = check_question(question, options, answer_index, explanation)
    con.execute("UPDATE topic_questions SET question = ?, options = ?, answer_index = ?, explanation = ?, "
                "source = 'manual' WHERE id = ?", (q, json.dumps(opts), ans, expl, int(question_id)))


def delete_topic_question(con, question_id):
    con.execute("DELETE FROM topic_questions WHERE id = ?", (int(question_id),))


def get_subject_questions(con, subject_id, topic_ids=None):
    """Every question of a subject (optionally only some topics), with topic_id and tags."""
    rows = con.execute("SELECT q.* FROM topic_questions q JOIN topics t ON t.id = q.topic_id WHERE t.subject_id = ? "
                       "ORDER BY q.id", (int(subject_id),)).fetchall()
    keep = None if topic_ids is None else {int(t) for t in topic_ids}
    return [{**dict(r), "options": json.loads(r["options"])} for r in rows if keep is None or r["topic_id"] in keep]


def topic_question_counts(con, subject_id):
    """{topic_id: number of questions} for every topic of a subject (0 if none)."""
    rows = con.execute("SELECT t.id, COUNT(q.id) FROM topics t LEFT JOIN topic_questions q ON q.topic_id = t.id "
                       "WHERE t.subject_id = ? GROUP BY t.id", (int(subject_id),)).fetchall()
    return {r[0]: r[1] for r in rows}


def save_topic_quiz_attempt(con, user_id, subject_id, topic_id, answers, confidence=None, created_at=None,
                            mode="topic", quiz_group=None, exam_id=None):
    """answers: list of (question_id, chosen_index, correct). Returns the attempt id."""
    if not answers:
        raise ValueError("A quiz attempt needs at least one answer.")
    n_ok = sum(int(bool(c)) for _, _, c in answers)
    cur = con.execute("INSERT INTO topic_quiz_attempts (user_id, subject_id, topic_id, n_correct, n_questions, score, "
                      "confidence, created_at, mode, quiz_group, exam_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (user_id, subject_id, topic_id, n_ok, len(answers), n_ok / len(answers), confidence,
                       created_at or now(), mode, quiz_group, exam_id))
    con.executemany("INSERT INTO topic_quiz_answers VALUES (?, ?, ?, ?)",
                    [(cur.lastrowid, q, ch, int(bool(c))) for q, ch, c in answers])
    return cur.lastrowid


def get_topic_quiz_attempts(con, user_id, subject_id=None):
    q = ("SELECT a.*, t.name AS topic FROM topic_quiz_attempts a LEFT JOIN topics t ON t.id = a.topic_id "
         "WHERE a.user_id = ?")
    q += " AND a.subject_id = ?" if subject_id else ""
    return _df(con, q + " ORDER BY a.created_at, a.id", (user_id, subject_id) if subject_id else (user_id,))


def save_mixed_quiz(con, user_id, subject_id, answers, question_topic, mode, confidence=None, exam_id=None):
    """
    A quiz over several topics is stored as one attempt per topic (same quiz_group), so every topic's
    preparation uses its own share of the answers (the existing rule). Returns the group id.
    """
    group = f"{mode}-{datetime.now():%Y%m%d%H%M%S%f}"
    by_topic = {}
    for qid, ch, ok in answers:
        by_topic.setdefault(int(question_topic[qid]), []).append((qid, ch, ok))
    for tid, ans in by_topic.items():
        save_topic_quiz_attempt(con, user_id, subject_id, tid, ans, confidence, mode=mode, quiz_group=group,
                                exam_id=exam_id)
    return group


def get_quiz_answers(con, user_id, subject_id):
    """Every answer given in the subject's quizzes: attempt, topic, question, correct, mode, date."""
    return _df(con, "SELECT a.id AS attempt_id, a.topic_id, a.mode, a.quiz_group, a.created_at, x.question_id, "
                    "x.correct FROM topic_quiz_attempts a JOIN topic_quiz_answers x ON x.attempt_id = a.id "
                    "WHERE a.user_id = ? AND a.subject_id = ? ORDER BY a.created_at", (user_id, subject_id))


def delete_topic_quiz_data(con, topic_id):
    """Remove a topic's questions, quiz attempts and answers (used when the topic or its subject is deleted)."""
    ids = [r[0] for r in con.execute("SELECT id FROM topic_quiz_attempts WHERE topic_id = ?", (topic_id,))]
    con.executemany("DELETE FROM topic_quiz_answers WHERE attempt_id = ?", [(i,) for i in ids])
    con.execute("DELETE FROM topic_quiz_attempts WHERE topic_id = ?", (topic_id,))
    con.execute("DELETE FROM topic_questions WHERE topic_id = ?", (topic_id,))


# ============================================================ predictions + notes
def log_prediction(con, user_id, subject_id, pred, readiness):
    vals = (round(pred["pass_prob"], 4), round(pred["future_score"], 2), round(pred["recon_error"], 4),
            round(readiness, 2))
    last = con.execute("SELECT pass_prob, future_score, recon_error, readiness FROM prediction_log "
                       "WHERE user_id = ? AND subject_id = ? ORDER BY id DESC LIMIT 1", (user_id, subject_id)).fetchone()
    if last and tuple(last) == vals:
        return
    con.execute("INSERT INTO prediction_log (user_id, subject_id, created_at, pass_prob, future_score, recon_error, "
                "flagged, readiness) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, subject_id, now(), vals[0], vals[1], vals[2], int(pred["flagged"]), vals[3]))


def get_prediction_log(con, user_id, subject_id):
    return _df(con, "SELECT * FROM prediction_log WHERE user_id = ? AND subject_id = ? ORDER BY id",
               (user_id, subject_id))


def add_note(con, student_id, instructor_id, note, status):
    con.execute("INSERT INTO instructor_notes (student_id, instructor_id, note, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (student_id, instructor_id, note.strip(), status, now()))


def get_notes(con, student_id=None):
    q = "SELECT n.*, u.display_name AS instructor FROM instructor_notes n JOIN users u ON u.id = n.instructor_id"
    if student_id is None:
        return _df(con, q + " ORDER BY n.id DESC")
    return _df(con, q + " WHERE n.student_id = ? ORDER BY n.id DESC", (student_id,))


__all__ = ["np"]


# ============================================================ lectures (phase 2)
def next_lecture_number(con, subject_id):
    return int(con.execute("SELECT COALESCE(MAX(number), 0) FROM lectures WHERE subject_id = ?",
                           (subject_id,)).fetchone()[0]) + 1


def add_lecture(con, user_id, subject_id, number, title, on_date, file_name, file_path, file_type, text,
                text_source="file"):
    cur = con.execute(
        "INSERT INTO lectures (subject_id, user_id, number, title, date, file_name, file_path, file_type, text, "
        "text_source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (subject_id, user_id, int(number), title.strip() or f"Lecture {number}", on_date, file_name,
         str(file_path) if file_path else None, file_type, text or "", text_source, now()))
    return cur.lastrowid


def get_lectures(con, subject_id):
    return _df(con, "SELECT * FROM lectures WHERE subject_id = ? ORDER BY number, id", (subject_id,))


def get_lecture(con, lecture_id):
    r = con.execute("SELECT * FROM lectures WHERE id = ?", (lecture_id,)).fetchone()
    return dict(r) if r else None


def update_lecture(con, lecture_id, **f):
    allowed = {"number", "title", "date", "text", "text_source", "taught", "studied", "revised"}
    f = {k: v for k, v in f.items() if k in allowed}
    if f:
        con.execute(f"UPDATE lectures SET {', '.join(k + ' = ?' for k in f)} WHERE id = ?", (*f.values(), lecture_id))


def delete_lecture(con, lecture_id):
    """Remove a lecture, its notes and topic links (the topics themselves stay in the syllabus).
    Returns the stored file path so the caller can delete the file."""
    r = con.execute("SELECT file_path FROM lectures WHERE id = ?", (lecture_id,)).fetchone()
    con.execute("DELETE FROM lecture_notes WHERE lecture_id = ?", (lecture_id,))
    con.execute("DELETE FROM lecture_topics WHERE lecture_id = ?", (lecture_id,))
    con.execute("UPDATE topic_questions SET lecture_id = NULL WHERE lecture_id = ?", (lecture_id,))
    for eid, ids in con.execute("SELECT id, lecture_ids FROM exams WHERE lecture_ids LIKE ?", (f"%{lecture_id}%",)).fetchall():
        keep = [i for i in json.loads(ids or "[]") if i != lecture_id]
        con.execute("UPDATE exams SET lecture_ids = ? WHERE id = ?", (json.dumps(keep), eid))
    con.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))
    return r[0] if r else None


def get_lecture_topics(con, subject_id):
    """lecture_id, topic_id, topic name for every link in the subject."""
    return _df(con, "SELECT lt.lecture_id, lt.topic_id, t.name FROM lecture_topics lt "
                    "JOIN topics t ON t.id = lt.topic_id JOIN lectures l ON l.id = lt.lecture_id "
                    "WHERE l.subject_id = ? ORDER BY t.position, t.id", (subject_id,))


def set_lecture_topics(con, lecture_id, topic_ids):
    con.execute("DELETE FROM lecture_topics WHERE lecture_id = ?", (lecture_id,))
    con.executemany("INSERT OR IGNORE INTO lecture_topics (lecture_id, topic_id) VALUES (?, ?)",
                    [(lecture_id, int(t)) for t in topic_ids])


def save_lecture_topics(con, subject_id, lecture_id, names):
    """Link topic names to a lecture. A name that matches a syllabus topic (case and spaces ignored) is linked
    to it; a new name is added to the syllabus first. Returns (number added to the syllabus, number linked)."""
    existing = {_norm(r[1]): r[0] for r in con.execute("SELECT id, name FROM topics WHERE subject_id = ?",
                                                        (subject_id,))}
    added, ids = 0, []
    for raw in names:
        name = " ".join(str(raw or "").split()).strip(" -:;.")
        if not name:
            continue
        key = _norm(name)
        if key not in existing:
            add_topics(con, subject_id, [name])
            existing[key] = con.execute("SELECT id FROM topics WHERE subject_id = ? AND lower(name) = lower(?)",
                                        (subject_id, name)).fetchone()[0]
            added += 1
        if existing[key] not in ids:
            ids.append(existing[key])
    con.executemany("INSERT OR IGNORE INTO lecture_topics (lecture_id, topic_id) VALUES (?, ?)",
                    [(lecture_id, t) for t in ids])
    return added, len(ids)


def save_lecture_notes(con, lecture_id, style, language, content, source, model=None):
    con.execute("INSERT INTO lecture_notes (lecture_id, style, language, content, source, model, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (lecture_id, style, language) DO UPDATE SET "
                "content = excluded.content, source = excluded.source, model = excluded.model, "
                "created_at = excluded.created_at", (lecture_id, style, language, content, source, model, now()))


def get_lecture_notes(con, lecture_id=None, subject_id=None):
    if lecture_id is not None:
        return _df(con, "SELECT * FROM lecture_notes WHERE lecture_id = ? ORDER BY created_at DESC", (lecture_id,))
    return _df(con, "SELECT n.*, l.number, l.title FROM lecture_notes n JOIN lectures l ON l.id = n.lecture_id "
                    "WHERE l.subject_id = ? ORDER BY l.number, n.created_at DESC", (subject_id,))


def log_ai_usage(con, user_id, feature, provider, model, tokens):
    con.execute("INSERT INTO ai_usage (user_id, feature, provider, model, tokens, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, feature, provider, model, int(tokens or 0), now()))


def ai_usage_today(con, user_id):
    """Requests and tokens used today by this student (all features), per model."""
    return _df(con, "SELECT model, COUNT(*) AS requests, SUM(tokens) AS tokens FROM ai_usage "
                    "WHERE user_id = ? AND substr(created_at, 1, 10) = ? GROUP BY model", (user_id, today()))


# ============================================================ CLOs (phase 3)
def _clean_float(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def save_clos(con, subject_id, df):
    """Apply an edited CLO table (id, code, description, bloom, ga, sdg, weight_pct); rows without id are new,
    rows that disappeared are deleted with their topic links. Rows without a description are ignored."""
    keep = set()
    for i, r in df.reset_index(drop=True).iterrows():
        desc = str(r.get("description") or "").strip()
        if not desc or desc.lower() == "nan":
            continue
        code = str(r.get("code") or "").strip() or f"CLO{i + 1}"
        vals = (code, desc, *(str(r.get(k)).strip() if r.get(k) not in (None, "") and str(r.get(k)) not in ("nan", "None")
                               else None for k in ("bloom", "ga", "sdg")), _clean_float(r.get("weight_pct")), i + 1)
        if pd.notna(r.get("id")) and r.get("id") not in ("", None):
            con.execute("UPDATE clos SET code = ?, description = ?, bloom = ?, ga = ?, sdg = ?, weight_pct = ?, "
                        "position = ? WHERE id = ? AND subject_id = ?", (*vals, int(r["id"]), subject_id))
            keep.add(int(r["id"]))
        else:
            cur = con.execute("INSERT INTO clos (subject_id, code, description, bloom, ga, sdg, weight_pct, position) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (subject_id, *vals))
            keep.add(cur.lastrowid)
    for (cid,) in con.execute("SELECT id FROM clos WHERE subject_id = ?", (subject_id,)).fetchall():
        if cid not in keep:
            con.execute("DELETE FROM clo_topics WHERE clo_id = ?", (cid,))
            con.execute("DELETE FROM clos WHERE id = ?", (cid,))


def get_clos(con, subject_id):
    return _df(con, "SELECT * FROM clos WHERE subject_id = ? ORDER BY position, id", (subject_id,))


def get_clo_topics(con, subject_id):
    return _df(con, "SELECT ct.clo_id, ct.topic_id, t.name FROM clo_topics ct JOIN clos c ON c.id = ct.clo_id "
                    "JOIN topics t ON t.id = ct.topic_id WHERE c.subject_id = ?", (subject_id,))


def set_clo_topics(con, clo_id, topic_ids):
    con.execute("DELETE FROM clo_topics WHERE clo_id = ?", (clo_id,))
    con.executemany("INSERT OR IGNORE INTO clo_topics (clo_id, topic_id) VALUES (?, ?)",
                    [(clo_id, int(t)) for t in topic_ids])


# ============================================================ exams
EXAM_TYPES = ["Quiz", "Mid-term", "Final", "Other"]


def _exam_fields(name, exam_type, on_date, total_marks, lecture_ids):
    if not str(name or "").strip():
        raise ValueError("Give the exam a name.")
    if exam_type not in EXAM_TYPES:
        raise ValueError(f"Type must be one of {EXAM_TYPES}")
    if total_marks is not None and float(total_marks) <= 0:
        raise ValueError("Total marks must be more than 0.")
    return (str(name).strip(), exam_type, str(on_date), None if total_marks is None else float(total_marks),
            json.dumps(sorted({int(i) for i in lecture_ids or []})))


def add_exam(con, user_id, subject_id, name, exam_type, on_date, total_marks=None, lecture_ids=(), notes=""):
    f = _exam_fields(name, exam_type, on_date, total_marks, lecture_ids)
    cur = con.execute("INSERT INTO exams (subject_id, user_id, name, type, date, total_marks, lecture_ids, notes, "
                      "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (int(subject_id), user_id, *f, notes or "", now()))
    return cur.lastrowid


def update_exam(con, exam_id, name, exam_type, on_date, total_marks=None, lecture_ids=(), notes=""):
    f = _exam_fields(name, exam_type, on_date, total_marks, lecture_ids)
    con.execute("UPDATE exams SET name = ?, type = ?, date = ?, total_marks = ?, lecture_ids = ?, notes = ? WHERE id = ?",
                (*f, notes or "", int(exam_id)))


def delete_exam(con, exam_id):
    con.execute("DELETE FROM exam_checklist WHERE exam_id = ?", (int(exam_id),))
    con.execute("UPDATE assessments SET exam_id = NULL WHERE exam_id = ?", (int(exam_id),))
    con.execute("UPDATE topic_quiz_attempts SET exam_id = NULL WHERE exam_id = ?", (int(exam_id),))
    con.execute("DELETE FROM exams WHERE id = ?", (int(exam_id),))


def get_exams(con, subject_id=None, user_id=None):
    if subject_id is not None:
        df = _df(con, "SELECT * FROM exams WHERE subject_id = ? ORDER BY date, id", (int(subject_id),))
    else:
        df = _df(con, "SELECT * FROM exams WHERE user_id = ? ORDER BY date, id", (user_id,))
    df["lecture_ids"] = df["lecture_ids"].map(lambda v: json.loads(v or "[]")) if len(df) else []
    return df


def get_exam(con, exam_id):
    df = _df(con, "SELECT * FROM exams WHERE id = ?", (int(exam_id),))
    if df.empty:
        return None
    r = df.iloc[0].to_dict()
    r["lecture_ids"] = json.loads(r["lecture_ids"] or "[]")
    return r


def sync_checklist(con, exam_id, items):
    """Add suggested items (auto_key, text) that are missing; drop suggested ones that no longer apply."""
    keys = [k for k, _ in items]
    old = {r[0] for r in con.execute("SELECT auto_key FROM exam_checklist WHERE exam_id = ? AND auto_key IS NOT NULL",
                                     (int(exam_id),))}
    for pos, (k, text) in enumerate(items):
        if k in old:
            con.execute("UPDATE exam_checklist SET text = ?, position = ? WHERE exam_id = ? AND auto_key = ?",
                        (text, pos, int(exam_id), k))
        else:
            con.execute("INSERT INTO exam_checklist (exam_id, text, auto_key, done, position) VALUES (?, ?, ?, 0, ?)",
                        (int(exam_id), text, k, pos))
    for k in old - set(keys):
        if not k.startswith("topic:"):          # a fixed weak topic disappears only if it was not ticked
            con.execute("DELETE FROM exam_checklist WHERE exam_id = ? AND auto_key = ?", (int(exam_id), k))
        else:
            con.execute("DELETE FROM exam_checklist WHERE exam_id = ? AND auto_key = ? AND done = 0", (int(exam_id), k))
            con.execute("UPDATE exam_checklist SET position = 1000 WHERE exam_id = ? AND auto_key = ?", (int(exam_id), k))


def add_checklist_item(con, exam_id, text):
    if not str(text or "").strip():
        raise ValueError("Write the checklist item first.")
    con.execute("INSERT INTO exam_checklist (exam_id, text, auto_key, done, position) VALUES (?, ?, NULL, 0, 9999)",
                (int(exam_id), str(text).strip()))


def get_checklist(con, exam_id):
    return _df(con, "SELECT * FROM exam_checklist WHERE exam_id = ? ORDER BY auto_key IS NULL, position, id",
               (int(exam_id),))


def set_checklist_done(con, item_id, done):
    con.execute("UPDATE exam_checklist SET done = ? WHERE id = ?", (int(bool(done)), int(item_id)))


def delete_checklist_item(con, item_id):
    con.execute("DELETE FROM exam_checklist WHERE id = ? AND auto_key IS NULL", (int(item_id),))
