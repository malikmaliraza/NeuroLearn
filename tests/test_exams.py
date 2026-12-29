"""
Exam prep: scope from lectures, readiness inside the scope, the plan until the exam, checklist, mixed quizzes,
per-CLO results, lecture-grounded question prompts and the exam tables.
Run:  python -m pytest -q
"""
import random
import sqlite3
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import config, database as db, exams as ex, question_gen as qg
from src.report import CSS
from src.preparation import topic_status

TOPICS = pd.DataFrame({"id": [1, 2, 3, 4], "name": ["Loops", "Functions", "Deadlock", "Paging"],
                       "planned_hours": [4.0] * 4, "importance": ["Medium", "Medium", "High", "Low"],
                       "position": [1, 2, 3, 4]})
LECTURES = pd.DataFrame({"id": [10, 11, 12], "number": [1, 2, 3], "title": ["Basics", "Deadlocks", "Memory"],
                         "taught": [1, 1, 0], "studied": [1, 0, 0], "revised": [0, 0, 0]})
LT = pd.DataFrame({"lecture_id": [10, 10, 11, 12], "topic_id": [1, 2, 3, 4]})
NO_S = pd.DataFrame(columns=["topic_id", "date", "hours", "understanding"])
NO_A = pd.DataFrame(columns=["date", "mark_pct", "topic_ids"])
CLOS = pd.DataFrame({"id": [1, 2], "code": ["CLO1", "CLO2"], "description": ["Apply loops", "Analyze deadlock"],
                     "bloom": ["C3", "C4"], "ga": None, "sdg": None, "weight_pct": [40.0, 60.0]})
CT = pd.DataFrame({"clo_id": [1, 1, 2], "topic_id": [1, 2, 3]})


def status(cover=None):
    return topic_status(TOPICS, NO_S, NO_A, lecture_cover=cover or {})


def test_scope_from_lecture_range_and_exceptions():
    ids = ex.lecture_range(LECTURES, 1, 2)
    assert ids == [10, 11]
    assert ex.exam_topic_ids(ids, LT, TOPICS["id"]) == [1, 2, 3]
    assert ex.exam_topic_ids([10, 12], LT, TOPICS["id"]) == [1, 2, 4]            # lecture 2 left out by hand
    assert ex.exam_topic_ids([], LT, TOPICS["id"]) == [1, 2, 3, 4]               # no lectures chosen: everything
    assert ex.lecture_ids_of({"lecture_ids": "[11, 10]"}) == [11, 10]


def test_readiness_only_counts_the_exams_topics():
    s = status({1: 0.8, 2: 0.8})                                                 # lecture 1 revised
    assert ex.exam_readiness(s, [1, 2]) == pytest.approx(0.8)
    assert ex.exam_readiness(s, [3, 4]) == pytest.approx(0)
    cl = ex.scope_clos(s, CLOS, CT, [1, 2])
    assert cl["code"].tolist() == ["CLO1"]                                       # CLO2 has no topic in this exam
    assert ex.exam_readiness(s, [1, 2], cl) == pytest.approx(0.8)
    cl = ex.scope_clos(s, CLOS, CT, [1, 2, 3])
    assert ex.exam_readiness(s, [1, 2, 3], cl) == pytest.approx(0.4 * 0.8 + 0.6 * 0)
    rows = ex.lecture_table(LECTURES, [10, 11], LT, s)
    assert rows[["number", "ready", "n_topics", "studied"]].values.tolist() == [[1, 2, 2, True], [2, 0, 1, False]]


def test_exam_plan_is_limited_to_scope_and_weighted_by_clo():
    s = status()
    w = ex.topic_clo_weight(CLOS, CT)
    assert w == {1: 40.0, 2: 40.0, 3: 60.0}
    today = date(2026, 3, 1)
    pri = ex.exam_priorities(s, [1, 2, 3], w, today + timedelta(days=5), "PF")
    assert set(pri["topic_id"]) == {1, 2, 3}
    p = pri.set_index("topic_id")["priority"]
    assert p[1] == pytest.approx(1 * 2 / 3 * 1.4, abs=1e-3) and p[3] == pytest.approx(1 * 3 / 3 * 1.6, abs=1e-3)
    assert pri["topic_id"].iloc[0] == 3                                         # weakest, heaviest CLO first
    plan = ex.plan_until_exam(pri, 2.0, today + timedelta(days=5), today=today)
    assert len(plan) == 5 and plan[0]["date"] == pd.Timestamp(today)
    topics = {t["topic"] for d in plan for t in d["tasks"] if t["subject"]}
    assert topics <= {"Loops", "Functions", "Deadlock"} and "Paging" not in topics
    assert all(sum(t["hours"] for t in d["tasks"]) <= 2.0 for d in plan)
    assert ex.plan_until_exam(pri, 2.0, today, today=today) == []                # exam today: nothing to plan
    assert len(ex.plan_until_exam(pri, 2.0, today + timedelta(days=400), today=today)) == ex.MAX_PLAN_DAYS


def test_checklist_suggestions():
    s = status({1: 0.8, 2: 0.8})
    lrows = ex.lecture_table(LECTURES, [10, 11], LT, s).to_dict("records")
    keys = [k for k, _ in ex.default_checklist(lrows, s, [1, 2, 3])]
    assert keys == ["lec:10", "lec:11", "topic:3", "quiz:exam", "sheet"]


def test_mixed_quiz_prefers_weak_topics():
    qs = [{"id": 100 * t + i, "topic_id": t} for t in (1, 2) for i in range(20)]
    counts = {1: 0, 2: 0}
    rng = random.Random(1)
    for _ in range(200):
        for qid in ex.pick_mixed(qs, {1: 1.0, 2: 0.0}, 10, rng):
            counts[qid // 100] += 1
    assert counts[2] > 2 * counts[1]                                             # weight 3 vs 1
    few = ex.pick_mixed([{"id": 1, "topic_id": 1}, {"id": 2, "topic_id": 2}], {}, 10, random.Random(0))
    assert sorted(few) == [1, 2]                                                 # never repeats a question
    res = ex.clo_results([(1, True), (2, False), (3, True)], {1: 1, 2: 3, 3: 2}, CLOS, CT).set_index("code")
    assert res.loc["CLO1", "score"] == 1.0 and res.loc["CLO1", "n"] == 2 and res.loc["CLO2", "score"] == 0.0


def test_question_prompt_uses_lecture_and_bloom_level():
    m = qg.build_messages("OS", "Deadlock", ["Paging"], [], 5, lecture_text="## Deadlock\n- four conditions",
                          bloom="C4", clo_text="CLO2: Analyze deadlock")[1]["content"]
    assert "four conditions" in m and "C4 (analyse)" in m and "CLO2: Analyze deadlock" in m
    assert "mix the difficulty" not in m
    plain = qg.build_messages("OS", "Deadlock")[1]["content"]
    assert "mix the difficulty" in plain and "Lecture material" not in plain
    assert "design" in qg.bloom_rule("c6") and qg.bloom_rule("P2") == qg.BLOOM_RULES["C3"] and qg.bloom_rule("") is None
    seen = []

    def factory(p):
        def create(**kw):
            seen.append(kw["messages"][1]["content"])
            item = '{"question": "Q%d?", "options": ["a", "b", "c", "d"], "answer_index": 0, "explanation": "e."}'
            body = "[" + ",".join(item % i for i in range(5)) + "]"
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    P = qg.Provider("Groq", "https://g.invalid", "openai/gpt-oss-120b", "k")
    items, _ = qg.generate("OS", "Deadlock", n=5, provider_list=[P], client_factory=factory,
                           lecture_text="Banker's algorithm text", bloom="C6")
    assert len(items) == 5 and "Banker's algorithm text" in seen[0] and "C6 (create" in seen[0]


def test_topic_context_picks_matching_lecture_text():
    lecs = [{"number": 2, "title": "Deadlocks", "text": "## Deadlock conditions\n- mutual exclusion\n- hold and wait\n"
                                                         "## Paging\n- frames and pages"}]
    t = ex.topic_context("Deadlock conditions", lecs, max_chars=200)
    assert "mutual exclusion" in t and "[Lecture 2: Deadlocks]" in t and len(t) < 300


def test_prep_sheet_is_a_full_page():
    s = status({1: 0.8})
    e = {"id": 1, "name": "Mid-term", "type": "Mid-term", "date": str(date.today() + timedelta(days=3)),
         "total_marks": 30.0, "lecture_ids": [10], "notes": "Bring calculator"}
    lrows = ex.lecture_table(LECTURES, [10], LT, s).to_dict("records")
    pri = ex.exam_priorities(s, [1, 2], {}, e["date"])
    page = ex.prep_sheet({"name": "PF"}, e, 0.6, lrows, ex.scope_clos(s, CLOS, CT, [1, 2]),
                         [("Lecture 1: Basics", [("Functions", "Not started")])],
                         ex.plan_until_exam(pri, 2, e["date"]), [("Revise Lecture 1: Basics", True)], CSS)
    assert page.startswith("<!DOCTYPE html>") and "Mid-term · PF" in page and "in 3 day(s)" in page
    assert "☑ Revise Lecture 1" in page and "Bring calculator" in page and "CLO1" in page and "60%" in page


# ----------------------------------------------------------------- database
@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as c:
        yield c


def test_exam_tables_checklist_and_cascades(con):
    uid = db.create_user(con, "u1", "U", "student", "secret1")
    sid = db.add_subject(con, uid, "OS", "", 3, "2026-02-01")
    db.add_topics(con, sid, ["Deadlock", "Paging"])
    l1 = db.add_lecture(con, uid, sid, 1, "Deadlocks", None, None, None, None, "## Deadlock", "pdf")
    l2 = db.add_lecture(con, uid, sid, 2, "Memory", None, None, None, None, "## Paging", "pdf")
    with pytest.raises(ValueError):
        db.add_exam(con, uid, sid, " ", "Mid-term", "2026-04-01")
    with pytest.raises(ValueError):
        db.add_exam(con, uid, sid, "Mid", "Viva", "2026-04-01")
    eid = db.add_exam(con, uid, sid, "Mid", "Mid-term", "2026-04-01", 30, [l2, l1, l1], "notes")
    e = db.get_exam(con, eid)
    assert e["lecture_ids"] == sorted([l1, l2]) and e["total_marks"] == 30
    assert db.get_exams(con, sid)["name"].tolist() == ["Mid"] and len(db.get_exams(con, user_id=uid)) == 1
    db.update_exam(con, eid, "Mid-term", "Mid-term", "2026-04-02", None, [l1])
    assert db.get_exam(con, eid)["lecture_ids"] == [l1]

    db.sync_checklist(con, eid, [("lec:1", "Revise Lecture 1"), ("topic:5", "Fix weak topic: X"), ("sheet", "Print")])
    db.add_checklist_item(con, eid, "Solve past paper")
    cl = db.get_checklist(con, eid)
    assert cl["text"].tolist() == ["Revise Lecture 1", "Fix weak topic: X", "Print", "Solve past paper"]
    db.set_checklist_done(con, int(cl["id"][0]), True)
    db.set_checklist_done(con, int(cl["id"][1]), True)
    db.sync_checklist(con, eid, [("lec:1", "Revise Lecture 1: Deadlocks"), ("sheet", "Print")])   # topic 5 now fine
    cl = db.get_checklist(con, eid)
    assert cl["text"].tolist() == ["Revise Lecture 1: Deadlocks", "Print", "Fix weak topic: X", "Solve past paper"]
    assert cl["done"].tolist()[0] == 1                          # tick kept; a ticked weak-topic item stays

    aid = db.add_assessment(con, uid, sid, "Mid-term", "Mid paper", "2026-04-02", 30, "Upcoming", exam_id=eid)
    assert db.get_assessments(con, uid, sid)["exam_id"].tolist() == [eid]
    db.delete_lecture(con, l1)
    assert db.get_exam(con, eid)["lecture_ids"] == []            # deleted lecture leaves the exam
    db.delete_exam(con, eid)
    assert db.get_checklist(con, eid).empty and pd.isna(db.get_assessments(con, uid, sid)["exam_id"][0])
    db.add_exam(con, uid, sid, "Final", "Final", "2026-06-01")
    db.delete_assessment(con, aid, uid)
    db.delete_subject(con, sid, uid)
    assert db.get_exams(con, user_id=uid).empty


def test_mixed_quiz_saved_per_topic_and_tags(con):
    uid = db.create_user(con, "u2", "U", "student", "secret1")
    sid = db.add_subject(con, uid, "OS", "", 3, "2026-02-01")
    db.add_topics(con, sid, ["Deadlock", "Paging"])
    t1, t2 = db.get_topics(con, sid)["id"].tolist()
    item = {"question": "Q1?", "options": ["a", "b", "c", "d"], "answer_index": 1, "explanation": "x"}
    db.add_topic_questions(con, t1, [item], lecture_id=7, clo_id=3, bloom="C4")
    db.add_topic_questions(con, t2, [{**item, "question": "Q2?"}, {**item, "question": "Q3?"}])
    qs = db.get_subject_questions(con, sid)
    assert [(q["lecture_id"], q["clo_id"], q["bloom"]) for q in qs][0] == (7, 3, "C4")
    assert len(db.get_subject_questions(con, sid, [t2])) == 2
    ids = [q["id"] for q in qs]
    group = db.save_mixed_quiz(con, uid, sid, [(ids[0], 1, True), (ids[1], 0, False), (ids[2], 1, True)],
                               {q["id"]: q["topic_id"] for q in qs}, "exam", 4, exam_id=None)
    att = db.get_topic_quiz_attempts(con, uid, sid).set_index("topic_id")
    assert att.loc[t1, "score"] == 1.0 and att.loc[t2, "score"] == 0.5 and set(att["quiz_group"]) == {group}
    assert set(att["mode"]) == {"exam"}
    ans = db.get_quiz_answers(con, uid, sid)
    assert len(ans) == 3 and ans["correct"].sum() == 2


def test_old_database_gets_new_columns(tmp_path, monkeypatch):
    p = tmp_path / "old.db"
    with sqlite3.connect(p) as c:
        c.executescript("CREATE TABLE assessments (id INTEGER PRIMARY KEY, title TEXT);"
                        "INSERT INTO assessments (title) VALUES ('kept');"
                        "CREATE TABLE topic_questions (id INTEGER PRIMARY KEY, topic_id INTEGER, question TEXT);"
                        "CREATE TABLE topic_quiz_attempts (id INTEGER PRIMARY KEY, user_id INTEGER, topic_id INTEGER, score REAL);")
    monkeypatch.setattr(config, "DB_PATH", p)
    db.init_db()
    with sqlite3.connect(p) as c:
        cols = lambda t: {r[1] for r in c.execute(f"PRAGMA table_info({t})")}  # noqa: E731
        assert {"exam_id"} <= cols("assessments") and {"lecture_id", "clo_id", "bloom"} <= cols("topic_questions")
        assert {"mode", "quiz_group", "exam_id"} <= cols("topic_quiz_attempts") and cols("exams")
        assert c.execute("SELECT title FROM assessments").fetchone()[0] == "kept"


def test_exams_feed_the_global_planner():
    E = pd.DataFrame({"id": [5], "name": ["Mid"], "type": ["Mid-term"], "date": [str(date.today() + timedelta(days=3))]})
    rows = ex.exams_as_assessments(E, {5: [1, 2]})
    assert rows[["status", "title"]].values.tolist() == [["Upcoming", "Mid"]] and rows["topic_ids"][0] == [1, 2]
    assert np.isnan(rows["mark_pct"][0])
