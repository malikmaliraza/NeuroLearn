"""
Topic quiz checks. The AI model is mocked - no network, no API key needed.
Run:  python -m pytest -q
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import config, database as db, question_gen as qg
from src.preparation import combine, prep_vs_marks, topic_priorities, topic_status


def item(q, ans=0, opts=None, expl="Because."):
    return {"question": q, "options": opts or [f"{q} a", f"{q} b", f"{q} c", f"{q} d"],
            "answer_index": ans, "explanation": expl}


GOOD = [item(f"Question {i}?", i % 4) for i in range(5)]


# ------------------------------------------------------------------ JSON parsing + validation
def test_parse_tolerates_fences_wrappers_and_thinking():
    assert len(qg.parse_items(json.dumps(GOOD))) == 5
    assert len(qg.parse_items("```json\n" + json.dumps(GOOD) + "\n```")) == 5
    assert len(qg.parse_items(json.dumps({"questions": GOOD}))) == 5
    assert len(qg.parse_items("<think>let me see [1]</think>Here you go: " + json.dumps(GOOD))) == 5
    assert qg.parse_items("sorry, I cannot help") == [] and qg.parse_items("") == []


def test_validation_drops_bad_items_and_repeats():
    bad = [
        item("Three options?", opts=["a", "b", "c"]),
        item("Same options?", opts=["a", "A ", "b", "c"]),
        item("Empty option?", opts=["a", "", "b", "c"]),
        item("Bad index?", ans=4),
        item("Bool index?", ans=True),
        item("No explanation?", expl=""),
        {"question": "", "options": ["a", "b", "c", "d"], "answer_index": 0, "explanation": "x"},
        "not a dict",
    ]
    ok = qg.valid_items(bad + GOOD + [item("question 0?  ")], existing=["Question 4?"])
    assert [q["question"] for q in ok] == ["Question 0?", "Question 1?", "Question 2?", "Question 3?"]
    assert all(len(q["options"]) == 4 and q["answer_index"] in range(4) for q in ok)


def test_prompt_mentions_topic_and_existing_questions():
    msgs = qg.build_messages("NLP", "Tokenization", ["BOW", "Tokenization"], ["What is a token?"], 5)
    text = msgs[-1]["content"]
    assert "Tokenization" in text and "What is a token?" in text and "BOW" in text and "JSON" in text


# ------------------------------------------------------------------ provider fallback (mocked)
def fake_client(replies, calls):
    """A stand-in for openai.OpenAI that returns the given replies (or raises them) in order."""
    def create(**kw):
        calls.append(kw["model"])
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class RateLimitError(Exception):
    """Same name and status code as the openai package's error (HTTP 429)."""
    status_code = 429


def rate_limit():
    return RateLimitError("rate limited")


P1 = qg.Provider("Groq", "https://g.invalid", "llama-3.3-70b-versatile", "secret-key-1")
P2 = qg.Provider("OpenRouter", "https://o.invalid", "openrouter/free", "secret-key-2")


def test_falls_back_to_next_provider_on_rate_limit():
    calls, script = [], {"Groq": [rate_limit()], "OpenRouter": [json.dumps(GOOD)]}
    items, p = qg.generate("NLP", "BOW", provider_list=[P1, P2],
                           client_factory=lambda prov: fake_client(script[prov.name], calls))
    assert p.name == "OpenRouter" and len(items) == 5
    assert calls == ["llama-3.3-70b-versatile", "openrouter/free"]


def test_retries_once_when_too_few_valid():
    calls = []
    replies = [json.dumps(GOOD[:2] + [item("broken", ans=9)]), json.dumps(GOOD[2:])]
    items, p = qg.generate("NLP", "BOW", provider_list=[P1], client_factory=lambda prov: fake_client(replies, calls))
    assert len(calls) == 2 and len(items) == 5 and p is P1
    assert len({q["question"] for q in items}) == 5          # no repeats across the two tries


def test_friendly_error_when_everything_fails_and_key_is_hidden():
    script = {"Groq": [rate_limit()], "OpenRouter": [TimeoutError("boom secret-key-2")]}
    with pytest.raises(qg.GenerationError) as e:
        qg.generate("NLP", "BOW", provider_list=[P1, P2], client_factory=lambda prov: fake_client(script[prov.name], []))
    msg = str(e.value)
    assert "Groq" in msg and "limit" in msg and "OpenRouter" in msg
    assert "secret-key" not in msg and "secret-key" not in repr(P1)
    with pytest.raises(qg.GenerationError) as e:
        qg.generate("NLP", "BOW", provider_list=[])
    assert "GROQ_API_KEY" in str(e.value)


def test_providers_read_from_environment(monkeypatch):
    monkeypatch.setattr(qg, "load_env", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    assert [p.name for p in qg.providers(check_ollama=False)] == ["OpenRouter"]
    monkeypatch.setenv("GROQ_API_KEY", "y")
    names = [(p.name, p.model) for p in qg.providers(check_ollama=False)]
    assert names[0] == ("Groq", config.GROQ_MODEL) and names[-1][0] == "OpenRouter"
    assert len(names) == 2 + len(config.GROQ_BACKUP_MODELS)       # main + backup Groq models, then OpenRouter


# ------------------------------------------------------------------ storage
@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as c:
        yield c


def test_init_db_is_additive(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as c:
        uid = db.create_user(c, "keep", "Keep Me", "student", "secret1")
    db.init_db()                                            # second start of the app
    with db.connect() as c:
        assert db.get_user(c, uid)["username"] == "keep"


def test_questions_attempts_and_cascading_delete(con):
    uid = db.create_user(con, "ali", "Ali", "student", "secret1")
    sid = db.add_subject(con, uid, "NLP", "", 3, "2026-09-01")
    db.add_topics(con, sid, ["Tokenization", "BOW"])
    t1, t2 = db.get_topics(con, sid)["id"].tolist()
    assert db.add_topic_questions(con, t1, GOOD + [item("question 1?"), item("x", ans=7)], "ai", "m via Groq") == 5
    assert db.add_topic_questions(con, t2, GOOD[:2], "manual") == 2
    assert db.topic_question_counts(con, sid) == {t1: 5, t2: 2}
    qs = db.get_topic_questions(con, t1)
    assert qs[0]["options"] == GOOD[0]["options"] and qs[0]["source"] == "ai"
    db.update_topic_question(con, qs[0]["id"], "Edited?", ["1", "2", "3", "4"], 2, "ok")
    assert db.get_topic_questions(con, t1)[0]["source"] == "manual"
    with pytest.raises(ValueError):
        db.update_topic_question(con, qs[0]["id"], "Bad", ["1", "1", "3", "4"], 0)
    db.delete_topic_question(con, qs[1]["id"])
    assert db.topic_question_counts(con, sid)[t1] == 4

    ans = [(q["id"], 0, q["answer_index"] == 0) for q in db.get_topic_questions(con, t1)]
    aid = db.save_topic_quiz_attempt(con, uid, sid, t1, ans, confidence=4)
    att = db.get_topic_quiz_attempts(con, uid, sid)
    assert len(att) == 1 and att["topic"].iloc[0] == "Tokenization"
    assert att["n_questions"].iloc[0] == 4 and att["score"].iloc[0] == pytest.approx(sum(c for *_, c in ans) / 4)
    assert con.execute("SELECT COUNT(*) FROM topic_quiz_answers WHERE attempt_id = ?", (aid,)).fetchone()[0] == 4

    # removing a topic from the syllabus removes its questions and attempts
    db.save_topics(con, sid, db.get_topics(con, sid)[lambda d: d["id"] == t2][["id", "name", "planned_hours", "importance"]])
    assert db.get_topic_questions(con, t1) == [] and len(db.get_topic_quiz_attempts(con, uid)) == 0
    assert con.execute("SELECT COUNT(*) FROM topic_quiz_answers").fetchone()[0] == 0
    # deleting the subject removes the rest
    db.delete_subject(con, sid, uid)
    assert con.execute("SELECT COUNT(*) FROM topic_questions").fetchone()[0] == 0


# ------------------------------------------------------------------ preparation weights
def frames(hours=0.0, mark=None, quiz_scores=()):
    topics = pd.DataFrame([{"id": 1, "name": "T", "planned_hours": 4.0, "importance": "Medium", "position": 1}])
    S = pd.DataFrame([{"topic_id": 1, "date": "2026-09-05", "hours": hours, "understanding": np.nan}]) if hours else \
        pd.DataFrame(columns=["topic_id", "date", "hours", "understanding"])
    A = pd.DataFrame([{"id": 1, "date": "2026-09-09", "mark_pct": mark, "topic_ids": [1], "status": "Submitted on time",
                       "title": "Q1", "category": "Quiz", "topics": "T"}]) if mark is not None else \
        pd.DataFrame(columns=["id", "date", "mark_pct", "topic_ids", "status", "title", "category", "topics"])
    Q = pd.DataFrame([{"topic_id": 1, "score": s, "created_at": f"2026-09-1{i} 10:00:00"} for i, s in enumerate(quiz_scores)])
    return topics, S, A, Q


def test_combine_weights():
    assert combine(0.5, 80, 60) == pytest.approx(0.5 * .5 + 0.3 * .8 + 0.2 * .6)
    assert combine(0.5, 80) == pytest.approx(0.6 * .5 + 0.4 * .8)
    assert combine(0.5, np.nan, 60) == pytest.approx(0.7 * .5 + 0.3 * .6)
    assert combine(0.5) == 0.5


def test_topic_status_uses_last_three_quiz_scores():
    t, S, A, Q = frames(hours=2, mark=80, quiz_scores=[0.0, 0.4, 0.6, 0.8])   # last 3 -> 60%
    r = topic_status(t, S, A, as_of="2026-12-01", quiz_attempts=Q).iloc[0]
    assert r["quiz_pct"] == pytest.approx(60) and r["n_quizzes"] == 4 and r["study_prep"] == pytest.approx(0.5)
    assert r["prep"] == pytest.approx(0.5 * .5 + 0.3 * .8 + 0.2 * .6)
    # existing callers (no quiz argument) keep the old marks-only rule
    r0 = topic_status(t, S, A, as_of="2026-12-01").iloc[0]
    assert np.isnan(r0["quiz_pct"]) and r0["n_quizzes"] == 0 and r0["prep"] == pytest.approx(0.6 * .5 + 0.4 * .8)
    # quiz only
    t, S, A, Q = frames(hours=2, quiz_scores=[1.0])
    assert topic_status(t, S, A, as_of="2026-12-01", quiz_attempts=Q).iloc[0]["prep"] == pytest.approx(0.7 * .5 + 0.3)
    # quizzes after the as_of date are ignored
    assert topic_status(t, S, A, as_of="2026-09-01", quiz_attempts=Q).iloc[0]["n_quizzes"] == 0


def test_not_started_only_without_any_evidence():
    t, S, A, Q = frames()
    assert topic_status(t, S, A, quiz_attempts=Q).iloc[0]["status"] == "Not started"
    t, S, A, Q = frames(quiz_scores=[0.8])
    r = topic_status(t, S, A, as_of="2026-12-01", quiz_attempts=Q).iloc[0]
    assert r["status"] != "Not started" and r["prep"] == pytest.approx(0.3 * .8)


def test_planner_mentions_quiz_and_prep_vs_marks_ignores_it():
    t, S, A, Q = frames(hours=2, mark=80, quiz_scores=[0.9])
    st = topic_status(t, S, A, as_of="2026-12-01", quiz_attempts=Q)
    pri = topic_priorities(st, A, {"exam_date": None}, today="2026-12-01")
    assert "quiz 90%" in pri.iloc[0]["evidence"]
    pairs = prep_vs_marks(t, S, A)
    assert pairs["prep_pct"].iloc[0] == pytest.approx(50)   # study only: 2 of 4 hours
