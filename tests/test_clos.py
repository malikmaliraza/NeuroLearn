"""
CLOs and the phase-3 preparation rules: CLO parsing, weights, links to topics (AI mocked), lecture coverage,
CLO readiness and CLO-weighted subject readiness.
Run:  python -m pytest -q
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import clos as C, config, database as db, question_gen as qg
from src.preparation import clo_readiness, lecture_coverage, subject_readiness, topic_status

SPEC = """CLO1: Design neural network architectures and deep learning models (Bloom: C6, GA4) 30%
CLO2: Apply neural networks to solve classification and real-world problems (Bloom: C3, GA5, SDG 4) 35%
CLO3: Analyze deep learning results and select appropriate solutions (Bloom: C4, GA3) 35%"""


def test_parse_the_format_from_the_course_outline():
    r = C.parse_clos(SPEC)
    assert [x["code"] for x in r] == ["CLO1", "CLO2", "CLO3"]
    assert r[0]["description"] == "Design neural network architectures and deep learning models"
    assert (r[1]["bloom"], r[1]["ga"], r[1]["sdg"], r[1]["weight_pct"]) == ("C3", "GA5", "SDG 4", 35.0)
    assert C.check_weights(r) == (100.0, None)


@pytest.mark.parametrize("text,code,desc,bloom,weight", [
    ("CLO-No\tDescription\tBloom\tPLO\tWeight\nCLO-2\tApply scheduling algorithms\tC3\tPLO2\t40%",
     "CLO2", "Apply scheduling algorithms", "C3", 40.0),                                      # table from Word
    ("| CLO3 | Analyze deep learning results | C4 | GA3 | 35% |", "CLO3", "Analyze deep learning results", "C4", 35.0),
    ("CLO1 Describe memory hierarchy 20% CLO2 Implement paging 80%", "CLO1", "Describe memory hierarchy", "C2", 20.0),
    ("CLO1: Understand basic concepts of\noperating systems (C2)", "CLO1",
     "Understand basic concepts of operating systems", "C2", None),                            # wrapped line
    ("1. Develop shell scripts for automation", "CLO1", "Develop shell scripts for automation", "C6", None),
])
def test_parse_tolerates_other_layouts(text, code, desc, bloom, weight):
    r = C.parse_clos(text)[0]
    assert (r["code"], r["description"], r["bloom"], r["weight_pct"]) == (code, desc, bloom, weight)


def test_bloom_from_verb_and_weight_warnings():
    assert C.infer_bloom("Evaluate deadlock strategies") == "C5" and C.infer_bloom("Things") is None
    assert "not 100%" in C.check_weights([{"weight_pct": 30}, {"weight_pct": 30}])[1]
    assert "no weight" in C.check_weights([{"weight_pct": 30}, {"weight_pct": None}])[1]
    assert "equally" in C.check_weights([{"weight_pct": None}])[1]
    assert C.parse_clos("") == []


TOPICS = pd.DataFrame({"id": [1, 2, 3], "name": ["Neural network architectures", "Classification", "Paging"]})


def test_mapping_ai_parsed_and_offline_fallback():
    clos = C.parse_clos(SPEC)
    reply = '{"links": [{"clo": "CLO 1", "topics": ["neural network architectures"]}, ' \
            '{"clo": "CLO2", "topics": ["Classificaton", "Unknown topic"]}]}'
    calls = []

    def factory(p):
        def create(**kw):
            calls.append(kw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))], usage=None)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    P = qg.Provider("Groq", "https://g.invalid", "openai/gpt-oss-120b", "k")
    r = C.suggest_mapping("ANN", clos, TOPICS, provider_list=[P], client_factory=factory)
    assert r["source"] == "ai" and r["links"] == {"CLO1": [1], "CLO2": [2], "CLO3": []}   # typo matched, unknown dropped
    assert "Paging" in calls[0]["messages"][1]["content"]
    r = C.suggest_mapping("ANN", clos, TOPICS, provider_list=[])
    assert r["source"] == "offline" and 1 in r["links"]["CLO1"] and 2 in r["links"]["CLO2"]
    assert all(3 not in v for v in r["links"].values())                       # no shared words: left for the student


def test_save_clos_links_and_cascades(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as con:
        uid = db.create_user(con, "u1", "U", "student", "secret1")
        sid = db.add_subject(con, uid, "ANN", "", 3, "2026-09-01")
        db.add_topics(con, sid, ["Perceptron", "Backprop"])
        db.save_clos(con, sid, pd.DataFrame(C.parse_clos(SPEC)).assign(id=None))
        cl = db.get_clos(con, sid)
        assert cl["code"].tolist() == ["CLO1", "CLO2", "CLO3"] and cl["weight_pct"].sum() == 100
        tids = db.get_topics(con, sid)["id"].tolist()
        db.set_clo_topics(con, int(cl["id"][0]), tids)
        assert len(db.get_clo_topics(con, sid)) == 2
        edited = cl.iloc[:2].copy()                                            # CLO3 removed in the editor
        db.save_clos(con, sid, edited)
        assert db.get_clos(con, sid)["code"].tolist() == ["CLO1", "CLO2"]
        db.save_topics(con, sid, db.get_topics(con, sid).iloc[:1])              # Backprop deleted
        assert db.get_clo_topics(con, sid)["name"].tolist() == ["Perceptron"]
        db.delete_subject(con, sid, uid)
        assert db.get_clos(con, sid).empty and db.get_clo_topics(con, sid).empty


# ----------------------------------------------------------------- preparation rules
T = pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"], "planned_hours": [4.0, 4.0, 4.0],
                  "importance": ["Medium", "Medium", "High"], "position": [1, 2, 3]})
NO_S = pd.DataFrame(columns=["topic_id", "date", "hours", "understanding"])
NO_A = pd.DataFrame(columns=["date", "mark_pct", "topic_ids"])


def test_lecture_ticks_give_coverage():
    L = pd.DataFrame({"id": [10, 11], "studied": [1, 1], "revised": [0, 1], "taught": [1, 1]})
    LT = pd.DataFrame({"lecture_id": [10, 11, 10], "topic_id": [1, 2, 2]})
    cover = lecture_coverage(L, LT)
    assert cover == {1: 0.5, 2: 0.8}                                    # revised wins over studied
    s = topic_status(T, NO_S, NO_A, lecture_cover=cover).set_index("topic_id")
    assert s.loc[1, "coverage"] == 0.5 and s.loc[2, "coverage"] == 0.8 and s.loc[3, "coverage"] == 0
    assert s.loc[1, "status"] == "In progress" and s.loc[2, "status"] == "Ready" and s.loc[3, "status"] == "Not started"
    S = pd.DataFrame({"topic_id": [1], "date": ["2026-01-01"], "hours": [4.0], "understanding": [np.nan]})
    s = topic_status(T, S, NO_A, lecture_cover=cover).set_index("topic_id")
    assert s.loc[1, "coverage"] == 1.0                                  # hours beat the lecture tick, capped at 1


def test_clo_readiness_and_weighted_subject_readiness():
    s = topic_status(T, NO_S, NO_A, lecture_cover={1: 0.5, 2: 0.8})
    CL = pd.DataFrame({"id": [1, 2, 3], "code": ["CLO1", "CLO2", "CLO3"], "description": ["x", "y", "z"],
                       "bloom": ["C6", "C3", None], "ga": None, "sdg": None, "weight_pct": [25.0, 75.0, 0.0]})
    CT = pd.DataFrame({"clo_id": [1, 2, 2], "topic_id": [1, 2, 3]})
    cl = clo_readiness(s, CL, CT).set_index("code")
    assert cl.loc["CLO1", "readiness"] == pytest.approx(0.5)
    assert cl.loc["CLO2", "readiness"] == pytest.approx(0.8 * 2 / 5)          # importance 2 and 3, topic 3 at 0
    assert np.isnan(cl.loc["CLO3", "readiness"]) and cl.loc["CLO3", "n_topics"] == 0
    assert subject_readiness(s, cl.reset_index()) == pytest.approx(0.25 * 0.5 + 0.75 * 0.32)
    assert subject_readiness(s, None) == pytest.approx((0.5 * 2 + 0.8 * 2) / 7)   # no CLOs: topic importance
    assert subject_readiness(s, cl.reset_index().assign(weight_pct=None)) == pytest.approx((0.5 + 0.32) / 2)
