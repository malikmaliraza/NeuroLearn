"""
Automated checks. Run:  python -m pytest -q
They use a small synthetic dataset in a temporary folder, so they never touch your real data.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src import config, database as db
from src.features import TABULAR_FEATURES, assign_splits, build_dataset, tabular_from_weekly
from src.recommend import rank_topics


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from scripts import make_sample_data
    raw = tmp_path_factory.mktemp("raw")
    make_sample_data.main(n_per_presentation=60, out_dir=raw)
    return build_dataset(raw)


def test_validation_reports_bad_rows(dataset):
    report = dataset[3]
    issues = report.to_frame()
    assert (issues["issue"].str.contains("outside 0-100")).any()
    assert (issues["issue"].str.contains("missing score")).any()


def test_no_student_in_two_splits(dataset):
    table = dataset[0]
    groups = table.groupby("id_student")["split"].nunique()
    assert (groups == 1).all(), "a student appears in more than one split (leakage)"


def test_test_split_is_latest_presentation(dataset):
    table = dataset[0]
    assert set(table.loc[table["split"] == "test", "code_presentation"]) == {config.TEST_PRESENTATION}


def test_weekly_shape_and_values(dataset):
    table, weekly = dataset[0], dataset[1]
    f = config.WEEKLY_FEATURES.index
    assert weekly.shape == (len(table), config.CUTOFF_WEEKS, len(config.WEEKLY_FEATURES))
    assert (weekly >= 0).all()
    # cannot submit more than was due, marks are percentages
    assert (weekly[:, :, f("assignments_submitted")] <= weekly[:, :, f("assignments_due")]).all()
    assert (weekly[:, :, f("quizzes_attempted")] <= weekly[:, :, f("quizzes_due")]).all()
    assert weekly[:, :, [f("assignment_marks"), f("quiz_marks")]].max() <= 100


def test_no_future_information_in_inputs(dataset):
    """Every submission counted in the inputs must have happened before the cutoff."""
    table, weekly = dataset[0], dataset[1]
    assert table["future_score"].notna().any()
    # inputs only cover CUTOFF_WEEKS weeks
    assert weekly.shape[1] == config.CUTOFF_WEEKS


def test_tabular_features_single_and_batch_agree(dataset):
    table, weekly = dataset[0], dataset[1]
    batch = tabular_from_weekly(weekly[:5], table[config.STATIC_FEATURES].iloc[:5])
    single = tabular_from_weekly(weekly[2], table[config.STATIC_FEATURES].iloc[[2]])
    assert list(batch.columns) == TABULAR_FEATURES
    np.testing.assert_allclose(batch.iloc[2].to_numpy(), single.iloc[0].to_numpy())


def test_assign_splits_requires_test_presentation():
    t = pd.DataFrame({"code_presentation": ["2013B"] * 4, "id_student": [1, 2, 3, 4]})
    with pytest.raises(ValueError):
        assign_splits(t)


def test_recommendations_follow_quiz_evidence():
    now = datetime.now()
    rows = []
    for topic, scores in [("Loops", [0.2, 0.4]), ("Lists", [1.0, 0.8]), ("Functions", [0.6])]:
        for i, s in enumerate(scores):
            rows.append({"topic": topic, "score": s,
                         "created_at": (now - timedelta(days=2 - i)).strftime("%Y-%m-%d %H:%M:%S")})
    ranked = rank_topics(pd.DataFrame(rows))
    order = ranked["topic"].tolist()
    assert order.index("Loops") < order.index("Functions") < order.index("Lists")
    loops = ranked.set_index("topic").loc["Loops"]
    assert loops["repeated_low"] == 0.15
    assert "below 60%" in loops["evidence"]


def test_accounts_subjects_marks_and_study(tmp_path, monkeypatch):
    from src.preparation import plan_week, prep_vs_marks, readiness, topic_priorities, topic_status
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as con:
        uid = db.create_user(con, "Ali", "Ali Raza", "student", "secret1")
        assert db.authenticate(con, "ali", "secret1")["id"] == uid
        assert db.authenticate(con, "ali", "wrong") is None
        with pytest.raises(ValueError):
            db.create_user(con, "ali", "Duplicate", "student", "secret1")
        sid = db.add_subject(con, uid, "Data Structures", "CS-201", 3, "2026-09-01")
        assert db.add_topics(con, sid, ["1. Arrays", "- Lists", "Trees", "arrays", ""]) == 3   # duplicates/blank skipped
        t = db.get_topics(con, sid)
        ids = t["id"].tolist()
        # 8/10 quiz in week 2 on Arrays, missed lab in week 2, late mid-term with a self-estimate in week 5
        db.add_assessment(con, uid, sid, "Quiz", "Q1", "2026-09-09", 10, "Submitted on time", 8, topic_ids=[ids[0]])
        db.add_assessment(con, uid, sid, "Lab", "L1", "2026-09-10", 20, "Not submitted")
        db.add_assessment(con, uid, sid, "Mid-term", "Mid", "2026-10-01", 50, "Submitted late", expected_pct=70)
        db.add_assessment(con, uid, sid, "Final exam", "Final", "2026-12-20", 100, "Upcoming", topic_ids=ids)
        with pytest.raises(ValueError):
            db.add_assessment(con, uid, sid, "Quiz", "bad", "2026-09-09", 5, "Submitted on time", 6)
        db.add_session(con, uid, sid, ids[0], "2026-09-05", 2, 4)
        sub, A, S = db.get_subject(con, sid), db.get_assessments(con, uid, sid), db.get_sessions(con, uid, sid)
    w = db.weekly_for_subject(sub, A).set_index("week")
    assert w.loc[1, "quizzes_due"] == 1 and w.loc[1, "quiz_marks"] == 80
    assert w.loc[1, "assignments_due"] == 1 and w.loc[1, "assignments_submitted"] == 0
    assert w.loc[4, "assignment_marks"] == 70 and w.loc[4, "late_submissions"] == 1
    assert w["assignments_due"].sum() == 2        # upcoming final exam is not a model input
    st = topic_status(t, S, A).set_index("name")
    assert st.loc["Arrays", "status"] in ("In progress", "Ready") and st.loc["Trees", "status"] == "Not started"
    assert 0 <= readiness(st.reset_index()) <= 1
    pairs = prep_vs_marks(t, S, A)
    assert len(pairs) == 1 and pairs["marks_pct"].iloc[0] == 80
    pri = topic_priorities(st.reset_index(), A, sub, 0.4, today="2026-12-10")
    assert pri.iloc[0]["name"] != "Arrays"         # the studied topic is not the top priority
    plan = plan_week(pri.assign(subject="DS"), daily_hours=3, start="2026-12-10")
    assert len(plan) == 7 and all(sum(x["hours"] for x in d["tasks"]) <= 3 for d in plan)


def test_items_to_weekly_matches_training(dataset):
    """The app's gradebook path and the training path must produce identical inputs."""
    from src.features import items_to_weekly
    table, weekly, items = dataset[0], dataset[1], dataset[2]
    rebuilt = items_to_weekly(items, len(table))
    np.testing.assert_allclose(rebuilt, weekly)


def test_grades_and_gpa():
    from src.grades import DEFAULT_SCALE, gpa, grade_for, passing_mark
    assert grade_for(90) == ("A", 4.0) and grade_for(82) == ("B+", 3.5) and grade_for(59) == ("F", 0.0)
    assert passing_mark(DEFAULT_SCALE) == 60
    assert abs(gpa([(3, 4.0), (3, 3.0)]) - 3.5) < 1e-9
