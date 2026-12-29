"""
Step 3 of the pipeline: create the local SQLite demo database.

Every demo student gets a semester with three subjects. The marks of each subject come from a
real (anonymised) OULAD TEST-SET record that the models never saw during training: OULAD
assignments (TMA) become "Assignment n", OULAD computer-marked assessments (CMA) become "Quiz n".
Syllabus topics, topic tags, study sessions, upcoming assessments and practice-quiz attempts are
SYNTHETIC examples generated for the demo, roughly consistent with the student's marks.

All demo accounts use the password  demo123
Run:  python -m scripts.seed_demo --reset
"""
import argparse
from datetime import date, timedelta

import joblib
import numpy as np

from src import config, database as db
from src.inference import NeuroLearnModels
from src.quiz_bank import QUESTIONS, TOPICS

DEMO_PASSWORD = "demo123"
SUBJECTS = [
    ("Programming Fundamentals", "CS-101", TOPICS),
    ("Discrete Mathematics", "MT-104", ["Propositional Logic", "Predicate Logic", "Proof Techniques", "Sets",
                                        "Functions & Relations", "Counting", "Recurrence Relations", "Graphs", "Trees"]),
    ("Digital Logic Design", "EE-150", ["Number Systems", "Boolean Algebra", "Logic Gates", "Karnaugh Maps",
                                        "Combinational Circuits", "Flip-Flops", "Counters & Registers",
                                        "Sequential Circuits"]),
]


def seed_subject(con, rng, uid, name, code, topic_names, rec, row, items, start):
    sid = db.add_subject(con, uid, name, code, 3, start, 16, start + timedelta(weeks=16),
                         int(row["num_of_prev_attempts"]))
    imp = rng.choice(["High", "Medium", "Medium", "Low"], len(topic_names))
    db.add_topics(con, sid, topic_names, 6)
    topics = db.get_topics(con, sid)
    for t, i in zip(topics.itertuples(), imp):
        con.execute("UPDATE topics SET importance = ?, planned_hours = ? WHERE id = ?",
                    (str(i), float(rng.choice([4, 5, 6, 8])), t.id))
    topics = db.get_topics(con, sid)
    ids = topics["id"].tolist()
    weeks_per_topic = 16 / len(ids)
    covered_by = lambda wk: max(1, min(len(ids), int((wk + 1) / weeks_per_topic) + 1))  # noqa: E731

    it = items[items["row"] == rec].sort_values(["due_day"])
    marks = it.loc[it["submitted"] == 1, "mark"]
    effort = float(np.clip((marks.mean() if len(marks) else 35) / 100 + rng.normal(0, .08), .1, 1))
    counters = {"Assignment": 0, "Quiz": 0}
    for _, a in it.iterrows():
        cat = "Assignment" if a["channel"] == "assignment" else "Quiz"
        counters[cat] += 1
        status = "Not submitted" if not a["submitted"] else "Submitted late" if a["late"] else "Submitted on time"
        total = 10.0 if cat == "Quiz" else 20.0
        on = start + timedelta(days=int(max(0, a["due_day"])))
        k = covered_by(int(a["week"]))
        tags = rng.choice(ids[:k], min(k, int(rng.integers(1, 3))), replace=False)
        db.add_assessment(con, uid, sid, cat, f"{cat} {counters[cat]}", on, total, status,
                          obtained_marks=None if not a["submitted"] else round(total * a["mark"] / 100, 1),
                          topic_ids=tags)

    today = date.today()
    weeks_so_far = max(1, (today - start).days // 7)
    for t in topics.iloc[:covered_by(weeks_so_far)].itertuples():
        target = t.planned_hours * float(np.clip(effort + rng.normal(0, .2), 0, 1.2))
        n_sessions = int(rng.integers(1, 4))
        for _ in range(n_sessions):
            hours = round(max(0.5, target / n_sessions) * 2) / 2
            if target < 0.5:
                break
            on = start + timedelta(days=int(rng.integers(0, max(1, (today - start).days))))
            und = int(np.clip(round(1 + 4 * effort + rng.normal(0, .8)), 1, 5))
            db.add_session(con, uid, sid, t.id, on, min(hours, 6), und)
    # upcoming work, so the planner has deadlines
    k = covered_by(weeks_so_far)
    db.add_assessment(con, uid, sid, "Quiz", f"Quiz {counters['Quiz'] + 1}", today + timedelta(days=int(rng.integers(2, 6))),
                      10, "Upcoming", topic_ids=ids[max(0, k - 2):k])
    db.add_assessment(con, uid, sid, "Mid-term", "Mid-term exam", today + timedelta(days=int(rng.integers(8, 14))),
                      30, "Upcoming", topic_ids=ids[:k])
    return sid


def main(reset=True):
    data = joblib.load(config.PROCESSED_DIR / "dataset.joblib")
    table, weekly, items = data["table"], data["weekly"], data["items"]
    test_idx = np.where(table["split"] == "test")[0]
    rng = np.random.default_rng(config.SEED)

    # varied demo students: low to high model risk, plus a couple of unusual records
    preds = NeuroLearnModels().predict_many(weekly[test_idx], table.iloc[test_idx][config.STATIC_FEATURES])
    order = np.argsort(preds["risk_prob"].to_numpy())
    n = config.N_DEMO_STUDENTS
    chosen = list(order[np.linspace(0, len(order) - 1, n - 2).astype(int)])
    flagged = np.where(preds["flagged"])[0]
    chosen += list(rng.choice(flagged, min(2, len(flagged)), replace=False)) if len(flagged) else []
    chosen = list(dict.fromkeys(chosen))[:n]

    db.init_db(reset=reset)
    start = date.today() - timedelta(weeks=10)
    with db.connect() as con:
        db.load_questions(con, QUESTIONS)
        db.create_user(con, "instructor", "Demo Instructor", "instructor", DEMO_PASSWORD, is_demo=1)
        for k, c in enumerate(chosen, start=1):
            uid = db.create_user(con, f"student{k:02d}", f"Demo Student {k:02d}", "student", DEMO_PASSWORD,
                                 share=int(k % 4 != 0), is_demo=1)
            db.save_profile(con, uid, "BS Computer Science", 3, 17, float(rng.choice([2, 3, 4])))
            records = [int(test_idx[c])] + [int(r) for r in rng.choice(test_idx, 2, replace=False)]
            for (name, code, topic_names), rec in zip(SUBJECTS, records):
                seed_subject(con, rng, uid, name, code, topic_names, rec, table.iloc[rec], items, start)
            skill = rng.uniform(0.3, 0.95)
            for t in rng.choice(TOPICS, int(rng.integers(2, 5)), replace=False):
                qs = db.get_questions(con, t)
                answers = []
                for q in qs:
                    ok = rng.random() < skill
                    answers.append((q["id"], q["answer_index"] if ok else (q["answer_index"] + 1) % len(q["options"]), ok))
                when = date.today() - timedelta(days=int(rng.integers(1, 25)))
                db.save_attempt(con, uid, t, answers, f"{when} 18:00:00", confidence=int(rng.integers(1, 6)),
                                seconds=float(rng.integers(60, 400)))
    print(f"Demo database ready at {config.DB_PATH}: {len(chosen)} students (3 subjects each) + 1 instructor.")
    print(f"Sign in with username 'student01' (or 'instructor') and password '{DEMO_PASSWORD}'.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete and rebuild the database")
    main(ap.parse_args().reset)
