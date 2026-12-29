"""
Syllabus preparation engine - transparent rules, no hidden model.

For every syllabus topic:
    coverage      = max(hours studied / planned hours,
                        0.5 if a lecture that covers the topic is ticked "Studied",
                        0.8 if it is ticked "Revised"), capped at 1
    understanding = (average of the last 3 self-ratings - 1) / 4          (ratings are 1-5)
    study_prep    = 0.65 x coverage + 0.35 x understanding                 (coverage only, if never rated)
    marks         = average marks % of graded assessments that covered the topic
    quiz          = average score % of the last 3 topic-quiz attempts on the topic
    preparation   = marks and quiz : 0.5 x study_prep + 0.3 x marks/100 + 0.2 x quiz/100
                    marks only     : 0.6 x study_prep + 0.4 x marks/100
                    quiz only      : 0.7 x study_prep + 0.3 x quiz/100
                    neither        : study_prep

Status:  Not started (no study, no studied lecture, no marks, no quiz) · Weak (< 50%) · In progress (50-74%) ·
         Ready (>= 75%)
CLO readiness     = importance-weighted average preparation of the topics linked to the CLO.
Subject readiness = with CLOs: CLO-weight-weighted average of CLO readiness (CLOs without topics are left out);
                    without CLOs: importance-weighted average of topic preparation (Low 1, Medium 2, High 3).

These numbers are what the student told the system. They are combined with - not replaced by -
the OULAD-trained neural networks.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.database import IMPORTANCE

STATUS_ORDER = ["Not started", "Weak", "In progress", "Ready"]
STATUS_ICON = {"Not started": "⚪", "Weak": "🔴", "In progress": "🟡", "Ready": "✅"}


def _study_prep(coverage, understanding):
    return np.where(np.isnan(understanding), coverage, 0.65 * coverage + 0.35 * np.nan_to_num(understanding))


def combine(study_prep, marks_pct=np.nan, quiz_pct=np.nan):
    """Preparation (0-1) from study preparation plus whatever evidence exists (marks %, quiz %)."""
    has_m, has_q = not np.isnan(marks_pct), not np.isnan(quiz_pct)
    if has_m and has_q:
        return 0.5 * study_prep + 0.3 * marks_pct / 100 + 0.2 * quiz_pct / 100
    if has_m:
        return 0.6 * study_prep + 0.4 * marks_pct / 100
    if has_q:
        return 0.7 * study_prep + 0.3 * quiz_pct / 100
    return study_prep


LECTURE_COVERAGE = {"studied": 0.5, "revised": 0.8}


def lecture_coverage(lectures, lecture_topics):
    """topic_id -> coverage credit from lecture ticks: 0.8 if a covering lecture is Revised, 0.5 if Studied."""
    out = {}
    if lectures is None or len(lectures) == 0 or lecture_topics is None or len(lecture_topics) == 0:
        return out
    flags = lectures.set_index("id")
    for r in lecture_topics.itertuples():
        if r.lecture_id not in flags.index:
            continue
        lec = flags.loc[r.lecture_id]
        v = LECTURE_COVERAGE["revised"] if lec["revised"] else LECTURE_COVERAGE["studied"] if lec["studied"] else 0.0
        out[int(r.topic_id)] = max(out.get(int(r.topic_id), 0.0), v)
    return out


def topic_status(topics, sessions, assessments, as_of=None, use_marks=True, quiz_attempts=None, lecture_cover=None):
    """
    One row per topic with hours, coverage, understanding, marks, quiz, preparation and status.
    quiz_attempts (optional): topic quiz attempts with topic_id, score (0-1) and created_at.
    lecture_cover (optional): topic_id -> 0.5 / 0.8 from lectures ticked Studied / Revised (see lecture_coverage).
    use_marks=False gives study-only preparation (no marks and no quiz).
    """
    lecture_cover = lecture_cover or {}
    cols = ["topic_id", "name", "importance", "planned_hours", "hours", "lecture_cov", "coverage", "understanding",
            "marks_pct", "n_graded", "quiz_pct", "n_quizzes", "study_prep", "prep", "status"]
    if topics.empty:
        return pd.DataFrame(columns=cols)
    as_of = pd.Timestamp(as_of or date.today())
    s = sessions[pd.to_datetime(sessions["date"]) <= as_of] if len(sessions) else sessions
    a = assessments[(pd.to_datetime(assessments["date"]) <= as_of) & assessments["mark_pct"].notna()] \
        if len(assessments) else assessments
    q = quiz_attempts if quiz_attempts is not None and len(quiz_attempts) else pd.DataFrame(
        columns=["topic_id", "score", "created_at"])
    if len(q):
        q = q[pd.to_datetime(q["created_at"]).dt.normalize() <= as_of.normalize()].sort_values("created_at")
    rows = []
    for t in topics.itertuples():
        ts = s[s["topic_id"] == t.id] if len(s) else s
        hours = float(ts["hours"].sum()) if len(ts) else 0.0
        ratings = ts["understanding"].dropna().tail(3) if len(ts) else []
        und = (float(np.mean(ratings)) - 1) / 4 if len(ratings) else np.nan
        tagged = a[a["topic_ids"].apply(lambda ids: t.id in ids)] if len(a) else a
        marks = float(tagged["mark_pct"].mean()) if len(tagged) else np.nan
        tq = q[q["topic_id"] == t.id] if len(q) else q
        quiz = 100 * float(tq["score"].tail(3).mean()) if len(tq) else np.nan
        planned = float(t.planned_hours or 1)
        lcov = float(lecture_cover.get(t.id, 0.0))
        cov = min(1.0, max(hours / planned if planned > 0 else 0.0, lcov))
        sp = float(_study_prep(np.array(cov), np.array(und)))
        prep = combine(sp, marks, quiz) if use_marks else sp
        if hours == 0 and lcov == 0 and np.isnan(marks) and len(tq) == 0:
            status = "Not started"
        else:
            status = "Weak" if prep < .5 else "In progress" if prep < .75 else "Ready"
        rows.append([t.id, t.name, t.importance, planned, hours, lcov, cov, und, marks, len(tagged), quiz, len(tq),
                     sp, prep, status])
    return pd.DataFrame(rows, columns=cols)


def readiness(status_df, column="prep"):
    if status_df.empty:
        return np.nan
    w = status_df["importance"].map(IMPORTANCE).fillna(2)
    return float(np.average(status_df[column], weights=w))


def clo_readiness(status_df, clos, clo_topics):
    """One row per CLO: its details, number of linked topics and readiness (NaN when no topic is linked)."""
    cols = ["clo_id", "code", "description", "bloom", "ga", "sdg", "weight_pct", "n_topics", "readiness"]
    if clos is None or len(clos) == 0:
        return pd.DataFrame(columns=cols)
    rows = []
    for c in clos.itertuples():
        ids = set(clo_topics.loc[clo_topics["clo_id"] == c.id, "topic_id"]) if len(clo_topics) else set()
        sub = status_df[status_df["topic_id"].isin(ids)] if len(status_df) else status_df
        rows.append([c.id, c.code, c.description, c.bloom, c.ga, c.sdg, c.weight_pct, len(sub),
                     readiness(sub) if len(sub) else np.nan])
    return pd.DataFrame(rows, columns=cols)


def subject_readiness(status_df, clo_df=None):
    """CLO-weighted readiness when CLOs are linked to topics, otherwise the topic-based readiness."""
    if clo_df is not None and len(clo_df) and clo_df["readiness"].notna().any():
        c = clo_df[clo_df["readiness"].notna()]
        w = pd.to_numeric(c["weight_pct"], errors="coerce").fillna(0).clip(lower=0)
        w = w if w.sum() > 0 else pd.Series(1.0, index=c.index)
        return float(np.average(c["readiness"], weights=w))
    return readiness(status_df)


def prep_vs_marks(topics, sessions, assessments):
    """
    For each graded assessment that lists its topics: how prepared was the student on those
    topics ON THAT DATE (study only - marks and quiz scores are not used, to avoid a circular comparison),
    and what marks did they get?
    """
    rows = []
    graded = assessments[assessments["mark_pct"].notna() & assessments["topic_ids"].apply(len).gt(0)] \
        if len(assessments) else assessments
    for a in graded.itertuples():
        st = topic_status(topics, sessions, assessments, as_of=a.date, use_marks=False)
        st = st[st["topic_id"].isin(a.topic_ids)]
        if st.empty:
            continue
        rows.append({"assessment_id": a.id, "title": a.title, "category": a.category, "date": a.date,
                     "topics": a.topics, "prep_pct": 100 * readiness(st, "study_prep"), "marks_pct": a.mark_pct})
    df = pd.DataFrame(rows, columns=["assessment_id", "title", "category", "date", "topics", "prep_pct", "marks_pct"])
    df["difference"] = df["marks_pct"] - df["prep_pct"]
    return df


def personal_calibration(pairs, current_prep_pct):
    """
    A straight line fitted to the student's OWN history of (preparation %, marks %).
    Needs at least 3 graded assessments with different preparation levels.
    """
    if len(pairs) < 3 or pairs["prep_pct"].std() < 1:
        return None
    slope, intercept = np.polyfit(pairs["prep_pct"], pairs["marks_pct"], 1)
    expected = float(np.clip(intercept + slope * current_prep_pct, 0, 100))
    resid = pairs["marks_pct"] - (intercept + slope * pairs["prep_pct"])
    return {"slope": float(slope), "intercept": float(intercept), "expected": expected,
            "typical_error": float(np.sqrt(np.mean(resid ** 2))), "n": int(len(pairs))}


def topic_priorities(status_df, assessments, subject, pass_prob=None, today=None):
    """
    priority = (1 - preparation) x importance / 3
             + 0.15 if an upcoming assessment within 14 days covers the topic
             + 0.10 if the latest graded assessment on the topic was below 50%
             x 1.2  if the final exam is within 21 days
             x 1.1  if the model's chance of passing is below 50%
    """
    today = pd.Timestamp(today or date.today())
    if status_df.empty:
        return status_df.assign(priority=[], evidence=[], deadline=[])
    up = assessments[(assessments["status"] == "Upcoming") & (pd.to_datetime(assessments["date"]) >= today)
                     & (pd.to_datetime(assessments["date"]) <= today + timedelta(days=14))] if len(assessments) else assessments
    exam_soon = bool(subject.get("exam_date")) and 0 <= (pd.Timestamp(subject["exam_date"]) - today).days <= 21
    out = []
    for r in status_df.itertuples():
        ev = [f"{STATUS_ICON[r.status]} {r.status}: {r.hours:g} of {r.planned_hours:g} h studied"]
        if not np.isnan(r.understanding):
            ev.append(f"understanding {1 + 4 * r.understanding:.1f}/5")
        if not np.isnan(r.marks_pct):
            ev.append(f"marks {r.marks_pct:.0f}% in {r.n_graded} assessment(s)")
        quiz_pct, n_quiz = getattr(r, "quiz_pct", np.nan), getattr(r, "n_quizzes", 0)
        if n_quiz and not np.isnan(quiz_pct):
            ev.append(f"quiz {quiz_pct:.0f}% (last {min(3, n_quiz)} of {n_quiz} attempt(s))")
        p = (1 - r.prep) * IMPORTANCE.get(r.importance, 2) / 3
        deadline = None
        hit = up[up["topic_ids"].apply(lambda ids: r.topic_id in ids)] if len(up) else up
        if len(hit):
            p += 0.15
            nxt = hit.sort_values("date").iloc[0]
            deadline = nxt["date"]
            ev.append(f"in upcoming {nxt['title']} on {pd.Timestamp(nxt['date']):%d %b}")
        tagged = assessments[assessments["mark_pct"].notna() & assessments["topic_ids"].apply(lambda ids: r.topic_id in ids)] \
            if len(assessments) else assessments
        if len(tagged) and tagged.sort_values("date")["mark_pct"].iloc[-1] < 50:
            p += 0.10
            ev.append("last marks below 50%")
        if exam_soon:
            p *= 1.2
        if pass_prob is not None and pass_prob < .5:
            p *= 1.1
        out.append({**r._asdict(), "priority": round(p, 3), "evidence": " · ".join(ev), "deadline": deadline})
    df = pd.DataFrame(out).drop(columns="Index")
    return df.sort_values(["priority", "deadline"], ascending=[False, True], na_position="last").reset_index(drop=True)


def plan_week(priorities, daily_hours=3.0, days=7, start=None):
    """
    Spread study hours over the next days. Topics are taken in priority order (earlier
    deadlines first). Each topic gets the hours it still needs (planned - studied, at least 1 h),
    in blocks of up to 2 h per topic per day.
    priorities: DataFrame with subject, name, priority, planned_hours, hours, deadline
    """
    start = pd.Timestamp(start or date.today())
    block = 0.5 if daily_hours < 2 else 1.0
    need = []
    for r in priorities.itertuples():
        remaining = max(block, r.planned_hours - r.hours) if r.status != "Ready" else block
        if r.priority <= 0.02:
            continue
        need.append({"subject": r.subject, "topic": r.name, "left": remaining, "priority": r.priority,
                     "deadline": pd.Timestamp(r.deadline) if r.deadline else None})
    plan = []
    for d in range(days):
        day = start + timedelta(days=d)
        free, blocks = daily_hours, {}
        cand = sorted([n for n in need if n["left"] > 0],
                      key=lambda n: (0 if n["deadline"] is not None and n["deadline"] >= day else 1,
                                     n["deadline"] or pd.Timestamp.max, -n["priority"]))
        for n in cand:
            if free < block:
                break
            give = min(2.0, n["left"], free)
            give = max(block, round(give / block) * block)
            if give > free:
                continue
            key = (n["subject"], n["topic"])
            blocks[key] = blocks.get(key, 0) + give
            n["left"] -= give
            free -= give
        tasks = [{"subject": s, "topic": t, "hours": h} for (s, t), h in blocks.items()]
        if free >= block:
            tasks.append({"subject": "Any", "topic": "Revision of weak points / topic quiz", "hours": free})
        plan.append({"date": day, "tasks": tasks})
    return plan
