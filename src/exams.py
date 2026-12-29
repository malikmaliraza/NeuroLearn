"""
Exam prep: which topics an exam covers, readiness inside that scope, a study plan until the exam,
a checklist, mixed practice quizzes and a printable prep sheet. Transparent rules only (no models).

Scope   : the topics linked to the exam's lectures; an exam without lectures covers every topic.
Readiness inside the scope: importance-weighted mean preparation of the scope's topics, or - when the
          subject has CLOs - the CLO-weight-weighted mean of CLO readiness computed on the scope only.
Priority until the exam: (1 - preparation) x importance / 3 x (1 + CLO weight / 100), where CLO weight is
          the largest weight of the CLOs the topic is linked to (0 if none).
"""
import html
import json
import random
from datetime import date

import numpy as np
import pandas as pd

from src.preparation import IMPORTANCE, STATUS_ICON, clo_readiness, plan_week, subject_readiness

EXAM_TYPES = ["Quiz", "Mid-term", "Final", "Other"]
MIXED_QUIZ_SIZE = 10
MAX_PLAN_DAYS = 60


# ----------------------------------------------------------------- scope
def lecture_ids_of(exam):
    v = exam.get("lecture_ids") if isinstance(exam, dict) else exam
    if isinstance(v, str):
        try:
            v = json.loads(v or "[]")
        except ValueError:
            v = []
    return [int(i) for i in (v or [])]


def lecture_range(lectures, lo, hi):
    """Ids of the lectures numbered lo..hi (inclusive)."""
    if lectures is None or lectures.empty:
        return []
    n = pd.to_numeric(lectures["number"], errors="coerce")
    return [int(i) for i in lectures.loc[(n >= lo) & (n <= hi), "id"]]


def exam_topic_ids(lecture_ids, lecture_topics, all_topic_ids):
    """Topics an exam covers: those of its lectures; with no lectures chosen, all topics."""
    if not lecture_ids:
        return [int(t) for t in all_topic_ids]
    lt = lecture_topics if lecture_topics is not None else pd.DataFrame(columns=["lecture_id", "topic_id"])
    ids = set(lt.loc[lt["lecture_id"].isin(lecture_ids), "topic_id"].astype(int)) if len(lt) else set()
    return [int(t) for t in all_topic_ids if int(t) in ids]


def scope_status(status_df, topic_ids):
    return status_df[status_df["topic_id"].isin(topic_ids)] if len(status_df) else status_df


def scope_clos(status_df, clos, clo_topics, topic_ids):
    """CLO readiness computed only on the exam's topics (CLOs with no topic in scope are dropped)."""
    if clos is None or len(clos) == 0:
        return pd.DataFrame()
    ct = clo_topics[clo_topics["topic_id"].isin(topic_ids)] if len(clo_topics) else clo_topics
    df = clo_readiness(scope_status(status_df, topic_ids), clos, ct)
    return df[df["n_topics"] > 0].reset_index(drop=True)


def exam_readiness(status_df, topic_ids, clo_df=None):
    return subject_readiness(scope_status(status_df, topic_ids), clo_df if clo_df is not None and len(clo_df) else None)


def lecture_table(lectures, lecture_ids, lecture_topics, status_df):
    """One row per lecture in the exam: taught / studied / revised and topics ready x of y."""
    rows = []
    if lectures is None or lectures.empty:
        return pd.DataFrame(columns=["id", "number", "title", "taught", "studied", "revised", "ready", "n_topics"])
    L = lectures[lectures["id"].isin(lecture_ids)] if lecture_ids else lectures
    st = status_df.set_index("topic_id")["status"] if len(status_df) else pd.Series(dtype=str)
    for r in L.sort_values("number").itertuples():
        tids = list(lecture_topics.loc[lecture_topics["lecture_id"] == r.id, "topic_id"]) if len(lecture_topics) else []
        tids = [t for t in tids if t in st.index]
        rows.append({"id": int(r.id), "number": int(r.number), "title": r.title, "taught": bool(r.taught),
                     "studied": bool(r.studied), "revised": bool(r.revised),
                     "ready": int(sum(st[t] == "Ready" for t in tids)), "n_topics": len(tids)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- plan until the exam
def topic_clo_weight(clos, clo_topics):
    """{topic_id: largest weight % of the CLOs it is linked to}."""
    if clos is None or len(clos) == 0 or clo_topics is None or len(clo_topics) == 0:
        return {}
    w = dict(zip(clos["id"], pd.to_numeric(clos["weight_pct"], errors="coerce").fillna(0)))
    out = {}
    for r in clo_topics.itertuples():
        out[int(r.topic_id)] = max(out.get(int(r.topic_id), 0.0), float(w.get(r.clo_id, 0.0)))
    return out


def exam_priorities(status_df, topic_ids, clo_weight, exam_date, subject_name=""):
    """
    priority = (1 - preparation) x importance / 3 x (1 + CLO weight / 100)
    Columns match what plan_week needs (subject, name, priority, planned_hours, hours, status, deadline).
    """
    s = scope_status(status_df, topic_ids)
    if s.empty:
        return s.assign(priority=[], evidence=[], deadline=[], subject=[], clo_weight=[])
    out = []
    for r in s.itertuples():
        w = clo_weight.get(int(r.topic_id), 0.0)
        p = (1 - r.prep) * IMPORTANCE.get(r.importance, 2) / 3 * (1 + w / 100)
        ev = f"{STATUS_ICON[r.status]} {r.status} · preparation {r.prep:.0%}" + (f" · CLO weight {w:g}%" if w else "")
        out.append({**r._asdict(), "priority": round(p, 3), "evidence": ev, "deadline": str(exam_date),
                    "subject": subject_name, "clo_weight": w})
    return pd.DataFrame(out).drop(columns="Index").sort_values("priority", ascending=False).reset_index(drop=True)


def days_until(exam_date, today=None):
    return (pd.Timestamp(exam_date).normalize() - pd.Timestamp(today or date.today()).normalize()).days


def plan_until_exam(priorities, daily_hours, exam_date, today=None):
    """Study days from today up to the day before the exam (at most MAX_PLAN_DAYS), via plan_week."""
    days = min(days_until(exam_date, today), MAX_PLAN_DAYS)
    if days <= 0 or priorities.empty:
        return []
    plan = plan_week(priorities, daily_hours, days=days, start=pd.Timestamp(today or date.today()).normalize())
    for d in plan:                                 # the free-time filler belongs to this exam, not "Any"
        for t in d["tasks"]:
            if t["subject"] == "Any":
                t["subject"], t["topic"] = "", "Revise weak points / practice quiz"
    return plan


# ----------------------------------------------------------------- checklist
def default_checklist(lecture_rows, status_df, topic_ids):
    """Suggested items: (auto_key, text). The student can tick them and add their own."""
    items = [(f"lec:{r['id']}", f"Revise Lecture {r['number']}: {r['title']}") for r in lecture_rows]
    weak = scope_status(status_df, topic_ids)
    weak = weak[weak["status"].isin(["Not started", "Weak"])] if len(weak) else weak
    items += [(f"topic:{int(r.topic_id)}", f"Fix weak topic: {r.name}") for r in weak.itertuples()]
    items += [("quiz:exam", "Score 70%+ in a whole-exam practice quiz"), ("sheet", "Print or save the exam prep sheet")]
    return items


# ----------------------------------------------------------------- mixed practice quiz
def pick_mixed(questions, prep_by_topic, n=MIXED_QUIZ_SIZE, rng=None):
    """
    Pick n questions from several topics; weaker topics get more: each draw picks a topic with
    probability proportional to 1 + 2 x (1 - preparation), then a random unused question of it.
    questions: dicts with id and topic_id. Returns a list of question ids.
    """
    rng = rng or random.Random()
    pool = {}
    for q in questions:
        pool.setdefault(int(q["topic_id"]), []).append(q["id"])
    for ids in pool.values():
        rng.shuffle(ids)
    picked = []
    while len(picked) < n and any(pool.values()):
        tids = [t for t, ids in pool.items() if ids]
        w = [1 + 2 * (1 - float(prep_by_topic.get(t, 0) if prep_by_topic.get(t) == prep_by_topic.get(t) else 0))
             for t in tids]
        t = rng.choices(tids, weights=w)[0]
        picked.append(pool[t].pop())
    return picked


def clo_results(answers, question_topic, clos, clo_topics):
    """
    Per-CLO result of a set of answers. answers: (question_id, correct) pairs; question_topic: {qid: topic_id}.
    A question counts for every CLO its topic is linked to. Returns rows code, bloom, n, correct, score.
    """
    if clos is None or len(clos) == 0:
        return pd.DataFrame()
    rows = []
    for c in clos.itertuples():
        tids = set(clo_topics.loc[clo_topics["clo_id"] == c.id, "topic_id"]) if len(clo_topics) else set()
        hits = [ok for qid, ok in answers if question_topic.get(qid) in tids]
        if hits:
            rows.append({"code": c.code, "bloom": c.bloom, "n": len(hits), "correct": int(sum(map(bool, hits))),
                         "score": sum(map(bool, hits)) / len(hits)})
    return pd.DataFrame(rows)


def topic_context(topic_name, lectures, max_chars=3500):
    """Lecture text for generating questions on one topic: the best matching passages of its lectures."""
    from src import lectures as lec
    items = lec.passages(lectures)
    hits = lec.search(topic_name, items, k=6) or items[:3]
    out, used = [], 0
    for p in hits:
        piece = p["text"].strip()
        if used + len(piece) > max_chars:
            piece = piece[:max(0, max_chars - used)]
        if piece:
            out.append(f"[{p['label']}]\n{piece}")
            used += len(piece)
        if used >= max_chars:
            break
    return "\n\n".join(out)


# ----------------------------------------------------------------- printable sheet
def _e(x):
    return html.escape(str(x))


def prep_sheet(subject, exam, readiness_value, lec_rows, clo_df, missing, plan, checklist, css):
    """One self-contained HTML page (prints to PDF from the browser)."""
    d = days_until(exam["date"])
    when = pd.Timestamp(exam["date"])
    head = (f"<div class='hero'><h1>{_e(exam['name'])} · {_e(subject['name'])}</h1>"
            f"<p>{_e(exam['type'])} · {when:%A %d %B %Y} · "
            f"{'today' if d == 0 else (f'in {d} day(s)' if d > 0 else f'{-d} day(s) ago')}"
            f"{f' · {exam['total_marks']:g} marks' if exam.get('total_marks') else ''}</p></div>")
    r = "-" if readiness_value != readiness_value else f"{readiness_value:.0%}"
    kpis = (f"<div class='kpis'><div class='kpi'><div class='l'>Exam readiness</div><div class='v'>{r}</div></div>"
            f"<div class='kpi'><div class='l'>Lectures</div><div class='v'>{len(lec_rows)}</div>"
            f"<div class='s'>{sum(x['revised'] for x in lec_rows)} revised</div></div>"
            f"<div class='kpi'><div class='l'>Missing topics</div><div class='v'>{len(missing)}</div></div>"
            f"<div class='kpi'><div class='l'>Days left</div><div class='v'>{max(d, 0)}</div></div></div>")
    body = [head, kpis]
    if lec_rows:
        body.append("<h2>Lectures in this exam</h2><table><tr><th>Lecture</th><th>Taught</th><th>Studied</th>"
                    "<th>Revised</th><th>Topics ready</th></tr>" + "".join(
                        f"<tr><td>{x['number']}. {_e(x['title'])}</td><td>{'✓' if x['taught'] else ''}</td>"
                        f"<td>{'✓' if x['studied'] else ''}</td><td>{'✓' if x['revised'] else ''}</td>"
                        f"<td>{x['ready']} of {x['n_topics']}</td></tr>" for x in lec_rows) + "</table>")
    if clo_df is not None and len(clo_df):
        body.append("<h2>CLO readiness</h2><table><tr><th>CLO</th><th>Bloom</th><th>Weight</th><th>Readiness</th></tr>"
                    + "".join(f"<tr><td><b>{_e(c.code)}</b> {_e(c.description)}</td><td>{_e(c.bloom or '-')}</td>"
                              f"<td>{'-' if c.weight_pct != c.weight_pct or c.weight_pct is None else f'{c.weight_pct:g}%'}</td>"
                              f"<td>{'-' if c.readiness != c.readiness else f'{c.readiness:.0%}'}</td></tr>"
                              for c in clo_df.itertuples()) + "</table>")
    if missing:
        body.append("<h2>Still missing</h2>" + "".join(
            f"<h3>{_e(g)}</h3><ul>{''.join(f'<li>{STATUS_ICON[s]} {_e(n)}</li>' for n, s in items)}</ul>"
            for g, items in missing))
    if plan:
        body.append("<h2>Plan until the exam</h2><table><tr><th>Day</th><th>Study</th></tr>" + "".join(
            f"<tr><td>{p['date']:%a %d %b}</td><td>" + "; ".join(f"{t['hours']:g} h {_e(t['topic'])}" for t in p["tasks"])
            + "</td></tr>" for p in plan) + "</table>")
    if checklist:
        body.append("<h2>Checklist</h2><ul style='list-style:none;padding-left:0'>" + "".join(
            f"<li>{'☑' if done else '☐'} {_e(text)}</li>" for text, done in checklist) + "</ul>")
    if exam.get("notes"):
        body.append(f"<h2>Notes</h2><p>{_e(exam['notes'])}</p>")
    body.append("<div class='note'>Made with NeuroLearn AI. Readiness and the plan use transparent rules from your "
                "study log, lecture ticks, marks and quiz results.</div>")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_e(exam['name'])} prep sheet</title>"
            f"<style>{css}</style></head><body><div class='wrap'>{''.join(body)}</div></body></html>")


def exams_as_assessments(exams, scopes):
    """Upcoming exams in the shape topic_priorities reads (so the global planner sees them)."""
    rows = []
    for e in exams.itertuples() if exams is not None and len(exams) else []:
        rows.append({"id": -int(e.id), "status": "Upcoming", "date": e.date, "title": e.name, "category": e.type,
                     "topic_ids": scopes.get(int(e.id), []), "mark_pct": np.nan})
    return pd.DataFrame(rows)
