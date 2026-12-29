"""
Transparent recommendation engine (requirement FR-04).

No hidden model here: every priority is a simple, documented formula, and every
recommendation carries the evidence that produced it.

Topic priority (higher = revise first):
    gap          = 1 - mastery          (mastery = recency-weighted quiz accuracy, last 3 attempts)
                   0.5 if the topic has no quiz attempts yet ("no evidence")
  + repeated_low = 0.15 if the last two attempts were both below 60%
  + stale        = 0.05 if the last attempt was more than 14 days ago
  + unsure       = 0.05 if the student rated their own confidence 1-2 (out of 5) on average
  x urgency      = 1.15 if the MLP rates overall risk as High
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import config
from src.quiz_bank import PRACTICE, TOPICS

LOW = 0.6


def topic_mastery(attempts):
    """attempts: DataFrame from database.get_attempts. Returns one row per topic."""
    rows = []
    for topic in TOPICS:
        a = attempts[attempts["topic"] == topic].sort_values("created_at")
        if a.empty:
            rows.append({"topic": topic, "attempts": 0, "mastery": None, "last_score": None,
                         "last_attempt": None, "trend": None, "confidence": None})
            continue
        last3 = a["score"].tail(3).to_list()
        weights = list(range(1, len(last3) + 1))           # newest attempt counts most
        mastery = sum(s * w for s, w in zip(last3, weights)) / sum(weights)
        trend = last3[-1] - last3[-2] if len(last3) >= 2 else None
        conf = a["confidence"].dropna().tail(3) if "confidence" in a else []
        rows.append({"topic": topic, "attempts": len(a), "mastery": mastery,
                     "last_score": last3[-1], "last_attempt": a["created_at"].iloc[-1],
                     "trend": trend, "last_two": a["score"].tail(2).to_list(),
                     "confidence": float(np.mean(conf)) if len(conf) else None})
    return pd.DataFrame(rows)


def rank_topics(attempts, prediction=None, today=None):
    today = today or datetime.now()
    m = topic_mastery(attempts)
    out = []
    for _, r in m.iterrows():
        ev = []
        if r["attempts"] == 0:
            gap, ev_ = 0.5, "No quiz attempts yet - take a quiz to measure this topic."
            ev.append(ev_)
        else:
            gap = 1 - r["mastery"]
            ev.append(f"Mastery {r['mastery']:.0%} from {r['attempts']} attempt(s); "
                      f"last score {r['last_score']:.0%}.")
        repeated = 0.0
        if r["attempts"] >= 2 and all(s < LOW for s in r["last_two"]):
            repeated = 0.15
            ev.append("Last two attempts were both below 60%.")
        stale = 0.0
        if isinstance(r["last_attempt"], str):
            days = (today - datetime.strptime(r["last_attempt"], "%Y-%m-%d %H:%M:%S")).days
            if days > 14:
                stale = 0.05
                ev.append(f"Not practised for {days} days.")
        unsure = 0.0
        if r["confidence"] is not None and not pd.isna(r["confidence"]) and r["confidence"] <= 2:
            unsure = 0.05
            ev.append(f"You rated your confidence {r['confidence']:.1f}/5.")
        urgency = 1.0
        if prediction and prediction["risk_level"] == "High":
            urgency = 1.15
        priority = (gap + repeated + stale + unsure) * urgency
        out.append({"topic": r["topic"], "priority": round(priority, 3),
                    "mastery": r["mastery"], "attempts": int(r["attempts"]),
                    "gap": round(gap, 3), "repeated_low": repeated, "stale": stale, "unsure": unsure,
                    "urgency": urgency, "evidence": " ".join(ev),
                    "practice": PRACTICE[r["topic"]]})
    return pd.DataFrame(out).sort_values("priority", ascending=False).reset_index(drop=True)


def general_advice(prediction, past_mean=None):
    """Recommendations that come from the three models (not topic specific)."""
    p, f = prediction, prediction["features"]
    advice = []
    if p["risk_level"] == "High":
        advice.append(("MLP", "Overall risk estimate is high",
                       f"Estimated probability of Fail/Withdraw: {p['risk_prob']:.0%}. "
                       "Plan regular weekly study time and talk to your instructor early."))
    elif p["risk_level"] == "Medium":
        advice.append(("MLP", "Some risk signals",
                       f"Estimated probability of Fail/Withdraw: {p['risk_prob']:.0%}. "
                       "Keep a steady weekly routine to bring this down."))
    if f["missed_submissions"] >= 1:
        advice.append(("Performance data", "Missed assessments",
                       f"{int(f['missed_submissions'])} of {int(f['total_due'])} assignments/quizzes "
                       "due so far were not submitted. Catch up on missed work first."))
    if f["late_submissions"] >= 1:
        advice.append(("Performance data", "Late submissions",
                       f"{int(f['late_submissions'])} submission(s) were late. Plan to start earlier."))
    if f["total_submitted"] > 0 and f["overall_avg"] < 50:
        advice.append(("Performance data", "Low marks so far",
                       f"Average marks so far: {f['overall_avg']:.0f}%. Review feedback on your graded work."))
    if p["future_score"] < 40:
        advice.append(("LSTM", "Low forecast for upcoming assessments",
                       f"Forecast average for future assessments: {p['future_score']:.0f}/100. "
                       "Start preparing for the next assessment now."))
    elif past_mean and past_mean - p["future_score"] > 10:
        advice.append(("LSTM", "Forecast is below your past average",
                       f"Past average {past_mean:.0f}, forecast {p['future_score']:.0f}."))
    if p["flagged"]:
        feats = ", ".join(f"{u['label']} ({u['direction']} than usual)" for u in p["unusual_features"][:2])
        advice.append(("Autoencoder", "Unusual learning pattern - review prompt",
                       f"Your recent record differs from typical patterns, mainly: {feats}. "
                       "This is only a prompt to check in, not a judgement."))
    if not advice:
        advice.append(("All models", "On track", "No warning signals. Keep your current routine."))
    return advice


def study_plan(topics, items, done=None, days=7, start=None):
    """
    A simple 7-day plan built from the evidence:
      1. catch up on missed work first, 2. then the highest-priority topics (not marked done),
      3. finish with a re-quiz so the new evidence updates the priorities.
    """
    start = start or datetime.now()
    done = done or {}
    tasks = []
    missed = items[items["status"] == "Not submitted"] if len(items) else items
    for _, it in missed.iterrows():
        tasks.append(("Catch up", f"Complete or review '{it['title']}' ({it['category']}, week {int(it['week']) + 1})"))
    low = items[(items["used_pct"] < 50)] if len(items) else items
    for _, it in low.iterrows():
        tasks.append(("Review feedback", f"Go through the feedback on '{it['title']}' ({it['used_pct']:.0f}%)"))
    for _, r in topics[~topics["topic"].map(lambda t: done.get(t, False))].head(4).iterrows():
        tasks.append(("Practise", f"{r['topic']}: {r['practice']}"))
        tasks.append(("Check", f"Take the {r['topic']} quiz again to update your mastery"))
    if not tasks:
        tasks.append(("Maintain", "Keep your current routine and take one quiz on any topic"))
    plan = []
    for d in range(days):
        # keep the order (most urgent first) and spread the tasks evenly over the days
        lo, hi = round(d * len(tasks) / days), round((d + 1) * len(tasks) / days)
        day_tasks = tasks[lo:hi] if len(tasks) > days else ([tasks[d]] if d < len(tasks) else [])
        if not day_tasks:
            day_tasks = [("Rest / light revision", "Short review of today's notes (20 minutes)")]
        plan.append({"day": (start + timedelta(days=d)).strftime("%a %d %b"), "tasks": day_tasks})
    return plan


def summary_report(name, profile, prediction, topics, advice):
    """Plain-text report the student can download."""
    lines = [f"NeuroLearn AI - Progress summary for {name}",
             f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
             f"Course: {profile.get('course_name')}", "",
             "MODEL ESTIMATES (estimates, not guaranteed results)",
             f"  Risk of Fail/Withdraw (MLP): {prediction['risk_prob']:.0%} "
             f"[{prediction['risk_level']}], range {prediction['risk_interval'][0]:.0%}-"
             f"{prediction['risk_interval'][1]:.0%}",
             f"  Forecast future assessment average (LSTM): {prediction['future_score']:.0f}/100, "
             f"range {prediction['future_interval'][0]:.0f}-{prediction['future_interval'][1]:.0f}",
             f"  Unusual-pattern flag (Autoencoder): {'YES' if prediction['flagged'] else 'no'} "
             f"(error {prediction['recon_error']:.3f}, threshold {prediction['threshold']:.3f})", "",
             "REVISION PRIORITIES"]
    for i, r in topics.iterrows():
        lines.append(f"  {i + 1}. {r['topic']} (priority {r['priority']:.2f}) - {r['evidence']}")
        lines.append(f"     Practice: {r['practice']}")
    lines += ["", "ADVICE"] + [f"  - [{s}] {t}: {d}" for s, t, d in advice]
    lines += ["", "Note: these outputs support learning; they do not replace your instructor."]
    return "\n".join(lines)


__all__ = ["rank_topics", "general_advice", "summary_report", "topic_mastery", "config"]


def subject_advice(pred, status_df, assessments, today=None):
    """Plain-language advice for one subject, each with the evidence it came from."""
    from datetime import date as _date
    today = pd.Timestamp(today or _date.today())
    f, out = pred["features"], []
    pp = pred["pass_prob"]
    if pp < 0.5:
        out.append(("MLP", "Chance of passing needs attention",
                    f"The model estimates a {pp:.0%} chance of passing based on your marks and submissions so far. "
                    "Focus on the topics below and talk to your teacher early.", "bad"))
    elif pp < 0.7:
        out.append(("MLP", "Chance of passing can improve",
                    f"Estimated chance of passing: {pp:.0%}. Steady weekly work will raise it.", "warn"))
    if f["missed_submissions"] >= 1:
        out.append(("Marks", "Missed work",
                    f"{int(f['missed_submissions'])} of {int(f['total_due'])} assessments were not submitted.", "bad"))
    if f["late_submissions"] >= 1:
        out.append(("Marks", "Late submissions", f"{int(f['late_submissions'])} submission(s) were late.", "warn"))
    if not status_df.empty:
        ns = status_df[status_df["status"] == "Not started"]["name"].tolist()
        weak = status_df[status_df["status"] == "Weak"]["name"].tolist()
        if ns:
            out.append(("Syllabus", f"{len(ns)} topic(s) not started", ", ".join(ns[:4]) + (" …" if len(ns) > 4 else ""), "warn"))
        if weak:
            out.append(("Syllabus", f"{len(weak)} weak topic(s)", ", ".join(weak[:4]) + (" …" if len(weak) > 4 else ""), "warn"))
    if len(assessments):
        up = assessments[(assessments["status"] == "Upcoming") & (pd.to_datetime(assessments["date"]) >= today)
                         & (pd.to_datetime(assessments["date"]) <= today + pd.Timedelta(days=7))]
        for a in up.itertuples():
            out.append(("Calendar", f"{a.title} on {pd.Timestamp(a.date):%a %d %b}",
                        f"Covers: {a.topics or 'topics not listed'}.", "info"))
    if f["total_submitted"] > 0 and pred["future_score"] < f["overall_avg"] - 10:
        out.append(("LSTM", "Forecast is below your current average",
                    f"Average so far {f['overall_avg']:.0f}%, forecast for the coming work {pred['future_score']:.0f}%.", "warn"))
    if pred["flagged"]:
        out.append(("Autoencoder", "Unusual pattern - worth a look",
                    "Your record differs from typical patterns. This is a prompt to check in, not a judgement.", "info"))
    if not out:
        out.append(("All models", "On track", "No warning signals. Keep your current routine.", "ok"))
    return out
