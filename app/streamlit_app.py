"""
NeuroLearn AI - dashboard (student + instructor views).

Run from the project folder:
    python -m streamlit run app/streamlit_app.py
"""
import json
import os
import random
import re
import secrets
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
from src import clos as clo_mod, config, database as db, exams as ex, lectures as lec, question_gen as qg  # noqa: E402
from src.grades import DEFAULT_SCALE, gpa, grade_for  # noqa: E402
from src.inference import FRIENDLY, ModelsNotTrained, NeuroLearnModels  # noqa: E402
from src.preparation import (STATUS_ICON, clo_readiness, lecture_coverage, personal_calibration,  # noqa: E402
                             plan_week, prep_vs_marks, readiness, subject_readiness, topic_priorities, topic_status)
from src.quiz_bank import TOPICS as PY_TOPICS  # noqa: E402
from src.recommend import subject_advice  # noqa: E402
from src.report import CSS as REPORT_CSS, html_report  # noqa: E402

st.set_page_config(page_title="NeuroLearn AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
K = config.CUTOFF_WEEKS
FILES_NOTE = (" The original files are not kept online, only their text." if db.online()
              else " The files stay on this computer.")
PCFG = {"displayModeBar": False}


# ===================================================================== helpers
@st.cache_resource
def upgrade_db(path, schema):
    """Add any new tables/columns to the existing database (never resets or deletes data).
    Runs once per path and schema version, so a running app picks up new columns after an update."""
    db.init_db(None if db.online() else path)
    if db.online():
        db.seed_online_demo()
        # the demo password is public, so online the instructor account needs its own (or stays locked)
        with db.connect() as con:
            r = con.execute("SELECT id FROM users WHERE username = 'instructor' AND is_demo = 1").fetchone()
            if r:
                db.set_password(con, r[0], os.environ.get("INSTRUCTOR_PASSWORD", "").strip() or secrets.token_urlsafe(24))
    return True


COOKIE = "nl_session"


def sign_in(user_id):
    """Remember the visitor in a cookie too: online, the server may drop a connection at any time."""
    st.session_state.uid = int(user_id)
    with db.connect() as con:
        st.session_state.token = db.start_session(con, int(user_id))
    st.session_state.pop("signed_out", None)


def restore_sign_in():
    if "uid" in st.session_state or st.session_state.get("signed_out"):
        return
    token = st.context.cookies.get(COOKIE)
    if token:
        with db.connect() as con:
            user_id = db.session_user(con, token)
        if user_id is not None:
            st.session_state.uid, st.session_state.token = user_id, token


@st.cache_resource
def load_models():
    return NeuroLearnModels()


@st.cache_data
def _json(path, mtime):
    return json.loads(Path(path).read_text())


def metrics():
    p = config.REPORTS_DIR / "metrics.json"
    return _json(str(p), p.stat().st_mtime) if p.exists() else None


def data_report():
    p = config.REPORTS_DIR / "data_report.json"
    return _json(str(p), p.stat().st_mtime) if p.exists() else None


def plot(fig, key, height=None):
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, config=PCFG, key=key, theme=None)


def synthetic():
    return (config.RAW_DIR / "SYNTHETIC_DATA.txt").exists()


def uid():
    return st.session_state.uid


def pct(x, d=0):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}%"


def subject_ctx(user_id, sid):
    """Everything known about one subject: data, preparation, model outputs, advice."""
    with db.connect() as con:
        sub = db.get_subject(con, sid)
        prof = db.get_profile(con, user_id)
        topics = db.get_topics(con, sid)
        A = db.get_assessments(con, user_id, sid)
        S = db.get_sessions(con, user_id, sid)
        Q = db.get_topic_quiz_attempts(con, user_id, sid)
        L, LT = db.get_lectures(con, sid), db.get_lecture_topics(con, sid)
        CL, CT = db.get_clos(con, sid), db.get_clo_topics(con, sid)
        E = db.get_exams(con, sid)
    models = load_models()
    weekly = db.weekly_for_subject(sub, A)
    static = db.static_inputs(sub, prof, models.feature_means["date_registration"])
    pred = models.predict(weekly, static)
    status = topic_status(topics, S, A, quiz_attempts=Q, lecture_cover=lecture_coverage(L, LT))
    clos = clo_readiness(status, CL, CT)
    ready = subject_readiness(status, clos)
    study_ready = readiness(status, "study_prep")
    pairs = prep_vs_marks(topics, S, A)
    calib = personal_calibration(pairs, 100 * study_ready) if not np.isnan(study_ready) else None
    known = set(L["id"].astype(int)) if len(L) else set()
    scopes = {int(e.id): ex.exam_topic_ids([i for i in e.lecture_ids if i in known], LT, topics["id"])
              for e in E.itertuples()}
    exam_ready = {i: ex.exam_readiness(status, t, ex.scope_clos(status, CL, CT, t)) for i, t in scopes.items()}
    upE = E[pd.to_datetime(E["date"]) >= pd.Timestamp.today().normalize()] if len(E) else E
    A_plan = pd.concat([A, ex.exams_as_assessments(upE, scopes)], ignore_index=True) if len(upE) else A
    pri = topic_priorities(status, A_plan, sub, pred["pass_prob"])
    f = pred["features"]
    has_marks = f["total_submitted"] > 0
    with db.connect() as con:
        db.log_prediction(con, user_id, sid, pred, 0 if np.isnan(ready) else ready)
    return dict(subject=sub, profile=prof, topics=topics, A=A, S=S, lectures=L, lecture_topics=LT, clos=clos,
                clo_list=CL, clo_topics=CT, exams=E, exam_scopes=scopes, exam_ready=exam_ready,
                weekly=weekly, static=static, pred=pred,
                status=status, readiness=ready, study_readiness=study_ready, pairs=pairs, calib=calib,
                priorities=pri, advice=subject_advice(pred, status, A), has_marks=has_marks,
                grade=grade_for(pred["future_score"], prof["grade_scale"]),
                current_avg=f["overall_avg"] if has_marks else None,
                explanation=models.explain(f))


def subjects_of(user_id):
    with db.connect() as con:
        return db.get_subjects(con, user_id)


def pick_subject(subjects, key="sid"):
    if subjects.empty:
        ui.callout("You have no subjects yet. Add one with <b>➕ Add subject</b>.", "info")
        st.stop()
    names = dict(zip(subjects["id"], subjects["name"]))
    cur = st.session_state.get(key)
    default = cur if cur in names else int(subjects["id"].iloc[0])
    sid = st.segmented_control("Subject", list(names), default=default, format_func=names.get, key=f"pick_{key}") or default
    st.session_state[key] = sid
    return int(sid)


def score_color(frac):
    return ui.GREEN if frac >= .75 else ui.AMBER if frac >= .5 else ui.RED


def note():
    st.caption("Forecasts and chances come from neural networks trained on OULAD; preparation comes from your own "
               "study log and marks. Estimates, not guaranteed results.")


# ===================================================================== sign-in
def login_page():
    if st.session_state.get("signed_out"):
        ui.browser_cookie(COOKIE, "", 0)
    st.markdown("<div class='g-login'><div class='g-brand' style='justify-content:center'><div class='logo'>🧠</div></div>"
                "<h1 style='font-size:2.6rem;font-weight:800;letter-spacing:-.04em;margin:10px 0 0'>NeuroLearn AI</h1>"
                "<p class='g-muted' style='font-size:1.05rem'>Know what you've covered. See where you're heading.</p></div>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        if synthetic():
            ui.callout("Models are trained on <b>synthetic test data</b>. Load OULAD for real results.", "warn")
        t1, t2 = st.tabs(["Sign in", "Create account"])
        with t1:
            with st.form("login"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", type="primary", width="stretch"):
                    with db.connect() as con:
                        user = db.authenticate(con, u, p)
                    if user:
                        sign_in(user["id"])
                        st.rerun()
                    st.error("Wrong username or password.")
            if db.online():
                st.caption("Demo: **student01** … **student12** · password **demo123**. Demo accounts are shared by "
                           "everyone; create your own account for your own data.")
            else:
                st.caption("Demo: **student01** … **student12** or **instructor** · password **demo123**")
        with t2:
            with st.form("register"):
                name = st.text_input("Full name")
                u = st.text_input("Username")
                p = st.text_input("Password (min. 6 characters)", type="password")
                prog = st.text_input("Programme", placeholder="e.g. BS Computer Science")
                c1, c2 = st.columns(2)
                sem = c1.number_input("Semester", 1, 12, 1)
                ch = c2.number_input("Total credit hours this semester", 1, 30, 17)
                if st.form_submit_button("Create account", type="primary", width="stretch"):
                    try:
                        with db.connect() as con:
                            new = db.create_user(con, u, name, "student", p)
                            db.save_profile(con, new, prog, sem, ch, 3)
                        sign_in(new)
                        st.session_state.onboarding = True
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))
            st.caption("Passwords are stored only as salted hashes.")
    ui.glass_fx()


def sidebar(user):
    with st.sidebar:
        st.markdown("<div class='g-brand'><div class='logo'>🧠</div><b>NeuroLearn AI</b></div>", unsafe_allow_html=True)
        st.caption(f"{user['display_name']} · {user['role']}")
        dark = st.toggle("Dark mode", value=ui.theme() == "dark", key="dark_toggle")
        want = "dark" if dark else "light"
        if want != ui.theme():
            st.session_state.theme = want
            with db.connect() as con:
                db.set_theme(con, user["id"], want)
            st.rerun()
        if st.button("Sign out", width="stretch"):
            with db.connect() as con:
                db.end_session(con, st.session_state.get("token"))
            for k in list(st.session_state):          # nothing of this student stays for the next one
                del st.session_state[k]
            st.session_state.signed_out = True
            st.rerun()
        ui.glass_fx()


# ===================================================================== student: home
def page_home():
    with db.connect() as con:
        user, prof = db.get_user(con, uid()), db.get_profile(con, uid())
        allA = db.get_assessments(con, uid())
        allS = db.get_sessions(con, uid())
    subs = subjects_of(uid())
    hour = pd.Timestamp.now().hour
    greet = "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"
    ctxs = [subject_ctx(uid(), int(s)) for s in subs["id"]]
    g = gpa([(c["subject"]["credit_hours"], c["grade"][1]) for c in ctxs if c["has_marks"]])
    ui.hero(f"{greet}, {user['display_name'].split()[0]}",
            f"{ui.e(prof.get('program') or 'Your semester')} · semester {prof.get('semester') or 1} · "
            f"{len(subs)} subject(s)" + (f" · expected GPA <b>{g:.2f}</b>" if g is not None else ""), "OVERVIEW")
    if synthetic():
        ui.callout("Models are currently trained on <b>synthetic test data</b>, not real OULAD.", "warn")
    if subs.empty:
        ui.callout("Start by adding the subjects you are taking this semester.", "info")
        add_subject_button("home_add_empty")
        return

    week_ago = pd.Timestamp.today().normalize() - pd.Timedelta(days=6)
    hours_week = allS[pd.to_datetime(allS["date"]) >= week_ago]["hours"].sum() if len(allS) else 0
    all_status = pd.concat([c["status"] for c in ctxs]) if ctxs else pd.DataFrame()
    up = allA[(allA["status"] == "Upcoming") & (pd.to_datetime(allA["date"]) >= pd.Timestamp.today().normalize())] if len(allA) else allA
    k = st.columns(4)
    ui.kpi(k[0], "Expected GPA", f"{g:.2f}" if g is not None else "-", "from AI marks forecasts", "🎓")
    ui.kpi(k[1], "Studied this week", f"{hours_week:g} h", f"goal {7 * (prof.get('daily_study_hours') or 3):g} h", "⏱️")
    n_ready = int((all_status["status"] == "Ready").sum()) if len(all_status) else 0
    ui.kpi(k[2], "Topics ready", f"{n_ready}/{len(all_status)}",
           f"{int((all_status['status'] == 'Not started').sum()) if len(all_status) else 0} not started", "✅")
    today_ = pd.Timestamp.today().normalize()
    coming = [{"date": pd.Timestamp(r.date), "title": r.title, "sid": r.subject_id, "info": r.topics or "topics not listed",
               "exam": False} for r in up.itertuples()]
    for cx in ctxs:
        E = cx["exams"]
        for e in E[pd.to_datetime(E["date"]) >= today_].itertuples() if len(E) else []:
            rd = cx["exam_ready"].get(int(e.id), np.nan)
            n_l = len(e.lecture_ids)
            coming.append({"date": pd.Timestamp(e.date), "title": f"{e.name} ({e.type})", "sid": cx["subject"]["id"],
                           "info": (f"lectures: {n_l}" if n_l else "all topics") +
                                   ("" if np.isnan(rd) else f" · readiness {rd:.0%}"), "exam": True})
    coming.sort(key=lambda x: x["date"])
    n_ex = sum(x["exam"] for x in coming)
    ui.kpi(k[3], "Upcoming", f"{len(coming)}", f"{n_ex} exam(s) · {len(coming) - n_ex} other", "🗓️")

    h1, h2 = st.columns([4, 1.3], vertical_alignment="bottom")
    with h1:
        ui.section(f"Your subjects ({len(subs)})")
    with h2:
        add_subject_button("home_add")
    cols = st.columns(min(3, len(ctxs)) or 1)
    for i, c in enumerate(ctxs):
        p, s = c["pred"], c["subject"]
        r = 0 if np.isnan(c["readiness"]) else c["readiness"]
        grade = c["grade"][0] if c["has_marks"] else "-"
        cols[i % len(cols)].markdown(
            f"<div class='g-card'><div class='g-row'><div><div style='font-weight:700;font-size:1.05rem'>{ui.e(s['name'])}</div>"
            f"<div class='g-muted'>{ui.e(' · '.join(x for x in [s.get('code'), f"{s['credit_hours']:g} credit hours"] if x))}</div></div>"
            f"{ui.pill(grade, ui.INDIGO)}</div><div class='g-ring' style='margin-top:12px'>{ui.ring_svg(r, score_color(r))}"
            f"<div><div class='g-muted'>Syllabus readiness</div>"
            f"<div style='margin-top:4px'><b>{p['future_score']:.0f}%</b> <span class='g-muted'>forecast marks</span></div>"
            f"<div><b>{p['pass_prob']:.0%}</b> <span class='g-muted'>chance of passing</span></div>"
            f"<div class='g-muted' style='margin-top:4px'>{int((c['status']['status'] == 'Not started').sum())} not started · "
            f"{int((c['status']['status'] == 'Weak').sum())} weak</div></div></div></div>", unsafe_allow_html=True)
        if cols[i % len(cols)].button("Open workspace →", key=f"open_ws_{s['id']}", type="tertiary"):
            st.session_state.sid = int(s["id"])
            st.switch_page(PAGES["workspace"])
        cols[i % len(cols)].write("")

    a, b = st.columns([3, 2], gap="large")
    with a:
        ui.section("Study hours · last 14 days")
        if len(allS):
            s14 = allS[pd.to_datetime(allS["date"]) >= pd.Timestamp.today().normalize() - pd.Timedelta(days=13)]
            days = pd.date_range(pd.Timestamp.today().normalize() - pd.Timedelta(days=13), periods=14)
            piv = s14.assign(d=pd.to_datetime(s14["date"])).pivot_table(index="d", columns="subject", values="hours",
                                                                       aggfunc="sum").reindex(days).fillna(0)
            fig = go.Figure()
            for i, col in enumerate(piv.columns):
                fig.add_bar(x=piv.index, y=piv[col], name=col, marker_color=ui.SERIES[i % len(ui.SERIES)])
            fig.add_hline(y=prof.get("daily_study_hours") or 3, line_dash="dot", line_color=ui.GRAY,
                          annotation_text="daily goal")
            fig.update_layout(barmode="stack", yaxis_title="hours", xaxis=dict(tickformat="%d %b"))
            plot(fig, "home_hours", 320)
        else:
            ui.callout("No study sessions yet - log one in a subject's <b>Study log</b> tab.", "info")
    with b:
        ui.section("Coming up")
        if coming:
            names = dict(zip(subs["id"], subs["name"]))
            for r in coming[:6]:
                days = (r["date"] - today_).days
                st.markdown(f"<div class='g-card' style='padding:12px 16px;margin-bottom:8px'><div class='g-row'><div>"
                            f"{'📝 ' if r['exam'] else ''}<b>{ui.e(r['title'])}</b> <span class='g-muted'>· "
                            f"{ui.e(names.get(r['sid'], ''))}</span><br><span class='g-muted'>{ui.e(r['info'])}</span></div>"
                            f"{ui.pill('today' if days == 0 else f'in {days} d', ui.RED if days <= 3 else ui.BLUE)}</div></div>",
                            unsafe_allow_html=True)
        else:
            st.markdown("<div class='g-muted'>Nothing scheduled. Add exams on a subject's <b>Exam prep</b> tab and "
                        "quizzes or assignments on <b>Assessments</b>.</div>", unsafe_allow_html=True)
    note()


# ===================================================================== student: adding subjects
WORKSPACE_TABS = ["Overview", "Lectures", "Notes", "Ask AI", "CLOs", "Assessments", "Exam prep", "Quiz", "Study log"]
PAGES = {}   # filled in main(): name -> st.Page, used for st.switch_page


def subject_fields(prefix):
    """The inputs for a new subject (used in the dialog and in onboarding). Returns a dict."""
    c = st.columns([2, 1])
    name = c[0].text_input("Subject name", placeholder="e.g. Artificial Neural Networks", key=f"{prefix}_name")
    code = c[1].text_input("Course code (optional)", placeholder="CS-462", key=f"{prefix}_code")
    c = st.columns(3)
    ch = c[0].number_input("Credit hours", 1.0, 6.0, 3.0, 0.5, key=f"{prefix}_ch")
    start = c[1].date_input("Semester start", date.today() - timedelta(weeks=4), key=f"{prefix}_start")
    teacher = c[2].text_input("Teacher (optional)", key=f"{prefix}_teacher")
    return dict(name=name, code=code, credit_hours=ch, start_date=start, teacher=teacher)


def create_subject(f, topics_text=""):
    """Save a new subject (+ optional topics). Raises ValueError with a friendly message."""
    with db.connect() as con:
        sid = db.add_subject(con, uid(), f["name"], f["code"], f["credit_hours"], f["start_date"], teacher=f["teacher"])
        n = db.add_topics(con, sid, topics_text.splitlines()) if topics_text.strip() else 0
    return sid, n


@st.dialog("Add a subject")
def add_subject_dialog():
    with st.form("dlg_add_subject"):
        f = subject_fields("dlg")
        topics = st.text_area("Syllabus topics (optional) - one per line", height=110,
                              placeholder="Introduction to ANN\nPerceptron\nBackpropagation")
        st.caption("You can also add topics later, or let NeuroLearn find them in your lectures.")
        ok = st.form_submit_button("Add subject", type="primary")
    if ok:
        try:
            sid, n = create_subject(f, topics)
        except ValueError as err:
            st.error(str(err))
            return
        st.session_state.sid = sid
        if n:
            st.session_state.gen_for = sid
        st.toast(f"{f['name'].strip()} added", icon="✅")
        if "workspace" in PAGES:
            st.switch_page(PAGES["workspace"])
        st.rerun()


def add_subject_button(key):
    if st.button("➕ Add subject", key=key, type="secondary", width="stretch"):
        add_subject_dialog()


def page_onboarding():
    """Shown right after sign-up: add several subjects one after another, then Done."""
    ui.hero("Add your subjects", "Add every course you are taking this semester - one after another. "
            "You can change details or add more later.", "WELCOME")
    subs = subjects_of(uid())
    a, b = st.columns([3, 2], gap="large")
    with a:
        with st.form("onb_add", clear_on_submit=True):
            f = subject_fields("onb")
            if st.form_submit_button("➕ Add this subject", type="primary"):
                try:
                    create_subject(f)
                    st.toast(f"{f['name'].strip()} added - add the next one", icon="✅")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))
    with b:
        ui.section(f"Your subjects ({len(subs)})")
        if subs.empty:
            st.markdown("<div class='g-muted'>None yet. Add your first subject on the left.</div>",
                        unsafe_allow_html=True)
        for s in subs.itertuples():
            extra = " · ".join(x for x in [s.code, f"{s.credit_hours:g} credit hours", s.teacher]
                               if isinstance(x, str) and x.strip())   # empty values come back as None / NaN
            st.markdown(f"<div class='g-card' style='padding:12px 16px;margin-bottom:8px'><b>{ui.e(s.name)}</b><br>"
                        f"<span class='g-muted'>{ui.e(extra)}</span></div>", unsafe_allow_html=True)
        st.write("")
        if st.button("Done", type="primary" if len(subs) else "secondary", width="stretch",
                     help="Go to your dashboard. You can add more subjects any time with ➕ Add subject."):
            st.session_state.pop("onboarding", None)
            st.rerun()


# ===================================================================== student: subject workspace
def page_workspace():
    subs = subjects_of(uid())
    if subs.empty:
        ui.hero("Subjects", "One workspace per subject: lectures, CLOs, assessments, exam prep, quiz and study log.",
                "WORKSPACE")
        ui.callout("You have no subjects yet. Add your first one to get started.", "info")
        add_subject_button("ws_add_empty")
        return
    top, right = st.columns([4, 1.3], vertical_alignment="bottom")
    with top:
        sid = pick_subject(subs)
    with right:
        add_subject_button("ws_add")
    with db.connect() as con:
        sub = db.get_subject(con, sid)
    info = " · ".join(ui.e(x) for x in [sub.get("code"), f"{sub['credit_hours']:g} credit hours",
                                         sub.get("teacher") and f"Teacher: {sub['teacher']}"]
                      if isinstance(x, str) and x.strip())
    ui.hero(sub["name"], info, "SUBJECT WORKSPACE")
    pending = st.session_state.pop("gen_for", None)
    with st.container():          # fixed slot, so messages here never move the tabs below
        if pending is not None:
            fill_questions(pending)
    c = subject_ctx(uid(), sid)
    # a key keeps the chosen tab when the page reruns (e.g. after saving a form)
    t = dict(zip(WORKSPACE_TABS, st.tabs(WORKSPACE_TABS, key="ws_tabs", on_change="rerun")))
    with t["Overview"]:
        overview_tab(sid, c)
    with t["Lectures"]:
        lectures_tab(sid, c)
    with t["Notes"]:
        notes_tab(sid)
    with t["Ask AI"]:
        assistant_tab(sid)
    with t["CLOs"]:
        clos_tab(sid, c)
    with t["Assessments"]:
        assessments_tab(sid, c)
    with t["Exam prep"]:
        exam_prep_tab(sid, c)
    with t["Quiz"]:
        quiz_tab(sid, c)
    with t["Study log"]:
        study_tab(sid)


def subject_settings(sid):
    with db.connect() as con:
        sub = db.get_subject(con, sid)
    with st.expander("⚙️ Subject details"):
        with st.form(f"edit_subject_{sid}"):
            c = st.columns(3)
            name = c[0].text_input("Name", sub["name"])
            code = c[1].text_input("Code", sub["code"] or "")
            teacher = c[2].text_input("Teacher", sub.get("teacher") or "")
            c = st.columns(4)
            ch = c[0].number_input("Credit hours", 1.0, 6.0, float(sub["credit_hours"] or 3), 0.5)
            start = c[1].date_input("Semester start", pd.Timestamp(sub["start_date"]).date())
            weeks = c[2].number_input("Weeks", 8, 24, int(sub["weeks"] or 16))
            exam = c[3].date_input("Final exam", pd.Timestamp(sub["exam_date"]).date() if sub["exam_date"] else None)
            prev = st.number_input("Times taken before", 0, 5, int(sub["prev_attempts"] or 0))
            if st.form_submit_button("Save details"):
                with db.connect() as con:
                    db.update_subject(con, sid, uid(), name=name, code=code, credit_hours=ch, start_date=start,
                                      weeks=weeks, exam_date=exam, prev_attempts=prev, teacher=teacher.strip() or None)
                st.rerun()
        st.markdown(f"<div class='g-muted'>Deleting <b>{ui.e(sub['name'])}</b> permanently removes its syllabus, "
                    "marks, study log, quiz questions, lectures (and their files) and notes.</div>", unsafe_allow_html=True)
        sure = st.checkbox("I understand, delete this subject", key=f"del_ok_{sid}")
        if st.button("Delete subject", disabled=not sure, key=f"del_{sid}"):
            with db.connect() as con:
                db.delete_subject(con, sid, uid())
            lec.remove_subject_files(uid(), sid)
            st.session_state.pop("sid", None)
            st.rerun()


# ===================================================================== workspace: lectures, notes, ask AI
@st.cache_data(ttl=60, show_spinner=False)
def _ai_providers():
    return qg.providers()


def ai_limit_reached():
    """Online, the AI key is shared, so every student has a daily limit."""
    if not db.online():
        return False
    with db.connect() as con:
        used = db.ai_usage_today(con, uid())
    return len(used) > 0 and int(used["requests"].sum()) >= config.AI_DAILY_LIMIT


def ai_providers():
    """Free AI providers this student can use now (providers are checked at most once a minute)."""
    return [] if ai_limit_reached() else _ai_providers()


def ai_allowed(sub):
    """AI may read this subject's lectures: the student allows it AND a provider is set up."""
    return bool(sub.get("ai_lectures", 1)) and bool(ai_providers())


def log_ai(feature, provider, tokens):
    if provider is None:
        return
    with db.connect() as con:
        db.log_ai_usage(con, uid(), feature, provider.name, provider.model, tokens)


def ai_status_line(sub):
    plist = ai_providers()
    with db.connect() as con:
        used = db.ai_usage_today(con, uid())
    n = int(used["requests"].sum()) if len(used) else 0
    if ai_limit_reached():
        return f"AI: you have used today's {config.AI_DAILY_LIMIT} AI requests. Everything still works without AI."
    if not plist:
        return "AI: not set up, so everything works without AI (add a free key to get AI notes and answers)."
    if not sub.get("ai_lectures", 1):
        return (f"AI: {plist[0].label} · your lectures are private, so notes are made without AI · "
                f"AI requests today: {n}")
    return (f"AI: {plist[0].label} · AI requests today: {n} (the free limit is about 100 a day per model, "
            f"{len(plist)} model(s) available)")


def lecture_topic_rows(topics, lecture_topics, lid):
    return topics[topics["id"].isin(lecture_topics.loc[lecture_topics["lecture_id"] == lid, "topic_id"])]


def find_topics(sub, lid):
    """Suggest topics for one lecture (AI if allowed, else headings) and queue them for review."""
    with db.connect() as con:
        lecture, names = db.get_lecture(con, lid), db.get_topics(con, sub["id"])["name"].tolist()
    r = lec.suggest_topics(sub["name"], lecture["title"], lecture["text"] or "", names, use_ai=ai_allowed(sub))
    log_ai("topics", r["provider"], r["tokens"])
    st.session_state.setdefault("topic_review", {})[lid] = r
    return r


def process_uploads(sub, files):
    """Save each file, read its text, number and title it, and suggest its topics. Returns messages."""
    sid = int(sub["id"])
    with db.connect() as con:
        have = set(db.get_lectures(con, sid)["file_name"].dropna())
    files = sorted(files, key=lambda f: (lec.guess_number(f.name) or 999, f.name.lower()))
    msgs, bar = [], st.progress(0.0, text="Reading lectures…")
    use_ai = ai_allowed(sub)
    for i, f in enumerate(files, 1):
        bar.progress((i - 1) / len(files), text=f"Reading {i}/{len(files)}: {f.name}")
        if f.name in have:
            msgs.append(("warn", f"<b>{ui.e(f.name)}</b> was uploaded before, skipped."))
            continue
        data = f.getvalue()
        r = lec.extract(data, f.name)
        text, source = r["text"], "file"
        if r["kind"] in ("png", "jpg"):
            source = "none"
            if use_ai and not st.session_state.get("vision_off"):
                try:
                    text, p, tokens = qg.read_image(data, f"image/{'png' if r['kind'] == 'png' else 'jpeg'}")
                    log_ai("photo", p, tokens)
                    source = "ai"
                except qg.GenerationError:
                    st.session_state.vision_off = True        # this key has no vision model: don't try again
        elif r["error"]:
            msgs.append(("warn", f"<b>{ui.e(f.name)}</b>: {ui.e(r['error'])}. You can paste its text later."))
            if r["error"].startswith("'."):
                continue
        with db.connect() as con:
            num = lec.guess_number(f.name)
            taken = set(db.get_lectures(con, sid)["number"])
            num = num if num and num not in taken else db.next_lecture_number(con, sid)
            path = lec.save_upload(uid(), sid, f.name, data, pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f"))
            title = lec.guess_title(f.name, r["title"])
            lid = db.add_lecture(con, uid(), sid, num, title, db.today(), f.name, path, r["kind"], text, source)
        have.add(f.name)
        if text.strip():
            bar.progress((i - 0.5) / len(files), text=f"Finding topics {i}/{len(files)}: {title}")
            find_topics(sub, lid)
        elif r["kind"] in ("png", "jpg"):
            msgs.append(("info", f"<b>{ui.e(f.name)}</b>: photo saved, text not extracted (no AI that can read "
                                 "images). Open the lecture's <b>⋯</b> menu to type or paste its text."))
        msgs.append(("ok", f"Added <b>Lecture {num}: {ui.e(title)}</b>"))
    bar.empty()
    return msgs


def topic_review(sub, lid, r):
    """Let the student check suggested topics before they go into the syllabus."""
    with db.connect() as con:
        lecture, existing = db.get_lecture(con, lid), db.get_topics(con, sub["id"])["name"].tolist()
    if not lecture:
        st.session_state["topic_review"].pop(lid, None)
        return
    src = "suggested by AI" if r["source"] == "ai" else "taken from the slide titles and headings"
    with st.container(border=True):
        st.markdown(f"**Review topics · Lecture {lecture['number']}: {ui.e(lecture['title'])}**")
        st.caption(f"Topics {src}. Untick what you don't need and fix names. A topic with the same name as one in "
                   "your syllabus is linked to it instead of being added twice. Add rows at the bottom.")
        if r.get("message") and r["source"] != "ai" and ai_providers() and sub.get("ai_lectures", 1):
            st.caption(f"AI was not used: {r['message']}")
        df = pd.DataFrame([{"keep": True, "topic": t["topic"], "description": t["description"],
                            "in_syllabus": "already in syllabus" if lec.match_existing(t["topic"], existing) else "new"}
                           for t in r["topics"]] or [{"keep": True, "topic": "", "description": "", "in_syllabus": ""}])
        ed = st.data_editor(df, key=f"rev_{lid}", hide_index=True, num_rows="dynamic", width="stretch",
                            column_config={"keep": st.column_config.CheckboxColumn("Keep", default=True, width="small"),
                                           "topic": st.column_config.TextColumn("Topic", width="medium"),
                                           "description": st.column_config.TextColumn("What it is about", width="large"),
                                           "in_syllabus": st.column_config.TextColumn("Syllabus", disabled=True)})
        a, b, _ = st.columns([1.1, 1, 3])
        if a.button("Save topics", type="primary", key=f"rev_save_{lid}"):
            names = [t for k, t in zip(ed["keep"], ed["topic"]) if k and isinstance(t, str) and t.strip()]
            with db.connect() as con:
                added, linked = db.save_lecture_topics(con, sub["id"], lid, names)
            st.session_state["topic_review"].pop(lid, None)
            if added:
                st.session_state.gen_for = int(sub["id"])          # quiz questions for the new topics
            st.toast(f"{linked} topic(s) linked to the lecture, {added} new in the syllabus", icon="✅")
            st.rerun()
        if b.button("Skip", key=f"rev_skip_{lid}"):
            st.session_state["topic_review"].pop(lid, None)
            st.rerun()


def set_lecture_flag(lid, field, key):
    with db.connect() as con:
        db.update_lecture(con, lid, **{field: int(bool(st.session_state[key]))})


def lecture_menu(sub, row):
    lid = int(row["id"])
    with st.popover("⋯", help="Edit, read topics again or delete this lecture"):
        with st.form(f"lec_edit_{lid}"):
            a, b = st.columns([1, 3])
            num = a.number_input("Number", 1, 99, int(row["number"]))
            title = b.text_input("Title", row["title"])
            when = st.date_input("Date", pd.Timestamp(row["date"]).date() if row["date"] else None)
            text = st.text_area("Lecture text", row["text"] or "", height=200,
                                help="Fix the text, or paste it for photos and scanned PDFs. "
                                     "Lines starting with '## ' are headings, '- ' are points.")
            if st.form_submit_button("Save lecture"):
                with db.connect() as con:
                    db.update_lecture(con, lid, number=int(num), title=title.strip() or row["title"],
                                      date=str(when) if when else None, text=text,
                                      text_source=row["text_source"] if text == (row["text"] or "") else "typed")
                st.rerun()
        if st.button("Find topics again", key=f"lec_topics_{lid}", disabled=not (row["text"] or "").strip()):
            find_topics(sub, lid)
            st.rerun()
        st.caption(f"File: {row['file_name'] or '-'} " + (" · only its text is kept online" if db.online() else " (kept on this computer)"))
        sure = st.checkbox("Delete this lecture and its notes", key=f"lec_del_ok_{lid}")
        if st.button("Delete lecture", key=f"lec_del_{lid}", disabled=not sure):
            with db.connect() as con:
                path = db.delete_lecture(con, lid)
            lec.remove_file(path)
            st.rerun()


def lectures_tab(sid, c):
    with db.connect() as con:
        sub, L = db.get_subject(con, sid), db.get_lectures(con, sid)
        topics, LT = db.get_topics(con, sid), db.get_lecture_topics(con, sid)
        notes = db.get_lecture_notes(con, subject_id=sid)
    # privacy + AI status
    a, b = st.columns([1.6, 3], vertical_alignment="center")
    allow = a.toggle("Allow AI to read my lectures", value=bool(sub.get("ai_lectures", 1)), key=f"ai_ok_{sid}",
                     help="Lecture text is sent to the chosen free AI provider (Groq / OpenRouter, or Ollama on this "
                          "computer) to find topics, write notes and answer questions." + FILES_NOTE)
    if allow != bool(sub.get("ai_lectures", 1)):
        with db.connect() as con:
            db.update_subject(con, sid, uid(), ai_lectures=int(allow))
        st.rerun()
    b.caption("Lecture text is sent to the AI provider only when this is on." + FILES_NOTE + " "
              + ai_status_line(sub))

    with st.expander("📤 Upload lectures", expanded=L.empty):
        st.caption("PDF, PowerPoint (PPTX), Word (DOCX) or photos (PNG/JPG). Choose several files at once; they are "
                   "numbered from their names (e.g. 'Lecture 3.pdf') and you can edit everything later."
                   + (" Online, each file can be up to 4 MB; compress larger ones first." if db.online() else ""))
        n = st.session_state.get(f"up_n_{sid}", 0)
        files = st.file_uploader("Lecture files", type=config.UPLOAD_TYPES, accept_multiple_files=True,
                                 key=f"up_{sid}_{n}", label_visibility="collapsed")
        if files and st.button(f"Add {len(files)} lecture(s)", type="primary", key=f"up_go_{sid}"):
            st.session_state[f"up_msgs_{sid}"] = process_uploads(sub, files)
            st.session_state[f"up_n_{sid}"] = n + 1                 # empties the uploader
            st.rerun()
    for kind, m in st.session_state.pop(f"up_msgs_{sid}", []):
        ui.callout(m, kind)

    for lid, r in list(st.session_state.get("topic_review", {}).items()):
        if lid in set(L["id"]):
            topic_review(sub, lid, r)

    ui.section(f"Lectures ({len(L)})")
    if L.empty:
        st.markdown("<div class='g-muted'>No lectures yet. Upload your slides or notes above.</div>",
                    unsafe_allow_html=True)
    else:
        status = c["status"].set_index("topic_id")["status"] if len(c["status"]) else pd.Series(dtype=str)
        h = st.columns([4, 1, 1, 1, 2, 0.6])
        for col, t in zip(h, ["Lecture", "Taught", "Studied", "Revised", "Topics ready", ""]):
            col.markdown(f"<div class='g-muted' style='font-size:.78rem'>{t}</div>", unsafe_allow_html=True)
        for _, row in L.iterrows():
            lid = int(row["id"])
            lt = lecture_topic_rows(topics, LT, lid)
            ready = int((status.reindex(lt["id"]) == "Ready").sum()) if len(lt) else 0
            n_notes = int((notes["lecture_id"] == lid).sum()) if len(notes) else 0
            cols = st.columns([4, 1, 1, 1, 2, 0.6], vertical_alignment="center")
            tags = " ".join(ui.pill(t) for t in lt["name"].head(6)) + (" …" if len(lt) > 6 else "")
            extra = []
            if not (row["text"] or "").strip():
                extra.append("no text yet")
            if n_notes:
                extra.append(f"📝 {n_notes} saved note(s)")
            cols[0].markdown(f"<b>{int(row['number'])}. {ui.e(row['title'])}</b> "
                             f"<span class='g-muted'>{' · '.join(extra)}</span><br>{tags or ''}",
                             unsafe_allow_html=True)
            for col, field, label in zip(cols[1:4], ["taught", "studied", "revised"],
                                         ["Taught in class", "Studied", "Revised"]):
                k = f"lec_{field}_{lid}"
                col.checkbox(label, value=bool(row[field]), key=k, label_visibility="collapsed",
                             on_change=set_lecture_flag, args=(lid, field, k))
            cols[4].markdown(f"{ui.bar(ready / len(lt) if len(lt) else 0)}<div class='g-muted' style='font-size:.78rem'>"
                             f"{ready}/{len(lt)} ready</div>" if len(lt) else
                             "<div class='g-muted' style='font-size:.78rem'>no topics</div>", unsafe_allow_html=True)
            with cols[5]:
                lecture_menu(sub, row)

    ui.section("All syllabus topics")
    st.caption("Topics from your lectures are added here. Edit names, planned study hours and importance directly in "
               "the table. Add rows at the bottom; select a row and press Delete to remove it.")
    edited = st.data_editor(
        topics[["id", "name", "planned_hours", "importance"]], key=f"topics_{sid}", num_rows="dynamic",
        hide_index=True, width="stretch",
        column_config={"id": None,
                       "name": st.column_config.TextColumn("Topic", required=True, width="large"),
                       "planned_hours": st.column_config.NumberColumn("Planned hours", min_value=0.5, max_value=100,
                                                                     step=0.5, default=4.0),
                       "importance": st.column_config.SelectboxColumn("Importance", options=list(db.IMPORTANCE),
                                                                      default="Medium")})
    c1, c2, _ = st.columns([1, 1.3, 2])
    if c1.button("Save syllabus", type="primary", key=f"save_syl_{sid}"):
        with db.connect() as con:
            db.save_topics(con, sid, edited)
        st.session_state.gen_for = sid
        st.toast("Syllabus saved", icon="✅")
        st.rerun()
    with c2.popover("Paste many topics"):
        txt = st.text_area("One topic per line", key=f"paste_{sid}")
        if st.button("Add topics", key=f"addt_{sid}"):
            with db.connect() as con:
                n = db.add_topics(con, sid, txt.splitlines())
            st.session_state.gen_for = sid
            st.toast(f"{n} topic(s) added", icon="✅")
            st.rerun()


def create_notes(sub, row, style, language):
    """Write notes for one lecture (AI if allowed, otherwise offline) and save them."""
    use_ai = ai_allowed(sub)
    box = st.empty()

    def progress(i, n):
        box.info(f"Writing notes… part {i} of {n}" if n > 1 else "Writing notes…", icon="✍️")

    def waiting(s):
        box.info(f"Waiting {s} s for the free AI limit (it resets every minute)…", icon="⏳")
    with st.spinner("Writing notes…"):
        r = lec.make_notes(sub["name"], row["title"], row["text"] or "", style, language, use_ai=use_ai,
                           on_progress=progress, on_wait=waiting) if use_ai else \
            lec.make_notes(sub["name"], row["title"], row["text"] or "", style, language, use_ai=False)
    box.empty()
    if not r["content"]:
        return r
    with db.connect() as con:
        db.save_lecture_notes(con, int(row["id"]), style, language, r["content"], r["source"], r["model"])
        for p, tokens in r.get("calls", []):                    # one row per AI request (long lectures: several)
            db.log_ai_usage(con, uid(), "notes", p.name, p.model, tokens)
    return r


def notes_tab(sid):
    with db.connect() as con:
        sub, L = db.get_subject(con, sid), db.get_lectures(con, sid)
        all_notes = db.get_lecture_notes(con, subject_id=sid)
    if L.empty:
        ui.callout("Upload your lectures on the <b>Lectures</b> tab first, then create notes from them here.", "info")
        return
    st.caption("Notes are made from your own lectures. Pick a style and a language, then create them; they are "
               "saved, so you can open them any time without using AI again. " + ai_status_line(sub))
    labels = {int(r.id): f"Lecture {int(r.number)}: {r.title}" for r in L.itertuples()}
    a, b = st.columns([2, 1])
    lid = a.selectbox("Lecture", list(labels), format_func=labels.get, key=f"notes_lec_{sid}")
    language = b.segmented_control("Notes language", lec.LANGUAGES, default="English", key=f"notes_lang_{sid}") \
        or "English"
    style = st.segmented_control("Style", list(lec.STYLES), default="Short & simple", key=f"notes_style_{sid}") \
        or "Short & simple"
    st.caption(lec.STYLES[style])
    row = L[L["id"] == lid].iloc[0]
    saved = all_notes[(all_notes["lecture_id"] == lid) & (all_notes["style"] == style)
                      & (all_notes["language"] == language)] if len(all_notes) else all_notes
    has_text = bool((row["text"] or "").strip())
    c1, c2, _ = st.columns([1.3, 1.3, 2])
    go_ = c1.button("Create notes" if saved.empty else "Create again", type="primary" if saved.empty else "secondary",
                    key=f"notes_go_{sid}", disabled=not has_text)
    if not has_text:
        st.caption("This lecture has no text yet. Paste it from the lecture's ⋯ menu on the Lectures tab.")
    if go_:
        r = create_notes(sub, row, style, language)
        if r["message"] and r["source"] == "offline" and ai_allowed(sub):
            st.session_state[f"notes_msg_{sid}"] = ("warn", "AI could not write these notes, so they were made "
                                                    f"without AI. {ui.e(r['message'])}")
        elif r["message"]:
            st.session_state[f"notes_msg_{sid}"] = ("warn", ui.e(r["message"]))
        st.rerun()
    msg = st.session_state.pop(f"notes_msg_{sid}", None)
    if msg:
        ui.callout(msg[1], msg[0])

    if not saved.empty:
        n = saved.iloc[0]
        made = pd.Timestamp(n["created_at"]).strftime("%d %b %H:%M")
        who = {"ai": f"AI notes by {n['model']}", "offline": "Made without AI, from the lecture text",
               "edited": "Edited by you"}[n["source"]]
        title = f"{sub['name']} · Lecture {int(row['number'])}: {row['title']}"
        st.caption(f"{who} · {made}" + (" · check AI notes against your lecture" if n["source"] == "ai" else ""))
        ver = st.session_state.get(f"notes_ver_{n['id']}", 0)        # new key after saving = switch turns off
        edit = c2.toggle("Edit notes", key=f"notes_edit_{n['id']}_{ver}")
        if edit:
            txt = st.text_area("Notes (Markdown)", n["content"], height=420, key=f"notes_txt_{n['id']}")
            if st.button("Save notes", key=f"notes_save_{n['id']}"):
                with db.connect() as con:
                    db.save_lecture_notes(con, lid, style, language, txt, "edited", n["model"])
                st.session_state[f"notes_ver_{n['id']}"] = ver + 1
                st.rerun()
        else:
            with st.container(border=True):
                st.markdown(n["content"])
        d1, d2, d3, _ = st.columns([1, 1.2, 1, 2])
        fname = re.sub(r"[^A-Za-z0-9]+", "_", f"{sub['name']}_lecture_{int(row['number'])}_{style}_{language}")
        d1.download_button("Word (.docx)", lec.to_docx(n["content"], title), f"{fname}.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           key=f"dl_docx_{n['id']}")
        d2.download_button("Printable page (PDF)", lec.to_html(n["content"], title, f"{style} · {language}"),
                           f"{fname}.html", "text/html", key=f"dl_html_{n['id']}",
                           help="Open it and choose File → Print → Save as PDF.")
        d3.download_button("Text (.md)", n["content"], f"{fname}.md", "text/markdown", key=f"dl_md_{n['id']}")
    other = all_notes[all_notes["lecture_id"] == lid] if len(all_notes) else all_notes
    other = other[~((other["style"] == style) & (other["language"] == language))] if len(other) else other
    if len(other):
        st.caption("Also saved for this lecture: " + ", ".join(f"{s} ({l})" for s, l in zip(other["style"],
                                                                                         other["language"])))

    ui.section("Revision sheet for the whole subject")
    st.caption(f"Joins the saved **{style} · {language}** notes of every lecture into one document (no AI needed).")
    same = all_notes[(all_notes["style"] == style) & (all_notes["language"] == language)] if len(all_notes) \
        else all_notes
    missing = L[~L["id"].isin(same["lecture_id"])] if len(same) else L
    if len(missing):
        st.caption("No notes in this style yet for: " + ", ".join(f"Lecture {int(x)}" for x in missing["number"]))
        texty = missing[missing["text"].fillna("").str.strip() != ""]
        if len(texty) and st.button(f"Create the missing notes ({len(texty)} lecture(s))", key=f"notes_all_{sid}",
                                    help="Uses about one AI request per lecture part. Lectures are done one after "
                                         "another; if the free limit is reached, the rest are made without AI."):
            for _, r in texty.iterrows():
                create_notes(sub, r, style, language)
            st.rerun()
    if len(same):
        rows = same.drop_duplicates("lecture_id").sort_values("number").to_dict("records")
        sheet = lec.revision_sheet(sub["name"], rows)
        fname = re.sub(r"[^A-Za-z0-9]+", "_", f"{sub['name']}_revision_{style}_{language}")
        e1, e2, _ = st.columns([1, 1.2, 3])
        e1.download_button("Word (.docx)", lec.to_docx(sheet, f"{sub['name']} - revision notes"), f"{fname}.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           key=f"dl_all_docx_{sid}")
        e2.download_button("Printable page (PDF)", lec.to_html(sheet, f"{sub['name']} - revision notes",
                                                               f"{style} · {language} · {len(rows)} lecture(s)"),
                           f"{fname}.html", "text/html", key=f"dl_all_html_{sid}")


def assistant_tab(sid):
    with db.connect() as con:
        sub, L = db.get_subject(con, sid), db.get_lectures(con, sid)
    key = f"chat_{sid}"
    hist = st.session_state.setdefault(key, [])
    use_ai = bool(ai_providers())
    shared = bool(sub.get("ai_lectures", 1))
    if use_ai and shared:
        info = "Answers use your uploaded lectures and say which lecture they come from."
    elif use_ai:
        info = "Your lectures are private, so answers come from general knowledge of the subject."
    else:
        info = "AI is not set up, so you get the parts of your lectures that match your question."
    a, b = st.columns([5, 1], vertical_alignment="center")
    a.caption(f"Ask anything about {sub['name']}: a concept, an example, a past-paper question. {info} "
              "You can write in English or Roman Urdu. " + ai_status_line(sub))
    if hist and b.button("Clear chat", key=f"chat_clear_{sid}"):
        st.session_state[key] = []
        st.rerun()
    box = st.container(height=480, border=True)
    with box:
        if not hist:
            st.markdown("<div class='g-muted'>No questions yet. Try one of these:</div>", unsafe_allow_html=True)
        for m in hist:
            with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🧠"):
                st.markdown(m["content"])
                if m.get("meta"):
                    st.caption(m["meta"])
    starters = []
    if not hist:
        first = f"Lecture {int(L['number'].iloc[0])}" if len(L) else None
        starters = ([f"Summarise {first} in 5 points"] if first else []) + \
                   ["What are the most important topics for the exam?", "Explain the hardest concept simply"]
        cols = st.columns(len(starters))
        for col, s in zip(cols, starters):
            if col.button(s, key=f"chat_start_{sid}_{s}"):
                st.session_state[f"chat_q_{sid}"] = s
                st.rerun()
    q = st.chat_input("Ask a question about this subject", key=f"chat_in_{sid}") \
        or st.session_state.pop(f"chat_q_{sid}", None)
    if q:
        q = q.strip()[:1000]
        hist.append({"role": "user", "content": q})
        rows = L.to_dict("records")
        with box:
            with st.chat_message("user", avatar="🧑‍🎓"):
                st.markdown(q)
            with st.chat_message("assistant", avatar="🧠"):
                with st.spinner("Thinking…"):
                    r = lec.answer(sub["name"], q, rows, history=[{"role": m["role"], "content": m["content"]}
                                                                  for m in hist[:-1]],
                                   use_ai=use_ai, lectures_shared=shared)
        log_ai("chat", r["provider"], r["tokens"])
        meta = []
        if r["sources"]:
            meta.append("From: " + ", ".join(r["sources"]))
        meta.append(r["provider"].label if r["provider"] else "Found in your lectures (no AI)")
        hist.append({"role": "assistant", "content": r["text"], "meta": " · ".join(meta)})
        st.rerun()


# ===================================================================== workspace: CLOs
CLO_EXAMPLE = ("CLO1: Design neural network architectures and deep learning models (Bloom: C6, GA4) 30%\n"
               "CLO2: Apply neural networks to solve classification and real-world problems (Bloom: C3, GA5, SDG 4) 35%\n"
               "CLO3: Analyze deep learning results and select appropriate solutions (Bloom: C4, GA3) 35%")
CLO_COLUMNS = {"id": None,
               "code": st.column_config.TextColumn("CLO", width="small"),
               "description": st.column_config.TextColumn("Outcome", width="large", required=True),
               "bloom": st.column_config.SelectboxColumn("Bloom", options=clo_mod.BLOOM_LEVELS, width="small"),
               "ga": st.column_config.TextColumn("GA / PLO", width="small"),
               "sdg": st.column_config.TextColumn("SDG", width="small"),
               "weight_pct": st.column_config.NumberColumn("Weight %", min_value=0, max_value=100, step=1,
                                                           format="%g%%", width="small")}


def bloom_label(b):
    return f"{b} · {clo_mod.BLOOM_NAMES[b]}" if isinstance(b, str) and b in clo_mod.BLOOM_NAMES else (b or "-")


def clo_bars(cl, compact=False):
    """CLO readiness next to its weight and Bloom level (CLOs tab; compact on the Overview tab)."""
    if cl is None or cl.empty:
        st.markdown("<div class='g-muted'>No CLOs yet. Paste them on the <b>CLOs</b> tab.</div>",
                    unsafe_allow_html=True)
        return
    rows = []
    for r in cl.itertuples():
        ready = r.readiness
        bar = ("<span class='g-muted'>no topics linked</span>" if ready != ready else
               f"<div style='display:flex;gap:8px;align-items:center'><div style='flex:1'>{ui.bar(ready)}</div>"
               f"<b>{ready:.0%}</b></div>")
        code = (f"<b title='{ui.e(r.description)}'>{ui.e(r.code)}</b>" if compact else f"<b>{ui.e(r.code)}</b>")
        rows.append({"CLO": code, "Outcome": ui.e(r.description),
                     "Bloom": ui.pill(r.bloom if compact else bloom_label(r.bloom), ui.VIOLET) if r.bloom else "",
                     "Weight": f"{r.weight_pct:g}%" if r.weight_pct == r.weight_pct and r.weight_pct is not None else "-",
                     "Topics": int(r.n_topics), "Readiness": bar})
    df = pd.DataFrame(rows)
    ui.table(df.drop(columns=["Outcome"]) if compact else df, html_cols=("CLO", "Outcome", "Bloom", "Readiness"))


def clo_draft_editor(sid, draft, replacing):
    st.markdown("**Check the CLOs I read** - fix anything that is wrong, then save.")
    df = pd.DataFrame(draft)[["code", "description", "bloom", "ga", "sdg", "weight_pct"]]
    df[["ga", "sdg"]] = df[["ga", "sdg"]].fillna("")          # empty cells, not the word "None"
    ed = st.data_editor(df, key=f"clo_draft_ed_{sid}", hide_index=True, num_rows="dynamic", width="stretch",
                        column_config=CLO_COLUMNS)
    inferred = [d["code"] for d in draft if d.get("bloom_inferred")]
    if inferred:
        st.caption(f"Bloom level estimated from the verb for {', '.join(inferred)} (your text had none). Change it if "
                   "your course outline says otherwise.")
    _, msg = clo_mod.check_weights(ed.to_dict("records"))
    if msg:
        ui.callout(msg, "warn")
    if replacing:
        st.caption("Saving replaces your current CLOs and their topic links.")
    a, b, _ = st.columns([1, 1, 3])
    if a.button("Save CLOs", type="primary", key=f"clo_draft_save_{sid}"):
        with db.connect() as con:
            db.save_clos(con, sid, ed.assign(id=None))
        st.session_state.pop(f"clo_draft_{sid}", None)
        st.session_state[f"clo_suggest_{sid}"] = True       # suggest topic links right away
        st.rerun()
    if b.button("Cancel", key=f"clo_draft_cancel_{sid}"):
        st.session_state.pop(f"clo_draft_{sid}", None)
        st.rerun()


def clo_paste(sid, label="Read CLOs"):
    txt = st.text_area("Paste your CLOs (from the course outline)", key=f"clo_paste_{sid}", height=130,
                       placeholder=CLO_EXAMPLE)
    if st.button(label, type="primary", key=f"clo_read_{sid}", disabled=not txt.strip()):
        found = clo_mod.parse_clos(txt)
        if found:
            st.session_state[f"clo_draft_{sid}"] = found
        else:
            st.session_state[f"clo_msg_{sid}"] = ("warn", "No CLOs found. Put each CLO on its own line, e.g. "
                                                          "<i>CLO1: Apply ... (C3) 30%</i>.")
        st.rerun()


def suggest_clo_links(sub, clos, topics):
    """Fill the link pickers with suggested topics (AI if available, otherwise matching words)."""
    r = clo_mod.suggest_mapping(sub["name"], clos.to_dict("records"), topics, use_ai=bool(ai_providers()))
    log_ai("clo_links", r["provider"], r["tokens"])
    for c in clos.itertuples():
        st.session_state[f"clo_ms_{c.id}"] = r["links"].get(c.code, [])
    how = ("suggested by " + r["provider"].label) if r["source"] == "ai" else "matched by shared words (no AI)"
    note = f" AI was not used: {ui.e(r['message'])}" if r["message"] and ai_providers() else ""
    st.session_state[f"clo_msg_{sid_of(sub)}"] = ("info", f"Links {how}. Check them and press <b>Save links</b>.{note}")


def sid_of(sub):
    return int(sub["id"])


def clos_tab(sid, c):
    with db.connect() as con:
        sub, clos, topics = db.get_subject(con, sid), db.get_clos(con, sid), db.get_topics(con, sid)
        links = db.get_clo_topics(con, sid)
    msg = st.session_state.pop(f"clo_msg_{sid}", None)
    draft = st.session_state.get(f"clo_draft_{sid}")
    st.caption("Course learning outcomes (CLOs) from your course outline. Link each CLO to the topics it needs; your "
               "readiness for each CLO is then the preparation of those topics, and the subject's readiness is "
               "weighted by the CLO weights.")
    if msg:
        ui.callout(msg[1], msg[0])
    if draft:
        with st.container(border=True):
            clo_draft_editor(sid, draft, replacing=not clos.empty)
        return
    if clos.empty:
        clo_paste(sid)
        return

    ui.section(f"Your CLOs ({len(clos)})")
    ed = st.data_editor(clos[["id", "code", "description", "bloom", "ga", "sdg", "weight_pct"]]
                        .assign(ga=clos["ga"].fillna(""), sdg=clos["sdg"].fillna("")),
                        key=f"clo_ed_{sid}", hide_index=True, num_rows="dynamic", width="stretch",
                        column_config=CLO_COLUMNS)
    _, wmsg = clo_mod.check_weights(ed.to_dict("records"))
    if wmsg:
        ui.callout(wmsg, "warn")
    a, b, _ = st.columns([1.1, 1.4, 3])
    if a.button("Save changes", key=f"clo_save_{sid}"):
        with db.connect() as con:
            db.save_clos(con, sid, ed)
        st.toast("CLOs saved", icon="✅")
        st.rerun()
    with b.popover("Paste CLOs again"):
        clo_paste(sid, "Read and replace")

    ui.section("Link CLOs to topics")
    if topics.empty:
        ui.callout("Add syllabus topics first (upload lectures or type them on the <b>Lectures</b> tab).", "info")
    else:
        names = dict(zip(topics["id"].astype(int), topics["name"]))
        if st.session_state.pop(f"clo_suggest_{sid}", False) or \
                st.button("Suggest links" + (" with AI" if ai_providers() else ""), key=f"clo_sugg_{sid}",
                          help="AI reads the CLO texts and your topic names (not your lectures) and links them. "
                               "Without AI, topics are matched to CLOs that share words with them."):
            suggest_clo_links(sub, clos, topics)
            st.rerun()
        for cl in clos.itertuples():
            k = f"clo_ms_{cl.id}"
            if k not in st.session_state:
                st.session_state[k] = [int(t) for t in links.loc[links["clo_id"] == cl.id, "topic_id"]
                                       if int(t) in names]
            st.session_state[k] = [t for t in st.session_state[k] if t in names]
            st.multiselect(f"{cl.code} · {bloom_label(cl.bloom)}" + (f" · {cl.weight_pct:g}%" if cl.weight_pct == cl.weight_pct
                                                                     and cl.weight_pct is not None else ""),
                           list(names), format_func=names.get, key=k, help=cl.description,
                           placeholder="Choose the topics this CLO needs")
        chosen = {t for cl in clos.itertuples() for t in st.session_state.get(f"clo_ms_{cl.id}", [])}
        free = [names[t] for t in names if t not in chosen]
        if free:
            st.caption("Not linked to any CLO yet: " + ", ".join(free[:15]) + (" …" if len(free) > 15 else ""))
        if st.button("Save links", type="primary", key=f"clo_links_save_{sid}"):
            with db.connect() as con:
                for cl in clos.itertuples():
                    db.set_clo_topics(con, int(cl.id), st.session_state.get(f"clo_ms_{cl.id}", []))
            st.toast("Links saved", icon="✅")
            st.rerun()

    ui.section("Readiness per CLO")
    clo_bars(c["clos"])
    st.caption("CLO readiness = importance-weighted preparation of its linked topics (saved links only).")


def missing_topics(c, topic_ids=None, lecture_ids=None):
    """Not started / Weak topics grouped by the lecture that covers them (optionally only an exam's scope)."""
    stt = c["status"]
    if topic_ids is not None and len(stt):
        stt = stt[stt["topic_id"].isin(topic_ids)]
    bad = stt[stt["status"].isin(["Not started", "Weak"])] if len(stt) else stt
    if bad.empty:
        return []
    L, LT = c["lectures"], c["lecture_topics"]
    if lecture_ids and len(L):
        L = L[L["id"].isin(lecture_ids)]
    groups, used = [], set()
    for lec_row in L.itertuples() if len(L) else []:
        ids = set(LT.loc[LT["lecture_id"] == lec_row.id, "topic_id"]) if len(LT) else set()
        rows = bad[bad["topic_id"].isin(ids)]
        if len(rows):
            groups.append((f"Lecture {int(lec_row.number)}: {lec_row.title}", rows))
            used |= set(rows["topic_id"])
    rest = bad[~bad["topic_id"].isin(used)]
    if len(rest):
        groups.append(("Not in any lecture yet" if len(L) else "Topics", rest))
    return groups


def next_exam(c):
    """(label, days) of the nearest upcoming assessment or final exam, or None."""
    today_ = pd.Timestamp.today().normalize()
    cands = []
    A = c["A"]
    if len(A):
        up = A[(A["status"] == "Upcoming") & (pd.to_datetime(A["date"]) >= today_)]
        cands += [(f"{r.title} ({r.category})", pd.Timestamp(r.date)) for r in up.itertuples()]
    E = c["exams"]
    if len(E):
        upE = E[pd.to_datetime(E["date"]) >= today_]
        cands += [(f"{r.name} ({r.type})", pd.Timestamp(r.date)) for r in upE.itertuples()]
    if c["subject"].get("exam_date") and pd.Timestamp(c["subject"]["exam_date"]) >= today_:
        cands.append(("Final exam", pd.Timestamp(c["subject"]["exam_date"])))
    if not cands:
        return None
    label, when = min(cands, key=lambda x: x[1])
    return label, (when - today_).days, when


def overview_summary(c):
    """Ring, next exam, lecture ticks, CLO readiness and missing topics (top of the Overview tab)."""
    r = 0 if np.isnan(c["readiness"]) else c["readiness"]
    L = c["lectures"]
    a, b = st.columns([1.15, 2], gap="large")
    with a:
        ne = next_exam(c)
        exam = (f"<div style='margin-top:6px'>🗓️ <b>{ui.e(ne[0])}</b><br><span class='g-muted'>in {ne[1]} day(s) · "
                f"{ne[2]:%d %b %Y}</span></div>" if ne else
                "<div class='g-muted' style='margin-top:6px'>No upcoming exam. Add one on <b>Exam prep</b>.</div>")
        lec_line = ("<div class='g-muted' style='margin-top:8px'>No lectures uploaded yet.</div>" if L.empty else
                    f"<div style='margin-top:8px'>📚 Lectures: <b>{int(L['taught'].sum())}</b>/{len(L)} taught · "
                    f"<b>{int(L['studied'].sum())}</b> studied · <b>{int(L['revised'].sum())}</b> revised</div>")
        how = "weighted by CLO" if len(c["clos"]) and c["clos"]["readiness"].notna().any() else "by topic importance"
        st.markdown(f"<div class='g-card'><div class='g-ring'>{ui.ring_svg(r, score_color(r), 96)}<div>"
                    f"<div style='font-weight:700'>Subject readiness</div><div class='g-muted'>{how}</div>{exam}"
                    f"</div></div>{lec_line}</div>", unsafe_allow_html=True)
    with b:
        ui.section("CLO readiness")
        clo_bars(c["clos"], compact=True)
    ui.section("What is missing")
    show_missing(missing_topics(c), "Nothing missing: every topic is at least in progress. 🎉" if len(c["status"])
                 else "No topics yet.")
    st.write("")


# ===================================================================== workspace: exam prep
def exam_label(e):
    d = ex.days_until(e["date"])
    when = "today" if d == 0 else (f"in {d} d" if d > 0 else "done")
    return f"{e['name']} · {pd.Timestamp(e['date']):%d %b %Y} · {when}"


def lecture_label(r):
    return f"Lecture {int(r['number'])}: {r['title']}"


@st.dialog("Exam", width="large")
def exam_dialog(sid, exam_id=None):
    with db.connect() as con:
        L, LT, topics = db.get_lectures(con, sid), db.get_lecture_topics(con, sid), db.get_topics(con, sid)
        e = db.get_exam(con, exam_id) if exam_id else None
    e = e or {"name": "", "type": "Mid-term", "date": str(date.today() + timedelta(days=14)), "total_marks": None,
              "lecture_ids": [], "notes": ""}
    c = st.columns([2, 1.2, 1.3, 1])
    name = c[0].text_input("Name", e["name"], placeholder="e.g. Mid-term exam")
    typ = c[1].selectbox("Type", ex.EXAM_TYPES,
                         index=ex.EXAM_TYPES.index(e["type"]) if e["type"] in ex.EXAM_TYPES else 1)
    when = c[2].date_input("Date", pd.Timestamp(e["date"]).date())
    total = c[3].number_input("Total marks", 0.0, 1000.0, float(e["total_marks"] or 0), 5.0,
                              help="Leave 0 if you don't know yet")
    chosen = []
    if L.empty:
        st.caption("No lectures uploaded yet, so this exam covers every syllabus topic. Upload lectures on the "
                   "**Lectures** tab to choose which ones the exam covers.")
    else:
        ids = [int(i) for i in L["id"]]
        num = dict(zip(ids, L["number"].astype(int)))
        nums = sorted(set(num.values()))
        cur = [i for i in e["lecture_ids"] if i in num]
        lo0, hi0 = (min(num[i] for i in cur), max(num[i] for i in cur)) if cur else (nums[0], nums[-1])
        lo, hi = (st.select_slider("Lectures (from - to), as the teacher announced", nums, value=(lo0, hi0),
                                   key=f"exd_rng_{exam_id}") if len(nums) > 1 else (nums[0], nums[0]))
        rng = ex.lecture_range(L, lo, hi)
        default = cur if cur and (lo, hi) == (lo0, hi0) else rng
        labels = {int(r.id): f"{int(r.number)}. {r.title}" for r in L.itertuples()}
        chosen = st.multiselect("Lectures in this exam (remove or add exceptions)", sorted(ids, key=num.get),
                                default=default, format_func=labels.get, key=f"exd_lecs_{exam_id}_{lo}_{hi}")
        n_t = len(ex.exam_topic_ids(chosen, LT, topics["id"]))
        st.caption(f"{n_t} syllabus topic(s) in this exam." if chosen else
                   "No lectures chosen: the exam covers every syllabus topic.")
    notes = st.text_area("Notes (optional)", e.get("notes") or "", height=80,
                         placeholder="e.g. Teacher said: one numerical from the Banker's algorithm")
    if st.button("Save exam", type="primary"):
        try:
            args = (name, typ, when, total or None, chosen, notes)
            with db.connect() as con:
                if exam_id:
                    db.update_exam(con, exam_id, *args)
                else:
                    exam_id = db.add_exam(con, uid(), sid, *args)
            st.session_state[f"exam_sel_{sid}"] = int(exam_id)
            st.rerun()
        except ValueError as err:
            st.error(str(err))


def exam_scope(c, e):
    """(lecture ids, topic ids) of an exam, ignoring lectures that were deleted."""
    known = set(c["lectures"]["id"].astype(int)) if len(c["lectures"]) else set()
    lids = [i for i in e["lecture_ids"] if i in known]
    return lids, c["exam_scopes"].get(int(e["id"]), ex.exam_topic_ids(lids, c["lecture_topics"], c["topics"]["id"]))


def show_missing(groups, empty_text):
    if not groups:
        st.markdown(f"<div class='g-muted'>{empty_text}</div>", unsafe_allow_html=True)
        return
    cols = st.columns(min(3, len(groups)))
    for i, (title, rows) in enumerate(groups[:6]):
        items = "".join(f"<li>{STATUS_ICON[s]} {ui.e(n)}</li>" for n, s in zip(rows["name"], rows["status"]))
        cols[i % len(cols)].markdown(f"<div class='g-card'><b>{ui.e(title)}</b><ul style='margin-top:6px'>{items}"
                                     "</ul></div>", unsafe_allow_html=True)
    if len(groups) > 6:
        st.caption(f"…and {len(groups) - 6} more lecture(s) with missing topics.")


def plan_cards(plan, max_days=28):
    """The plan until an exam as one row per day (long topic names stay readable)."""
    chip = ("<span style='display:inline-block;margin:2px 6px 2px 0;padding:3px 10px;border-radius:999px;"
            "background:var(--glass2);border-left:3px solid {c}'><b>{h:g} h</b> {t}</span>")
    today_ = pd.Timestamp.today().normalize()
    rows = [{"Day": f"<b>{d['date']:%a}</b> {d['date']:%d %b}" + (" <span class='g-muted'>(today)</span>"
                                                                  if d["date"] == today_ else ""),
             "Study": "".join(chip.format(c=ui.VIOLET if t["subject"] else ui.GRAY, h=t["hours"], t=ui.e(t["topic"]))
                              for t in d["tasks"])} for d in plan[:max_days]]
    ui.table(pd.DataFrame(rows), html_cols=("Day", "Study"))
    if len(plan) > max_days:
        st.caption(f"Showing the first {max_days} of {len(plan)} days. The prep sheet has the full plan.")


def set_check(item_id, key):
    with db.connect() as con:
        db.set_checklist_done(con, item_id, st.session_state[key])


def exam_checklist(e, items):
    with db.connect() as con:
        db.sync_checklist(con, int(e["id"]), items)
        cl = db.get_checklist(con, int(e["id"]))
    done = int(cl["done"].sum()) if len(cl) else 0
    st.markdown(f"<div style='display:flex;gap:10px;align-items:center;margin-bottom:6px'><div style='flex:1'>"
                f"{ui.bar(done / len(cl) if len(cl) else 0)}</div><b>{done}/{len(cl)}</b></div>", unsafe_allow_html=True)
    for r in cl.itertuples():
        k = f"chk_{r.id}"
        if r.auto_key is None:
            a, b = st.columns([12, 1])
            a.checkbox(r.text, bool(r.done), key=k, on_change=set_check, args=(int(r.id), k))
            if b.button("✕", key=f"chk_del_{r.id}", type="tertiary", help="Remove this item"):
                with db.connect() as con:
                    db.delete_checklist_item(con, int(r.id))
                st.rerun()
        else:
            st.checkbox(r.text, bool(r.done), key=k, on_change=set_check, args=(int(r.id), k))
    with st.form(f"chk_add_{e['id']}", clear_on_submit=True, border=False):
        a, b = st.columns([4, 1], vertical_alignment="bottom")
        txt = a.text_input("Add your own item", placeholder="e.g. Solve past paper 2024")
        if b.form_submit_button("Add") and txt.strip():
            with db.connect() as con:
                db.add_checklist_item(con, int(e["id"]), txt)
            st.rerun()
    st.caption("Suggested items follow the exam's lectures and weak topics; ticks are saved.")
    return [(r.text, bool(r.done)) for r in cl.itertuples()]


def upcoming_work(c):
    A, today_ = c["A"], pd.Timestamp.today().normalize()
    up = A[(A["status"] == "Upcoming") & (pd.to_datetime(A["date"]) >= today_)].sort_values("date") if len(A) else A
    ui.section("Other upcoming work in this subject")
    if len(up):
        ui.table(up.assign(Date=pd.to_datetime(up["date"]).dt.strftime("%d %b %Y"),
                           In=pd.to_datetime(up["date"]).map(lambda d: f"{(d - today_).days} d"))
                 [["Date", "In", "category", "title", "topics"]]
                 .rename(columns={"category": "Type", "title": "Title", "topics": "Topics"}))
    else:
        st.markdown("<div class='g-muted'>No upcoming quizzes or assignments. Add them on the <b>Assessments</b> "
                    "tab.</div>", unsafe_allow_html=True)


def exam_prep_tab(sid, c):
    E, sub = c["exams"], c["subject"]
    st.caption("Add each exam with the lectures it covers (e.g. \"Mid-term: lectures 1-7\"). You then get readiness "
               "for exactly those lectures, a day-by-day plan until the exam, a checklist and a printable prep sheet.")
    if E.empty:
        ui.callout("No exams yet. Add your next quiz, mid-term or final with the lectures it covers.", "info")
        if st.button("➕ Add exam", type="primary", key=f"exam_add0_{sid}"):
            exam_dialog(sid)
        upcoming_work(c)
        return
    today_ = pd.Timestamp.today().normalize()
    d = pd.to_datetime(E["date"])
    order = list(E[d >= today_].sort_values("date")["id"]) + list(E[d < today_].sort_values("date", ascending=False)["id"])
    rows = {int(r["id"]): r for r in E.to_dict("records")}
    key = f"exam_sel_{sid}"
    cur = st.session_state.get(key)
    top = st.columns([3, 1, 0.8, 0.8], vertical_alignment="bottom")
    eid = top[0].selectbox("Exam", [int(i) for i in order], index=order.index(cur) if cur in order else 0,
                           format_func=lambda i: exam_label(rows[i]))
    st.session_state[key] = eid
    if top[1].button("➕ Add exam", key=f"exam_add_{sid}", width="stretch"):
        exam_dialog(sid)
    if top[2].button("✏️ Edit", key=f"exam_edit_{eid}", width="stretch"):
        exam_dialog(sid, eid)
    with top[3].popover("🗑️", width="stretch", help="Delete this exam"):
        sure = st.checkbox("Yes, delete this exam", key=f"exam_del_ok_{eid}")
        if st.button("🗑️ Delete exam", key=f"exam_del_{eid}", disabled=not sure):
            with db.connect() as con:
                db.delete_exam(con, eid)
            st.session_state.pop(key, None)
            st.rerun()

    e = rows[eid]
    lids, tids = exam_scope(c, e)
    stt = c["status"]
    cl = ex.scope_clos(stt, c["clo_list"], c["clo_topics"], tids)
    r = ex.exam_readiness(stt, tids, cl)
    lrows = ex.lecture_table(c["lectures"], lids, c["lecture_topics"], stt).to_dict("records")
    groups = missing_topics(c, tids, lids)
    days = ex.days_until(e["date"])
    daily = float(c["profile"].get("daily_study_hours") or 3)
    pri = ex.exam_priorities(stt, tids, ex.topic_clo_weight(c["clo_list"], c["clo_topics"]), e["date"], sub["name"])
    plan = ex.plan_until_exam(pri, daily, e["date"])

    k = st.columns(4)
    ui.kpi(k[0], "Days left", "today" if days == 0 else (f"{days}" if days > 0 else "done"),
           f"{'day' if days == 1 else 'days'} · {pd.Timestamp(e['date']):%a %d %b %Y}" if days > 0
           else f"{pd.Timestamp(e['date']):%a %d %b %Y}", "🗓️")
    ui.kpi(k[1], "Exam readiness", "-" if np.isnan(r) else f"{r:.0%}",
           f"{len(tids)} topic(s)" + (" · by CLO" if len(cl) and cl["readiness"].notna().any() else ""), "🎯")
    ui.kpi(k[2], "Lectures revised", f"{sum(x['revised'] for x in lrows)}/{len(lrows)}" if lrows else "-",
           f"{sum(x['studied'] for x in lrows)} studied · {sum(x['taught'] for x in lrows)} taught" if lrows
           else "all topics (no lectures chosen)", "📚")
    ui.kpi(k[3], "Missing topics", f"{sum(len(g[1]) for g in groups)}", "not started or weak", "🧩")
    st.write("")
    t = dict(zip(["Readiness", "Plan until exam", "Checklist"],
                 st.tabs(["Readiness", "Plan until exam", "Checklist"], key=f"exam_tabs_{sid}", on_change="rerun")))
    with t["Checklist"]:
        items = ex.default_checklist(lrows, stt, tids)
        checklist = exam_checklist(e, items)
    with t["Readiness"]:
        if lrows:
            ui.section("Lectures in this exam")
            ui.table(pd.DataFrame([{
                "Lecture": f"<b>{x['number']}</b>. {ui.e(x['title'])}",
                "Taught": "✅" if x["taught"] else "–", "Studied": "✅" if x["studied"] else "–",
                "Revised": "✅" if x["revised"] else "–",
                "Topics ready": (f"<div style='display:flex;gap:8px;align-items:center'><div style='flex:1;min-width:60px'>"
                                 f"{ui.bar(x['ready'] / x['n_topics'])}</div>{x['ready']} of {x['n_topics']}</div>")
                if x["n_topics"] else "<span class='g-muted'>no topics</span>"} for x in lrows]),
                html_cols=("Lecture", "Topics ready"))
            st.caption("Tick Taught / Studied / Revised on the **Lectures** tab.")
        if len(c["clo_list"]):
            ui.section("CLO readiness in this exam")
            clo_bars(cl)
        ui.section("What is missing")
        show_missing(groups, "Nothing missing in this exam: every topic is at least in progress. 🎉" if tids
                     else "This exam has no topics yet.")
        linked = c["A"][c["A"]["exam_id"] == eid] if len(c["A"]) and "exam_id" in c["A"] else pd.DataFrame()
        if len(linked):
            ui.section("Linked assessments")
            ui.table(linked.assign(Date=pd.to_datetime(linked["date"]).dt.strftime("%d %b %Y"),
                                   Marks=linked["mark_pct"].map(lambda m: "-" if pd.isna(m) else f"{m:.0f}%"))
                     [["Date", "category", "title", "status", "Marks"]]
                     .rename(columns={"category": "Type", "title": "Title", "status": "Status"}))
    with t["Plan until exam"]:
        if days <= 0:
            ui.callout("This exam is today or already done, so there is nothing left to plan. Good luck! 🍀"
                       if days == 0 else "This exam is over. Enter your marks on the <b>Assessments</b> tab.", "info")
        elif pri.empty:
            ui.callout("This exam has no topics yet. Add topics to its lectures on the <b>Lectures</b> tab.", "info")
        else:
            st.caption(f"{min(days, ex.MAX_PLAN_DAYS)} study day(s) at **{daily:g} h/day** (change your daily hours on "
                       "the Study planner page). Topics of this exam only, weakest and highest-weight first.")
            plan_cards(plan)
            ui.section("Priority in this exam")
            st.caption("priority = (1 − preparation) × importance/3 × (1 + CLO weight/100); CLO weight is the "
                       "largest weight of the CLOs the topic belongs to")
            show = pri.head(12)
            ui.table(show.assign(**{"#": range(1, len(show) + 1), "Topic": show["name"],
                                    "Priority": show["priority"].map(lambda x: f"{x:.2f}"), "Why": show["evidence"]})
                     [["#", "Topic", "Priority", "Why"]])
    sheet = ex.prep_sheet(sub, e, r, lrows, cl, [(g, list(zip(rows_["name"], rows_["status"]))) for g, rows_ in groups],
                          plan, checklist, REPORT_CSS)
    st.download_button("⬇️ Exam prep sheet (HTML · print to PDF)", sheet,
                       f"{sub['name']}_{e['name']}_prep.html".replace(" ", "_"), "text/html", key=f"sheet_{eid}")
    upcoming_work(c)


# ===================================================================== workspace: quiz modes
QUIZ_MODES = ["One topic", "One lecture", "Whole exam"]


def quiz_tab(sid, c):
    a, b = st.tabs(["Syllabus quiz", "Python practice"], key="ws_quiz_tabs", on_change="rerun")
    with a:
        mode = st.segmented_control("Quiz mode", QUIZ_MODES, default="One topic", key=f"quiz_mode_{sid}") or "One topic"
        if mode == "One topic":
            syllabus_quiz(sid, c)
        elif mode == "One lecture":
            lecture_quiz(sid, c)
        else:
            exam_quiz(sid, c)
        clo_quiz_summary(sid, c)
    with b:
        python_quiz()


def q_tags(q, c):
    """'Lecture 5 · CLO3 · C4' for a question (empty for untagged ones)."""
    parts = []
    L, CL = c["lectures"], c["clo_list"]
    if q.get("lecture_id") and len(L) and q["lecture_id"] in set(L["id"]):
        parts.append(f"Lecture {int(L.set_index('id').loc[q['lecture_id'], 'number'])}")
    if q.get("clo_id") and len(CL) and q["clo_id"] in set(CL["id"]):
        parts.append(CL.set_index("id").loc[q["clo_id"], "code"])
    if q.get("bloom"):
        parts.append(q["bloom"])
    return " · ".join(parts)


def lecture_quiz(sid, c):
    L, LT = c["lectures"], c["lecture_topics"]
    if L.empty:
        ui.callout("Upload lectures on the <b>Lectures</b> tab first.", "info")
        return
    recs = {int(r["id"]): r for r in L.sort_values("number").to_dict("records")}
    lid = st.selectbox("Lecture", list(recs), format_func=lambda i: lecture_label(recs[i]), key=f"lq_lec_{sid}")
    tids = [int(t) for t in LT.loc[LT["lecture_id"] == lid, "topic_id"]] if len(LT) else []
    if not tids:
        ui.callout("This lecture has no topics yet. Use <b>⋯ → Find topics again</b> on the Lectures tab.", "info")
        return
    mixed_quiz(sid, c, f"lecture-{lid}", tids, "lecture")


def exam_quiz(sid, c):
    E = c["exams"]
    if E.empty:
        ui.callout("Add an exam on the <b>Exam prep</b> tab first.", "info")
        return
    today_ = pd.Timestamp.today().normalize()
    E = pd.concat([E[pd.to_datetime(E["date"]) >= today_], E[pd.to_datetime(E["date"]) < today_]])
    recs = {int(r["id"]): r for r in E.to_dict("records")}
    eid = st.selectbox("Exam", list(recs), format_func=lambda i: exam_label(recs[i]), key=f"eq_exam_{sid}")
    tids = c["exam_scopes"].get(eid, [])
    if not tids:
        ui.callout("This exam has no topics yet.", "info")
        return
    mixed_quiz(sid, c, f"exam-{eid}", tids, "exam", exam_id=eid)


def create_missing_questions(sub, topics, missing, limit=6):
    names = topics["name"].tolist()
    tn = dict(zip(topics["id"].astype(int), topics["name"]))
    todo = missing[:limit]
    bar, made, err = st.progress(0.0), 0, None
    for i, tid in enumerate(todo):
        bar.progress(i / len(todo), text=f"Creating questions for {tn[tid]} ({i + 1}/{len(todo)})…")
        added, err = generate_for(sub["name"], names, tid, tn[tid])
        made += added
        if err:
            break
    bar.empty()
    return made, err


def mixed_quiz(sid, c, qkey, tids, mode, exam_id=None):
    with db.connect() as con:
        qs = db.get_subject_questions(con, sid, tids)
    tn = dict(zip(c["topics"]["id"].astype(int), c["topics"]["name"]))
    missing = [t for t in tids if t not in {q["topic_id"] for q in qs}]
    st.caption(f"{len(tids)} topic(s) · {len(qs)} question(s) in the bank · each quiz has {ex.MIXED_QUIZ_SIZE} mixed "
               "questions, more from your weaker topics.")
    if missing:
        label = qg.active_label()
        a, b = st.columns([3, 1.3], vertical_alignment="center")
        a.markdown(f"<div class='g-muted'>No questions yet for: {ui.e(', '.join(tn[t] for t in missing[:8]))}"
                   f"{' …' if len(missing) > 8 else ''}</div>", unsafe_allow_html=True)
        n_make = min(6, len(missing))
        if b.button(f"✨ Create questions ({n_make} topic{'s' if n_make > 1 else ''})", key=f"mq_make_{qkey}", disabled=not label,
                    help="Uses the free AI and your lecture text. Up to 6 topics per click, to stay in the free limit."):
            made, err = create_missing_questions(c["subject"], c["topics"], missing)
            if err:
                st.session_state[f"mq_err_{qkey}"] = err
            st.toast(f"{made} question(s) created", icon="✨")
            st.rerun()
        if st.session_state.get(f"mq_err_{qkey}"):
            ui.callout(ui.e(st.session_state.pop(f"mq_err_{qkey}")), "warn")
    if not qs:
        if not missing:
            ui.callout("No questions yet.", "info")
        return
    res = st.session_state.get("mq_result")
    if res and res["key"] == qkey:
        mixed_result(res, c)
        return
    qmap = {q["id"]: q for q in qs}
    pk = f"mq_pick_{qkey}"
    pick = st.session_state.get(pk)
    if not pick or any(i not in qmap for i in pick):
        prep = dict(zip(c["status"]["topic_id"], c["status"]["prep"])) if len(c["status"]) else {}
        pick = ex.pick_mixed(qs, prep, ex.MIXED_QUIZ_SIZE)
        st.session_state[pk] = pick
    nonce = st.session_state.get("mq_nonce", 0)
    with st.form(f"mq_form_{qkey}_{nonce}"):
        choices = {}
        for i, qid in enumerate(pick, 1):
            q = qmap[qid]
            tags = " · ".join(x for x in [tn.get(q["topic_id"], ""), q_tags(q, c)] if x)
            st.markdown(f"<div class='g-row' style='margin-top:10px'><b>Question {i} of {len(pick)}</b>"
                        f"{ui.pill(tags, ui.VIOLET)}</div>", unsafe_allow_html=True)
            st.markdown(q["question"])
            choices[qid] = st.radio(f"Answer {i}", q["options"], index=None, key=f"mq_{nonce}_{qid}",
                                    label_visibility="collapsed")
        conf = st.slider("How confident do you feel? (1 = not at all · 5 = very)", 1, 5, 3, key=f"mq_conf_{nonce}")
        submitted = st.form_submit_button("Submit", type="primary")
    if submitted:
        if any(v is None for v in choices.values()):
            st.warning("Please answer every question.")
            return
        ans = [(qid, qmap[qid]["options"].index(choices[qid]),
                qmap[qid]["options"].index(choices[qid]) == qmap[qid]["answer_index"]) for qid in pick]
        with db.connect() as con:
            db.save_mixed_quiz(con, uid(), sid, ans, {qid: qmap[qid]["topic_id"] for qid in pick}, mode, conf, exam_id)
        st.session_state.mq_result = {"key": qkey, "answers": ans, "questions": {qid: qmap[qid] for qid in pick}}
        st.session_state.pop(pk, None)
        st.session_state.mq_nonce = nonce + 1
        st.rerun()
    if st.button("🔀 New quiz", key=f"mq_new_{qkey}", help="Pick a new set of questions"):
        st.session_state.pop(pk, None)
        st.rerun()


def mixed_result(res, c):
    ans, Q = res["answers"], res["questions"]
    n, tot = sum(int(ok) for *_, ok in ans), len(ans)
    tn = dict(zip(c["topics"]["id"].astype(int), c["topics"]["name"]))
    ui.callout(f"<b>Score {n}/{tot} ({n / tot:.0%})</b> · saved · each topic's share counts toward its preparation.",
               "ok" if n / tot >= .6 else "bad")
    a, b = st.columns(2, gap="large")
    with a:
        ui.section("By topic")
        per = {}
        for qid, _, ok in ans:
            t = Q[qid]["topic_id"]
            per.setdefault(t, [0, 0])
            per[t][0] += int(ok)
            per[t][1] += 1
        ui.table(pd.DataFrame([{"Topic": tn.get(t, "?"), "Result": f"{g}/{m}",
                                "": "✅" if g == m else ("🟡" if g else "🔴")} for t, (g, m) in per.items()]))
    with b:
        ui.section("By CLO")
        cr = ex.clo_results([(qid, ok) for qid, _, ok in ans], {qid: Q[qid]["topic_id"] for qid in Q},
                            c["clo_list"], c["clo_topics"])
        if cr.empty:
            st.markdown("<div class='g-muted'>Link CLOs to topics on the <b>CLOs</b> tab to see results per CLO."
                        "</div>", unsafe_allow_html=True)
        else:
            ui.table(cr.assign(CLO=cr["code"].map(lambda x: f"<b>{ui.e(x)}</b>"), Bloom=cr["bloom"].fillna("-"),
                               Result=cr.apply(lambda r: f"<div style='display:flex;gap:8px;align-items:center'>"
                                                         f"<div style='flex:1;min-width:60px'>{ui.bar(r['score'])}</div>"
                                                         f"{r['correct']}/{r['n']}</div>", axis=1))
                     [["CLO", "Bloom", "Result"]], html_cols=("CLO", "Result"))
    ui.section("Answers")
    for i, (qid, ch, ok) in enumerate(ans, 1):
        q = Q[qid]
        st.markdown(f"{'✅' if ok else '❌'} **{i}.** {q['question']}")
        st.markdown("<div class='g-muted' style='margin:-6px 0 4px 26px'>"
                    + ("" if ok else f"Your answer: {ui.e(q['options'][ch])} · ")
                    + f"Correct: <b>{ui.e(q['options'][q['answer_index']])}</b>. {code_html(q['explanation'])}</div>",
                    unsafe_allow_html=True)
    if st.button("Take another quiz", type="primary", key="mq_again"):
        st.session_state.pop("mq_result", None)
        st.rerun()


def clo_quiz_summary(sid, c):
    if c["clo_list"].empty:
        return
    with db.connect() as con:
        A = db.get_quiz_answers(con, uid(), sid)
    with st.expander("📊 Quiz results by CLO (all your quizzes in this subject)"):
        if A.empty:
            st.caption("No quiz answers yet.")
            return
        cr = ex.clo_results(list(enumerate(A["correct"])), dict(enumerate(A["topic_id"])), c["clo_list"],
                            c["clo_topics"])
        if cr.empty:
            st.caption("None of your answered questions belong to a topic linked to a CLO yet.")
            return
        ui.table(cr.assign(CLO=cr["code"].map(lambda x: f"<b>{ui.e(x)}</b>"), Bloom=cr["bloom"].fillna("-"),
                           Answered=cr["n"],
                           Correct=cr.apply(lambda r: f"<div style='display:flex;gap:8px;align-items:center'>"
                                                      f"<div style='flex:1;min-width:60px'>{ui.bar(r['score'])}</div>"
                                                      f"{r['score']:.0%}</div>", axis=1))
                 [["CLO", "Bloom", "Answered", "Correct"]], html_cols=("CLO", "Correct"))
        st.caption("A question counts for every CLO its topic is linked to.")


def question_context(tid, tname):
    """Lecture text, lecture, CLO and Bloom level to use when creating questions for one topic."""
    with db.connect() as con:
        row = con.execute("SELECT subject_id FROM topics WHERE id = ?", (int(tid),)).fetchone()
        if not row:
            return {}
        sub = db.get_subject(con, row[0])
        L, LT = db.get_lectures(con, row[0]), db.get_lecture_topics(con, row[0])
        CL, CT = db.get_clos(con, row[0]), db.get_clo_topics(con, row[0])
    out = {}
    lecs = L[L["id"].isin(LT.loc[LT["topic_id"] == tid, "lecture_id"])].sort_values("number") if len(LT) else L.iloc[0:0]
    if len(lecs):
        out["lecture_id"] = int(lecs.iloc[0]["id"])
        if ai_allowed(sub):
            out["lecture_text"] = ex.topic_context(tname, lecs.to_dict("records"), config.AI_QUIZ_CONTEXT_CHARS) or None
    cl = CL[CL["id"].isin(CT.loc[CT["topic_id"] == tid, "clo_id"])] if len(CT) else CL.iloc[0:0]
    if len(cl):
        best = cl.assign(w=pd.to_numeric(cl["weight_pct"], errors="coerce").fillna(0)).sort_values("w").iloc[-1]
        out.update(clo_id=int(best["id"]), bloom=best["bloom"] or None, clo_text=f"{best['code']}: {best['description']}")
    return out


# ===================================================================== student: marks
def assessments_tab(sid, c):
    st.caption("Quizzes, assignments, labs, mid-terms, projects and finals - with the topics each one covered. "
               "Add upcoming ones too, so the planner can prepare you.")
    with db.connect() as con:
        topics, A = db.get_topics(con, sid), db.get_assessments(con, uid(), sid)
    tnames = dict(zip(topics["id"], topics["name"]))
    E = c["exams"]
    enames = {int(r["id"]): f"{r['name']} · {pd.Timestamp(r['date']):%d %b}" for r in E.to_dict("records")}
    with st.form(f"add_assessment_{sid}", clear_on_submit=True):
        st.markdown("**Add an assessment**")
        c = st.columns([1.2, 2, 1.2, 1])
        cat = c[0].selectbox("Type", db.CATEGORIES)
        title = c[1].text_input("Title", placeholder="e.g. Quiz 3 - Loops")
        on = c[2].date_input("Date", date.today())
        total = c[3].number_input("Total marks", 1.0, 500.0, 10.0)
        c = st.columns([1.5, 1, 1])
        status = c[0].selectbox("Status", db.STATUSES)
        result = c[1].radio("Result out?", ["Yes", "Not yet"], horizontal=True)
        got = c[2].number_input("Marks obtained", 0.0, 500.0, 0.0)
        c2 = st.columns([2, 1.4])
        tops = c2[0].multiselect("Topics covered", list(tnames), format_func=tnames.get)
        exam_pick = c2[1].selectbox("Part of an exam?", [None] + list(enames),
                                    format_func=lambda i: "No" if i is None else enames[i],
                                    help="Link it to an exam from the Exam prep tab. If you leave Topics empty, "
                                         "the exam's topics are used.")
        exp = st.slider("Result not out yet? How do you think it went (%)", 0, 100, 60)
        if st.form_submit_button("Add", type="primary"):
            try:
                with db.connect() as con:
                    db.add_assessment(con, uid(), sid, cat, title, on, total, status,
                                      obtained_marks=got if (result == "Yes" and status in db.STATUSES[:2]) else None,
                                      expected_pct=exp if result == "Not yet" else None,
                                      topic_ids=tops or (c["exam_scopes"].get(exam_pick, []) if exam_pick else []),
                                      exam_id=exam_pick)
                st.toast("Saved - predictions updated", icon="✅")
                st.rerun()
            except ValueError as err:
                st.error(str(err))

    if A.empty:
        ui.callout("No marks yet for this subject.", "info")
        return
    past = A[A["status"] != "Upcoming"]
    graded = past[past["mark_pct"].notna()]
    k = st.columns(4)
    ui.kpi(k[0], "Average marks", pct(graded["mark_pct"].mean()) if len(graded) else "-", f"{len(graded)} graded", "📊")
    ui.kpi(k[1], "Submitted", f"{int((past['status'] != 'Not submitted').sum())}/{len(past)}", "past assessments", "📝")
    ui.kpi(k[2], "Late", f"{int((past['status'] == 'Submitted late').sum())}", "submissions", "⏰")
    ui.kpi(k[3], "Upcoming", f"{int((A['status'] == 'Upcoming').sum())}", "scheduled", "🗓️")

    ui.section("Timeline")
    t = A.assign(d=pd.to_datetime(A["date"]), Marks=A["used_pct"].round(0),
                 size=A["used_pct"].fillna(40).clip(lower=20))
    fig = px.scatter(t, x="d", y="category", color="status", size="size", hover_name="title",
                     hover_data={"Marks": True, "topics": True, "size": False, "d": False},
                     color_discrete_map=ui.ASSESS_COLORS, category_orders={"category": db.CATEGORIES})
    fig.add_vline(x=pd.Timestamp.today().normalize(), line_dash="dot", line_color=ui.GRAY)
    fig.update_layout(xaxis_title="", yaxis_title="", xaxis=dict(tickformat="%d %b"))
    plot(fig, "marks_timeline", 300)

    ui.section("All assessments")
    rows = A.assign(Date=pd.to_datetime(A["date"]).dt.strftime("%d %b %Y"),
                    Score=A.apply(lambda r: f"{r['obtained_marks']:g} / {r['total_marks']:g}" if pd.notna(r["obtained_marks"])
                                  else f"– / {r['total_marks']:g}", axis=1),
                    Marks=A.apply(lambda r: "" if pd.isna(r["used_pct"]) else f"{r['used_pct']:.0f}%" +
                                  (" (estimate)" if r["is_estimate"] else ""), axis=1),
                    Status=A["status"].map(lambda s: ui.pill(s, ui.ASSESS_COLORS[s])),
                    Exam=A["exam_id"].map(lambda i: enames.get(int(i), "").split(" · ")[0] if pd.notna(i) else ""))
    cols_ = ["Date", "category", "title", "topics", "Status", "Score", "Marks"] + (["Exam"] if rows["Exam"].any() else [])
    ui.table(rows[cols_]
             .rename(columns={"category": "Type", "title": "Title", "topics": "Topics"}), html_cols=("Status",))
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    label = lambda i: f"{A.set_index('id').loc[i, 'title']} · {pd.Timestamp(A.set_index('id').loc[i, 'date']):%d %b}"  # noqa: E731
    with c1.expander("✏️ Enter a result"):
        pend = A[A["obtained_marks"].isna() & (A["status"] != "Not submitted")]
        if pend.empty:
            st.caption("No results pending.")
        else:
            pick = st.selectbox("Assessment", pend["id"], format_func=label, key="res_pick")
            row = A.set_index("id").loc[pick]
            got = st.number_input(f"Marks obtained (out of {row['total_marks']:g})", 0.0, float(row["total_marks"]), 0.0)
            st_new = st.selectbox("Status", db.STATUSES[:3], key="res_status")
            if st.button("Save result", type="primary"):
                with db.connect() as con:
                    db.update_assessment(con, int(pick), uid(), obtained_marks=None if st_new == "Not submitted" else got,
                                         status=st_new)
                st.rerun()
    with c2.expander("🏷️ Change topics"):
        pick = st.selectbox("Assessment", A["id"], format_func=label, key="top_pick")
        cur = A.set_index("id").loc[pick, "topic_ids"]
        new = st.multiselect("Topics", list(tnames), default=[t for t in cur if t in tnames], format_func=tnames.get)
        if st.button("Save topics"):
            with db.connect() as con:
                db.update_assessment(con, int(pick), uid(), topic_ids=new)
            st.rerun()
    with c3.expander("🔗 Link to exam"):
        if not enames:
            st.caption("Add an exam on the Exam prep tab first.")
        else:
            pick = st.selectbox("Assessment", A["id"], format_func=label, key="lnk_pick")
            cur = A.set_index("id").loc[pick, "exam_id"]
            opts = [None] + list(enames)
            ex_new = st.selectbox("Exam", opts, index=opts.index(int(cur)) if pd.notna(cur) and int(cur) in enames else 0,
                                  format_func=lambda i: "Not linked" if i is None else enames[i], key=f"lnk_exam_{pick}")
            if st.button("Save link"):
                with db.connect() as con:
                    db.update_assessment(con, int(pick), uid(), exam_id=ex_new)
                st.rerun()
    with c4.expander("🗑️ Delete"):
        pick = st.selectbox("Assessment", A["id"], format_func=label, key="del_pick")
        if st.button("Delete assessment"):
            with db.connect() as con:
                db.delete_assessment(con, int(pick), uid())
            st.rerun()
    with st.expander("⬆️ Import from CSV"):
        st.caption("Columns: type, title, date (YYYY-MM-DD), total_marks, obtained_marks (blank if not out), status, "
                   "topics (names separated by ;)")
        st.download_button("Download template", "type,title,date,total_marks,obtained_marks,status,topics\n"
                           f"Quiz,Quiz 1,{date.today()},10,8,Submitted on time,{';'.join(list(tnames.values())[:2])}\n",
                           "marks_template.csv")
        up = st.file_uploader("CSV file", type="csv", key=f"csv_{sid}")
        if up is not None and st.button("Validate and import"):
            df, ok, bad = pd.read_csv(up), 0, []
            by_name = {v.lower(): k for k, v in tnames.items()}
            with db.connect() as con:
                for i, r in df.iterrows():
                    try:
                        tids = [by_name[n.strip().lower()] for n in str(r.get("topics") or "").split(";") if n.strip().lower() in by_name]
                        db.add_assessment(con, uid(), sid, str(r["type"]), str(r["title"]), pd.Timestamp(r["date"]).date(),
                                          float(r["total_marks"]), str(r["status"]),
                                          obtained_marks=None if pd.isna(r.get("obtained_marks")) else float(r["obtained_marks"]),
                                          topic_ids=tids)
                        ok += 1
                    except (ValueError, KeyError, TypeError) as err:
                        bad.append(f"row {i + 2}: {err}")
            st.success(f"Imported {ok} row(s).")
            if bad:
                st.error("Not imported:\n\n" + "\n".join(f"- {b}" for b in bad))


# ===================================================================== student: study log
def study_tab(sid):
    with db.connect() as con:
        topics = db.get_topics(con, sid)
    tn = dict(zip(topics["id"], topics["name"]))
    with st.form(f"log_{sid}", clear_on_submit=True):
        st.markdown("**Log a study session**")
        c = st.columns([2.2, 1, 1])
        tid = c[0].selectbox("Topic", list(tn) or [None], format_func=lambda i: tn.get(i, "(no topics yet)"))
        on = c[1].date_input("Date", date.today())
        hours = c[2].number_input("Hours", 0.25, 16.0, 1.0, 0.25)
        und = st.select_slider("How well did you understand it?", [1, 2, 3, 4, 5], value=3,
                               format_func=lambda v: {1: "1 · lost", 2: "2", 3: "3 · okay", 4: "4", 5: "5 · confident"}[v])
        txt = st.text_input("Note (optional)", placeholder="e.g. solved 10 practice problems")
        if st.form_submit_button("Save session", type="primary"):
            try:
                with db.connect() as con:
                    db.add_session(con, uid(), sid, tid, on, hours, und, txt)
                st.toast("Session saved", icon="✅")
                st.rerun()
            except ValueError as err:
                st.error(str(err))
    with db.connect() as con:
        S = db.get_sessions(con, uid(), sid)
    if S.empty:
        ui.callout("No study sessions for this subject yet.", "info")
        return
    S["d"] = pd.to_datetime(S["date"])
    k = st.columns(4)
    last7 = S[S["d"] >= pd.Timestamp.today().normalize() - pd.Timedelta(days=6)]
    ui.kpi(k[0], "This week", f"{last7['hours'].sum():g} h", f"{len(last7)} sessions", "⏱️")
    ui.kpi(k[1], "All time", f"{S['hours'].sum():g} h", f"{len(S)} sessions", "📚")
    streak, d = 0, pd.Timestamp.today().normalize()
    days_set = set(S["d"].dt.normalize())
    while d in days_set:
        streak, d = streak + 1, d - pd.Timedelta(days=1)
    ui.kpi(k[2], "Streak", f"{streak} d", "days in a row", "🔥")
    ui.kpi(k[3], "Avg understanding", f"{S['understanding'].mean():.1f}/5" if S["understanding"].notna().any() else "-",
           "self-rated", "💡")
    a, b = st.columns([3, 2], gap="large")
    with a:
        ui.section("Activity · last 12 weeks")
        today_ = pd.Timestamp.today().normalize()
        end = today_ + pd.Timedelta(days=6 - today_.weekday())          # Sunday of this week
        days = pd.date_range(end - pd.Timedelta(days=83), periods=84)     # 12 full weeks, Monday first
        daily = S.groupby(S["d"].dt.normalize())["hours"].sum().reindex(days).fillna(0)
        grid = daily.to_numpy().reshape(12, 7).T
        fig = go.Figure(go.Heatmap(z=grid, x=[d.strftime("%d %b") for d in days[::7]], y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                                   colorscale=[[0, "rgba(142,142,147,0.12)"], [0.01, "#c7c6ff"], [1, ui.INDIGO]],
                                   xgap=4, ygap=4, showscale=False, hovertemplate="%{z} h<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        plot(fig, "study_heat", 260)
    with b:
        ui.section("Hours by topic")
        by = S.assign(topic=S["topic"].fillna("(no topic)")).groupby("topic")["hours"].sum().reset_index()
        plot(px.pie(by, names="topic", values="hours", hole=.62,
                    color_discrete_sequence=ui.SERIES), "study_pie", 260)
    ui.section("Recent sessions")
    rec = S.sort_values(["date", "id"], ascending=False).head(15)
    ui.table(rec.assign(Date=rec["d"].dt.strftime("%d %b"), Hours=rec["hours"].map("{:g}".format),
                        Understanding=rec["understanding"].map(lambda v: "" if pd.isna(v) else "●" * int(v) + "○" * (5 - int(v))))
             [["Date", "topic", "Hours", "Understanding", "note"]]
             .rename(columns={"topic": "Topic", "note": "Note"}))
    with st.expander("🗑️ Delete a session"):
        pick = st.selectbox("Session", rec["id"], format_func=lambda i: f"{rec.set_index('id').loc[i, 'date']} · "
                            f"{rec.set_index('id').loc[i, 'topic']} · {rec.set_index('id').loc[i, 'hours']:g} h")
        if st.button("Delete session"):
            with db.connect() as con:
                db.delete_session(con, int(pick), uid())
            st.rerun()


# ===================================================================== student: insights (per subject)
def overview_tab(sid, c):
    p, f = c["pred"], c["pred"]["features"]
    if not c["has_marks"]:
        ui.callout("No graded work in this subject yet, so the AI forecasts are based on very little evidence.", "warn")
    r = 0 if np.isnan(c["readiness"]) else c["readiness"]
    k = st.columns(4)
    ui.kpi(k[0], "Syllabus readiness", pct(100 * r), f"{len(c['status'])} topics", "📘")
    ui.kpi(k[1], "Forecast marks", f"{p['future_score']:.0f}%", f"LSTM · {p['future_interval'][0]:.0f}-{p['future_interval'][1]:.0f}", "📈")
    ui.kpi(k[2], "Expected grade", c["grade"][0] or "-", f"{c['grade'][1]:.1f} points" if c["grade"][1] is not None else "", "🎓")
    ui.kpi(k[3], "Chance of passing", f"{p['pass_prob']:.0%}", f"MLP · {p['pass_interval'][0]:.0%}-{p['pass_interval'][1]:.0%}", "🎯")
    st.write("")
    overview_summary(c)
    t1, t2, t3, t4 = st.tabs(["Preparation", "AI predictions", "Trends", "Pattern check"], key="ws_overview_tabs", on_change="rerun")

    with t1:
        stt = c["status"]
        if stt.empty:
            ui.callout("This subject has no syllabus yet.", "info")
        else:
            a, b = st.columns([3, 2], gap="large")
            with a:
                ui.section("Topic by topic")
                ui.table(stt.assign(
                    Topic=stt["name"], Status=stt["status"].map(lambda s: f"{STATUS_ICON[s]} {s}"),
                    Studied=stt.apply(lambda r: f"{r['hours']:g} / {r['planned_hours']:g} h"
                                      + {0.5: " · 📖 lecture studied", 0.8: " · 📖 lecture revised"}.get(r["lecture_cov"], ""),
                                      axis=1),
                    Understanding=stt["understanding"].map(lambda u: "" if np.isnan(u) else f"{1 + 4 * u:.1f}/5"),
                    Marks=stt["marks_pct"].map(lambda m: "" if np.isnan(m) else f"{m:.0f}%"),
                    Quiz=stt.apply(lambda r: "" if np.isnan(r["quiz_pct"]) else
                                   f"{r['quiz_pct']:.0f}% ({int(r['n_quizzes'])}×)", axis=1),
                    Preparation=stt["prep"].map(lambda x: f"<div style='display:flex;gap:8px;align-items:center'>"
                                                          f"<div style='flex:1'>{ui.bar(x)}</div><b>{x:.0%}</b></div>"))
                    [["Topic", "importance", "Status", "Studied", "Understanding", "Marks", "Quiz", "Preparation"]]
                    .rename(columns={"importance": "Importance"}), html_cols=("Preparation",))
            with b:
                ui.section("Coverage")
                cnt = stt["status"].value_counts().reindex(["Ready", "In progress", "Weak", "Not started"]).fillna(0)
                fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.68, sort=False, textinfo="none",
                                       marker=dict(colors=[ui.STATUS_COLORS[s] for s in cnt.index])))
                fig.add_annotation(text=f"<b>{r:.0%}</b><br>ready", showarrow=False, font=dict(size=18))
                plot(fig, "cov_pie", 280)
                ui.callout("<b>How preparation is calculated.</b> Coverage = hours ÷ planned hours, but at least "
                           "<b>50%</b> if a lecture with the topic is ticked <i>Studied</i> and <b>80%</b> if "
                           "<i>Revised</i>. Coverage and your understanding ratings give a study score. Evidence is then added: with marks and quiz "
                           "<b>50% study + 30% marks + 20% quiz</b>; marks only <b>60% + 40%</b>; quiz only "
                           "<b>70% + 30%</b>; neither: the study score alone. Quiz = average of your last 3 Quiz-tab "
                           "scores on that topic. With CLOs, each CLO's readiness is the preparation of its topics and the "
                           "subject's readiness is weighted by the CLO weights.", "info")
            ui.section("Prepared vs. marks obtained")
            pr = c["pairs"]
            if pr.empty:
                st.markdown("<div class='g-muted'>Tag your graded assessments with topics to see how your preparation on "
                            "those topics compared with the marks you got.</div>", unsafe_allow_html=True)
            else:
                a, b = st.columns([3, 2], gap="large")
                fig = go.Figure()
                fig.add_bar(x=pr["title"], y=pr["prep_pct"], name="Prepared", marker_color=ui.VIOLET)
                fig.add_bar(x=pr["title"], y=pr["marks_pct"], name="Marks", marker_color=ui.INDIGO)
                fig.update_layout(barmode="group", yaxis=dict(range=[0, 105], title="%"))
                with a:
                    plot(fig, "prep_marks", 320)
                with b:
                    cal = c["calib"]
                    fig = px.scatter(pr, x="prep_pct", y="marks_pct", hover_name="title", color_discrete_sequence=[ui.PINK],
                                     labels={"prep_pct": "prepared %", "marks_pct": "marks %"})
                    if cal:
                        xs = np.array([0, 100])
                        fig.add_scatter(x=xs, y=np.clip(cal["intercept"] + cal["slope"] * xs, 0, 100), mode="lines",
                                        name="your trend", line=dict(dash="dot", color=ui.GRAY))
                    fig.update_layout(xaxis_range=[0, 100], yaxis_range=[0, 105], showlegend=False)
                    plot(fig, "calib", 320)
                if cal:
                    ui.callout(f"<b>Your personal pattern</b> (from {cal['n']} assessments): at your current study "
                               f"preparation of {100 * c['study_readiness']:.0f}% you usually score about "
                               f"<b>{cal['expected']:.0f}%</b> (± {cal['typical_error']:.0f}).", "ok")

    with t2:
        a, b = st.columns(2, gap="large")
        with a:
            ui.section("Chance of passing · MLP")
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p["pass_prob"] * 100,
                                         number={"suffix": "%", "valueformat": ".0f", "font": {"size": 46}},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": score_color(p["pass_prob"]), "thickness": .32},
                                                "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                                                "steps": [{"range": [0, 100], "color": "rgba(142,142,147,0.12)"}]}))
            plot(fig, "pass_gauge", 250)
            st.caption(f"Range {p['pass_interval'][0]:.0%} - {p['pass_interval'][1]:.0%} from {config.MC_DROPOUT_SAMPLES} "
                       "Monte-Carlo dropout runs. Learned from OULAD: chance of finishing the course with a pass, given "
                       f"the marks and submissions of the first {K} weeks.")
        with b:
            ui.section("Forecast marks · LSTM")
            lo, hi = p["future_interval"]
            fig = go.Figure()
            fig.add_bar(x=["Current average", "Forecast"], y=[c["current_avg"] or 0, p["future_score"]], width=.5,
                        marker_color=[ui.GRAY, ui.INDIGO], error_y=dict(type="data", array=[0, hi - p["future_score"]],
                                                                        arrayminus=[0, p["future_score"] - lo]))
            fig.update_layout(yaxis=dict(range=[0, 105], title="%"))
            plot(fig, "forecast", 250)
            st.caption("The LSTM reads your assessments week by week and forecasts the average of your coming marks.")
        ui.section("What moves your chance of passing")
        ex = pd.DataFrame(c["explanation"][:8])
        ex["effect_pass"] = -ex["effect"] * 100
        ex["direction"] = np.where(ex["effect_pass"] >= 0, "raises", "lowers")
        fig = px.bar(ex.iloc[::-1], x="effect_pass", y="label", orientation="h", color="direction",
                     color_discrete_map={"raises": ui.GREEN, "lowers": ui.RED},
                     text=ex.iloc[::-1]["effect_pass"].map("{:+.1f}".format),
                     labels={"effect_pass": "change in chance of passing (points)", "label": ""})
        plot(fig, "explain", 340)
        st.caption("Occlusion analysis: each input is replaced by its typical training value and the change in the MLP "
                   "output is measured. It describes model behaviour, not causes.")
        ui.section("What if…")
        s = st.columns(4)
        cat = s[0].selectbox("Next assessment", [x for x in db.CATEGORIES if db.CHANNEL_OF[x]], key="wi_cat")
        m = s[1].slider("Your marks (%)", 0, 100, 75, key="wi_m")
        on = s[2].date_input("Date", date.today(), key="wi_d")
        fix = s[3].toggle("…and submit all missed work at this mark", key="wi_fix")
        A2 = c["A"].copy()
        if fix and len(A2):
            miss = A2["status"] == "Not submitted"
            A2.loc[miss, "status"], A2.loc[miss, "used_pct"] = "Submitted on time", m
        A2 = pd.concat([A2, pd.DataFrame([{"category": cat, "date": str(on), "status": "Submitted on time", "used_pct": m}])],
                       ignore_index=True)
        scen = load_models().predict(db.weekly_for_subject(c["subject"], A2), c["static"], n_samples=10)
        g2 = grade_for(scen["future_score"], c["profile"]["grade_scale"])
        mm = st.columns(3)
        mm[0].metric("Chance of passing", f"{scen['pass_prob']:.0%}", f"{(scen['pass_prob'] - p['pass_prob']) * 100:+.1f} pts")
        mm[1].metric("Forecast marks", f"{scen['future_score']:.0f}%", f"{scen['future_score'] - p['future_score']:+.1f}")
        mm[2].metric("Expected grade", g2[0] or "-", None)
        with st.expander("Model inputs compared with a typical OULAD student"):
            ui.table(pd.DataFrame([{"Input": FRIENDLY[k2], "You": round(v, 2),
                                    "Typical": round(load_models().feature_means[k2], 2)} for k2, v in f.items()]))
            st.caption("Assignments, labs, mid-terms, projects and presentations are read as OULAD tutor-marked work; "
                       "quizzes and activities as computer-marked work; final exams are not inputs. Work after week "
                       f"{K} is counted in week {K}.")

    with t3:
        ui.section("Marks over time")
        g = c["A"][c["A"]["used_pct"].notna()].assign(d=lambda x: pd.to_datetime(x["date"]))
        fig = go.Figure()
        if len(g):
            fig.add_scatter(x=g["d"], y=g["used_pct"], mode="lines+markers", name="Your marks", text=g["title"],
                            line=dict(color=ui.INDIGO, width=3, shape="spline"), marker=dict(size=10))
        nxt = pd.Timestamp.today().normalize() + pd.Timedelta(days=14)
        fig.add_scatter(x=[nxt], y=[p["future_score"]], mode="markers", name="LSTM forecast",
                        marker=dict(size=18, color=ui.VIOLET, symbol="diamond"),
                        error_y=dict(type="data", array=[p["future_interval"][1] - p["future_score"]],
                                     arrayminus=[p["future_score"] - p["future_interval"][0]]))
        fig.add_vrect(x0=pd.Timestamp.today().normalize(), x1=nxt + pd.Timedelta(days=4), fillcolor="rgba(191,90,242,0.08)",
                      line_width=0, layer="below", annotation_text="ahead", annotation_position="top left")
        fig.update_layout(yaxis=dict(range=[0, 105], title="%"), xaxis=dict(tickformat="%d %b"))
        plot(fig, "trend_marks", 360)
        with db.connect() as con:
            log = db.get_prediction_log(con, uid(), sid)
        if len(log) > 1:
            ui.section("How your estimates changed")
            fig = go.Figure()
            fig.add_scatter(x=log["created_at"], y=log["readiness"] * 100, name="Readiness %", line=dict(color=ui.GREEN))
            fig.add_scatter(x=log["created_at"], y=log["future_score"], name="Forecast %", line=dict(color=ui.INDIGO))
            fig.add_scatter(x=log["created_at"], y=log["pass_prob"] * 100, name="Chance of passing %", line=dict(color=ui.PINK))
            fig.update_layout(yaxis_range=[0, 105])
            plot(fig, "trend_log", 300)

    with t4:
        m_ = metrics()
        k2 = st.columns(3)
        ui.kpi(k2[0], "Pattern", "Unusual" if p["flagged"] else "Typical", "Autoencoder", "🔎" if p["flagged"] else "✅")
        ui.kpi(k2[1], "Reconstruction error", f"{p['recon_error']:.3f}", "lower = more typical", "📐")
        ui.kpi(k2[2], "Threshold", f"{p['threshold']:.3f}", m_["autoencoder"]["threshold_rule"] if m_ else "", "📏")
        a, b = st.columns(2, gap="large")
        if m_:
            fig = px.histogram(x=m_["autoencoder"]["errors_test_sample"], nbins=40, color_discrete_sequence=["rgba(94,92,230,0.45)"],
                               labels={"x": "reconstruction error"}, title="You among OULAD test students")
            fig.add_vline(x=p["threshold"], line_dash="dash", line_color=ui.RED, annotation_text="threshold")
            fig.add_vline(x=p["recon_error"], line_color=ui.INDIGO, line_width=3, annotation_text="you")
            with a:
                plot(fig, "ae_hist", 320)
        u = pd.DataFrame(p["unusual_features"])
        fig = px.bar(u.iloc[::-1], x="share_of_error", y="label", orientation="h", title="Least typical inputs",
                     color_discrete_sequence=[ui.VIOLET], labels={"share_of_error": "share of error", "label": ""})
        fig.update_layout(xaxis_tickformat=".0%")
        with b:
            plot(fig, "ae_feat", 320)
        ui.callout("A flag means the record is <b>different</b> from learned patterns - not that anything is wrong. "
                   "It is only a prompt to check in.", "info")

    ui.section("Advice")
    for src, title, detail, kind in c["advice"]:
        ui.callout(f"<b>{ui.e(title)}</b> · <span class='g-muted'>{ui.e(src)}</span><br>{ui.e(detail)}", kind)
    note()
    subject_settings(sid)


# ===================================================================== student: planner
def page_planner():
    ui.hero("Study planner", "Your next seven days, built from what is not yet covered, what is weak and what is "
            "coming up - across all subjects.", "PLAN")
    subs = subjects_of(uid())
    if subs.empty:
        ui.callout("Add subjects first.", "info")
        return
    with db.connect() as con:
        prof, user = db.get_profile(con, uid()), db.get_user(con, uid())
    c1, c2 = st.columns([1, 3])
    daily = c1.slider("Hours you can study per day", 0.5, 10.0, float(prof.get("daily_study_hours") or 3), 0.5)
    if daily != prof.get("daily_study_hours"):
        with db.connect() as con:
            db.save_profile(con, uid(), prof["program"], prof["semester"], prof["semester_credit_hours"], daily)
    ctxs = [subject_ctx(uid(), int(s)) for s in subs["id"]]
    pri = pd.concat([cx["priorities"].assign(subject=cx["subject"]["name"]) for cx in ctxs if len(cx["priorities"])],
                    ignore_index=True) if any(len(cx["priorities"]) for cx in ctxs) else pd.DataFrame()
    if pri.empty:
        ui.callout("Add syllabus topics to your subjects to get a plan.", "info")
        return
    pri = pri.sort_values("priority", ascending=False).reset_index(drop=True)
    today_ = pd.Timestamp.today().normalize()
    exams_up = [(cx, e) for cx in ctxs for e in (cx["exams"].itertuples() if len(cx["exams"]) else [])
                if pd.Timestamp(e.date) >= today_]
    if exams_up:
        ui.section("Upcoming exams")
        exams_up.sort(key=lambda x: x[1].date)
        cols = st.columns(3)
        for i, (cx, e) in enumerate(exams_up[:6]):
            rd = cx["exam_ready"].get(int(e.id), np.nan)
            days = (pd.Timestamp(e.date) - today_).days
            rv = 0 if np.isnan(rd) else rd
            cols[i % len(cols)].markdown(
                f"<div class='g-card'><div class='g-row'><div><b>{ui.e(e.name)}</b><div class='g-muted'>"
                f"{ui.e(cx['subject']['name'])} · {pd.Timestamp(e.date):%d %b}</div></div>"
                f"{ui.pill('today' if days == 0 else f'in {days} d', ui.RED if days <= 3 else ui.BLUE)}</div>"
                f"<div class='g-ring' style='margin-top:10px'>{ui.ring_svg(rv, score_color(rv), 64)}<div class='g-muted'>"
                f"exam readiness<br>{len(cx['exam_scopes'].get(int(e.id), []))} topic(s)</div></div></div>",
                unsafe_allow_html=True)
        st.caption("Open a subject's **Exam prep** tab for the plan until each exam, its checklist and prep sheet.")
    plan = plan_week(pri, daily)
    ui.section("Next 7 days")
    cols = st.columns(7)
    colors = {n: col for n, col in zip(subs["name"], ui.SERIES)}
    for col, d in zip(cols, plan):
        items = "".join(f"<div style='margin-top:8px;padding:8px 10px;border-radius:12px;background:var(--glass2);"
                        f"border-left:3px solid {colors.get(t['subject'], ui.GRAY)}'><b>{t['hours']:g} h</b> "
                        f"<span class='g-muted'>{ui.e(t['subject'])}</span><br>{ui.e(t['topic'])}</div>" for t in d["tasks"])
        col.markdown(f"<div class='g-card' style='padding:14px'><div style='font-weight:700'>{d['date']:%a}</div>"
                     f"<div class='g-muted'>{d['date']:%d %b}</div>{items}</div>", unsafe_allow_html=True)
    ui.section("Priority list")
    st.caption("priority = (1 − preparation) × importance/3 · +0.15 if an upcoming assessment or exam within 14 days covers it · "
               "+0.10 if its last marks were below 50% · ×1.2 if the final exam is within 21 days · ×1.1 if the "
               "chance of passing is below 50%")
    show = pri.head(15)
    ui.table(show.assign(**{"#": range(1, len(show) + 1), "Topic": show["name"], "Subject": show["subject"],
                            "Priority": show["priority"].map(lambda x: f"<div style='display:flex;gap:8px;align-items:center'>"
                                                                       f"<div style='flex:1;min-width:70px'>{ui.bar(min(1, x))}</div>{x:.2f}</div>"),
                            "Why": show["evidence"]})[["#", "Subject", "Topic", "Priority", "Why"]], html_cols=("Priority",))
    ui.section("Download")
    g = gpa([(cx["subject"]["credit_hours"], cx["grade"][1]) for cx in ctxs if cx["has_marks"]])
    rep = html_report(user["display_name"], prof, [dict(subject=cx["subject"], pred=cx["pred"], status=cx["status"],
                                                        pairs=cx["pairs"], advice=cx["advice"], grade=cx["grade"],
                                                        readiness=0 if np.isnan(cx["readiness"]) else cx["readiness"])
                                                   for cx in ctxs], plan, g)
    st.download_button("⬇️ Semester report (HTML · printable to PDF)", rep,
                       f"NeuroLearn_report_{user['display_name'].replace(' ', '_')}.html", "text/html", type="primary")


# ===================================================================== student: topic quiz
NQ = config.QUESTIONS_PER_TOPIC


def generate_for(subject_name, topic_names, tid, tname, n=NQ, plist=None):
    """Ask the free AI model for n new questions on one topic and store them. Returns (added, error message)."""
    with db.connect() as con:
        existing = [q["question"] for q in db.get_topic_questions(con, tid)]
    ctx = question_context(tid, tname)
    try:
        items, p = qg.generate(subject_name, tname, topic_names, existing, n, provider_list=plist,
                               lecture_text=ctx.get("lecture_text"), bloom=ctx.get("bloom"), clo_text=ctx.get("clo_text"))
    except qg.GenerationError as err:
        return 0, str(err)
    except Exception:  # noqa: BLE001 - the app must never crash on the AI step
        return 0, "Could not create questions right now. Please try again later."
    with db.connect() as con:
        added = db.add_topic_questions(con, tid, items, "ai", f"{p.model} via {p.name}", lecture_id=ctx.get("lecture_id"),
                                       clo_id=ctx.get("clo_id"), bloom=ctx.get("bloom"))
        db.log_ai_usage(con, uid(), "quiz", p.name, p.model, 0)
    return added, None


def fill_questions(sid):
    """Create questions for every topic of a subject that has fewer than NQ, with a progress bar."""
    plist = ai_providers()
    if not plist:
        ui.callout("<b>Questions were not created automatically.</b> " + ui.e(qg.SETUP_HINT), "info")
        return
    with db.connect() as con:
        sub, topics, counts = db.get_subject(con, sid), db.get_topics(con, sid), db.topic_question_counts(con, sid)
    if not sub:
        return
    todo = [t for t in topics.itertuples() if counts.get(t.id, 0) < NQ]
    if not todo:
        return
    names = topics["name"].tolist()
    bar = st.progress(0.0, text=f"Creating questions 1/{len(todo)} topics…")
    made, errors, fails_in_row = 0, [], 0
    for i, t in enumerate(todo, 1):
        bar.progress((i - 1) / len(todo), text=f"Creating questions {i}/{len(todo)} topics… ({t.name})")
        added, err = generate_for(sub["name"], names, t.id, t.name, NQ - counts.get(t.id, 0), plist)
        made += added
        if err:
            errors.append(err)
            fails_in_row += 1
            if fails_in_row >= 2:   # the service is down or the limit is reached: stop, the quiz page retries later
                break
        else:
            fails_in_row = 0
    bar.empty()
    if made:
        ui.callout(f"✨ Created <b>{made}</b> quiz question(s) for {ui.e(sub['name'])} with {ui.e(plist[0].label)}. "
                   "Try them on the <b>Quiz</b> tab.", "ok")
    if errors:
        ui.callout(f"Some topics have no questions yet. {ui.e(errors[-1])} They will be created when you open the "
                   "topic on the <b>Quiz</b> tab.", "warn")


def syllabus_quiz(sid, c):
    label = qg.active_label()
    if label:
        st.markdown(f"<div class='g-muted' style='margin:0 0 8px'>✨ Questions by <b>{ui.e(label)}</b></div>",
                    unsafe_allow_html=True)
    else:
        ui.callout("<b>Automatic questions are off.</b> " + ui.e(qg.SETUP_HINT), "info")
    with db.connect() as con:
        sub, topics = db.get_subject(con, sid), db.get_topics(con, sid)
        counts, att = db.topic_question_counts(con, sid), db.get_topic_quiz_attempts(con, uid(), sid)
    if topics.empty:
        ui.callout("This subject has no syllabus topics yet. Add them on the <b>Lectures</b> tab.", "info")
        return
    names = dict(zip(topics["id"].astype(int), topics["name"]))
    last = att.groupby("topic_id")["score"].last() if len(att) else pd.Series(dtype=float)

    def fmt(t):
        n = counts.get(t, 0)
        info = f"{n} questions" if n else "no questions yet"
        return f"{names[t]}  ·  {info}" + (f"  ·  last score {last[t]:.0%}" if t in last.index else "")

    # The labels change (question count, last score), which makes Streamlit treat the box as a new widget,
    # so the chosen topic is remembered here instead of in a widget key.
    ids, keep = list(names), f"quiz_topic_{sid}"
    cur = st.session_state.get(keep)
    tid = st.selectbox("Topic", ids, index=ids.index(cur) if cur in ids else 0, format_func=fmt)
    st.session_state[keep] = tid
    tname, others = names[tid], list(names.values())
    with db.connect() as con:
        qs = db.get_topic_questions(con, tid)
    fail_key = f"gen_failed_{tid}"
    if not qs and label and fail_key not in st.session_state:
        with st.spinner(f"Creating questions for {tname}…"):
            _, err = generate_for(sub["name"], others, tid, tname)
        if err:
            st.session_state[fail_key] = err
        else:
            st.rerun()   # refresh the topic list so it shows the new question count

    if not qs:
        if st.session_state.get(fail_key):
            ui.callout(ui.e(st.session_state[fail_key]), "warn")
            if st.button("Try again", key=f"retry_{tid}"):
                st.session_state.pop(fail_key, None)
                st.rerun()
        else:
            ui.callout("This topic has no questions yet. Add your own under <b>Manage questions</b>.", "info")
    else:
        res = st.session_state.get("tq_result")
        if res and res["topic_id"] == tid:
            quiz_result(res, {q["id"] for q in qs})
        else:
            quiz_form(sid, tid, qs, c)
        c1, c2, _ = st.columns([1, 1.4, 1.6])
        if c1.button("🔀 New quiz", key=f"reshuffle_{tid}", help="Pick a new random set of questions"):
            st.session_state.pop(f"tq_pick_{tid}", None)
            st.session_state.pop("tq_result", None)
            st.rerun()
        if c2.button(f"✨ New questions (+{NQ})", key=f"more_{tid}", disabled=not label,
                     help="Ask the AI for more questions on this topic (no repeats)"):
            with st.spinner(f"Creating {NQ} more questions…"):
                added, err = generate_for(sub["name"], others, tid, tname)
            if err:
                st.warning(err)
            else:
                st.toast(f"{added} new question(s) added", icon="✨")
                st.session_state.pop(f"tq_pick_{tid}", None)
                st.session_state.pop("tq_result", None)
                st.rerun()
    manage_questions(tid, qs)
    ui.section(f"Your attempts · {tname}")
    h = att[att["topic_id"] == tid] if len(att) else att
    if len(h):
        ui.table(h.iloc[::-1].assign(
            Date=pd.to_datetime(h["created_at"]).dt.strftime("%d %b %Y, %H:%M"),
            Score=h.apply(lambda r: f"{int(r['n_correct'])}/{int(r['n_questions'])} ({r['score']:.0%})", axis=1),
            Confidence=h["confidence"].map(lambda c: "" if pd.isna(c) else f"{int(c)}/5"))
                 [["Date", "Score", "Confidence"]])
        st.caption("The average of your last 3 scores on a topic counts toward its preparation (see the Overview tab).")
    else:
        st.markdown("<div class='g-muted'>No attempts on this topic yet.</div>", unsafe_allow_html=True)


def quiz_form(sid, tid, qs, c=None):
    qmap = {q["id"]: q for q in qs}
    pk = f"tq_pick_{tid}"
    pick = st.session_state.get(pk)
    if not pick or any(i not in qmap for i in pick):
        pick = random.sample(list(qmap), min(NQ, len(qmap)))
        st.session_state[pk] = pick
    nonce = st.session_state.get("tq_nonce", 0)
    with st.form(f"tq_form_{tid}_{nonce}"):
        choices = {}
        for i, qid in enumerate(pick, 1):
            q = qmap[qid]
            badge = ui.pill("AI-generated", ui.VIOLET) if q["source"] == "ai" else ui.pill("Added by you", ui.TEAL)
            tags = q_tags(q, c) if c else ""
            badge = (ui.pill(tags, ui.INDIGO) + " " if tags else "") + badge
            st.markdown(f"<div class='g-row' style='margin-top:10px'><b>Question {i} of {len(pick)}</b>{badge}</div>",
                        unsafe_allow_html=True)
            st.markdown(q["question"])
            choices[qid] = st.radio(f"Answer {i}", q["options"], index=None, key=f"tq_{nonce}_{qid}",
                                    label_visibility="collapsed")
        conf = st.slider("How confident do you feel about this topic? (1 = not at all · 5 = very)", 1, 5, 3,
                         key=f"tq_conf_{nonce}")
        submitted = st.form_submit_button("Submit", type="primary")
    if submitted:
        if any(v is None for v in choices.values()):
            st.warning("Please answer every question.")
            return
        chosen = {qid: qmap[qid]["options"].index(choices[qid]) for qid in pick}
        ans = [(qid, chosen[qid], chosen[qid] == qmap[qid]["answer_index"]) for qid in pick]
        with db.connect() as con:
            db.save_topic_quiz_attempt(con, uid(), sid, tid, ans, confidence=conf)
        st.session_state.tq_result = {"topic_id": tid, "answers": ans, "questions": {qid: qmap[qid] for qid in pick}}
        st.session_state.pop(pk, None)
        st.session_state.tq_nonce = nonce + 1
        st.rerun()


def code_html(text):
    """Escape text for HTML and show `backticks` as inline code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", ui.e(text or ""))


def quiz_result(res, current_ids):
    ans = res["answers"]
    n, tot = sum(int(ok) for _, _, ok in ans), len(ans)
    ui.callout(f"<b>Score {n}/{tot} ({n / tot:.0%})</b> · saved · it now counts toward this topic's preparation.",
               "ok" if n / tot >= .6 else "bad")
    for i, (qid, ch, ok) in enumerate(ans, 1):
        q = res["questions"][qid]
        st.markdown(f"{'✅' if ok else '❌'} **{i}.** {q['question']}")
        st.markdown("<div class='g-muted' style='margin:-6px 0 4px 26px'>"
                    + ("" if ok else f"Your answer: {ui.e(q['options'][ch])} · ")
                    + f"Correct: <b>{ui.e(q['options'][q['answer_index']])}</b>. {code_html(q['explanation'])}</div>",
                    unsafe_allow_html=True)
        if qid in current_ids:
            if q["source"] == "ai" and st.button("🚩 Report wrong question", key=f"report_{qid}", type="tertiary",
                                                 help="Removes this question from the bank"):
                with db.connect() as con:
                    db.delete_topic_question(con, qid)
                st.toast("Question removed. Thanks for reporting!", icon="🚩")
                st.rerun()
        else:
            st.caption("Removed from the question bank.")
    if st.button("Take another quiz", type="primary", key="tq_again"):
        st.session_state.pop("tq_result", None)
        st.rerun()


def manage_questions(tid, qs):
    with st.expander(f"✏️ Manage questions ({len(qs)})"):
        qmap = {q["id"]: q for q in qs}
        sel = st.selectbox("Question", [None] + list(qmap), key=f"mq_sel_{tid}",
                           format_func=lambda i: "➕ Add a new question" if i is None else
                           f"{'🤖' if qmap[i]['source'] == 'ai' else '✍️'} {qmap[i]['question'][:100]}")
        q = qmap.get(sel) or {"question": "", "options": ["", "", "", ""], "answer_index": 0, "explanation": ""}
        with st.form(f"mq_form_{tid}_{sel}"):
            text = st.text_area("Question", q["question"], height=90)
            cols = st.columns(2)
            opts = [cols[i % 2].text_input(f"Option {i + 1}", q["options"][i]) for i in range(4)]
            right = st.radio("Correct option", range(4), index=int(q["answer_index"]), horizontal=True,
                             format_func=lambda k: f"Option {k + 1}")
            expl = st.text_input("Explanation (one sentence)", q["explanation"] or "")
            c = st.columns([1, 1, 3])
            save = c[0].form_submit_button("Save", type="primary")
            delete = c[1].form_submit_button("Delete", disabled=sel is None)
        if save:
            try:
                with db.connect() as con:
                    if sel is None:
                        db.check_question(text, opts, right, expl)
                        if not db.add_topic_questions(con, tid, [{"question": text, "options": opts,
                                                                  "answer_index": right, "explanation": expl}],
                                                      source="manual"):
                            raise ValueError("That question is already in this topic.")
                    else:
                        db.update_topic_question(con, sel, text, opts, right, expl)
                st.toast("Question saved", icon="✅")
                st.session_state.pop(f"tq_pick_{tid}", None)
                st.rerun()
            except ValueError as err:
                st.error(str(err))
        if delete and sel is not None:
            with db.connect() as con:
                db.delete_topic_question(con, sel)
            st.session_state.pop(f"tq_pick_{tid}", None)
            st.toast("Question deleted", icon="🗑️")
            st.rerun()
        st.caption("🤖 = created by AI · ✍️ = added or edited by you. AI questions can contain mistakes - fix or "
                   "delete any that look wrong.")


def python_quiz():
    st.caption("Optional Python practice: seven topics, five questions each, with explanations.")
    topic = st.pills("Topic", PY_TOPICS, default=PY_TOPICS[0]) or PY_TOPICS[0]
    with db.connect() as con:
        qs, att = db.get_questions(con, topic), db.get_attempts(con, uid())
    if st.session_state.get("quiz_topic") != topic:
        st.session_state.quiz_topic, st.session_state.quiz_start = topic, pd.Timestamp.now()
    with st.form(f"quiz_{topic}"):
        choices = {}
        for i, q in enumerate(qs, 1):
            st.markdown(f"**Question {i} of {len(qs)}**")
            st.code(q["question"], language="python")
            choices[q["id"]] = st.radio("Answer", q["options"], index=None, key=f"q_{q['id']}", label_visibility="collapsed")
        conf = st.select_slider("How confident do you feel about this topic?", [1, 2, 3, 4, 5], value=3)
        sub = st.form_submit_button("Submit", type="primary")
    if sub:
        if any(v is None for v in choices.values()):
            st.warning("Please answer every question.")
        else:
            ans = [(q["id"], q["options"].index(choices[q["id"]]), q["options"].index(choices[q["id"]]) == q["answer_index"]) for q in qs]
            secs = (pd.Timestamp.now() - st.session_state.quiz_start).total_seconds()
            with db.connect() as con:
                db.save_attempt(con, uid(), topic, ans, confidence=conf, seconds=secs)
            n = sum(a[2] for a in ans)
            ui.callout(f"<b>Score {n}/{len(qs)} ({n / len(qs):.0%})</b> · saved.", "ok" if n / len(qs) >= .6 else "bad")
            for (_, _, ok), q in zip(ans, qs):
                st.markdown(f"{'✅' if ok else '❌'} **{q['question'].splitlines()[0]}**  \n"
                            f"<span class='g-muted'>Answer: <b>{ui.e(q['options'][q['answer_index']])}</b>. {ui.e(q['explanation'])}</span>",
                            unsafe_allow_html=True)
            att = pd.concat([att, pd.DataFrame([{"topic": topic, "score": n / len(qs), "created_at": db.now()}])])
    if len(att):
        ui.section("Your practice mastery")
        m = att.groupby("topic")["score"].agg(["mean", "count"]).reindex(PY_TOPICS)
        fig = go.Figure(go.Scatterpolar(r=(m["mean"].fillna(0) * 100).tolist() + [m["mean"].fillna(0).iloc[0] * 100],
                                        theta=PY_TOPICS + [PY_TOPICS[0]], fill="toself", line=dict(color=ui.INDIGO),
                                        fillcolor="rgba(94,92,230,0.25)"))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor=ui.T()["grid"]),
                                     angularaxis=dict(gridcolor=ui.T()["grid"])), showlegend=False)
        plot(fig, "quiz_radar", 380)


# ===================================================================== student: settings
def page_settings():
    ui.hero("Settings", "Your profile, grading scale and privacy.", "PREFERENCES")
    with db.connect() as con:
        prof, user = db.get_profile(con, uid()), db.get_user(con, uid())
    a, b = st.columns(2, gap="large")
    with a:
        with st.form("profile"):
            st.markdown("**Profile**")
            prog = st.text_input("Programme", prof.get("program") or "")
            c = st.columns(3)
            sem = c[0].number_input("Semester", 1, 12, int(prof.get("semester") or 1))
            ch = c[1].number_input("Credit hours (semester)", 1, 30, int(prof.get("semester_credit_hours") or 17))
            dh = c[2].number_input("Study hours / day", 0.5, 12.0, float(prof.get("daily_study_hours") or 3), 0.5)
            if st.form_submit_button("Save profile", type="primary"):
                with db.connect() as con:
                    db.save_profile(con, uid(), prog, sem, ch, dh)
                st.toast("Saved", icon="✅")
        share = bool(user["share_with_instructor"])
        new = st.toggle("Let my instructor see my detailed record", value=share)
        if new != share:
            with db.connect() as con:
                db.set_sharing(con, uid(), new)
            st.rerun()
        st.caption("When off, your instructor only sees you inside class totals.")
    with b:
        st.markdown("**Grading scale**")
        sc = pd.DataFrame(prof["grade_scale"], columns=["Grade", "From %", "Points"])
        ed = st.data_editor(sc, num_rows="dynamic", hide_index=True, width="stretch", key="scale")
        c1, c2 = st.columns(2)
        if c1.button("Save scale", type="primary"):
            rows = [[str(r["Grade"]), float(r["From %"]), float(r["Points"])] for _, r in ed.dropna().iterrows()]
            with db.connect() as con:
                db.save_profile(con, uid(), prof["program"], prof["semester"], prof["semester_credit_hours"],
                                prof["daily_study_hours"], sorted(rows, key=lambda r: -r[1]))
            st.toast("Scale saved", icon="✅")
        if c2.button("Reset to default"):
            with db.connect() as con:
                db.save_profile(con, uid(), prof["program"], prof["semester"], prof["semester_credit_hours"],
                                prof["daily_study_hours"], DEFAULT_SCALE)
            st.rerun()


# ===================================================================== shared: analytics + about
def curve_fig(h, title):
    df = pd.DataFrame({"epoch": range(1, len(h["train_loss"]) + 1), "train": h["train_loss"], "validation": h["val_loss"]})
    fig = px.line(df, x="epoch", y=["train", "validation"], title=title, labels={"value": "loss", "variable": ""},
                  color_discrete_sequence=[ui.BLUE, ui.INDIGO])
    fig.add_vline(x=h["best_epoch"], line_dash="dot", line_color=ui.GRAY, annotation_text="best")
    return fig


def mtable(ours_name, ours, baselines):
    df = pd.DataFrame({ours_name: ours, **baselines}).T
    best = {c: (df[c].min() if c in ("mae", "rmse") else df[c].max()) for c in df.columns}
    shown = df.apply(lambda col: col.map(lambda v, c=col.name: f"<b>{v:.3f}</b>" if v == best[c] else f"{v:.3f}"))
    ui.table(shown.reset_index().rename(columns={"index": "Model"}), html_cols=tuple(df.columns))


def arch(a, inputs):
    st.markdown(f"<div class='g-card'><b>{a['parameters']:,} trainable parameters</b><br>"
                f"<span class='g-muted'>{len(inputs)} inputs: {ui.e(', '.join(inputs))}</span>"
                f"<pre style='font-size:.78rem;margin-top:8px;white-space:pre-wrap;color:var(--text);background:transparent'>"
                f"{ui.e(chr(10).join(a['layers']))}</pre></div>", unsafe_allow_html=True)


def page_analytics():
    m, d = metrics(), data_report()
    ui.hero("Model analytics", "Held-out test results, baselines, curves and data provenance.", "EVALUATION")
    if not m:
        st.error("reports/metrics.json not found. Run: python -m scripts.train_models")
        return
    if m.get("dataset") != "OULAD":
        ui.callout("These results come from <b>synthetic test data</b> and have no academic meaning.", "warn")
    k = st.columns(4)
    ui.kpi(k[0], "MLP ROC-AUC", f"{m['mlp']['test']['roc_auc']:.3f}",
           f"logistic regression {m['mlp']['baselines']['logistic_regression']['roc_auc']:.3f}", "🎯")
    ui.kpi(k[1], "LSTM MAE", f"{m['lstm']['test']['mae']:.1f}",
           f"persistence {m['lstm']['baselines']['persistence (past average)']['mae']:.1f}", "📈")
    ui.kpi(k[2], "LSTM within ±10", f"{m['lstm'].get('within_10_points', 0):.0%}", "of test students", "🎯")
    ui.kpi(k[3], "Autoencoder flags", f"{m['autoencoder']['flag_rate_test']:.1%}", f"threshold {m['autoencoder']['threshold']:.3f}", "🔎")
    st.write("")
    t1, t2, t3, t4, t5, t6 = st.tabs(["MLP", "LSTM", "Autoencoder", "Fairness", "Data", "Reproducibility"])
    with t1:
        st.markdown(f"**Target:** {m['mlp']['target']} (shown to students as chance of passing = 1 − risk) · "
                    f"training at-risk rate {m['mlp']['class_balance_train']:.0%} · weighted loss for imbalance")
        mtable("MLP (ours)", m["mlp"]["test"], m["mlp"]["baselines"])
        a, b = st.columns(2)
        cv, lr = m["mlp"]["curves"], m["mlp"]["curves_logreg"]
        fig = go.Figure()
        fig.add_scatter(x=cv["roc"]["fpr"], y=cv["roc"]["tpr"], name=f"MLP (AUC {m['mlp']['test']['roc_auc']:.3f})", line=dict(color=ui.INDIGO, width=3))
        fig.add_scatter(x=lr["roc"]["fpr"], y=lr["roc"]["tpr"], name="Logistic regression", line=dict(color=ui.GRAY, dash="dot"))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color=ui.GRAY, dash="dash", width=1))
        fig.update_layout(title="ROC curve", xaxis_title="false positive rate", yaxis_title="true positive rate")
        with a:
            plot(fig, "roc", 360)
        fig = go.Figure(go.Scatter(x=cv["pr"]["recall"], y=cv["pr"]["precision"], line=dict(color=ui.VIOLET, width=3)))
        fig.update_layout(title=f"Precision-recall (AP {cv['pr']['average_precision']:.3f})", xaxis_title="recall", yaxis_title="precision")
        with b:
            plot(fig, "pr", 360)
        fig = go.Figure()
        fig.add_scatter(x=cv["calibration"]["predicted"], y=cv["calibration"]["observed"], mode="lines+markers", name="MLP",
                        line=dict(color=ui.GREEN, width=3))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="perfect", line=dict(color=ui.GRAY, dash="dash", width=1))
        fig.update_layout(title="Calibration", xaxis_title="predicted risk", yaxis_title="observed rate")
        with a:
            plot(fig, "calib_m", 360)
        cm = np.array(m["mlp"]["confusion_matrix"])
        fig = px.imshow(cm, text_auto=True, x=["not at risk", "at risk"], y=["not at risk", "at risk"],
                        color_continuous_scale=[[0, "rgba(94,92,230,0.08)"], [1, ui.INDIGO]],
                        labels=dict(x="Predicted", y="Actual"), title="Confusion matrix")
        fig.update_layout(coloraxis_showscale=False)
        with b:
            plot(fig, "cm", 360)
        with a:
            plot(curve_fig(m["mlp"]["history"], "Training curve"), "mlp_curve", 320)
        with b:
            arch(m["mlp"]["architecture"], m["mlp"]["input_features"])
    with t2:
        st.markdown(f"**Target:** {m['lstm']['target']} · {m['lstm']['n_test']:,} test records")
        mtable("LSTM (ours)", m["lstm"]["test"], m["lstm"]["baselines"])
        a, b = st.columns(2)
        s = m["lstm"]["scatter"]
        fig = px.scatter(x=s["actual"], y=s["predicted"], opacity=.5, title="Predicted vs actual",
                         labels={"x": "actual", "y": "predicted"}, color_discrete_sequence=[ui.INDIGO])
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash", color=ui.GRAY))
        with a:
            plot(fig, "lstm_sc", 360)
        fig = px.histogram(x=m["lstm"]["residuals_sample"], nbins=40, title="Errors (predicted − actual)",
                           color_discrete_sequence=[ui.VIOLET], labels={"x": "marks"})
        with b:
            plot(fig, "lstm_res", 360)
        with a:
            plot(curve_fig(m["lstm"]["history"], "Training curve"), "lstm_curve", 320)
        with b:
            arch(m["lstm"]["architecture"], m["lstm"]["input_features"])
    with t3:
        ae = m["autoencoder"]
        st.markdown(f"Threshold **{ae['threshold']:.3f}** ({ae['threshold_rule']}) · test flag rate **{ae['flag_rate_test']:.1%}**")
        a, b = st.columns(2)
        fig = px.histogram(x=ae["errors_test_sample"], nbins=40, title="Reconstruction error (test)",
                           color_discrete_sequence=["rgba(94,92,230,0.5)"], labels={"x": "error"})
        fig.add_vline(x=ae["threshold"], line_dash="dash", line_color=ui.RED)
        with a:
            plot(fig, "ae_e", 340)
        with b:
            plot(curve_fig(ae["history"], "Training curve"), "ae_c", 340)
        ui.callout("<b>Proxy check.</b> " + ui.e(ae["proxy_check"]["note"]), "info")
        ui.table(pd.DataFrame([ae["proxy_check"]]).drop(columns="note"))
        arch(ae["architecture"], m["mlp"]["input_features"])
    with t4:
        st.caption("Demographic fields are NOT model inputs. This shows how the MLP behaves for each group in the test set.")
        fr = pd.DataFrame(m["mlp"]["fairness"])
        attr = st.segmented_control("Group by", sorted(fr["attribute"].unique()), default="gender", key="fair_attr") or "gender"
        sub = fr[fr["attribute"] == attr]
        fig = go.Figure()
        for col, colr in [("accuracy", ui.INDIGO), ("recall", ui.GREEN), ("false_positive_rate", ui.PINK)]:
            fig.add_bar(x=sub["group"], y=sub[col], name=col.replace("_", " "), marker_color=colr)
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1]))
        plot(fig, "fair", 340)
        ui.table(fr)
    with t5:
        if d:
            st.markdown(f"**Source:** {d.get('source', 'OULAD')}  \n**Files used:** {', '.join(d.get('files_used', []))}  \n"
                        f"**Cutoff:** first {d['cutoff_weeks']} weeks · **test presentation:** {d['test_presentation']} · "
                        f"**records:** {d['records']:,} · **assessment items:** {d.get('assessment_items', 0):,}")
            a, b = st.columns(2)
            sp = pd.DataFrame({"split": list(d["split_sizes"]), "records": list(d["split_sizes"].values())})
            with a:
                plot(px.pie(sp, names="split", values="records", hole=.6, title="Splits",
                            color_discrete_sequence=[ui.BLUE, ui.INDIGO, ui.TEAL]), "splits", 320)
            ar = pd.DataFrame({"split": list(d["at_risk_rate_by_split"]), "rate": list(d["at_risk_rate_by_split"].values())})
            with b:
                plot(px.bar(ar, x="split", y="rate", title="At-risk rate by split", color_discrete_sequence=[ui.VIOLET])
                     .update_layout(yaxis_tickformat=".0%"), "rr", 320)
            ui.section("Validation issues found while loading (FR-01)")
            ui.table(pd.DataFrame(d["issues"]))
    with t6:
        st.markdown(f"**Model version** `{m.get('model_version', '-')}` · trained {m['created']} · seed {m['seed']} · "
                    f"Python {m['environment']['python']} · PyTorch {m['environment']['torch']} · {m.get('training_seconds', '-')} s")
        st.json(m["config"])
        st.markdown(f"**Leakage protection:** inputs only from weeks 1-{K} · test = latest presentation · its students removed "
                    "from training · train/validation split by student · scalers fitted on training data · final exams never inputs.")


def page_about():
    ui.hero("About NeuroLearn AI", "An adaptive student learning intelligence system using artificial neural networks "
            "and deep learning.", "PROJECT")
    a, b = st.columns([3, 2], gap="large")
    with a:
        ui.section("Architecture")
        dark = ui.theme() == "dark"
        fc, bc, tc = ("#1c1c24", "#3a3a48", "#f5f5f7") if dark else ("#ffffff", "#d6d6ea", "#1d1d1f")
        st.graphviz_chart(f"""
digraph G {{ rankdir=TB; bgcolor="transparent"; node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11
 color="{bc}" fillcolor="{fc}" fontcolor="{tc}" penwidth=1.2]; edge [color="#8e8e93"];
 s [label="Student input\\nmarks · syllabus · study hours · understanding"];
 o [label="OULAD (training data)\\n25k student-course records"];
 p [label="Preprocessing\\nweekly aggregation · scaling · sequences"];
 mlp [label="MLP\\nchance of passing" color="#5e5ce6"]; lstm [label="LSTM\\nforecast marks" color="#bf5af2"];
 ae [label="Autoencoder\\npattern check" color="#ff375f"];
 prep [label="Preparation engine\\ntopic status · readiness · prep vs marks" color="#30d158"];
 rec [label="Planner & advice\\npriorities · 7-day plan"]; ui [label="Dashboard\\nstudent · instructor"];
 o -> p [style=dashed label=" train" fontsize=9 fontcolor="#8e8e93"]; s -> p; s -> prep; p -> mlp; p -> lstm; p -> ae;
 mlp -> rec; lstm -> rec; ae -> rec; prep -> rec; rec -> ui; }}""")
    with b:
        ui.section("What each part does")
        st.markdown("**MLP** - estimates the chance of passing from 17 performance features.  \n"
                    "**LSTM** - reads assessments week by week and forecasts coming marks.  \n"
                    "**Autoencoder** - learns typical records and notices unusual ones.  \n"
                    "**Preparation engine** - turns your study hours, understanding and topic marks into topic status "
                    "and readiness (transparent rules).  \n**Planner** - schedules your study hours.")
        ui.section("Responsible use")
        st.markdown("- Estimates, never guaranteed results\n- No demographic inputs; fairness reported\n"
                    "- Pattern flags are prompts, not judgements\n- Students control what instructors see\n"
                    "- Not for admission, expulsion or scholarship decisions")
        ui.section("Data")
        st.caption("Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. "
                   "Scientific Data, 4, 170171. CC BY 4.0.")


# ===================================================================== instructor
def class_rows():
    with db.connect() as con:
        students = db.list_users(con, "student")
    rows = []
    for s in students.itertuples():
        for sid in subjects_of(s.id)["id"]:
            c = subject_ctx(s.id, int(sid))
            rows.append({"student_id": s.id, "Student": s.display_name, "shared": s.share_with_instructor,
                         "Subject": c["subject"]["name"], "readiness": c["readiness"], "pass_prob": c["pred"]["pass_prob"],
                         "forecast": c["pred"]["future_score"], "flagged": c["pred"]["flagged"],
                         "not_started": int((c["status"]["status"] == "Not started").sum()),
                         "missed": int(c["pred"]["features"]["missed_submissions"])})
    return pd.DataFrame(rows), students


def page_class():
    df, students = class_rows()
    ui.hero("Class overview", "Aggregated readiness and forecasts. Individual details only for students who share them.",
            "INSTRUCTOR")
    if synthetic():
        ui.callout("Models are trained on <b>synthetic test data</b>.", "warn")
    if df.empty:
        ui.callout("No student data yet.", "info")
        return
    need = df[(df["pass_prob"] < .5) | df["flagged"]]["student_id"].nunique()
    k = st.columns(4)
    ui.kpi(k[0], "Students", len(students), f"{int(students['share_with_instructor'].sum())} share details", "👥")
    ui.kpi(k[1], "Avg readiness", pct(100 * df["readiness"].mean()), "syllabus preparation", "📘")
    ui.kpi(k[2], "Avg forecast", f"{df['forecast'].mean():.0f}%", "LSTM", "📈")
    ui.kpi(k[3], "May need support", need, "pass chance < 50% or unusual pattern", "🤝")
    a, b = st.columns(2, gap="large")
    with a:
        ui.section("Readiness by subject")
        by = df.groupby("Subject").agg(readiness=("readiness", "mean"), forecast=("forecast", "mean")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=by["Subject"], y=by["readiness"] * 100, name="Readiness %", marker_color=ui.GREEN)
        fig.add_bar(x=by["Subject"], y=by["forecast"], name="Forecast %", marker_color=ui.INDIGO)
        fig.update_layout(barmode="group", yaxis_range=[0, 100])
        plot(fig, "cls_by", 320)
    with b:
        ui.section("Readiness vs chance of passing")
        sh = df.assign(name=np.where(df["shared"] == 1, df["Student"], "private"))
        fig = px.scatter(sh, x="readiness", y="pass_prob", color="Subject", hover_name="name",
                         color_discrete_sequence=[ui.BLUE, ui.INDIGO, ui.TEAL, ui.AMBER],
                         labels={"readiness": "readiness", "pass_prob": "chance of passing"})
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        plot(fig, "cls_sc", 320)
    shared = df[df["shared"] == 1]
    ui.section("Readiness heatmap (students who share)")
    if len(shared):
        piv = shared.pivot_table(index="Student", columns="Subject", values="readiness") * 100
        fig = px.imshow(piv, text_auto=".0f", aspect="auto", zmin=0, zmax=100,
                        color_continuous_scale=[[0, ui.RED], [.5, ui.AMBER], [1, ui.GREEN]])
        plot(fig, "cls_heat", 60 + 32 * len(piv))
    st.caption(f"{int((students['share_with_instructor'] == 0).sum())} student(s) keep their record private; they appear only in totals.")
    out = shared.assign(Readiness=(shared["readiness"] * 100).round(0), Pass=(shared["pass_prob"] * 100).round(0),
                        Forecast=shared["forecast"].round(0))[["Student", "Subject", "Readiness", "Pass", "Forecast",
                                                               "not_started", "missed", "flagged"]]
    st.download_button("⬇️ Export (CSV)", out.to_csv(index=False), "neurolearn_class.csv")


def page_review():
    df, _ = class_rows()
    ui.hero("Review queue", "Students who may benefit from a conversation. Outputs are prompts for people, never "
            "automatic judgements.", "SUPPORT")
    if df.empty:
        return
    q = df[(df["pass_prob"] < .5) | df["flagged"]]
    private = q[q["shared"] == 0]["student_id"].nunique()
    if private:
        ui.callout(f"{private} student(s) in the queue keep their record private - reach out through normal course channels.", "info")
    q = q[q["shared"] == 1]
    if q.empty:
        ui.callout("Nobody who shares their record needs review right now.", "ok")
        return
    with db.connect() as con:
        notes = db.get_notes(con)
    latest = notes.groupby("student_id")["status"].first() if len(notes) else pd.Series(dtype=str)
    ui.table(q.assign(Pass=(q["pass_prob"] * 100).round(0).astype(int).astype(str) + "%",
                      Readiness=(q["readiness"] * 100).round(0).astype(int).astype(str) + "%",
                      Reason=np.where(q["pass_prob"] < .5, "low pass chance", "") + np.where(q["flagged"], " unusual pattern", ""),
                      Review=q["student_id"].map(latest).fillna("Open"))
             [["Student", "Subject", "Pass", "Readiness", "missed", "Reason", "Review"]].rename(columns={"missed": "Missed"}))
    names = q.drop_duplicates("student_id").set_index("student_id")["Student"]
    sid = st.selectbox("Open a student", list(names.index), format_func=names.get)
    a, b = st.columns([3, 2], gap="large")
    with a:
        for sub_id in subjects_of(sid)["id"]:
            c = subject_ctx(sid, int(sub_id))
            p = c["pred"]
            st.markdown(f"<div class='g-card' style='margin-bottom:10px'><div class='g-row'><b>{ui.e(c['subject']['name'])}</b>"
                        f"{ui.pill('pass ' + format(p['pass_prob'], '.0%'), score_color(p['pass_prob']))}</div>"
                        f"<div class='g-muted'>readiness {pct(100 * (0 if np.isnan(c['readiness']) else c['readiness']))} · forecast "
                        f"{p['future_score']:.0f}% · {int((c['status']['status'] == 'Not started').sum())} topics not started · "
                        f"{int(p['features']['missed_submissions'])} missed</div>"
                        + "".join(f"<div style='margin-top:6px;font-size:.88rem'>• {ui.e(t)} - {ui.e(dd)}</div>"
                                  for _, t, dd, _ in c["advice"][:3]) + "</div>", unsafe_allow_html=True)
    with b:
        with st.form("note", clear_on_submit=True):
            txt = st.text_area("Review note", placeholder="e.g. Met after class; suggested office hours for Loops.")
            status = st.selectbox("Status", ["Open", "Contacted", "Resolved"])
            if st.form_submit_button("Save note", type="primary") and txt.strip():
                with db.connect() as con:
                    db.add_note(con, sid, uid(), txt, status)
                st.rerun()
        with db.connect() as con:
            n = db.get_notes(con, sid)
        for r in n.itertuples():
            st.markdown(f"<div class='g-card' style='padding:12px 14px;margin-top:8px'><div class='g-row'><b>{ui.e(r.status)}</b>"
                        f"<span class='g-muted'>{r.created_at}</span></div>{ui.e(r.note)}</div>", unsafe_allow_html=True)


# ===================================================================== main
def main():
    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    try:
        load_models()
        ready = db.online() or config.DB_PATH.exists()
    except ModelsNotTrained:
        ready = False
    if ready:
        upgrade_db(config.DB_PATH, repr(db.NEW_COLUMNS))
    ui.apply_streamlit_theme()
    ui.setup_plotly()
    ui.inject_css()
    if not ready:
        ui.hero("NeuroLearn AI is not set up yet", "Run the pipeline once, then refresh this page.", "SETUP")
        st.code("python -m scripts.run_all          # real OULAD data in data/raw/\npython -m scripts.run_all --sample # synthetic test data")
        return
    restore_sign_in()
    if "uid" not in st.session_state:
        login_page()
        return
    with db.connect() as con:
        user = db.get_user(con, st.session_state.uid)
        prof = db.get_profile(con, st.session_state.uid) if user else None
    if user is None:
        st.session_state.pop("uid")
        st.rerun()
    if st.session_state.get("theme_loaded") != user["id"]:
        st.session_state.theme, st.session_state.theme_loaded = prof.get("theme", "light"), user["id"]
        st.rerun()
    sidebar(user)
    if st.session_state.get("token") and st.context.cookies.get(COOKIE) != st.session_state.token:
        ui.browser_cookie(COOKIE, st.session_state.token, db.SESSION_DAYS)
    P = st.Page
    if user["role"] == "instructor":
        pages = {"Instructor": [P(page_class, title="Class overview", icon=":material/groups:", default=True),
                                P(page_review, title="Review queue", icon=":material/support_agent:")],
                 "Insights": [P(page_analytics, title="Model analytics", icon=":material/analytics:"),
                              P(page_about, title="About", icon=":material/info:")]}
    else:
        if st.session_state.get("onboarding"):
            page_onboarding()
            return
        PAGES["workspace"] = P(page_workspace, title="Subjects", icon=":material/library_books:", url_path="subjects")
        pages = {"": [P(page_home, title="Home", icon=":material/space_dashboard:", default=True),
                      PAGES["workspace"],
                      P(page_planner, title="Study planner", icon=":material/event_note:")],
                 "More": [P(page_analytics, title="Model analytics", icon=":material/analytics:"),
                          P(page_settings, title="Settings", icon=":material/settings:"),
                          P(page_about, title="About", icon=":material/info:")]}
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
