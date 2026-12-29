"""
Downloadable semester report as one self-contained HTML file.
No internet needed; prints cleanly to PDF from any browser (File -> Print -> Save as PDF).
"""
import html
from datetime import datetime

import pandas as pd

from src.preparation import STATUS_ICON

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text',Inter,Segoe UI,Roboto,sans-serif;color:#1d1d1f;margin:0;
background:linear-gradient(135deg,#eef2ff,#fdf2f8 50%,#ecfeff)}
.wrap{max-width:900px;margin:28px auto;background:rgba(255,255,255,.85);border-radius:24px;padding:36px 44px;
box-shadow:0 20px 50px rgba(30,27,75,.12);border:1px solid rgba(255,255,255,.7)}
.hero{background:linear-gradient(120deg,#5b5bf7,#a855f7 60%,#ec4899);color:#fff;border-radius:18px;padding:24px 28px;margin-bottom:22px}
.hero h1{margin:0;font-size:25px;letter-spacing:-.02em}.hero p{margin:6px 0 0;opacity:.9}
h2{font-size:19px;margin:30px 0 8px;letter-spacing:-.01em}h3{font-size:14px;color:#6e6e73;margin:18px 0 6px;text-transform:uppercase;letter-spacing:.06em}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.kpi{border:1px solid #e8e8ed;border-radius:14px;padding:12px 14px;background:#fff}
.kpi .l{font-size:11px;color:#6e6e73;text-transform:uppercase;letter-spacing:.05em}.kpi .v{font-size:24px;font-weight:700;margin-top:3px}
.kpi .s{font-size:11px;color:#6e6e73}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #f0f0f5}
th{color:#6e6e73;font-weight:600;background:#fafafc}
.bar{height:7px;background:#ececf3;border-radius:6px;overflow:hidden;min-width:80px}.bar i{display:block;height:100%;background:linear-gradient(90deg,#5b5bf7,#a855f7)}
.subject{border-top:1px solid #ececf3;margin-top:26px;padding-top:6px}
.note{font-size:11.5px;color:#6e6e73;margin-top:28px;border-top:1px solid #eee;padding-top:12px}
ul{margin:4px 0;padding-left:18px}li{margin:3px 0}
@media print{body{background:#fff}.wrap{box-shadow:none;margin:0;border:0}}
"""


def _e(x):
    return html.escape(str(x))


def _pct(x):
    return "-" if x is None or x != x else f"{x:.0f}%"


def html_report(student, profile, summaries, plan, gpa_value):
    """summaries: list of dicts with subject, pred, status, pairs, advice, grade, readiness, assessments."""
    blocks = []
    for s in summaries:
        p = s["pred"]
        topics = "".join(
            f"<tr><td>{STATUS_ICON[r.status]} {_e(r.name)}</td><td>{_e(r.importance)}</td><td>{r.hours:g} / {r.planned_hours:g} h</td>"
            f"<td>{_pct(r.marks_pct)}</td><td><div class='bar'><i style='width:{100 * r.prep:.0f}%'></i></div></td>"
            f"<td>{100 * r.prep:.0f}%</td></tr>" for r in s["status"].itertuples()) or "<tr><td colspan=6>No syllabus yet.</td></tr>"
        pairs = "".join(f"<tr><td>{_e(r.title)}</td><td>{pd.Timestamp(r.date):%d %b}</td><td>{_e(r.topics)}</td>"
                        f"<td>{r.prep_pct:.0f}%</td><td>{r.marks_pct:.0f}%</td></tr>" for r in s["pairs"].itertuples())
        adv = "".join(f"<li><b>{_e(t)}</b> - {_e(d)} <i>({_e(src)})</i></li>" for src, t, d, _ in s["advice"])
        blocks.append(f"""<div class="subject"><h2>{_e(s['subject']['name'])} <span style="color:#6e6e73;font-weight:500">
{_e(s['subject'].get('code') or '')}</span></h2>
<div class="kpis"><div class="kpi"><div class="l">Syllabus readiness</div><div class="v">{_pct(100 * s['readiness'])}</div><div class="s">your study + marks</div></div>
<div class="kpi"><div class="l">Forecast marks</div><div class="v">{p['future_score']:.0f}%</div><div class="s">LSTM · range {p['future_interval'][0]:.0f}-{p['future_interval'][1]:.0f}</div></div>
<div class="kpi"><div class="l">Expected grade</div><div class="v">{_e(s['grade'][0] or '-')}</div><div class="s">{'' if s['grade'][1] is None else f"{s['grade'][1]:.1f} grade points"}</div></div>
<div class="kpi"><div class="l">Chance of passing</div><div class="v">{p['pass_prob']:.0%}</div><div class="s">MLP · range {p['pass_interval'][0]:.0%}-{p['pass_interval'][1]:.0%}</div></div></div>
<h3>Syllabus</h3><table><tr><th>Topic</th><th>Importance</th><th>Studied</th><th>Marks</th><th colspan=2>Preparation</th></tr>{topics}</table>
{f"<h3>Preparation vs marks</h3><table><tr><th>Assessment</th><th>Date</th><th>Topics</th><th>Prepared</th><th>Marks</th></tr>{pairs}</table>" if pairs else ""}
<h3>Advice</h3><ul>{adv}</ul></div>""")
    plan_rows = "".join(f"<tr><td><b>{d['date']:%a %d %b}</b></td><td>" +
                        "<br>".join(f"{t['hours']:g} h · {_e(t['subject'])} - {_e(t['topic'])}" for t in d["tasks"]) + "</td></tr>"
                        for d in plan)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>NeuroLearn report - {_e(student)}</title>
<style>{CSS}</style></head><body><div class="wrap">
<div class="hero"><h1>NeuroLearn AI · Semester report</h1><p>{_e(student)} · {_e(profile.get('program') or '')}
{'· semester ' + str(profile.get('semester')) if profile.get('semester') else ''} · {datetime.now():%d %b %Y, %H:%M}</p>
<p style="font-size:20px;margin-top:10px"><b>Expected semester GPA: {'-' if gpa_value is None else f'{gpa_value:.2f}'}</b></p></div>
{''.join(blocks)}
<div class="subject"><h2>Study plan - next 7 days</h2><table>{plan_rows}</table></div>
<div class="note">Forecasts and chances come from neural networks trained on the Open University Learning Analytics Dataset
(OULAD); preparation comes from your own study log and marks. They are estimates, not guaranteed results, and should be
discussed with your teacher.</div></div></body></html>"""
