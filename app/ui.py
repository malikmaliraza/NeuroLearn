"""
NeuroLearn design system - "liquid glass": translucent blurred surfaces over a soft colour mesh,
large rounded corners, gentle depth and motion. Light and dark themes.
"""
import html

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BLUE, INDIGO, VIOLET, PINK, TEAL, GREEN, AMBER, RED, GRAY = (
    "#0a84ff", "#5e5ce6", "#8e7cf0", "#e5527a", "#30b0c7", "#30c15a", "#f5a524", "#f0473c", "#8e8e93")
ACCENT = BLUE
SERIES = [BLUE, INDIGO, TEAL, AMBER, VIOLET, GREEN]   # charts with several series
STATUS_COLORS = {"Ready": GREEN, "In progress": AMBER, "Weak": RED, "Not started": GRAY}
ASSESS_COLORS = {"Submitted on time": GREEN, "Submitted late": AMBER, "Not submitted": RED, "Upcoming": BLUE}

# Design tokens. Calm neutral canvas, one blue accent, glass that lets a soft light field show through.
THEMES = {
    "light": dict(
        bg="#eef0f5", text="#1d1d1f", muted="#6e6e73", glass="rgba(255,255,255,0.56)",
        glass_strong="rgba(255,255,255,0.80)", border="rgba(255,255,255,0.78)", hair="rgba(15,23,42,0.08)",
        shadow="0 1px 2px rgba(15,23,42,.05), 0 10px 30px rgba(15,23,42,.08)",
        inset="inset 0 1px 0 rgba(255,255,255,.95), inset 0 -1px 0 rgba(15,23,42,.04)",
        mesh="radial-gradient(1200px 700px at 0% 0%, rgba(10,132,255,0.16), transparent 60%),"
             "radial-gradient(900px 600px at 100% 0%, rgba(94,92,230,0.12), transparent 60%),"
             "radial-gradient(900px 700px at 100% 100%, rgba(48,176,199,0.12), transparent 60%),"
             "radial-gradient(800px 600px at 0% 100%, rgba(10,132,255,0.08), transparent 60%)",
        field="rgba(255,255,255,0.72)", grid="rgba(15,23,42,0.06)", sidebar="rgba(255,255,255,0.50)",
        btn="linear-gradient(180deg, rgba(255,255,255,.88), rgba(255,255,255,.52))",
        spec="rgba(255,255,255,.95)", glow="rgba(10,132,255,.20)", sheen="rgba(255,255,255,.75)",
        tint="rgba(10,132,255,.10)", orb1="rgba(10,132,255,.30)", orb2="rgba(94,92,230,.22)", orb3="rgba(48,176,199,.22)"),
    "dark": dict(
        bg="#0a0b10", text="#f5f5f7", muted="#9a9aa2", glass="rgba(30,32,42,0.52)",
        glass_strong="rgba(48,50,62,0.62)", border="rgba(255,255,255,0.11)", hair="rgba(255,255,255,0.08)",
        shadow="0 1px 2px rgba(0,0,0,.35), 0 12px 34px rgba(0,0,0,.45)",
        inset="inset 0 1px 0 rgba(255,255,255,.13), inset 0 -1px 0 rgba(0,0,0,.30)",
        mesh="radial-gradient(1200px 700px at 0% 0%, rgba(10,132,255,0.20), transparent 60%),"
             "radial-gradient(900px 600px at 100% 0%, rgba(94,92,230,0.18), transparent 60%),"
             "radial-gradient(900px 700px at 100% 100%, rgba(48,176,199,0.12), transparent 60%),"
             "radial-gradient(800px 600px at 0% 100%, rgba(10,132,255,0.10), transparent 60%)",
        field="rgba(255,255,255,0.06)", grid="rgba(255,255,255,0.07)", sidebar="rgba(18,19,26,0.62)",
        btn="linear-gradient(180deg, rgba(255,255,255,.14), rgba(255,255,255,.05))",
        spec="rgba(255,255,255,.28)", glow="rgba(10,132,255,.30)", sheen="rgba(255,255,255,.22)",
        tint="rgba(10,132,255,.16)", orb1="rgba(10,132,255,.38)", orb2="rgba(94,92,230,.30)", orb3="rgba(48,176,199,.22)"),
}


def theme():
    return st.session_state.get("theme", "light")


def T():
    return THEMES[theme()]


STREAMLIT_THEME = {
    "light": {"base": "light", "primaryColor": "#0a84ff", "backgroundColor": "#eef0f5",
              "secondaryBackgroundColor": "#ffffff", "textColor": "#1d1d1f"},
    "dark": {"base": "dark", "primaryColor": "#0a84ff", "backgroundColor": "#0a0b10",
             "secondaryBackgroundColor": "#1c1d26", "textColor": "#f5f5f7"},
}


def apply_streamlit_theme():
    """Give Streamlit's own widgets (inputs, tables, editors) the light/dark theme of THIS visitor.
    Streamlit's theme option is shared by the whole server, so with several users online one person's
    dark mode would reach everybody. Instead, the theme is put into the message each session gets."""
    from streamlit.runtime.app_session import AppSession
    if getattr(AppSession, "_nl_theme", False):
        return
    original = AppSession._create_new_session_message

    def with_theme(self, *args, **kwargs):
        msg = original(self, *args, **kwargs)
        try:
            name = self._session_state["theme"]
        except KeyError:
            name = "light"
        t, ct = STREAMLIT_THEME.get(name, STREAMLIT_THEME["light"]), msg.new_session.custom_theme
        ct.base = ct.BaseTheme.DARK if t["base"] == "dark" else ct.BaseTheme.LIGHT
        ct.primary_color, ct.background_color = t["primaryColor"], t["backgroundColor"]
        ct.secondary_background_color, ct.text_color = t["secondaryBackgroundColor"], t["textColor"]
        return msg

    AppSession._create_new_session_message = with_theme
    AppSession._nl_theme = True


def browser_cookie(name, value, days):
    """Set a cookie in the visitor's browser (days=0 removes it)."""
    import json
    import streamlit.components.v1 as components
    components.html("<script>const p = window.parent; p.document.cookie = "
                    f"{json.dumps(name)} + '=' + {json.dumps(value)} + '; path=/; SameSite=Lax; max-age={int(days * 86400)}'"
                    " + (p.location.protocol === 'https:' ? '; Secure' : '');</script>", height=0)


def setup_plotly():
    t = T()
    pio.templates["glass"] = go.layout.Template(layout=dict(
        font=dict(family="-apple-system, BlinkMacSystemFont, 'SF Pro Text', Inter, Segoe UI, sans-serif",
                  size=13, color=t["text"]),
        colorway=[BLUE, INDIGO, TEAL, GREEN, AMBER, VIOLET, PINK],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["grid"]),
        yaxis=dict(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["grid"]),
        margin=dict(t=46, b=30, l=10, r=10),
        title=dict(x=0, font=dict(size=15, color=t["text"])),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title_text="",
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=t["glass_strong"], font_color=t["text"], bordercolor=t["border"]),
        bargap=0.25))
    pio.templates.default = "plotly_white+glass" if theme() == "light" else "plotly_dark+glass"


# Motion: Apple-like springs. Everything respects "reduce motion" in the OS settings.
EASE = "cubic-bezier(.2,.8,.2,1)"
SPRING = "cubic-bezier(.34,1.56,.64,1)"


def inject_css():
    t = T()
    glass = ("background: var(--glass); backdrop-filter: blur(26px) saturate(190%); "
             "-webkit-backdrop-filter: blur(26px) saturate(190%); border: 1px solid var(--border);")
    button_sel = (".stButton > button, .stDownloadButton > button, .stFormSubmitButton > button, "
                  "[data-testid='stPopover'] > div > button, [data-testid='stPopoverButton'], "
                  "[data-testid='stLinkButton'] a")
    st.markdown(f"""<style>
:root {{ --text:{t['text']}; --muted:{t['muted']}; --glass:{t['glass']}; --glass2:{t['glass_strong']};
  --border:{t['border']}; --hair:{t['hair']}; --shadow:{t['shadow']}; --inset:{t['inset']}; --field:{t['field']};
  --accent:{ACCENT}; --glow:{t['glow']}; --spec:{t['spec']}; --sheen:{t['sheen']}; --tint:{t['tint']};
  --ease:{EASE}; --spring:{SPRING}; }}
html, body, .stApp, [class*="css"], .stMarkdown, p, label, input, textarea, button, li, td, th {{
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", Inter, "Segoe UI", Roboto, sans-serif !important;
  -webkit-font-smoothing: antialiased; }}
.stApp {{ background: {t['mesh']}, {t['bg']}; background-attachment: fixed; color: var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1320px; }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] {{ color: var(--text); }}
[data-testid="stCaptionContainer"], .stCaption, small {{ color: var(--muted) !important; }}
::selection {{ background: var(--glow); }}

/* ---------- page and tab transitions ---------- */
@keyframes pageIn {{ from {{ opacity: 0; transform: translateY(16px) scale(.985); filter: blur(8px); }}
                    to {{ opacity: 1; transform: none; filter: none; }} }}
@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes popIn {{ from {{ opacity: 0; transform: translateY(8px) scale(.96); filter: blur(4px); }}
                   to {{ opacity: 1; transform: none; filter: none; }} }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > div {{
  animation: pageIn .7s var(--ease) both; }}
{"".join(f'[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > div:nth-child({i}) {{ animation-delay: {(i - 1) * 45}ms; }}' for i in range(2, 11))}
[role="dialog"] {{ animation: popIn .42s var(--spring) both; }}
[data-baseweb="popover"] > div {{ animation: popIn .3s var(--ease) both; }}
@media (prefers-reduced-motion: reduce) {{ *, *:before, *:after {{ animation: none !important; transition: none !important; }} }}

/* ---------- sidebar: frosted glass ---------- */
[data-testid="stSidebar"] {{ background: {t['sidebar']}; backdrop-filter: blur(34px) saturate(190%);
  -webkit-backdrop-filter: blur(34px) saturate(190%); border-right: 1px solid var(--hair); box-shadow: var(--inset); }}
[data-testid="stSidebarNavLink"] {{ border-radius: 12px !important; transition: background .25s var(--ease), transform .35s var(--spring); }}
[data-testid="stSidebarNavLink"]:hover {{ background: var(--glass2) !important; transform: translateX(2px); }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: var(--tint) !important;
  box-shadow: var(--inset), 0 0 0 1px var(--border); }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color: var(--accent) !important; font-weight: 600; }}
[data-testid="stSidebarNavSeparator"] {{ border-color: var(--hair); }}

/* ---------- glass surfaces ---------- */
.g-card, div[data-testid="stForm"], div[data-testid="stExpander"] details {{ {glass}
  border-radius: 22px !important; box-shadow: var(--shadow), var(--inset); }}
.g-card {{ position: relative; overflow: hidden; padding: 18px 20px; height: 100%; animation: fadeUp .55s var(--ease) both;
  transition: transform .45s var(--spring), box-shadow .35s var(--ease); }}
.g-card:before {{ content: ""; position: absolute; inset: 0; pointer-events: none; opacity: 0; transition: opacity .35s var(--ease);
  background: radial-gradient(420px circle at var(--mx, 50%) var(--my, 0%), var(--spec), transparent 45%); mix-blend-mode: soft-light; }}
.g-card:hover {{ transform: translateY(-3px); box-shadow: 0 18px 44px var(--glow), var(--inset); }}
.g-card:hover:before {{ opacity: 1; }}
.g-card > * {{ position: relative; }}
div[data-testid="stForm"] {{ padding: 20px 22px; }}
div[data-testid="stExpander"] details {{ transition: box-shadow .3s var(--ease); }}
div[data-testid="stExpander"] details[open] {{ box-shadow: 0 14px 38px var(--glow), var(--inset); }}
div[data-testid="stExpander"] summary {{ border-radius: 22px; transition: background .25s var(--ease); }}
div[data-testid="stExpander"] summary:hover {{ background: var(--glass2); }}
div[data-testid="stMetric"] {{ {glass} border-radius: 18px; padding: 12px 16px; box-shadow: var(--inset); }}
[data-testid="stMetricValue"] {{ color: var(--text); }}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{ border-radius: 22px; }}

/* ---------- hero ---------- */
.g-hero {{ position: relative; overflow: hidden; border-radius: 30px; padding: 32px 36px; margin-bottom: 22px; {glass}
  box-shadow: var(--shadow), var(--inset); }}
.g-hero:before, .g-hero:after {{ content: ""; position: absolute; border-radius: 50%; filter: blur(70px); pointer-events: none; }}
.g-hero:before {{ width: 420px; height: 420px; right: -120px; top: -220px;
  background: radial-gradient(circle at 30% 30%, {t['orb1']}, transparent 65%), radial-gradient(circle at 70% 70%, {t['orb2']}, transparent 60%);
  animation: drift 16s ease-in-out infinite alternate; }}
.g-hero:after {{ width: 320px; height: 320px; right: 18%; bottom: -230px; background: radial-gradient(circle, {t['orb3']}, transparent 65%);
  animation: drift 20s ease-in-out infinite alternate-reverse; }}
@keyframes drift {{ from {{ transform: translate(0, 0) scale(1); }} to {{ transform: translate(-60px, 30px) scale(1.12); }} }}
.g-hero > * {{ position: relative; z-index: 1; }}
.g-hero .eyebrow {{ font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--accent); }}
.g-hero h1 {{ font-size: 2.4rem; font-weight: 750; letter-spacing: -.035em; margin: 6px 0 6px; padding: 0; line-height: 1.1;
  color: var(--text); }}
.g-hero p {{ color: var(--muted); font-size: 1.02rem; margin: 0; }}

/* ---------- typography helpers ---------- */
.g-section {{ font-size: 1.18rem; font-weight: 700; letter-spacing: -.02em; margin: 24px 0 10px; color: var(--text); }}
.g-muted {{ color: var(--muted); font-size: .88rem; }}
.g-kpi {{ min-height: 152px; }}
.g-kpi .label {{ font-size: .7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .09em; color: var(--muted); }}
.g-kpi .value {{ font-size: 2.05rem; font-weight: 750; letter-spacing: -.04em; margin: 6px 0 2px; color: var(--text);
  font-variant-numeric: tabular-nums; }}
.g-kpi .sub {{ font-size: .8rem; color: var(--muted); }}
.g-kpi .icon {{ float: right; width: 40px; height: 40px; border-radius: 13px; display: flex; align-items: center; justify-content: center;
  font-size: 19px; background: var(--btn, var(--glass2)); background: {t['btn']}; border: 1px solid var(--border);
  box-shadow: var(--inset); }}
.g-pill {{ display: inline-block; white-space: nowrap; padding: 3px 11px; border-radius: 999px; font-size: .74rem; font-weight: 650;
  background: var(--glass2); border: 1px solid var(--border); box-shadow: var(--inset); }}
.g-bar {{ height: 8px; background: var(--hair); border-radius: 8px; overflow: hidden; }}
.g-bar > i {{ display: block; height: 100%; border-radius: 8px; background: linear-gradient(90deg, #0a84ff, #5e5ce6);
  box-shadow: 0 0 10px var(--glow); animation: grow 1s var(--ease) both; transform-origin: left; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.g-callout {{ border-radius: 18px; padding: 13px 16px; margin: 8px 0; font-size: .92rem; {glass}
  border-left: 4px solid var(--c, var(--accent)); color: var(--text); box-shadow: var(--inset); animation: fadeUp .45s var(--ease) both; }}
.g-row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}

/* ---------- glass table ---------- */
.g-table {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: .88rem; overflow: hidden; border-radius: 18px;
  {glass} box-shadow: var(--inset); }}
.g-table th {{ text-align: left; font-weight: 600; color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .07em;
  padding: 11px 14px; border-bottom: 1px solid var(--hair); background: var(--glass2); }}
.g-table td {{ padding: 10px 14px; border-bottom: 1px solid var(--hair); color: var(--text); transition: background .2s var(--ease); }}
.g-table tr:last-child td {{ border-bottom: 0; }} .g-table tbody tr:hover td {{ background: var(--tint); }}

/* ---------- rings ---------- */
.g-ring {{ display: flex; align-items: center; gap: 14px; }}
.g-ring svg {{ filter: drop-shadow(0 4px 10px var(--glow)); }}
.g-ring svg circle.fg {{ animation: dash 1.2s var(--ease) both; }}
@keyframes dash {{ from {{ stroke-dashoffset: 264; }} }}

/* ---------- inputs ---------- */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-baseweb="base-input"],
.stNumberInput div[data-baseweb="input"], .stDateInput div[data-baseweb="input"] {{
  background: var(--field) !important; border-radius: 14px !important; border-color: var(--hair) !important;
  backdrop-filter: blur(18px); transition: box-shadow .25s var(--ease), border-color .25s var(--ease); }}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within {{
  border-color: var(--accent) !important; box-shadow: 0 0 0 4px var(--glow) !important; }}
input, textarea, [data-baseweb="select"] span {{ color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }}
[data-testid="stFileUploaderDropzone"] {{ {glass} border-radius: 18px; border-style: dashed !important;
  transition: background .25s var(--ease), border-color .25s var(--ease); }}
[data-testid="stFileUploaderDropzone"]:hover {{ background: var(--tint); border-color: var(--accent) !important; }}

/* ---------- liquid glass buttons ---------- */
{button_sel} {{
  position: relative; overflow: hidden; isolation: isolate; border-radius: 999px !important; font-weight: 600;
  padding: .52rem 1.2rem; color: var(--text) !important; border: 1px solid var(--border) !important;
  background: {t['btn']} !important; backdrop-filter: blur(22px) saturate(200%); -webkit-backdrop-filter: blur(22px) saturate(200%);
  box-shadow: var(--inset), 0 1px 2px rgba(15,23,42,.06), 0 6px 16px rgba(15,23,42,.06);
  transition: transform .45s var(--spring), box-shadow .3s var(--ease), background .3s var(--ease), border-color .3s var(--ease); }}
.stButton > button:before, .stDownloadButton > button:before, .stFormSubmitButton > button:before,
[data-testid='stPopover'] > div > button:before {{
  content: ""; position: absolute; inset: 0; z-index: -1; pointer-events: none; border-radius: inherit;
  background: radial-gradient(160px circle at var(--mx, 50%) var(--my, -40%), var(--spec), transparent 60%);
  opacity: .0; transition: opacity .3s var(--ease); }}
.stButton > button:after, .stDownloadButton > button:after, .stFormSubmitButton > button:after,
[data-testid='stPopover'] > div > button:after {{
  content: ""; position: absolute; top: 0; bottom: 0; left: -60%; width: 45%; z-index: -1; pointer-events: none;
  background: linear-gradient(105deg, transparent, var(--sheen), transparent); transform: skewX(-18deg) translateX(0);
  opacity: 0; }}
{button_sel.replace(', ', ':hover, ')}:hover {{ transform: translateY(-1px) scale(1.025);
  border-color: rgba(10,132,255,.35) !important; box-shadow: var(--inset), 0 10px 26px var(--glow); }}
.stButton > button:hover:before, .stDownloadButton > button:hover:before, .stFormSubmitButton > button:hover:before,
[data-testid='stPopover'] > div > button:hover:before {{ opacity: 1; }}
.stButton > button:hover:after, .stDownloadButton > button:hover:after, .stFormSubmitButton > button:hover:after,
[data-testid='stPopover'] > div > button:hover:after {{ animation: sheen .9s var(--ease); }}
@keyframes sheen {{ 0% {{ opacity: 0; transform: skewX(-18deg) translateX(0); }} 30% {{ opacity: 1; }}
                   100% {{ opacity: 0; transform: skewX(-18deg) translateX(420%); }} }}
{button_sel.replace(', ', ':active, ')}:active {{ transform: scale(.96); transition-duration: .12s; box-shadow: var(--inset); }}
{button_sel.replace(', ', ':focus-visible, ')}:focus-visible {{ outline: none; box-shadow: 0 0 0 4px var(--glow), var(--inset) !important; }}
button:disabled {{ opacity: .45; transform: none !important; }}
/* primary: tinted glass */
button[kind="primary"], button[kind="primaryFormSubmit"], .stButton > button[kind="primary"] {{
  background: linear-gradient(180deg, rgba(64,156,255,.96), rgba(10,112,235,.96)) !important; color: #fff !important;
  border: 1px solid rgba(255,255,255,.28) !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.45), inset 0 -1px 0 rgba(0,0,0,.12), 0 6px 18px rgba(10,132,255,.35) !important; }}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{
  box-shadow: inset 0 1px 0 rgba(255,255,255,.5), 0 12px 30px rgba(10,132,255,.45) !important; }}
button[kind="primary"] p, button[kind="primaryFormSubmit"] p {{ color: #fff !important; }}
.stButton > button[kind="tertiary"] {{ background: transparent !important; border: 0 !important; box-shadow: none !important;
  backdrop-filter: none !important; -webkit-backdrop-filter: none !important; padding-left: .2rem; padding-right: .2rem; }}
.stButton > button[kind="tertiary"]:before, .stButton > button[kind="tertiary"]:after {{ display: none; }}
button[kind="tertiary"] p {{ color: var(--accent) !important; font-weight: 600; }}
.stButton > button[kind="tertiary"]:hover {{ transform: translateX(3px) !important; box-shadow: none !important; }}
.stButton > button > div, .stDownloadButton > button > div, .stFormSubmitButton > button > div {{ position: relative; z-index: 1; }}

/* ---------- tabs and segmented controls: glass track with a lit thumb ---------- */
.stTabs [role="tablist"] {{ gap: 4px; {glass} padding: 5px; border-radius: 16px; width: fit-content; max-width: 100%;
  box-shadow: var(--inset); overflow-x: auto; scrollbar-width: none; }}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before {{ display: none !important; }}
.stTabs [role="tab"] {{ position: relative; isolation: isolate; border-radius: 12px; padding: 7px 16px; height: auto;
  background: transparent; transition: background .3s var(--ease), transform .4s var(--spring); }}
.stTabs [role="tab"]:hover {{ background: var(--glass2); }}
.stTabs [role="tab"]:active {{ transform: scale(.95); }}
.stTabs [role="tab"][aria-selected="true"] {{ background: transparent; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: var(--accent) !important; font-weight: 650; }}
/* the sliding selection becomes a lit glass pill behind the selected tab */
.stTabs .react-aria-SelectionIndicator {{ inset: 0 !important; height: auto !important; width: auto !important; z-index: -1;
  border-radius: 12px; background: {t['btn']} !important; border: 1px solid var(--border);
  box-shadow: var(--inset), 0 2px 10px rgba(15,23,42,.12); transition: translate .45s var(--spring), width .45s var(--spring); }}
[data-testid="stTabPanel"]:not([hidden]) > div {{ animation: fadeUp .45s var(--ease) both; }}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}
[data-testid="stButtonGroup"] > [role="radiogroup"], [data-testid="stButtonGroup"] > [role="group"] {{ {glass} padding: 4px;
  gap: 4px; border-radius: 16px; width: fit-content; max-width: 100%; box-shadow: var(--inset); }}
[data-testid="stButtonGroup"] button {{ background: transparent !important; border: 0 !important; color: var(--text) !important;
  border-radius: 12px !important; transition: background .3s var(--ease), transform .4s var(--spring); }}
[data-testid="stButtonGroup"] button:hover {{ background: var(--glass2) !important; }}
[data-testid="stButtonGroup"] button:active {{ transform: scale(.95); }}
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {{
  background: {t['btn']} !important; box-shadow: var(--inset), 0 2px 10px rgba(15,23,42,.12); }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p, [data-testid="stButtonGroup"] button[kind*="Active"] p {{
  color: var(--accent) !important; font-weight: 650; }}
[data-testid="stButtonGroup"] button p {{ color: inherit !important; }}

/* ---------- toggles, checkboxes, sliders ---------- */
[data-testid="stCheckbox"] label, [data-baseweb="checkbox"] {{ transition: transform .3s var(--spring); }}
[data-testid="stCheckbox"] label:active {{ transform: scale(.97); }}
[data-testid="stSlider"] [role="slider"] {{ box-shadow: 0 2px 8px rgba(15,23,42,.25), 0 0 0 4px var(--glow) !important;
  transition: transform .3s var(--spring); }}
[data-testid="stSlider"] [role="slider"]:active {{ transform: scale(1.15); }}

/* ---------- overlays ---------- */
[role="dialog"] {{ background: var(--glass2) !important; backdrop-filter: blur(40px) saturate(190%) !important;
  -webkit-backdrop-filter: blur(40px) saturate(190%) !important; border: 1px solid var(--border) !important;
  border-radius: 26px !important; box-shadow: 0 30px 80px rgba(0,0,0,.25), var(--inset) !important; }}
[data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"] {{ background: var(--glass2) !important;
  backdrop-filter: blur(34px) saturate(190%); -webkit-backdrop-filter: blur(34px) saturate(190%); border-radius: 16px !important; }}
[data-testid="stToast"] {{ background: var(--glass2) !important; backdrop-filter: blur(28px); border-radius: 18px;
  border: 1px solid var(--border); box-shadow: var(--shadow), var(--inset); }}
.g-scroll {{ overflow-x: auto; border-radius: 18px; }}
#MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; }}

/* ---------- brand ---------- */
.g-brand {{ display:flex; align-items:center; gap:10px; margin: 4px 0 2px; }}
.g-brand .logo {{ width: 38px; height: 38px; border-radius: 12px; display:flex; align-items:center; justify-content:center; font-size: 21px;
  background: linear-gradient(160deg, #4da3ff, #0a6fe6 55%, #4b49d6); box-shadow: inset 0 1px 0 rgba(255,255,255,.5),
  0 8px 20px rgba(10,132,255,.35); }}
.g-brand b {{ font-size: 1.1rem; letter-spacing: -.02em; color: var(--text); }}
.g-login {{ max-width: 440px; margin: 7vh auto 0; text-align: center; }}
.g-login h1 {{ color: var(--text); }}
</style>""", unsafe_allow_html=True)


GLASS_FX = """<script>
// Liquid-glass light: buttons and cards light up where the pointer is.
// Streamlit recreates this frame on reruns, so the previous listener is replaced, never stacked.
const doc = window.parent.document;
if (doc.__nlGlassFn) doc.removeEventListener('pointermove', doc.__nlGlassFn);
doc.__nlGlassFn = (ev) => {
  const el = ev.target && ev.target.closest && ev.target.closest('button, .g-card');
  if (!el) return;
  const r = el.getBoundingClientRect();
  el.style.setProperty('--mx', (ev.clientX - r.left) + 'px');
  el.style.setProperty('--my', (ev.clientY - r.top) + 'px');
};
doc.addEventListener('pointermove', doc.__nlGlassFn, {passive: true});
</script>"""


def glass_fx():
    """Pointer-following highlight (tiny invisible component; run once per page, in the sidebar)."""
    import streamlit.components.v1 as components
    components.html(GLASS_FX, height=0)


def e(x):
    return html.escape(str(x))


def hero(title, subtitle, eyebrow=""):
    st.markdown(f"<div class='g-hero'><div class='eyebrow'>{e(eyebrow)}</div><h1>{e(title)}</h1>"
                f"<p>{subtitle}</p></div>", unsafe_allow_html=True)


def section(title):
    st.markdown(f"<div class='g-section'>{e(title)}</div>", unsafe_allow_html=True)


def kpi(col, label, value, sub="", icon=""):
    col.markdown(f"<div class='g-card g-kpi'><div class='icon'>{icon}</div><div class='label'>{e(label)}</div>"
                 f"<div class='value'>{e(value)}</div><div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def pill(text, color=None):
    style = f" style='color:{color};border-color:{color}55'" if color else ""
    return f"<span class='g-pill'{style}>{e(text)}</span>"


def callout(text, kind="info"):
    c = {"info": BLUE, "ok": GREEN, "warn": AMBER, "bad": RED}.get(kind, INDIGO)
    st.markdown(f"<div class='g-callout' style='--c:{c}'>{text}</div>", unsafe_allow_html=True)


def bar(frac):
    return f"<div class='g-bar'><i style='width:{max(0, min(1, frac)) * 100:.0f}%'></i></div>"


def ring_svg(frac, color=BLUE, size=86, label=""):
    frac = 0 if frac != frac else max(0, min(1, frac))
    r, c = 42, 263.9
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 100 100'>"
            f"<circle cx='50' cy='50' r='{r}' fill='none' stroke='{T()['hair']}' stroke-width='11'/>"
            f"<circle class='fg' cx='50' cy='50' r='{r}' fill='none' stroke='{color}' stroke-width='11' stroke-linecap='round' "
            f"stroke-dasharray='{c}' stroke-dashoffset='{c * (1 - frac):.1f}' transform='rotate(-90 50 50)'/>"
            f"<text x='50' y='56' text-anchor='middle' font-size='22' font-weight='800' fill='{T()['text']}'>"
            f"{label or f'{frac * 100:.0f}%'}</text></svg>")


def table(df, html_cols=()):
    """Render a DataFrame as a glass table (looks right in light and dark themes)."""
    if df is None or len(df) == 0:
        st.markdown("<div class='g-muted'>Nothing to show yet.</div>", unsafe_allow_html=True)
        return
    head = "".join(f"<th>{e(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            v = "" if (not isinstance(v, str) and pd.isna(v)) else v
            cells.append(f"<td>{v if c in html_cols else e(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(f"<div class='g-scroll'><table class='g-table'><thead><tr>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div>", unsafe_allow_html=True)
