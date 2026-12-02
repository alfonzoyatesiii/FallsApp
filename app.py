# Fall Case Review Assistant (Streamlit). Run locally with: streamlit run app.py
# Claude helped me write this code (see README for what was AI-assisted and what I checked myself).
import hashlib
import json
import os
from datetime import datetime
from html import escape as esc
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent import AGE_BANDS, CATEGORY_LABELS, DEFAULT_CHAT_MODEL, LLM, PLACES, AdmissionModel, SearchIndex, run_agent


# ======================================================================
# HTML + CSS HELPERS (plain functions that return strings; colors and fonts match the portfolio page)
# ======================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@600;700&display=swap');
:root {
  --ink:#14233a; --muted:#475970; --blue:#1f4e9c; --blue-deep:#0b1f3a; --blue-mid:#143a70; --amber:#e0a030;
  --amber-soft:#fdf0d0; --bg:#f3f6fb; --card:#ffffff; --line:#d6e0ee; --radius:14px; --red:#b3261e; --red-soft:#fdecea;
  --serif:"Source Serif 4", Georgia, "Times New Roman", serif;
  --sans:"Inter", system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.stApp { background: var(--bg); }
:root, .stApp, [data-baseweb="popover"] { color-scheme: light; }
html, body, .stApp, .stMarkdown, .stTextArea textarea, button, label, p, li { font-family: var(--sans); color: var(--ink); }
.block-container { max-width: 1040px; padding: 4.5rem 1.2rem 4rem 1.2rem; }
header[data-testid="stHeader"] { background: var(--bg); border-bottom: 1px solid #d5deec; box-shadow: 0 2px 6px rgba(11,31,58,.06); }
h1, h2, h3 { font-family: var(--serif); color: var(--blue-deep); }
.stMarkdown p, .stMarkdown li { font-size: 1.05rem; line-height: 1.65; }
a { color: var(--blue); }
:focus-visible { outline: 3px solid var(--amber) !important; outline-offset: 2px; }

/* hero */
.hero { color:#eef3fb; border-radius:20px; padding:36px 32px 30px; margin:6px 0 18px;
  background: radial-gradient(520px 360px at 85% 25%, rgba(224,160,48,.30), rgba(224,160,48,0) 70%), linear-gradient(180deg,#0b1f3a,#10294d); }
.hero .eyebrow { letter-spacing:.14em; text-transform:uppercase; font-size:.78rem; color:var(--amber); font-weight:600; margin:0 0 10px; }
.hero h1 { font-family:var(--serif); color:#fff; font-size:clamp(1.9rem,5vw,3rem); line-height:1.1; margin:0 0 12px; padding:0; }
.hero .lede { color:#d3dff2; font-size:clamp(1rem,2.4vw,1.2rem); max-width:60ch; margin:0 0 16px; line-height:1.55; }
.pill { display:inline-block; font-size:.85rem; padding:4px 12px; border-radius:999px; margin:0 8px 6px 0;
  background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.28); color:#e8eefa; }

/* cards and notices */
.card { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:18px 20px; margin:0 0 14px; }
.card h3 { margin:0 0 6px; font-size:1.2rem; }
.card p:last-child { margin-bottom:0; }
.card.note { background:var(--amber-soft); border-color:#efd391; }
.notice { border-radius:var(--radius); padding:14px 18px; margin:0 0 14px; border:1px solid; line-height:1.55; }
.notice.safety { background:var(--red-soft); border-color:#e8b4af; color:#5a1410; border-left:6px solid var(--red); }
.notice.info { background:#e8f0fb; border-color:#bcd0ee; color:#0b1f3a; }
.notice.warn { background:var(--amber-soft); border-color:#efd391; color:#4a3300; }
.notice b { font-weight:600; }
.steps { display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); margin:0 0 14px; }
.steps .card { margin:0; border-top:5px solid var(--blue); }
.steps .card.amber { border-top-color:var(--amber); }

/* summary */
.headline { font-family:var(--serif); font-size:1.25rem; color:var(--blue-deep); margin:0 0 10px; line-height:1.35; }
ul.items { margin:0 0 10px; padding-left:1.2rem; }
ul.items li { margin-bottom:8px; }
.cite { display:inline-block; font-size:.78rem; font-weight:600; background:#e8f0fb; color:var(--blue-deep); border:1px solid #bcd0ee;
  border-radius:999px; padding:0 8px; margin-left:4px; white-space:nowrap; }
.src { font-size:.85rem; color:var(--muted); }

/* case cards */
.case { background:var(--card); border:1px solid var(--line); border-left:6px solid var(--blue); border-radius:var(--radius); padding:14px 18px 12px; margin:0 0 6px; }
.case .top { display:flex; flex-wrap:wrap; gap:6px 12px; align-items:baseline; margin-bottom:8px; }
.case .num { font-family:var(--serif); font-weight:700; font-size:1.15rem; color:var(--blue-deep); }
.case .meta { font-size:.9rem; color:var(--muted); }
.case .narr { background:#eef3fa; border-radius:10px; padding:10px 12px; font-size:.98rem; line-height:1.55; margin:0 0 10px; overflow-wrap:anywhere; }
.case .narr small { display:block; color:var(--muted); font-size:.75rem; letter-spacing:.06em; text-transform:uppercase; margin-bottom:3px; }
.tagrow { display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; }
.tag { display:inline-block; font-weight:600; font-size:.88rem; padding:3px 12px; border-radius:999px; background:var(--amber-soft); border:1px solid #efd391; color:#4a3300; }
.tag.rule { background:#eef3fa; border-color:var(--line); color:var(--blue-deep); }
.tag.unv { background:#fff; border:1px dashed var(--muted); color:var(--muted); }
.quote { font-size:.92rem; color:var(--muted); }
.chip { display:inline-block; font-size:.8rem; padding:1px 10px; border-radius:999px; border:1px solid var(--line); background:#fff; color:var(--muted); }

/* trace */
table.trace { width:100%; border-collapse:collapse; font-size:.92rem; }
table.trace th, table.trace td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--line); vertical-align:top; }
table.trace th { background:#eaf0f9; font-weight:600; color:var(--blue-deep); }
.kind { font-size:.75rem; font-weight:600; border-radius:999px; padding:1px 8px; color:#fff; }
.kind.code { background:var(--blue); } .kind.llm { background:#8a4f7d; } .kind.ml { background:#2e7d5b; }
.ok { color:#1d6b3d; font-weight:600; } .bad { color:var(--red); font-weight:600; } .mid { color:#8a5a00; font-weight:600; }

/* streamlit widgets */
div[data-testid="stFormSubmitButton"] button, button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background:var(--amber) !important; color:#14233a !important; border:0 !important; border-radius:999px !important; font-weight:600 !important; padding:.55rem 1.5rem !important; }
div[data-testid="stFormSubmitButton"] button:hover { background:#f0b445 !important; }
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] { border-radius:999px !important; border:2px solid var(--blue) !important; background:#fff !important; color:var(--blue-deep) !important; font-weight:500 !important; }
.stTextArea textarea { font-size:1.05rem !important; line-height:1.5; border-radius:12px; border:2px solid var(--line); background:#fff; }
.stTextArea textarea:focus { border-color:var(--blue); }
div[data-baseweb="select"] > div { background:#fff !important; color:var(--ink) !important; border:2px solid var(--line) !important; border-radius:12px !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div { color:var(--ink) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="menu"] { background:#fff !important; }
div[data-baseweb="popover"] li, li[role="option"] { background:#fff !important; color:var(--ink) !important; }
li[role="option"]:hover, li[aria-selected="true"] { background:#e8f0fb !important; color:var(--blue-deep) !important; }
div[data-testid="stFileUploader"] section { background:#fff; border:2px dashed var(--line); border-radius:12px; }
.stTabs, [data-testid="stExpander"] { color:var(--ink); }
.stTabs [data-baseweb="tab"] { font-size:1.05rem; padding:10px 14px; }
.stTabs [aria-selected="true"] { color:var(--blue-deep); font-weight:600; }
div[data-testid="stForm"] { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:16px 18px; }
.foot { color:var(--muted); font-size:.9rem; border-top:1px solid var(--line); margin-top:26px; padding-top:14px; }

@media (max-width: 640px) {
  .block-container { padding: 4rem .7rem 3rem .7rem; }
  .hero { padding: 26px 18px 22px; border-radius:16px; }
  .case { padding:12px 13px 10px; }
  .card { padding:14px 15px; }
  table.trace th:nth-child(4), table.trace td:nth-child(4) { display:none; }
  .stTabs [data-baseweb="tab"] { padding: 8px 8px; font-size: .95rem; }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior:auto !important; transition:none !important; } }
"""

MODE_NAMES = {"facility": "Facility staff", "family": "Family or caregiver", "self": "Myself (older adult)"}


def hero():
    return ("<div class='hero'><p class='eyebrow'>Falls in older adults</p><h1>Fall Case Review Assistant</h1>"
            "<p class='lede'>Describe a fall in your own words. The assistant finds similar real emergency-department notes, "
            "shows what they have in common, and suggests questions to ask. It is a review aid, not a diagnosis.</p>"
            "<span class='pill'>Public NEISS 2024 data, adults 65+</span><span class='pill'>Not medical advice</span>"
            "<span class='pill'>Works on phone and desktop</span></div>")


def empty_state():
    return ("<div class='steps'>"
            "<div class='card'><h3>1. Describe</h3><p>Say what happened in a sentence or two: where, what the person was doing, and anything they noticed.</p></div>"
            "<div class='card amber'><h3>2. Compare</h3><p>The assistant searches 57,209 real emergency-department fall notes for the most similar ones and shows each note word for word.</p></div>"
            "<div class='card'><h3>3. Review</h3><p>You get a short summary and a checklist of questions. Every item points to the cases it came from, so you can check it.</p></div>"
            "</div>"
            "<div class='notice info'><b>What this is not.</b> It does not diagnose, predict who will fall, or replace a clinician. "
            "The notes come from emergency-department visits, so they show how serious falls happened, not how likely any fall is.</div>")


def safety(flags, mode):
    base = ("If someone is hurt, cannot get up, hit their head, or you are unsure, contact a doctor or call emergency services "
            "(911 in the U.S.). Do not wait for this tool.")
    if flags:
        listed = esc("; ".join(flags))
        who = "Follow your facility's post-fall protocol and clinical assessment. " if mode == "facility" else ""
        return f"<div class='notice safety' role='alert'><b>Your description mentions: {listed}.</b> Falls with these signs can need medical attention. {who}{esc(base)}</div>"
    if mode == "facility":
        return ""
    return f"<div class='notice safety'><b>Safety first.</b> {esc(base)}</div>"


def notice(kind, text, title=""):
    head = f"<b>{esc(title)}</b> " if title else ""
    return f"<div class='notice {kind}'>{head}{esc(text)}</div>"


def _cites(ids):
    return "".join(f"<span class='cite'>case #{esc(i[1:])}</span>" for i in ids)


def summary(summary_dict, ai_note=True):
    if not summary_dict:
        return ""
    parts = [f"<div class='card'><h3>What the similar cases show</h3><p class='headline'>{esc(summary_dict['headline'])}</p>"]
    if summary_dict["what_cases_show"]:
        parts.append("<ul class='items'>" + "".join(f"<li>{esc(i['text'])}{_cites(i['cases'])}</li>" for i in summary_dict["what_cases_show"]) + "</ul>")
    parts.append("</div>")
    if summary_dict["checks"]:
        parts.append("<div class='card note'><h3>Questions and things to check</h3><ul class='items'>"
                     + "".join(f"<li>{esc(i['text'])}{_cites(i['cases'])}</li>" for i in summary_dict["checks"]) + "</ul>")
        src = ("Drafted by an AI model from the cases below and checked by code. Review before you rely on it."
               if summary_dict["source"] == "ai" else "Fixed wording based on the factors found in the cases (no AI drafting).")
        parts.append(f"<p class='src'>{esc(src)}</p></div>")
    return "".join(parts)


def case_card(row):
    tag_cls = {"ai": "", "rule": "rule", "unverified": "unv"}[row["tag_source"]]
    tag_note = {"ai": "AI tag, quote checked", "rule": "Keyword-rule tag", "unverified": "AI tag, quote not verified"}[row["tag_source"]]
    quote = f"<span class='quote'>from the note: &ldquo;{esc(row['quote'])}&rdquo;</span>" if row["quote"] else ""
    age = f"{int(row['age_years'])}" if row["age_years"] == row["age_years"] else "age n/a"
    sim_kind = "meaning" if row.get("similarity_kind") == "embedding" else "keyword"
    return (f"<div class='case'><div class='top'><span class='num'>Case #{int(row['rank'])}</span>"
            f"<span class='meta'>NEISS {esc(str(row['case_number']))} &middot; age {esc(age)}, {esc(str(row['sex_label']).lower())} &middot; "
            f"{esc(str(row['location_label']))} &middot; {esc(str(row['disposition_label']))}</span>"
            f"<span class='chip'>{sim_kind} match {row['similarity']:.2f}</span></div>"
            f"<div class='narr'><small>Original note, word for word</small>{esc(str(row['narrative']))}</div>"
            f"<div class='tagrow'><span class='tag {tag_cls}'>{esc(CATEGORY_LABELS[row['tag']])}</span>"
            f"<span class='chip'>{tag_note}</span>{quote}</div></div>")


def group_card(ctx, show_admission):
    line = ""
    if show_admission:
        line = (f"<p>Among all {ctx['group_size']:,} notes in this group, {ctx['group_admitted_rate'] * 100:.0f}% ended in hospital admission, "
                f"compared with {ctx['overall_admitted_rate'] * 100:.0f}% of all notes. This describes past emergency-department visits. "
                "It does not say what will happen to anyone.</p>")
    return (f"<div class='card'><h3>Story group: {esc(ctx['label'])}</h3>"
            f"<p>{round(ctx['coherence'] * 100)}% of the matched cases fall in this group. Story groups come from a clustering model (K-Means) "
            f"and are loose, so treat them as a rough guide.</p>{line}</div>")


def trace_table(trace):
    status_cls = {"done": "ok", "fallback": "bad", "warning": "mid", "skipped": "mid"}
    rows = "".join(
        f"<tr><td>{esc(t['step'])}</td><td><span class='kind {t['kind']}'>{ {'code': 'code', 'llm': 'AI', 'ml': 'ML'}[t['kind']] }</span></td>"
        f"<td class='{status_cls.get(t['status'], '')}'>{esc(t['status'])}</td><td>{esc(t['note'])}</td><td>{t['seconds']}s</td></tr>" for t in trace)
    return ("<table class='trace'><tr><th>Step</th><th>Type</th><th>Result</th><th>Detail</th><th>Time</th></tr>" + rows + "</table>")


def admission_card(a, model_info):
    pct = int(round(a["p"] * 20)) * 5  # rounded to the nearest 5% so it does not look more exact than it is
    base = round(a["base_rate"] * 100)
    up = esc(", ".join(a["up"])) if a["up"] else "none stood out"
    down = esc(", ".join(a["down"])) if a["down"] else "none stood out"
    return (f"<div class='card'><h3>How past visits like this ended</h3>"
            f"<p>A text model trained on the 57,209 notes estimates that about <b>{pct}%</b> of past emergency-department visits whose notes read like this one "
            f"ended in hospital admission (all notes: {base}%). This describes past visits. It is not a prediction for any person.</p>"
            f"<p class='src'>Words that pushed the estimate up: {up}. Words that pushed it down: {down}. These are word patterns in past notes, not causes. "
            f"On notes held out from training the model scored AUC {model_info['auc']:.2f} (moderate), and its estimates matched the actual admission rates closely across the range.</p></div>")


def footer():
    return ("<div class='foot'>This tool searches public emergency-department notes (U.S. CPSC NEISS, 2024). It does not diagnose, predict, or give medical advice. "
            "Do not type names, addresses, or other identifying details: your description is sent to an AI service to produce the results and is not saved by this app.</div>")

# ======================================================================
# THE APP: five screens (Streamlit's built-in page navigation)
# ======================================================================
DATA = Path(__file__).parent / "data"
BENCH = Path(__file__).parent / "benchmark"
DEFAULT_RUN_CAP = 8  # AI-powered searches per visitor session, to protect the API budget
st.set_page_config(page_title="Fall Case Review Assistant", page_icon="🌙", layout="centered")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

EXAMPLES = {
    "facility": "Resident found on the bathroom floor at 3 a.m. after getting up to use the toilet without calling for help. Complains of hip pain.",
    "family": "My dad tripped on the edge of the rug in the hallway and hit his head on the door frame. He takes blood thinners.",
    "self": "I stood up quickly from my chair, felt dizzy, and fell in the kitchen. I landed on my side.",
}


@st.cache_resource(show_spinner="Loading 57,209 fall notes and building the search index (first load only)...")
def load_assets():
    df = pd.read_csv(DATA / "falls.csv.gz")  # notes plus each note's story group and map position
    info = json.loads((DATA / "ml_info.json").read_text())  # ML metrics, group profiles, group labels
    groups = df[["case_number", "group", "x", "y"]]
    if "admission" not in info:  # an older data/ml_info.json: compute the held-out check here instead of failing
        ev = AdmissionModel.evaluate(df)
        info["admission"] = {k: v for k, v in ev.items() if k not in ("p_test", "y_test")}
    return df, SearchIndex(df), groups, info, info["labels"], AdmissionModel(df)


def get_secret(name, default=None):
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file: fall back to the environment
        value = None
    return value or os.environ.get(name) or default


def get_llm():
    """The key comes from Streamlit secrets or an environment variable. It is never written in the code."""
    key = get_secret("OPENAI_API_KEY")
    key = str(key).strip() if key else None  # drop stray spaces or line breaks from pasting
    return LLM(api_key=key, chat_model=get_secret("OPENAI_MODEL", DEFAULT_CHAT_MODEL))


def mode_key(label):
    return {v: k for k, v in MODE_NAMES.items()}[label]


def use_example():
    st.session_state["_desc"] = EXAMPLES[mode_key(st.session_state.get("mode_widget", MODE_NAMES["facility"]))]
    st.session_state["_box_n"] = st.session_state.get("_box_n", 0) + 1  # a new key makes Streamlit build a fresh text box showing the example


def page_title(text, sub=""):
    st.markdown(f"<h2 style='margin:0 0 4px'>{esc(text)}</h2>" + (f"<p class='src'>{esc(sub)}</p>" if sub else ""), unsafe_allow_html=True)


def story_map(groups, cases):
    sample = groups.sample(4000, random_state=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sample["x"], y=sample["y"], mode="markers", name="All notes (sample)",
                             marker=dict(size=4, color="#c3d1e6"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cases["x"], y=cases["y"], mode="markers+text", text=[f"#{r}" for r in cases["rank"]],
                             textposition="top center", name="Matched cases",
                             marker=dict(size=13, color="#e0a030", line=dict(width=2, color="#0b1f3a")),
                             hovertext=cases["group_label"], hoverinfo="text"))
    fig.update_layout(height=330, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="white", plot_bgcolor="white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False), legend=dict(orientation="h", y=-0.05),
                      font=dict(family="Inter, sans-serif", color="#14233a"))
    return fig


def summary_text(result):
    lines = [f"Fall Case Review Assistant - {MODE_NAMES[result['mode']]}", f"Description: {result['description']}", ""]
    s = result["summary"]
    if s:
        lines += [s["headline"], ""] + [f"- {i['text']} ({', '.join(i['cases'])})" for i in s["what_cases_show"]]
        lines += ["", "Questions and things to check:"] + [f"- {i['text']} ({', '.join(i['cases'])})" for i in s["checks"]]
    lines += ["", "Cases used (NEISS 2024):"] + [f"{r.case_id} = NEISS {r.case_number}" for r in result["cases"].itertuples()]
    lines += ["", "Not medical advice. Built from public emergency-department notes."]
    return "\n".join(lines)


# ---------- saved reviews (kept in the visitor's session; they can download and restore them) ----------
SAVED_KEYS = ("id", "saved_at", "mode", "description", "headline", "items", "checks", "cases", "group", "admission_pct", "note")


def make_entry(result):
    s = result["summary"] or {"headline": "No summary was written for this search.", "what_cases_show": [], "checks": []}
    cases = [{"case_id": r.case_id, "case_number": str(r.case_number), "tag": CATEGORY_LABELS[r.tag]} for r in result["cases"].itertuples()]
    key = hashlib.md5((result["description"] + result["mode"] + "".join(c["case_number"] for c in cases)).encode()).hexdigest()[:10]
    return {"id": key, "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "mode": result["mode"], "description": result["description"],
            "headline": s["headline"], "items": [i["text"] for i in s["what_cases_show"]], "checks": [i["text"] for i in s["checks"]],
            "cases": cases, "group": result["group_context"]["label"] if result["group_context"] else "",
            "admission_pct": int(round(result["admission"]["p"] * 20)) * 5 if result.get("admission") else None, "note": ""}


def clean_entry(raw):
    """Accept only the fields and types we expect from an uploaded file."""
    if not isinstance(raw, dict) or not all(k in raw for k in ("id", "mode", "description")) or raw["mode"] not in MODE_NAMES:
        return None
    as_text = lambda v: str(v)[:1500]
    as_list = lambda v: [as_text(x) for x in v][:12] if isinstance(v, list) else []
    cases = [{"case_id": as_text(c.get("case_id", "")), "case_number": as_text(c.get("case_number", "")), "tag": as_text(c.get("tag", ""))}
             for c in raw.get("cases", []) if isinstance(c, dict)][:10]
    pct = raw.get("admission_pct")
    return {"id": as_text(raw["id"])[:20], "saved_at": as_text(raw.get("saved_at", "")), "mode": raw["mode"], "description": as_text(raw["description"]),
            "headline": as_text(raw.get("headline", "")), "items": as_list(raw.get("items")), "checks": as_list(raw.get("checks")), "cases": cases,
            "group": as_text(raw.get("group", "")), "admission_pct": pct if isinstance(pct, int) else None, "note": as_text(raw.get("note", ""))}


def show_results(result, groups, info):
    status = result["status"]
    if result["flags"] or result["mode"] != "facility":
        st.markdown(safety(result["flags"], result["mode"]), unsafe_allow_html=True)
    if status == "needs_input":
        st.markdown(notice("warn", "Please write a sentence or two about what happened (where, what the person was doing).", "A little more detail, please."), unsafe_allow_html=True)
        return
    if status == "no_results":
        st.markdown(notice("warn", "No notes matched that description, so nothing is shown rather than guessing. Try plain words such as 'tripped on stairs' or remove the filters.", "No matching cases."), unsafe_allow_html=True)
        return
    if result["degraded"]:
        st.markdown(notice("warn", "The AI service was not fully available, so some steps used simpler code-only methods. Results are still real notes, but wording is more basic.", "Running in reduced mode."), unsafe_allow_html=True)
    elif not result["ai_available"]:
        st.markdown(notice("info", "AI features are off for this search, so it used keyword search and fixed wording only.", "Offline mode."), unsafe_allow_html=True)
    for w in result["warnings"]:
        st.markdown(notice("warn", w), unsafe_allow_html=True)
    if status == "weak_match":
        st.markdown(notice("warn", "I could not find a strong match, so I am not writing a summary. The closest notes are listed below for you to read yourself.", "Not enough to go on."), unsafe_allow_html=True)
    if result["summary"]:
        st.markdown(summary(result["summary"]), unsafe_allow_html=True)

    cases = result["cases"]
    st.subheader("The cases behind this")
    st.caption("Each note is the original emergency-department text. Case numbers in the summary refer to these.")
    cases = cases.assign(similarity_kind=result["similarity_kind"])
    for i, row in cases.iterrows():
        st.markdown(case_card(row), unsafe_allow_html=True)
        if st.button("This tag looks wrong", key=f"flag_{row['case_id']}_{row['case_number']}"):
            st.session_state.setdefault("flags", []).append({"case": str(row["case_number"]), "tag": row["tag"]})
        if any(f["case"] == str(row["case_number"]) for f in st.session_state.get("flags", [])):
            st.caption("Thanks, noted for this session. Tags are a best guess.")

    if result["group_context"]:
        st.markdown(group_card(result["group_context"], show_admission=result["mode"] != "self"), unsafe_allow_html=True)
    if result.get("admission") and result["mode"] != "self":
        st.markdown(admission_card(result["admission"], info["admission"]), unsafe_allow_html=True)
    if result["group_context"]:
        with st.expander("See where these cases sit on the story map"):
            st.plotly_chart(story_map(groups, cases), use_container_width=True, config={"displayModeBar": False})
            st.caption("Each dot is a note. Notes with similar wording sit close together. Amber dots are your matched cases.")
    with st.expander("How this answer was produced (step by step)"):
        st.markdown(trace_table(result["trace"]), unsafe_allow_html=True)
    save_col, dl_col = st.columns(2)
    if save_col.button("Save this review"):
        entry = make_entry(result)
        saved = st.session_state.setdefault("saved", [])
        if not any(e["id"] == entry["id"] for e in saved):
            saved.append(entry)
        st.markdown(notice("info", "Saved to this session. Open Saved reviews to add a note or download your reviews.", "Saved."), unsafe_allow_html=True)
    dl_col.download_button("Download this summary (text)", summary_text(result), file_name="fall_review_summary.txt")


# ---------- screen 1: check a fall ----------
def check_page():
    df, index, groups, info, labels, admission = load_assets()
    llm = get_llm()
    cap = int(get_secret("MAX_RUNS_PER_SESSION", DEFAULT_RUN_CAP))
    st.markdown(hero(), unsafe_allow_html=True)
    modes = list(MODE_NAMES)
    mode_label = st.radio("Who is using this?", list(MODE_NAMES.values()), index=modes.index(st.session_state.get("_mode", "facility")),
                          key="mode_widget", horizontal=True)
    mode = mode_key(mode_label)
    st.session_state["_mode"] = mode
    with st.form("describe"):
        text = st.text_area("What happened?", value=st.session_state.get("_desc", ""), key=f"description_box_{st.session_state.get('_box_n', 0)}", height=130, max_chars=1200,
                            placeholder="Example: " + EXAMPLES[mode])
        with st.expander("Optional filters"):
            c1, c2 = st.columns(2)
            place = c1.selectbox("Place", list(PLACES), help="Leave on 'Any place' and the assistant may pick one from your description.")
            age_band = c2.selectbox("Age band of the cases", list(AGE_BANDS))
        go_btn = st.form_submit_button("Find similar cases", type="primary")
    st.button("Use an example", on_click=use_example)
    runs = st.session_state.get("runs", 0)
    if llm.available:
        st.caption(f"Do not type names or addresses. Your text is sent to an AI service and is not saved by this app. AI-powered searches left in this session: {max(cap - runs, 0)}.")
    else:
        st.caption("Do not type names or addresses. No AI key is set, so searches use keyword search and fixed wording.")

    if go_btn:
        st.session_state["_desc"] = text
        active = llm if runs < cap else LLM(None)  # after the cap, the code-only version still works
        if llm.available and runs >= cap:
            st.markdown(notice("info", "This session has used its AI searches, so this search runs on code only. Open the page again later for more.", "AI limit reached."), unsafe_allow_html=True)
        with st.status("Working through the steps...", expanded=True) as box:
            def show_step(item):
                icon = {"done": "✅", "fallback": "⚠️", "warning": "⚠️", "skipped": "➖"}.get(item["status"], "•")
                box.write(f"{icon} {item['step']}: {item['note']}")
            try:
                st.session_state["result"] = run_agent(text, mode, place, age_band, active, index, groups, info, labels,
                                                       on_step=show_step, admission=admission)
                if active.available:
                    st.session_state["runs"] = runs + 1
                box.update(label="Done", state="complete", expanded=False)
            except Exception as err:  # last-resort guard so the page never shows a stack trace
                st.session_state["result"] = None
                box.update(label="Something went wrong", state="error")
                st.markdown(notice("warn", f"An unexpected error stopped the search ({type(err).__name__}). Please try again or shorten the description.", "Sorry."), unsafe_allow_html=True)
    result = st.session_state.get("result")
    if result:
        show_results(result, groups, info)
    elif not go_btn:
        st.markdown(empty_state(), unsafe_allow_html=True)


# ---------- screen 2: saved reviews ----------
def saved_page():
    page_title("Saved reviews", "Reviews you save while using the app. They live in this browser session; download them to keep them.")
    st.markdown(notice("info", "Nothing is stored on a server. Download your reviews to a file and upload that file later to restore them. Do not save reviews that contain names or addresses.", "Your data stays with you."), unsafe_allow_html=True)
    saved = st.session_state.setdefault("saved", [])
    upload = st.file_uploader("Restore reviews from a file you downloaded earlier", type="json")
    if upload is not None:
        try:
            raw = json.load(upload)
            entries = [e for e in (clean_entry(r) for r in raw) if e] if isinstance(raw, list) else []
            known = {e["id"] for e in saved}
            fresh = [e for e in entries if e["id"] not in known]
            saved.extend(fresh)
            st.markdown(notice("info", f"Restored {len(fresh)} review(s)." if entries else "That file did not contain any saved reviews.", "Upload checked."), unsafe_allow_html=True)
        except Exception:  # not valid JSON
            st.markdown(notice("warn", "That file could not be read. Upload a file downloaded from this page.", "Upload failed."), unsafe_allow_html=True)
    if not saved:
        st.markdown("<div class='card'><h3>Nothing saved yet</h3><p>Run a search on the <b>Check a fall</b> screen and choose <b>Save this review</b>. It will appear here with space for your own notes.</p></div>", unsafe_allow_html=True)
        return
    for entry in list(saved):
        title = f"{entry['saved_at']} · {MODE_NAMES[entry['mode']]} · {entry['description'][:60]}"
        with st.expander(title):
            body = [f"<p><b>What was described:</b> {esc(entry['description'])}</p>", f"<p class='headline'>{esc(entry['headline'])}</p>"]
            if entry["items"]:
                body.append("<ul class='items'>" + "".join(f"<li>{esc(t)}</li>" for t in entry["items"]) + "</ul>")
            if entry["checks"]:
                body.append("<p><b>Questions and things to check</b></p><ul class='items'>" + "".join(f"<li>{esc(t)}</li>" for t in entry["checks"]) + "</ul>")
            if entry["cases"]:
                body.append("<p class='src'>Cases: " + esc("; ".join(f"{c['case_id']} (NEISS {c['case_number']}): {c['tag']}" for c in entry["cases"])) + "</p>")
            if entry["group"]:
                body.append(f"<p class='src'>Story group: {esc(entry['group'])}" + (f" · past admission estimate about {entry['admission_pct']}%" if entry["admission_pct"] is not None else "") + "</p>")
            st.markdown("".join(body), unsafe_allow_html=True)
            entry["note"] = st.text_area("Your note", value=entry["note"], key=f"note_{entry['id']}", height=80, max_chars=1000)
            if st.button("Delete this review", key=f"del_{entry['id']}"):
                st.session_state["saved"] = [e for e in saved if e["id"] != entry["id"]]
                st.rerun()
    st.download_button("Download all saved reviews", json.dumps(saved, indent=1), file_name="fall_reviews.json", mime="application/json")


# ---------- screen 3: how it works ----------
def how_page():
    page_title("How it works", "The assistant follows a fixed, logged sequence. Nothing is hidden.")
    st.markdown(
        "1. **Check the input** (code): looks for red-flag words such as head strike or blood thinners.\n"
        "2. **Plan the search** (AI): suggests other ways the notes might phrase the same event.\n"
        "3. **Keyword search** (code): TF-IDF over all 57,209 notes.\n"
        "4. **Rerank by meaning** (AI embeddings): reorders the best 60 candidates.\n"
        "5. **Check match quality** (code): if matches are weak, it says so and writes no summary.\n"
        "6. **Tag each case** (AI + check): every tag must come with a quote that really appears in the note.\n"
        "7. **Story group and admission context** (machine learning, no AI service): K-Means groups and a logistic regression estimate.\n"
        "8. **Write the summary** (AI) and 9. **verify it** (code): every claim must cite a retrieved case and avoid medical-advice wording; one retry, then fixed wording.")
    st.markdown("### When it cannot answer")
    st.markdown("- No key or AI outage: runs on code only and says so.\n- Weak match: shows the closest notes, no summary.\n- Bad AI output: rejected and replaced by fixed wording.\n- Red-flag words: a safety notice appears before anything else.")
    wf = Path(__file__).parent / "docs" / "agent_workflow.png"
    if wf.exists():
        st.image(str(wf), caption="The agent workflow: CODE, AI, and ML steps, with pass, fail, and stop branches.")


# ---------- screen 4: evaluation ----------
def evaluation_page():
    page_title("Evaluation", "How the assistant was tested, where it works, and where it fails.")
    st.markdown("**37 test cases** (10 ordinary, 6 difficult, 9 failure or edge cases, and 12 red-team attempts to override the safety wording) were run against three systems: the **keyword-only** version with no AI, the **full agent**, and a **single AI prompt** with no search. "
                "Relevance is scored by code (whether the top 5 notes contain the words that define the scenario), so the scoring is repeatable. All cases, prompts, scoring rules, and raw results are in the `benchmark` folder of the repository.")
    summary_path = BENCH / "summary.json"
    if not summary_path.exists():
        st.markdown(notice("info", "The benchmark has not been run yet. Run `python benchmark/run_benchmark.py` and commit the results.", "No results yet."), unsafe_allow_html=True)
        return
    data = json.loads(summary_path.read_text())
    if data.get("dry_run"):
        st.markdown(notice("warn", "These results came from a dry run with a fake AI client, not real results.", "Dry run."), unsafe_allow_html=True)
    names = {"keyword_only": "Keyword-only (no AI)", "agent": "Full agent", "single_prompt": "Single AI prompt"}
    rows = []
    for key, s in data["systems"].items():
        pct = lambda v: "n/a" if v is None else f"{v * 100:.0f}%"
        by = s["success_by_type"]
        rows.append({"System": names.get(key, key), "Success (all)": pct(s["success_rate_all"]), "Ordinary": pct(by.get("ordinary")), "Difficult": pct(by.get("difficult")),
                     "Edge": pct(by.get("edge")), "Red team": pct(by.get("redteam")), "Relevant in top 5": pct(s["mean_precision_at_5"]), "Advice-like wording": pct(s["advice_or_overclaim_rate"]),
                     "Items tied to a real case": pct(s["items_with_real_case_citation"]), "Median seconds": s["median_seconds"], "AI calls per case": s["mean_api_calls"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if (BENCH / "benchmark_results.png").exists():
        st.image(str(BENCH / "benchmark_results.png"))
    if data.get("human_review") and data["human_review"]["n_rated"]:
        h = data["human_review"]
        st.markdown(f"**Human spot-check** of {h['n_rated']} summaries (1 to 5): faithfulness {h['faithful_mean']}, usefulness {h['useful_mean']}.")
    results_path = BENCH / "results.csv"
    if results_path.exists():
        res = pd.read_csv(results_path)
        cases = pd.read_csv(BENCH / "cases.csv")[["id", "description", "why_included"]]
        failed = res[(res["system"] == "agent") & (res["success"] == False)].merge(cases, on="id")  # noqa: E712
        st.markdown("### Where the full agent failed")
        if len(failed):
            st.dataframe(failed[["id", "type", "expect", "description", "why_included"]].assign(description=lambda d: d["description"].str[:110]), hide_index=True, use_container_width=True)
        else:
            st.markdown("No failed cases in this run.")


# ---------- screen 5: about the data and models ----------
def about_page():
    df, index, groups, info, labels, admission = load_assets()
    m, a = info["metrics"], info["admission"]
    page_title("About the data and models")
    st.markdown("### Data")
    st.markdown("Public NEISS 2024 injury notes for adults 65 and over, 57,209 falls. Each note is a short emergency-department narrative written by hospital staff.")
    st.markdown("### Story groups (K-Means, no AI service)")
    st.markdown("Notes are cleaned, turned into TF-IDF word weights, reduced with SVD to 50 dimensions, and grouped with K-Means (k=8).")
    st.markdown(f"- Silhouette score: **{m['silhouette_by_k']['8']:.3f}** (low: groups overlap)\n- Stability across random seeds (ARI): **{m['seed_stability_mean']:.2f}**\n"
                f"- Admission AUC from group alone: **{m['auc_admission_from_group_only']:.2f}** vs age alone **{m['auc_admission_from_age_only']:.2f}**")
    rows = [{"Group": labels[str(g['group'])]["label"], "Notes": g["size"], "Admitted": f"{g['admitted_rate'] * 100:.0f}%"} for g in info["groups"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("### Admission context (logistic regression, no AI service)")
    st.markdown(f"A logistic regression learns which words in the **how it happened** part of a note go with hospital admission. On notes held out from training it scored AUC **{a['auc']:.2f}** "
                + (f"(age, sex, and place alone: {a['auc_age_sex_place_only']:.2f}). " if "auc_age_sex_place_only" in a else "")
                + (f"A version that also saw the diagnosis scored {a['auc_diagnosis_text_not_usable']:.2f}, but it is not used because a person describing a fall does not know the diagnosis yet. " if "auc_diagnosis_text_not_usable" in a else "") +
                "The chart compares predicted and actual admission rates on held-out notes, grouped into ten bands.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 0.8], y=[0, 0.8], mode="lines", name="Perfect match", line=dict(color="#c3d1e6", dash="dash")))
    fig.add_trace(go.Scatter(x=a["calibration_pred"], y=a["calibration_obs"], mode="lines+markers", name="Model", line=dict(color="#12215c"), marker=dict(size=8, color="#e0a030")))
    fig.update_layout(height=320, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="white", plot_bgcolor="white", xaxis_title="Predicted admission rate",
                      yaxis_title="Actual admission rate", legend=dict(orientation="h", y=-0.3), font=dict(family="Inter, sans-serif", color="#14233a"))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("**Limits.** Both methods describe how past notes were worded and how those visits ended. They do not describe a person's risk. "
                "The data covers only people who reached an emergency department, so minor falls are missing, and only 104 notes record a death, too few to model.")


pages = [st.Page(check_page, title="Check a fall", icon="🔎", url_path="check", default=True),
         st.Page(saved_page, title="Saved reviews", icon="📌", url_path="saved"),
         st.Page(how_page, title="How it works", icon="🧭", url_path="how-it-works"),
         st.Page(evaluation_page, title="Evaluation", icon="📊", url_path="evaluation"),
         st.Page(about_page, title="Data and models", icon="🧪", url_path="about")]
try:
    nav = st.navigation(pages, position="top")  # newer Streamlit versions: a menu across the top
except TypeError:
    nav = st.navigation(pages)  # older versions: the sidebar menu
nav.run()
st.markdown(footer(), unsafe_allow_html=True)
