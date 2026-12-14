import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


# =============================================================================
# PAGE + MODEL CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="ScamSense | Job Posting Checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = next(
    (
        folder for folder in (
            os.path.join(APP_DIR, "scamsense_stack_export"),
            APP_DIR,
        )
        if os.path.exists(os.path.join(folder, "scamsense_stack_b.joblib"))
    ),
    None,
)
VARIANT = "stack_b"

# --- Design tokens + global styling (copied from the ScamSense mockup) --------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #153975;        /* primary buttons, logo, dark chart bars */
        --navy-hover: #102c5c;
        --blue: #2b57a0;        /* icons, lighter chart bars */
        --ink: #102950;         /* headings and strong text */
        --body: #4a5b78;        /* body copy */
        --muted: #6b7c97;       /* captions and subtitles */
        --line: #e6eef8;        /* card borders */
        --line-soft: #ecf2f9;   /* header rule */
        --tint: #f5f8fd;        /* input / metric / empty-state fill */
        --tint-icon: #e5efff;   /* icon squares */
        --tab-active: #eaf2ff;
    }

    html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-icons):not(code):not(pre):not(svg):not(svg *) {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
    }
    html, body, .stApp, [data-testid="stAppViewContainer"], section.main { overflow-x: hidden; }
    .stApp { background: #ffffff; color: var(--body); }
    [data-testid="stHeader"] { background: transparent; }
    .stAppDeployButton { display: none; }
    [data-testid="stMainBlockContainer"], .block-container {
        max-width: 1180px; padding: 0 2rem 3rem !important;
    }

    /* ---------- Top bar ---------- */
    .brand-bar { position: relative; display: flex; align-items: center; gap: 10px; padding: 14px 0 13px; }
    .brand-bar::after {
        content: ""; position: absolute; left: 50%; bottom: 0; width: 100vw;
        transform: translateX(-50%); border-bottom: 1px solid var(--line-soft);
    }
    .brand-mark {
        width: 32px; height: 32px; border-radius: 9px; background: var(--navy); color: #fff;
        display: flex; align-items: center; justify-content: center;
    }
    .brand-name { font-weight: 700; font-size: 1rem; color: var(--ink); letter-spacing: -.01em; }

    /* ---------- Hero ---------- */
    .hero-title {
        font-size: clamp(2rem, 4vw, 2.6rem); line-height: 1.12; font-weight: 800;
        letter-spacing: -.035em; text-align: center; color: var(--ink); margin: 40px 0 12px;
    }
    .hero-subtitle {
        text-align: center; color: var(--muted); font-size: .92rem; line-height: 1.65;
        max-width: 640px; margin: 0 auto 30px;
    }

    /* ---------- Cards ---------- */
    .st-key-panel_left, .st-key-panel_right, .st-key-chart_card {
        background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 22px 24px 24px;
    }
    .st-key-chart_card { padding: 18px 22px 14px; border-radius: 10px; }
    [data-testid="stHorizontalBlock"]:has(.st-key-panel_left) { align-items: stretch; }
    [data-testid="stHorizontalBlock"]:has(.st-key-panel_left) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] { height: 100%; }
    .st-key-panel_left, .st-key-panel_right { height: 100%; }

    .panel-heading { font-size: 1.05rem; font-weight: 700; color: var(--ink); letter-spacing: -.01em; margin-bottom: 3px; }
    .panel-caption { color: var(--muted); font-size: .78rem; margin-bottom: 14px; }

    /* ---------- Input mode switch (looks like tabs) ---------- */
    .st-key-tabbar { border-bottom: 1px solid var(--line); gap: 6px !important; margin-bottom: 4px; }
    .st-key-tabbar button {
        background: transparent !important; border: 0 !important; border-bottom: 2px solid transparent !important;
        border-radius: 7px 7px 0 0 !important; min-height: 38px !important; padding: 0 14px !important;
        margin-bottom: -1px; color: #3d4f6e !important; box-shadow: none !important;
    }
    .st-key-tabbar button p { font-size: .78rem !important; font-weight: 600 !important; }
    .st-key-tabbar button:hover { background: #f1f6fd !important; }
    .st-key-tab_paste_on button, .st-key-tab_fields_on button {
        background: var(--tab-active) !important; border-bottom-color: var(--blue) !important; color: var(--ink) !important;
    }

    /* ---------- Expander ---------- */
    [data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 10px !important; background: #fff; }
    [data-testid="stExpander"] summary { background: var(--tint); border-radius: 10px; }
    [data-testid="stExpander"] summary p { font-weight: 600; color: var(--ink); }

    /* ---------- Inputs ---------- */
    [data-testid="stWidgetLabel"] p { font-size: .76rem; font-weight: 700; color: var(--ink); }
    [data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="base-input"] {
        background: var(--tint) !important; border-color: #e1e9f5 !important; border-radius: 8px !important;
    }
    .stTextArea textarea, .stTextInput input { background: var(--tint) !important; font-size: .8rem; color: var(--ink); }
    .stTextArea textarea::placeholder, .stTextInput input::placeholder { color: #8d9db5; opacity: 1; }
    [data-baseweb="textarea"]:focus-within, [data-baseweb="input"]:focus-within { border-color: var(--navy) !important; }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: .74rem; color: var(--muted); }

    /* ---------- Buttons ---------- */
    .stButton button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: var(--navy); color: #fff; border: 1px solid var(--navy);
        border-radius: 7px; font-weight: 600; font-size: .82rem; min-height: 42px;
    }
    .stButton button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
        background: var(--navy-hover); border-color: var(--navy-hover); color: #fff;
    }
    .stButton button[kind="secondary"], button[data-testid="stBaseButton-secondary"], .stDownloadButton button {
        background: #fff; color: var(--ink); border: 1px solid #dfe7f3;
        border-radius: 7px; font-weight: 600; font-size: .82rem; min-height: 42px;
    }
    .stButton button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover, .stDownloadButton button:hover {
        border-color: var(--navy); color: var(--navy);
    }

    /* ---------- Empty result state ---------- */
    .result-empty {
        min-height: 330px; display: flex; flex-direction: column; align-items: center; justify-content: center;
        text-align: center; padding: 28px 22px; background: var(--tint); border: 1px solid var(--line); border-radius: 10px;
    }
    .result-empty.tall { min-height: 560px; }
    .ring-outer { width: 98px; height: 98px; border-radius: 50%; border: 1px solid #e3ecf9; display: flex; align-items: center; justify-content: center; margin-bottom: 18px; }
    .ring-inner { width: 78px; height: 78px; border-radius: 50%; border: 1px solid #dce7f8; display: flex; align-items: center; justify-content: center; }
    .result-icon {
        width: 50px; height: 50px; border-radius: 13px; background: var(--tint-icon); color: var(--navy);
        display: flex; align-items: center; justify-content: center;
    }
    .result-title { font-size: 1.1rem; font-weight: 700; color: var(--ink); letter-spacing: -.01em; margin-bottom: 7px; }
    .result-copy { max-width: 300px; font-size: .8rem; line-height: 1.65; color: var(--body); }
    .result-copy b { color: var(--ink); }

    /* ---------- Result states ---------- */
    .result-box { border-radius: 10px; padding: 15px 16px; margin: 2px 0 14px; border: 1px solid transparent; }
    .risk-high { background: #fff1f1; border-color: #fecaca; }
    .risk-medium { background: #fff8e8; border-color: #f6dfa8; }
    .risk-low { background: #eaf8f2; border-color: #bce8d5; }
    .risk-title { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 1.08rem; margin-bottom: 4px; }
    .risk-high .risk-title { color: #b42318; }
    .risk-medium .risk-title { color: #8a5a00; }
    .risk-low .risk-title { color: #11704a; }
    .risk-copy { color: var(--body); font-size: .84rem; line-height: 1.5; }
    .meter { margin: 6px 0 16px; }
    .meter-head { display: flex; justify-content: space-between; align-items: baseline; font-size: .76rem; color: var(--muted); font-weight: 600; margin-bottom: 7px; }
    .meter-head b { font-size: 1.7rem; color: var(--ink); font-weight: 800; letter-spacing: -.02em; }
    .meter-track { position: relative; height: 10px; border-radius: 99px; background: #e6edf7; }
    .meter-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 99px; }
    .meter-tick { position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--ink); border-radius: 2px; }
    .meter-foot { position: relative; height: 1.1rem; font-size: .68rem; color: #94a3b8; margin-top: 8px; }
    .meter-foot span { position: absolute; top: 0; white-space: nowrap; }
    .meter-foot .lo { left: 0; }
    .meter-foot .hi { right: 0; }
    .meter-foot .thr { color: var(--ink); font-weight: 600; }
    .mini-stat { background: var(--tint); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
    .mini-stat-label { color: var(--muted); font-size: .72rem; font-weight: 500; }
    .mini-stat-value { color: var(--ink); font-size: 1.1rem; font-weight: 800; }

    /* ---------- Sections ---------- */
    hr { border-color: var(--line-soft); margin: 2rem 0 1.5rem; }
    .section-title { font-weight: 800; font-size: 1.4rem; color: var(--ink); letter-spacing: -.025em; margin: 0 0 6px; }
    .section-subtitle { color: var(--muted); font-size: .8rem; line-height: 1.6; margin-bottom: 16px; }
    .feature-card { background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px 18px; height: 100%; }
    .feature-icon {
        width: 30px; height: 30px; border-radius: 8px; background: var(--tint-icon); color: var(--blue);
        display: flex; align-items: center; justify-content: center; margin-bottom: 12px;
    }
    .feature-title { font-weight: 700; font-size: .88rem; color: var(--ink); margin-bottom: 5px; }
    .feature-copy { color: var(--muted); font-size: .76rem; line-height: 1.6; }

    .metric-card { background: var(--tint); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px 13px; }
    .metric-label { display: flex; align-items: center; gap: 5px; color: var(--muted); font-size: .74rem; font-weight: 500; }
    .metric-label svg { color: #8d9db5; }
    .metric-value { color: var(--ink); font-size: 1.85rem; font-weight: 800; letter-spacing: -.025em; margin-top: 3px; line-height: 1.2; }

    /* ---------- Bar chart (plain HTML/CSS, no extra libraries) ---------- */
    .perf-chart { padding: 8px 4px 0 0; }
    .perf-plot { position: relative; height: 250px; margin-left: 44px; border-bottom: 1px solid #dbe6f5; }
    .perf-grid { position: absolute; left: 0; right: 0; border-top: 1px solid #f1f6fa; }
    .perf-grid span { position: absolute; left: -44px; top: -8px; width: 36px; text-align: right; font-size: .66rem; color: #94a3b8; }
    .perf-bars { position: absolute; inset: 0; display: grid; }
    .perf-slot { display: flex; align-items: flex-end; justify-content: center; height: 100%; }
    .perf-bar { width: 38%; border-radius: 2px 2px 0 0; transition: filter .15s; }
    .perf-bar:hover { filter: brightness(1.15); }
    .perf-bar.dark { background: #153975; }
    .perf-bar.mid { background: #2b57a0; }
    .perf-labels { display: grid; margin: 9px 0 6px 44px; text-align: center; font-size: .74rem; color: var(--body); }

    .disclaimer {
        background: var(--tint); border: 1px solid var(--line); border-radius: 10px;
        padding: 12px 16px; color: var(--body); font-size: .76rem; line-height: 1.6; margin-top: 18px;
    }
    .disclaimer b { color: var(--ink); }

    @media (max-width: 800px) {
        [data-testid="stMainBlockContainer"], .block-container { padding: 0 1rem 2rem !important; }
        .hero-title { font-size: 1.9rem; margin-top: 26px; }
        .st-key-panel_left, .st-key-panel_right { padding: 18px 16px 20px; }
        .result-empty, .result-empty.tall { min-height: 280px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Inline SVG line icons (same style as the mockup) -------------------------
_SHIELD = '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
_ICON_PATHS = {
    "shield": _SHIELD,
    "shield-check": _SHIELD + '<path d="m9 12 2 2 4-4"/>',
    "shield-alert": _SHIELD + '<path d="M12 8v4"/><path d="M12 16h.01"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "layers": '<path d="M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "flag": '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" x2="4" y1="22" y2="15"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "circle-check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
}


def icon(name, size=18, stroke=2):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="{size}" height="{size}" '
        f'fill="none" stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{_ICON_PATHS[name]}</svg>'
    )


@st.cache_resource(show_spinner="Loading the ScamSense model...")
def load_model():
    if MODEL_DIR is None:
        return None, None, None
    if MODEL_DIR not in sys.path:
        sys.path.insert(0, MODEL_DIR)
    import scamsense_stack as sst
    loaded_model, metadata = sst.load(MODEL_DIR, VARIANT)
    return sst, loaded_model, metadata


sst, model, meta = load_model()
if model is None:
    st.error(
        "Model files not found. Place the `scamsense_stack_export` folder "
        "(containing `scamsense_stack_b.joblib` and `scamsense_stack.py`) "
        "beside this app file, then reload."
    )
    st.stop()

THRESHOLD = float(meta["threshold"])
TEST_METRICS = meta.get("test_metrics", {})

try:
    import sklearn
    if sklearn.__version__ != meta.get("sklearn_version"):
        st.warning(
            f"Version notice: this model was trained with scikit-learn "
            f"{meta.get('sklearn_version')}, while this app uses {sklearn.__version__}."
        )
except Exception:
    pass


# =============================================================================
# ORIGINAL SCAMSENSE PARSING + EXPLANATION LOGIC
# =============================================================================
HEADINGS = {
    "company_profile": r"(about (us|the company|our company)|company (profile|overview|description)|who we are)",
    "requirements": r"(requirements?|qualifications?|what you('| wi)?ll need|what we('re| are) looking for|skills required|who you are)",
    "benefits": r"(benefits?|perks|what we offer|we offer|compensation( and benefits)?)",
    "description": r"(job description|responsibilit(y|ies)|duties|the role|about the (job|role|position)|what you('| wi)?ll do|overview)",
}
HEAD_RE = {
    key: re.compile(rf"^\s*[#*\-\u2022]*\s*{pattern}\s*[:\-]?\s*$", re.I)
    for key, pattern in HEADINGS.items()
}

FLAGS = [
    ("Asks you to pay money (fee, deposit, starter kit, visa, training)",
     r"\b(registration|processing|application|onboarding|activation|visa|starter kit)\s+(fee|deposit|payment)s?\b|"
     r"\bpay (a|an|the)\s+(small |one-time |refundable |initial )?(registration |processing |training |application |onboarding |visa )?(fee|deposit)\b|"
     r"\b(purchase|buy) your own (equipment|laptop|kit|software)|\bdeposit (a small|an initial) amount", True),
    ("Mentions risky payment methods (wire, gift cards, cashier's check)",
     r"(western union|moneygram)[^.]{0,40}(send|transfer|pay|wire|payment)|(send|pay|wire|transfer)[^.]{0,40}(western union|moneygram)|"
     r"(buy|purchase|send)[^.]{0,30}gift ?cards?|gift ?card (numbers?|codes?)|cashier'?s check|wire (the rest|the money|us|back)|"
     r"keep \d+% and (send|wire)|(send|pay|deposit|transfer)[^.]{0,30}(gcash|paymaya|bitcoin|crypto)", True),
    ("Asks for bank, identity, or personal details early",
     r"\b(send|provide|share|submit|give|email)\s+(us\s+)?(your|a|the)?\s*(bank (account|details|login|information)|ssn|social security( number)?|"
     r"credit card (number|details|info)|copy of your (id|passport)|passport (number|copy))", True),
    ("Moves the conversation to a messaging app (Telegram, WhatsApp, WeChat)",
     r"telegram|whatsapp|wechat|viber", False),
    ("Promises unusually high pay or guaranteed income",
     r"(\$|\u20b1|php|usd)\s?\d[\d,]*\s*(per|a|/|each)\s*(day|daily|week|weekly)|no experience (needed|required|necessary)|guaranteed income|easy money", False),
    ("Creates urgency or pressure to act quickly",
     r"urgent(ly)? hiring|immediate(ly)? (hiring|start)|limited (slots?|spots?|seats?|openings?)|"
     r"(slots?|spots?|seats?|openings?) (are |is )?(very |extremely )?limited|act (now|fast)|today only", False),
    ("Uses a free personal email address",
     r"@(gmail|yahoo|hotmail|outlook)\.com|via (gmail|yahoo|hotmail)|contact .{0,20}gmail", False),
    ("Involves cryptocurrency or digital wallets for pay, deposits, or withdrawals (USDT, USDC, Bitcoin)",
     r"\b(usdt|usdc|tether|bitcoin|btc|ethereum|stablecoins?|crypto(currency)?|digital wallets?)\b[^.]{0,60}\b(wallets?|withdraw(al)?s?|settle(ment)?s?|payouts?|payments?|deposits?|transfers?|paid|salary|commission)\b|"
     r"\b(withdraw(al)?s?|settle(ment)?s?|payouts?|paid|pay|salary|commission)\b[^.]{0,60}\b(usdt|usdc|tether|bitcoin|btc|ethereum|stablecoins?|crypto(currency)?)\b", False),
    ("Offers a 'training account', login credentials, or 'paid trial session' instead of a normal hiring process",
     r"\b(training|trial|task|work|demo) accounts?\b|\baccount credentials\b|\blogin credentials\b|\b(paid|free) (trial|test) (session|task|period)\b|\btrial (session|task)\b", False),
]
NEGATION = re.compile(r"\b(no|without|never|free of)\b[^.]{0,25}\b(fees?|deposits?|payments?)\b")


def parse_posting(text):
    lines = [line.rstrip() for line in text.replace("\r", "").split("\n")]
    fields = {key: [] for key in ["title", "company_profile", "description", "requirements", "benefits"]}
    nonempty = [line for line in lines if line.strip()]
    start = 0
    if len(nonempty) > 1 and len(nonempty[0]) <= 100 and not any(
        regex.match(nonempty[0]) for regex in HEAD_RE.values()
    ):
        fields["title"].append(nonempty[0].strip())
        start = lines.index(nonempty[0]) + 1
    current, found = "description", 0
    for line in lines[start:]:
        heading = next((key for key, regex in HEAD_RE.items() if regex.match(line)), None)
        if heading:
            current = heading
            found += 1
        elif line.strip():
            fields[current].append(line.strip())
    return {key: " ".join(value) for key, value in fields.items()}, found


def red_flags(text):
    cleaned = NEGATION.sub(" ", text.lower())
    return [(label, strong) for label, pattern, strong in FLAGS if re.search(pattern, cleaned)]


def top_terms(fields, k=6):
    try:
        frame = pd.DataFrame([fields])
        frame = sst._ensure_columns(frame)
        cleaned = sst._clean_series(frame)
        matrix = model.tfidf.transform(cleaned)
        contributions = matrix.multiply(model.text_model.coef_.ravel()).tocsr()
        names = np.array(model.tfidf.get_feature_names_out())
        row = contributions.getrow(0)
        indices, values = row.indices, row.data
        order = np.argsort(-values)[:k]
        return [names[indices[i]] for i in order if values[i] > 0]
    except Exception:
        return []


def word_count(fields):
    return sum(len(value.split()) for value in fields.values())


def clear_inputs():
    for key in ["paste_text", "f_title", "f_company", "f_desc", "f_req", "f_ben"]:
        st.session_state[key] = ""
    st.session_state.pop("analysis_result", None)


def analyze_posting(fields, source, headings_found=0):
    result = sst.predict(**fields, model_dir=MODEL_DIR, variant=VARIANT)
    score = float(result["score"])
    flagged = result["label"] == "fraudulent"
    all_text = " ".join(fields.values())
    flags = red_flags(all_text)
    strong_flags = any(is_strong for _, is_strong in flags)
    weak_count = sum(1 for _, is_strong in flags if not is_strong)

    if flagged and (score >= 0.5 or strong_flags):
        verdict = "Likely fraudulent"
        message = "High risk. Do not pay money or share sensitive personal information."
        level = "high"
    elif flagged and score >= 0.3:
        verdict = "Possibly fraudulent"
        message = "This posting looks suspicious. Verify the employer independently before applying."
        level = "medium"
    elif flagged:
        verdict = "Unclear — verify first"
        message = "The model score is near its alert level. Check the employer carefully before proceeding."
        level = "medium"
    elif strong_flags:
        verdict = "Suspicious warning signs"
        message = "The model score is below its alert level, but the text contains a serious warning sign."
        level = "high"
    elif weak_count >= 3:
        verdict = "Suspicious warning signs"
        message = ("The model score is below its alert level, but the text shows several warning signs that are "
                   "typical of job scams. Do not share personal or payment details until you verify the employer.")
        level = "high"
    elif weak_count == 2:
        verdict = "Unclear — verify first"
        message = "The model score is below its alert level, but two warning signs were found. Check the employer carefully before applying."
        level = "medium"
    elif weak_count == 1:
        verdict = "Likely legitimate"
        message = "The model found no strong signs of fraud, but one warning sign was detected (listed below). Verify the employer before applying."
        level = "low"
    else:
        verdict = "Likely legitimate"
        message = "No strong warning signs were identified. Still verify the employer before applying."
        level = "low"

    return {
        "fields": fields,
        "source": source,
        "headings_found": headings_found,
        "score": score,
        "flagged": flagged,
        "flags": flags,
        "strong_flags": strong_flags,
        "verdict": verdict,
        "message": message,
        "level": level,
        "terms": top_terms(fields) if flagged else [],
        "words": word_count(fields),
        "checked_at": datetime.now().strftime("%b %d, %Y • %I:%M %p"),
    }


def make_gauge(score, level="medium"):
    if not PLOTLY_AVAILABLE:
        return None
    color = LEVEL_COLORS.get(level, "#e0a100")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat": ".2f", "font": {"size": 38, "color": "#0f1f3d"}},
        title={"text": "Fraud-risk score (0 to 1)", "font": {"size": 15, "color": "#64748b"}},
        gauge={
            "axis": {"range": [0, 1], "tickformat": ".1f", "tickcolor": "#94a3b8"},
            "bar": {"color": color, "thickness": .23},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, THRESHOLD], "color": "#e5f5ef"},
                {"range": [THRESHOLD, 1], "color": "#fff0ed"},
            ],
            "threshold": {
                "line": {"color": "#334155", "width": 3},
                "thickness": .8,
                "value": THRESHOLD,
            },
        },
    ))
    fig.update_layout(
        height=250, margin=dict(l=15, r=15, t=50, b=8),
        paper_bgcolor="rgba(0,0,0,0)", font={"family": "Inter"},
    )
    return fig


LEVEL_COLORS = {"high": "#d64545", "medium": "#e0a100", "low": "#2f9e6b"}


def meter_html(score, level="medium"):
    """Styled risk meter, used when Plotly is not installed."""
    pct = min(max(score, 0), 1) * 100
    color = LEVEL_COLORS.get(level, "#e0a100")
    tpos = THRESHOLD * 100
    # Anchor the label to the tick on the side with more room, so it never touches the 0 or 1 labels
    if tpos <= 60:
        thr_style = f"left:{tpos:.1f}%;padding-left:10px"
    else:
        thr_style = f"left:{tpos:.1f}%;transform:translateX(-100%);padding-right:10px"
    return (
        f'<div class="meter"><div class="meter-head"><span>Fraud-risk score (0 to 1)</span><b>{score:.2f}</b></div>'
        f'<div class="meter-track"><div class="meter-fill" style="width:{pct:.1f}%;background:{color}"></div>'
        f'<div class="meter-tick" style="left:{tpos:.1f}%" title="Alert threshold"></div></div>'
        f'<div class="meter-foot"><span class="lo">0</span>'
        f'<span class="thr" style="{thr_style}">Alert threshold {THRESHOLD:.2f}</span>'
        f'<span class="hi">1</span></div></div>'
    )


def performance_chart_html(values):
    """Four-bar metric chart (navy / blue bars, 0-100% axis) drawn with plain HTML/CSS."""
    n = len(values)
    grid = "".join(
        f'<div class="perf-grid" style="top:{100 - tick}%"><span>{tick}%</span></div>'
        for tick in (100, 75, 50, 25, 0)
    )
    bars = "".join(
        f'<div class="perf-slot"><div class="perf-bar {"dark" if i % 2 == 0 else "mid"}" '
        f'style="height:{min(max(v, 0), 1) * 100:.1f}%" title="{name}: {v:.1%}"></div></div>'
        for i, (name, v) in enumerate(values.items())
    )
    labels = "".join(f"<div>{name}</div>" for name in values)
    return (
        f'<div class="perf-chart"><div class="perf-plot">{grid}'
        f'<div class="perf-bars" style="grid-template-columns:repeat({n},1fr)">{bars}</div></div>'
        f'<div class="perf-labels" style="grid-template-columns:repeat({n},1fr)">{labels}</div></div>'
    )


# =============================================================================
# HEADER
# =============================================================================
st.markdown(
    f'<div class="brand-bar"><div class="brand-mark">{icon("shield-check", 18, 1.8)}</div>'
    f'<div class="brand-name">ScamSense</div></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="hero-title">Check a job posting before you apply.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Paste a complete job advertisement or enter its details. '
    'ScamSense analyzes the wording and structure to identify potential job-scam warning signs.</div>',
    unsafe_allow_html=True,
)


# =============================================================================
# MAIN EXPERIENCE: INPUT LEFT, LIVE RESULT RIGHT
# =============================================================================
if "input_mode" not in st.session_state:
    st.session_state["input_mode"] = "paste"


def set_mode(value):
    st.session_state["input_mode"] = value


left, right = st.columns([1, 1], gap="medium")

with left:
    with st.container(key="panel_left"):
        st.markdown('<div class="panel-heading">Analyze a job posting</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">Choose how you want to provide the job information.</div>', unsafe_allow_html=True)

        fields_mode = st.session_state["input_mode"] == "fields"
        with st.container(horizontal=True, key="tabbar"):
            st.button(
                "Paste full post", icon=":material/content_paste:", on_click=set_mode, args=("paste",),
                key="tab_paste_off" if fields_mode else "tab_paste_on",
            )
            st.button(
                "Enter posting fields", icon=":material/edit_note:", on_click=set_mode, args=("fields",),
                key="tab_fields_on" if fields_mode else "tab_fields_off",
            )

        if not fields_mode:
            st.text_area(
                "Full job posting",
                key="paste_text",
                height=280,
                placeholder=(
                    "Example:\nCustomer Support Representative\n\n"
                    "About the company\n...\n\n"
                    "Job description\n...\n\n"
                    "Requirements\n...\n\n"
                    "Benefits\n..."
                ),
                label_visibility="collapsed",
            )
            st.caption("ScamSense will try to separate the title, company profile, description, requirements, and benefits using section headings.")
        else:
            st.text_input("Job title", key="f_title", placeholder="e.g., Customer Support Representative")
            st.text_area("Company profile", key="f_company", height=68, placeholder='Paste the "About the company" section.')
            st.text_area("Job description", key="f_desc", height=90, placeholder="Paste the role overview and day-to-day responsibilities.")
            req_col, ben_col = st.columns(2, gap="small")
            with req_col:
                st.text_area("Requirements", key="f_req", height=68, placeholder="Paste qualifications and experience.")
            with ben_col:
                st.text_area("Benefits", key="f_ben", height=68, placeholder="Paste pay, perks, and other benefits.")
            st.caption("Leave any field blank if that information isn't included in the posting.")

        action1, action2 = st.columns([2.2, 1], gap="small")
        with action1:
            check_clicked = st.button("Scan job posting", type="primary", icon=":material/shield:", width="stretch")
        with action2:
            st.button("Clear", on_click=clear_inputs, width="stretch")

        if check_clicked:
            if fields_mode:
                typed = {
                    "title": st.session_state.get("f_title", "").strip(),
                    "company_profile": st.session_state.get("f_company", "").strip(),
                    "description": st.session_state.get("f_desc", "").strip(),
                    "requirements": st.session_state.get("f_req", "").strip(),
                    "benefits": st.session_state.get("f_ben", "").strip(),
                }
                fields_to_check, source, found = (typed, "fields", 5) if any(typed.values()) else (None, None, 0)
                empty_message = "Enter at least one posting field first."
            else:
                pasted = st.session_state.get("paste_text", "").strip()
                if pasted:
                    fields_to_check, found = parse_posting(pasted)
                    source = "pasted"
                else:
                    fields_to_check, source, found = None, None, 0
                empty_message = "Paste a job posting first."

            if fields_to_check is None:
                st.session_state.pop("analysis_result", None)
                st.warning(empty_message)
            else:
                with st.spinner("Analyzing the job posting..."):
                    st.session_state["analysis_result"] = analyze_posting(fields_to_check, source, found)

with right:
    with st.container(key="panel_right"):
        st.markdown('<div class="panel-heading">ScamSense detection results</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">Your risk assessment will appear here after scanning.</div>', unsafe_allow_html=True)

        analysis = st.session_state.get("analysis_result")
        if not analysis:
            if fields_mode:
                hint = "Fill in the posting fields and select <b>Scan job posting</b>. The model's risk score and detection details will show here."
            else:
                hint = "Add a job posting on the left and select <b>Scan job posting</b>. The model's risk score and detection details will show here."
            st.markdown(
                f'<div class="result-empty{" tall" if fields_mode else ""}">'
                f'<div class="ring-outer"><div class="ring-inner"><div class="result-icon">{icon("shield-check", 24, 1.8)}</div></div></div>'
                f'<div class="result-title">Ready to check a job?</div><div class="result-copy">{hint}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            level_class = {"high": "risk-high", "medium": "risk-medium", "low": "risk-low"}[analysis["level"]]
            level_icon = {"high": "shield-alert", "medium": "alert", "low": "circle-check"}[analysis["level"]]
            st.markdown(
                f'<div class="result-box {level_class}">'
                f'<div class="risk-title">{icon(level_icon, 20)} {analysis["verdict"]}</div>'
                f'<div class="risk-copy">{analysis["message"]}</div></div>',
                unsafe_allow_html=True,
            )

            if PLOTLY_AVAILABLE:
                st.plotly_chart(make_gauge(analysis["score"], analysis["level"]), width="stretch", config={"displayModeBar": False})
            else:
                st.markdown(meter_html(analysis["score"], analysis["level"]), unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3, gap="small")
            with m1:
                st.markdown(f'<div class="mini-stat"><div class="mini-stat-label">Risk score</div><div class="mini-stat-value">{analysis["score"]:.2f}</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="mini-stat"><div class="mini-stat-label">Alert threshold</div><div class="mini-stat-value">{THRESHOLD:.2f}</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="mini-stat"><div class="mini-stat-label">Words analyzed</div><div class="mini-stat-value">{analysis["words"]:,}</div></div>', unsafe_allow_html=True)

            st.caption("The score is the model's vote share, not a guaranteed probability. It should be treated as a risk indicator.")
            with st.expander("View detection details", expanded=True):
                st.markdown("**Warning signs found in the text**")
                if analysis["flags"]:
                    for label, is_strong in analysis["flags"]:
                        st.markdown(f"- {'🚩 ' if is_strong else ''}{label}")
                else:
                    st.success("No listed keyword warning signs were detected.")

                if analysis["terms"]:
                    st.markdown("**Words that contributed to the text-model score**")
                    st.write(", ".join(f"`{term}`" for term in analysis["terms"]))

                if analysis["source"] == "pasted" and analysis["headings_found"] == 0:
                    st.info("No recognizable section headings were found. The pasted text was read mainly as one description. For a more complete structural analysis, try the Enter posting fields option.")

            st.caption(f"Checked: {analysis['checked_at']}")

            report = pd.DataFrame([{
                "checked_at": analysis["checked_at"],
                "verdict": analysis["verdict"],
                "fraud_risk_score": analysis["score"],
                "alert_threshold": THRESHOLD,
                "word_count": analysis["words"],
                "warning_signs": "; ".join(label for label, _ in analysis["flags"]),
                **analysis["fields"],
            }])
            st.download_button(
                "Download scan report (CSV)",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="scamsense_scan_report.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )


# =============================================================================
# ABOUT / MODEL INFORMATION
# =============================================================================
st.markdown("---")
st.markdown('<div class="section-title">About ScamSense</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">ScamSense is a machine-learning-based job-posting screening tool. '
    'It helps job seekers notice suspicious patterns before sharing information or accepting an offer.</div>',
    unsafe_allow_html=True,
)

feature_cols = st.columns(3, gap="medium")
features = [
    ("search", "Text pattern analysis", "TF-IDF and logistic regression analyze the language used in a job advertisement and identify wording patterns associated with fraudulent postings."),
    ("layers", "Hybrid classification", "A random forest combines text-based signals with structural details such as missing fields, text lengths, links, email addresses, and money-related amounts."),
    ("flag", "Warning-sign checks", "Additional keyword checks look for requests involving upfront payments, risky transfers, personal information, messaging apps, unusually high pay, and urgency."),
]
for col, (symbol, heading, description) in zip(feature_cols, features):
    with col:
        st.markdown(
            f'<div class="feature-card"><div class="feature-icon">{icon(symbol, 16)}</div>'
            f'<div class="feature-title">{heading}</div><div class="feature-copy">{description}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
st.markdown('<div class="section-title">Model performance</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">The following metrics come from the model evaluation data saved with the trained model. '
    'They describe test-set performance, not the accuracy of the individual posting being checked.</div>',
    unsafe_allow_html=True,
)

if TEST_METRICS:
    metric_specs = [
        ("accuracy", "Accuracy", "Overall correct classifications"),
        ("precision", "Precision", "How often scam alerts were correct"),
        ("recall", "Recall", "How many fraudulent postings were caught"),
        ("f1", "F1-score", "Balance between precision and recall"),
    ]
    metric_cols = st.columns(4, gap="small")
    for col, (key, label, note) in zip(metric_cols, metric_specs):
        value = TEST_METRICS.get(key)
        shown = f"{float(value):.1%}" if value is not None else "N/A"
        with col:
            st.markdown(
                f'<div class="metric-card" title="{note}"><div class="metric-label">{label} {icon("info", 13)}</div>'
                f'<div class="metric-value">{shown}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    chart_values = {label: float(TEST_METRICS[key]) for key, label, _ in metric_specs if key in TEST_METRICS}
    if chart_values:
        with st.container(key="chart_card"):
            st.markdown(performance_chart_html(chart_values), unsafe_allow_html=True)
else:
    st.info("Evaluation metrics were not included in the model metadata.")

st.markdown(
    f"""
    <div class="disclaimer">
      <b>Important:</b> ScamSense is a screening aid, not proof that a job or employer is genuine.
      The model can miss fraudulent postings or flag legitimate ones. Always verify the company through
      independently found official contact details. The model's alert threshold is <b>{THRESHOLD:.3f}</b>.
    </div>
    """,
    unsafe_allow_html=True,
)