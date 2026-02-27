from __future__ import annotations

from typing import Any


def inject_demo_styles(st: Any) -> None:
    st.markdown(
        """
        <style>
        :root { color-scheme: light !important; }
        .stApp { color-scheme: light !important; }
        [data-testid="stAppViewContainer"] { color-scheme: light !important; }
        :root {
          --teal-deep: #0e9083;
          --teal-medium: #1b9b8f;
          --teal-light: #a0d5d0;
          --teal-pale: #e8f5f3;
          --bg-main: #ffffff;
          --bg-section: #f0f5f4;
          --bg-card: #ffffff;
          --bg-hover: #f8fafa;
          --ink-1: #2c3e3a;
          --ink-2: #5a6b68;
          --ink-light: #ffffff;
          --border-teal: rgba(14, 144, 131, 0.25);
          --border-teal-strong: rgba(14, 144, 131, 0.35);
          --border-light: rgba(0, 0, 0, 0.08);
          --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.08);
          --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.10);
          --shadow-lg: 0 12px 32px rgba(0, 0, 0, 0.12);
          --glow-teal: 0 0 20px rgba(14, 144, 131, 0.20);
          --ok-soft: rgba(14,144,131,.10);
          --warn-soft: rgba(245, 158, 11, .12);
          --danger-soft: rgba(239, 68, 68, .10);
        }
        .stApp {
          background:
            radial-gradient(circle at 88% 8%, rgba(160, 213, 208, .35), transparent 34%),
            radial-gradient(circle at 10% 16%, rgba(14, 144, 131, .08), transparent 32%),
            linear-gradient(180deg, #ffffff 0%, #f8fbfb 55%, #f0f5f4 100%);
          color: var(--ink-1);
        }
        [data-testid="stAppViewContainer"] .main .block-container {
          color: var(--ink-1);
          padding-top: 0.9rem;
          max-width: 1320px;
        }
        [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"],
        [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] p,
        [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] li {
          color: var(--ink-1);
        }
        [data-testid="stAppViewContainer"] .main .stCaption,
        [data-testid="stAppViewContainer"] .main [data-testid="stCaptionContainer"] {
          color: var(--ink-2) !important;
        }
        [data-testid="stHeader"] {
          background: transparent;
        }
        [data-testid="stSidebar"] {
          background:
            radial-gradient(circle at 14% 8%, rgba(160, 213, 208, .18), transparent 36%),
            linear-gradient(180deg, #143a37 0%, #122f2c 55%, #102724 100%);
          border-right: 1px solid rgba(160, 213, 208, .18);
        }
        [data-testid="stSidebar"] .stCaption { color: #d6ece8 !important; }
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span {
          color: #f5fffd !important;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
          color: #f5fffd !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="select"] input {
          color: #f5fffd !important;
          background: rgba(255,255,255,.04) !important;
          border-color: rgba(160,213,208,.22) !important;
        }
        [data-testid="stSidebar"] [data-baseweb="base-input"] > div {
          background: rgba(255,255,255,.04) !important;
          border-color: rgba(160,213,208,.22) !important;
        }
        [role="listbox"] [role="option"] {
          color: var(--ink-1) !important;
          background: #ffffff !important;
        }
        [role="radiogroup"] label {
          background: rgba(255,255,255,.04);
          border: 1px solid rgba(160,213,208,.16);
          border-radius: 10px;
          padding: 6px 8px;
          margin-bottom: 6px;
        }
        [role="radiogroup"] label:has(input:checked) {
          background: rgba(14,144,131,.16);
          border-color: rgba(160,213,208,.35);
          box-shadow: inset 0 0 0 1px rgba(160,213,208,.12);
        }
        .hero {
          background: linear-gradient(135deg, #1b9b8f 0%, #0e9083 100%);
          border:1px solid var(--border-teal-strong);
          border-radius:20px;
          padding:18px 18px;
          box-shadow: var(--shadow-md), var(--glow-teal);
        }
        .hero h1 { margin:0; font-size:1.35rem; color: var(--ink-light) !important; }
        .hero p { margin:.25rem 0 0 0; color:rgba(255,255,255,.92) !important; }
        .pill {
          display:inline-block; padding:5px 10px; border-radius:999px;
          background: linear-gradient(135deg, rgba(14,144,131,.08), rgba(160,213,208,.16));
          color:var(--teal-deep) !important;
          border:1px solid var(--border-teal); font-size:.75rem; font-weight:700;
          margin-right:6px; margin-top:6px;
        }
        .status-badge {
          display:inline-block; padding:6px 10px; border-radius:999px;
          border:1px solid var(--border-light); margin-right:8px; margin-top:8px;
          font-size:.76rem; font-weight:700;
          background: rgba(255,255,255,.96);
          color: var(--ink-1) !important;
          box-shadow: var(--shadow-sm);
        }
        .status-badge.ok { background: var(--ok-soft); border-color: var(--border-teal); color: var(--teal-deep) !important; }
        .status-badge.warn { background: var(--warn-soft); border-color: rgba(245,158,11,.25); color: #92400e !important; }
        .status-badge.bad { background: var(--danger-soft); border-color: rgba(239,68,68,.25); color: #991b1b !important; }
        [data-testid="stMetric"] {
          background: linear-gradient(rgba(255,255,255,.98), rgba(248,250,250,.96));
          border:1px solid var(--border-teal);
          border-radius:16px;
          padding:8px 10px;
          box-shadow: var(--shadow-md);
        }
        [data-testid="stMetric"] * { color: var(--ink-1) !important; }
        [data-testid="stMetricDelta"] { color: var(--ink-2) !important; }
        .small-muted { color:var(--ink-2) !important; font-size:.84rem; }
        .timeline-item {
          border-left:2px solid var(--border-teal-strong);
          padding:8px 0 8px 10px; margin:8px 0;
          background: linear-gradient(135deg, rgba(14,144,131,.035), rgba(160,213,208,.035));
          border-radius: 0 10px 10px 0;
        }
        .focus-note {
          background: linear-gradient(rgba(14,144,131,.06), rgba(160,213,208,.04));
          border: 1px solid var(--border-teal);
          border-radius: 12px;
          padding: 10px 12px;
          color: var(--ink-2) !important;
          font-size: .88rem;
        }
        .panel-note {
          background: #ffffff;
          border: 1px solid var(--border-teal);
          border-radius: 14px;
          padding: 10px 12px;
          box-shadow: var(--shadow-sm);
        }
        .guide-card {
          background: linear-gradient(rgba(255,255,255,.98), rgba(248,250,250,.96));
          border: 1px solid var(--border-teal);
          border-radius: 16px;
          padding: 12px 14px;
          box-shadow: var(--shadow-md), var(--glow-teal);
        }
        .guide-title {
          color: var(--teal-deep) !important;
          font-weight: 700;
          margin-bottom: 4px;
        }
        [data-testid="stTabs"] [role="tablist"] {
          gap: 8px;
          border-bottom: 1px solid var(--border-light);
          margin-bottom: .25rem;
        }
        [data-testid="stTabs"] [role="tab"] {
          border-radius: 10px 10px 0 0;
          padding: .45rem .8rem;
          color: var(--ink-2) !important;
          background: transparent;
          border: 1px solid transparent;
        }
        [data-testid="stTabs"] [aria-selected="true"] {
          color: var(--teal-deep) !important;
          background: rgba(14,144,131,.06) !important;
          border-color: var(--border-teal) !important;
        }
        .stButton > button {
          border-radius: 12px;
          border: 1px solid rgba(14,144,131,.18);
          background: #ffffff;
          color: var(--teal-deep) !important;
          box-shadow: var(--shadow-sm);
          font-weight: 600;
          transition: all 120ms ease;
        }
        .stButton > button:hover {
          background: var(--teal-pale);
          border-color: var(--teal-deep);
          transform: translateY(-1px);
          box-shadow: var(--shadow-md);
        }
        .stButton > button[kind="primary"] {
          background: linear-gradient(135deg, #0e9083 0%, #1b9b8f 100%);
          color: #ffffff !important;
          border: none;
          box-shadow: var(--shadow-md), var(--glow-teal);
        }
        .stButton > button[kind="primary"]:hover {
          transform: translateY(-2px);
          box-shadow: var(--shadow-lg), var(--glow-teal);
        }
        [data-testid="stExpander"] {
          background: rgba(255,255,255,.92);
          border: 1px solid var(--border-teal);
          border-radius: 14px;
          box-shadow: var(--shadow-sm);
        }
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
          color: var(--ink-1);
        }
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] li,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] span,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] label {
          color: var(--ink-1) !important;
        }
        [data-testid="stVerticalBlock"] [data-testid="stContainer"] {
          border-radius: 14px;
        }
        [data-testid="stMarkdownContainer"] a {
          color: var(--teal-deep) !important;
        }
        .stAlert {
          border-radius: 14px;
          border: 1px solid var(--border-teal);
          box-shadow: var(--shadow-sm);
        }
        [data-testid="stDataFrame"] {
          border-radius: 14px;
          border: 1px solid var(--border-light);
          overflow: hidden;
          box-shadow: var(--shadow-sm);
          background: #fff;
        }
        .vega-embed, .vega-embed > div, .vega-embed canvas, .vega-embed svg {
          background: #ffffff !important;
          border-radius: 12px !important;
        }
        .vega-embed text {
          fill: #2c3e3a !important;
        }
        [data-testid="stHorizontalBlock"] > div:has(> div > [data-testid="stMetric"]) {
          align-self: stretch;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
