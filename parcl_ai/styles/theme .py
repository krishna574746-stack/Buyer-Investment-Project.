DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root & Base ─────────────────────────────── */
:root {
  --bg:        #06060f;
  --bg2:       #0d0d1a;
  --surface:   rgba(255,255,255,0.04);
  --border:    rgba(255,255,255,0.08);
  --cyan:      #00e5ff;
  --purple:    #a855f7;
  --pink:      #ec4899;
  --amber:     #f59e0b;
  --green:     #10b981;
  --text:      #e2e8f0;
  --muted:     #64748b;
  --font:      'Syne', sans-serif;
  --mono:      'JetBrains Mono', monospace;
}

html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--font) !important;
}

[data-testid="stSidebar"] {
  background: var(--bg2) !important;
  border-right: 1px solid var(--border) !important;
}

/* ── Typography ──────────────────────────────── */
h1, h2, h3, h4 { font-family: var(--font) !important; font-weight: 800 !important; }
code, pre { font-family: var(--mono) !important; }

/* ── Metric cards ────────────────────────────── */
[data-testid="metric-container"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 20px !important;
  transition: transform 0.2s, border-color 0.2s;
}
[data-testid="metric-container"]:hover {
  transform: translateY(-2px);
  border-color: var(--cyan) !important;
}
[data-testid="metric-container"] label {
  color: var(--muted) !important;
  font-size: 0.72rem !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
  color: var(--text) !important;
  font-size: 1.9rem !important;
  font-weight: 800 !important;
}

/* ── Plotly charts bg ────────────────────────── */
.js-plotly-plot .plotly .bg { fill: transparent !important; }

/* ── Selectbox / inputs ──────────────────────── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stNumberInput"] > div > div > input,
[data-testid="stTextInput"] > div > div > input {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 8px !important;
}

/* ── Buttons ─────────────────────────────────── */
[data-testid="baseButton-secondary"],
[data-testid="baseButton-primary"] {
  background: linear-gradient(135deg, var(--purple), var(--cyan)) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 700 !important;
  letter-spacing: 0.05em !important;
  transition: opacity 0.2s, transform 0.2s;
}
[data-testid="baseButton-secondary"]:hover,
[data-testid="baseButton-primary"]:hover {
  opacity: 0.88;
  transform: translateY(-1px);
}

/* ── Dividers ─────────────────────────────────── */
hr { border-color: var(--border) !important; }

/* ── Tabs ─────────────────────────────────────── */
[data-testid="stTabs"] button {
  color: var(--muted) !important;
  font-weight: 600 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--cyan) !important;
  border-bottom: 2px solid var(--cyan) !important;
}

/* ── Dataframe ───────────────────────────────── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  overflow: hidden;
}

/* ── Sidebar nav items ───────────────────────── */
.nav-link { color: var(--muted) !important; border-radius: 8px !important; }
.nav-link.active { background: linear-gradient(90deg,rgba(168,85,247,0.2),rgba(0,229,255,0.1)) !important; color: var(--cyan) !important; border-left: 3px solid var(--cyan) !important; }

/* ── Scrollbar ───────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg2); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

/* ── Glass card helper ───────────────────────── */
.glass-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px;
  margin-bottom: 16px;
}

/* ── Section header ──────────────────────────── */
.section-header {
  font-size: 0.68rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 4px;
}

/* ── Insight pill ────────────────────────────── */
.insight-pill {
  display: inline-block;
  background: rgba(0,229,255,0.1);
  border: 1px solid rgba(0,229,255,0.25);
  color: var(--cyan);
  font-size: 0.78rem;
  padding: 4px 12px;
  border-radius: 999px;
  margin: 4px 4px 4px 0;
}

/* ── Animated gradient title ─────────────────── */
.gradient-title {
  background: linear-gradient(135deg, #00e5ff, #a855f7, #ec4899);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  font-size: 2.6rem;
  font-weight: 800;
  line-height: 1.15;
}

/* ── Segment badge ───────────────────────────── */
.badge {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  padding: 3px 10px;
  border-radius: 6px;
  text-transform: uppercase;
}

/* ── Expander ─────────────────────────────────── */
[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}
</style>
"""
