"""Shared bits for the Streamlit thin client: config, theming, and small API
helpers used by every page. No RAG logic -- every call is HTTP to the FastAPI
service (UI -> API -> pipeline).

Theming: the UI is driven by CSS variables, so light/dark is a matter of swapping
one variable block (plus overrides for Streamlit's own chrome in dark mode, the
default). `.streamlit/config.toml` holds the light palette and the fonts (Space
Grotesk headings, Inter text, JetBrains Mono for the "code" look); dark is layered
on top here. `inject_theme(mode)` is called once per run by the router, as the
page's first element.
"""
from __future__ import annotations

import hmac
import html
import os
import re

import altair as alt
import requests
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000").rstrip("/")
# Shared-password gate for the Ask/Analytics/Evaluation pages. If unset, the gate
# is DISABLED (local dev just works); set APP_PASSWORD in the deployment env to
# turn it on. The Guide page is always public.
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
# Optional API key for the API's cost/mutation endpoints (/query, /ingest,
# /upload). When the API runs with API_KEY set, the UI forwards it as an
# X-API-Key header (see auth_headers()); unset = open (local dev).
API_KEY = os.environ.get("API_KEY", "")
SERVER_DEFAULT_K = 4            # matches Settings.top_k; k is only sent when overridden
ALLOWED_TYPES = ["md", "txt", "html", "htm", "pdf"]
MAX_FILE_BYTES = 10 * 1024 * 1024      # per-file cap (mirrors the API)
MAX_REQUEST_BYTES = 50 * 1024 * 1024   # whole-request cap (mirrors the API)
REQUEST_TIMEOUT = 120                  # seconds for a /query call

# Monochrome brand logomark: an "indexed cloud" (a cloud carrying two
# retrieved-doc index lines). currentColor -> inherits the wrapper's colour (the
# banner draws it in the accent green).
BRAND_MARK = (
    '<span class="mark"><svg width="20" height="20" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
    'stroke-linejoin="round" style="flex:none;vertical-align:-3px;margin-right:8px">'
    '<path d="M7 17.5h9a3.6 3.6 0 0 0 .5-7.16 4.8 4.8 0 0 0-9.2-1.2A3.35 3.35 0 0 0 7 17.5Z"/>'
    '<path d="M9 13h6" stroke-width="1.4"/><path d="M9 15.2h4" stroke-width="1.4"/></svg></span>'
)

# Tiny status-badge glyphs (12px). fill/stroke=currentColor so each inherits its
# badge's own tint. Distinct shapes so amber-vs-red isn't the only signal.
CACHE_ICON = (
    '<svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" style="flex:none">'
    '<path d="M9 1 3.5 9H7l-1 6 6.5-8.5H9L9 1Z"/></svg>'
)
WARN_ICON = (
    '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linejoin="round" style="flex:none">'
    '<path d="M8 2.5 14.5 13.5H1.5L8 2.5Z"/><path d="M8 6.6v3.1" stroke-linecap="round"/>'
    '<circle cx="8" cy="11.7" r=".55" fill="currentColor" stroke="none"/></svg>'
)
ERR_ICON = (
    '<svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" style="flex:none">'
    '<path d="M8 1.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13Zm2.3 8.3-1 1L8 8.9l-1.3 1.4-1-1'
    'L7.1 8 5.7 6.6l1-1L8 7.1l1.3-1.4 1 1L9 8Z"/></svg>'
)

# --- Theme palettes (only these change between light and dark) ----------------
# Every text colour clears WCAG AA (4.5:1) on each surface it is drawn on, in both
# themes. The accent green #14bb83 is only 2.5:1 on white, so light mode never uses
# it for text: --primary (green as text) is #0a7350 there.
_LIGHT_VARS = """
:root{
  --bg:#FFFFFF; --surface:#F6FAF8; --surface-2:#F2F7F4; --sidebar-bg:#F2F7F4; --border:#DCE7E1;
  --code-bg:#E9F2ED; --ink:#0F1A14; --body:#4D5F55; --muted:#4D5F55;
  --primary:#0A7350; --link:#0A7350; --accent:#14BB83; --accent-2:#62E1B0;
  --cite-bg:#E3F4EC; --success:#0B7A50; --success-bg:#E3F4EC;
  --warn:#A3540B; --warn-bg:#FDF1E3; --cache:#1D64A8; --cache-bg:#E6F0FA;
  --danger:#B42318; --danger-bg:#FDECEA; --info:#1D64A8;
  --seg-retr:#1D64A8; --seg-gen:#0A7350; --seg-rw:#A3540B;
  --th-bg:#0F5C40; --th-fg:#FFFFFF;
  --font-head:'Space Grotesk',sans-serif; --font-body:'Inter',sans-serif;
  --mono:'JetBrains Mono',ui-monospace,Menlo,Consolas,monospace;
}
"""
_DARK_VARS = """
:root{
  --bg:#060807; --surface:#0E110F; --surface-2:#121714; --sidebar-bg:#0A0D0B; --border:#1F2823;
  --code-bg:#121714; --ink:#E8F0EB; --body:#8A9B90; --muted:#8A9B90;
  --primary:#5EDFAE; --link:#5EDFAE; --accent:#14BB83; --accent-2:#62E1B0;
  --cite-bg:#12382A; --success:#5EDFAE; --success-bg:#0F2A20;
  --warn:#F0A04B; --warn-bg:#2A1D0E; --cache:#7CC4F0; --cache-bg:#0F2433;
  --danger:#FF7B72; --danger-bg:#2C1614; --info:#7CC4F0;
  --seg-retr:#7CC4F0; --seg-gen:#14BB83; --seg-rw:#F0A04B;
  --th-bg:#12382A; --th-fg:#E8F0EB;
  --font-head:'Space Grotesk',sans-serif; --font-body:'Inter',sans-serif;
  --mono:'JetBrains Mono',ui-monospace,Menlo,Consolas,monospace;
}
"""

# --- Structural rules (theme-agnostic; read from the variables) ---------------
_STRUCT = """
html, body{ background:var(--bg); }
.stApp, [data-testid="stAppViewContainer"]{ background:var(--bg); }
[data-testid="stSidebar"]{ background:var(--sidebar-bg); }
[data-testid="stHeader"]{ background:transparent; }
.block-container{ max-width:840px; padding-top:3rem; padding-bottom:5rem; }
[data-testid="stChatInput"]{ max-width:840px; margin:0 auto; }
[data-testid="stChatMessage"] .stMarkdown p{ font-size:14.5px; line-height:1.62; }
[data-testid="stChatMessage"] .stMarkdown :is(h1,h2,h3,h4){
  font-size:15px; font-weight:700; margin:.5em 0 .25em; line-height:1.4; }
/* Sidebar lifetime metrics: shrink st.metric so long values ("$0.000012",
   "853 ms") fit the narrow sidebar column instead of truncating with an ellipsis. */
[data-testid="stSidebar"] [data-testid="stMetricValue"]{ font-size:1.05rem; line-height:1.3; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] p{ font-size:11.5px; }
"""

# --- Type, links and Streamlit widgets drawn in the accent (both themes) ------
_TYPE = """
/* Space Grotesk: headings and big numbers. Inter (config.toml) is the body text. */
.stApp :is(h1,h2,h3,h4,h5,h6){ font-family:var(--font-head); }
.stApp [data-testid="stMetricValue"], .tile .val{ font-family:var(--font-head); }
/* Space Grotesk runs wider than the old font: keep values like "$0.0000" from
   truncating in the six-up KPI rows. (The sidebar's metrics are sized in _STRUCT.) */
[data-testid="stMain"] [data-testid="stMetricValue"]{ font-size:1.5rem; }
/* JetBrains Mono, the "code" look: buttons, page links, tabs, small labels,
   captions and code. The example-question chips read as sentences, so they keep
   Inter. Never set a font on nav/tab spans: that turns Material icons into words. */
.stApp [data-testid^="stBaseButton"] p, [data-testid="stSidebarNavLink"] p,
.stApp [data-baseweb="tab"] p, .stApp [data-testid="stTab"] p,
.stApp [data-testid="stMetricLabel"] p, [data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p, .stApp code{ font-family:var(--mono); }
.stApp [class*="st-key-chip_"] button p{ font-family:var(--font-body); }
/* Links and code */
.stApp [data-testid="stMarkdownContainer"] a, .stApp [data-testid="stCaptionContainer"] a{
  color:var(--link) !important; }
.stApp code{ background:var(--code-bg); color:var(--ink); }
/* Captions and slider ticks are the text colour at 60% opacity: too faint. */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] strong, [data-testid="stSliderTickBar"] *{
  color:var(--muted) !important; opacity:1 !important; }
[data-testid="stTooltipIcon"] svg{ stroke:var(--muted) !important; }
/* Markdown tables: the green header band. */
.stApp [data-testid="stMarkdownContainer"] th{ background:var(--th-bg); color:var(--th-fg); }
.stApp [data-testid="stMarkdownContainer"] :is(td,th){ border-color:var(--border) !important; }
/* Text Streamlit draws in primaryColor (the selected tab, a slider's value) is too
   light to read in light mode: draw it in the green-as-text shade. */
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid="stSliderThumbValue"] p{
  color:var(--primary) !important; }
.stApp [data-baseweb="tab"][aria-selected="true"], .stApp [data-baseweb="tab"][aria-selected="true"] p,
.stApp [data-testid="stTab"][aria-selected="true"], .stApp [data-testid="stTab"][aria-selected="true"] p{
  color:var(--primary) !important; }
/* Primary buttons: the green gradient with dark text, in both themes. */
.stApp [data-testid^="stBaseButton-primary"]{ border:none; color:#04140D;
  background:linear-gradient(90deg, var(--accent) 0%, var(--accent-2) 100%); }
.stApp [data-testid^="stBaseButton-primary"] p{ color:#04140D !important; font-weight:600; }
.stApp [data-testid^="stBaseButton-primary"]:hover{ filter:brightness(1.06);
  box-shadow:0 0 18px rgba(20,187,131,0.35); border:none; color:#04140D; }
.stApp [data-testid^="stBaseButton-primary"]:disabled{ opacity:0.45; filter:none;
  box-shadow:none; cursor:not-allowed; }
"""

# --- Component styles (all colours via the variables above) -------------------
_COMPONENTS = """
/* The banner: a terminal window, dark in BOTH themes. */
.stApp .hero-term{ background:#0A0D0B; border:1px solid #1C2620; border-radius:14px;
  margin:0 0 18px; overflow:hidden;
  box-shadow:0 0 0 1px rgba(20,187,131,0.08), 0 10px 36px rgba(20,187,131,0.10); }
.stApp .hero-term .bar{ display:flex; align-items:center; gap:7px; padding:9px 14px;
  background:#0F1311; border-bottom:1px solid #1C2620; }
.stApp .hero-term .bar i{ width:10px; height:10px; border-radius:50%; background:#2F3833; }
.stApp .hero-term .bar span{ margin-left:auto; font:500 11.5px var(--mono); color:#8A9B90; }
.stApp .hero-term .body{ padding:14px 22px 18px; }
.stApp .hero-term .cmd{ font:12.5px var(--mono); color:#8A9B90; margin-bottom:6px; }
.stApp .hero-term .cmd b{ color:#5EDFAE; font-weight:500; }
.stApp .hero-term .title{ font:700 26px/1.2 var(--font-head); color:#E8F0EB; letter-spacing:-.01em;
  display:flex; align-items:center; margin:0 0 6px; }
.stApp .hero-term .title .mark{ color:#5EDFAE; display:inline-flex; }
.stApp .hero-term .title em{ font-style:normal;
  background:linear-gradient(90deg, #14BB83, #62E1B0);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.stApp .hero-term .sub{ color:#A3B3A9; font-size:13.5px; line-height:1.55; margin:0; }
.stApp .hero-term .pills{ margin-top:12px; }
.stApp .hero-term .pill{ background:#0E110F; border-color:#1F2823; color:#A3B3A9; }
.stApp .hero-term .dot.ok{ background:#5EDFAE; } .stApp .hero-term .dot.off{ background:#FF7B72; }

.stApp .pills{ display:flex; flex-wrap:wrap; gap:6px; }
.stApp .pill{ font:600 12px var(--mono); background:var(--surface); border:1px solid var(--border);
  border-radius:999px; padding:3px 10px; color:var(--body); }
.stApp .dot{ height:8px; width:8px; border-radius:50%; display:inline-block; margin-right:6px;
  vertical-align:middle; }
.stApp .dot.ok{ background:var(--success); } .stApp .dot.off{ background:var(--danger); }

.stApp .cite{ background:var(--cite-bg); color:var(--primary); font-weight:600;
  border-radius:6px; padding:0 5px; font-size:.82em; }

.stApp .badges{ margin:8px 0 2px; }
.stApp .badge{ display:inline-flex; align-items:center; gap:4px; font:600 12px var(--mono);
  border-radius:999px; padding:2px 10px; margin-right:6px; }
.stApp .badge.mode{ background:var(--surface-2); color:var(--body); border:1px solid var(--border); }
.stApp .badge.cache{ background:var(--cache-bg); color:var(--cache); }
.stApp .badge.refuse{ background:var(--warn-bg); color:var(--warn); }
.stApp .badge.err{ background:var(--danger-bg); color:var(--danger); }
.stApp .rewrite{ font:12px/1.4 var(--mono); color:var(--muted); margin:4px 0 2px; }

.stApp .telemetry{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 2px; }
.stApp .tile{ background:var(--surface-2); border:1px solid var(--border); border-radius:10px;
  padding:6px 11px; min-width:82px; }
.stApp .tile .lab{ font:600 11px/1.4 var(--mono); text-transform:uppercase; letter-spacing:.04em;
  color:var(--muted); }
.stApp .tile .val{ font-size:16px; line-height:1.4; font-weight:600; color:var(--ink); }
.stApp .tile .sub{ font:11px/1.3 var(--mono); color:var(--muted); }
.stApp .latbar{ height:6px; border-radius:999px; overflow:hidden; display:flex;
  background:var(--border); width:100%; margin-top:6px; }
.stApp .latbar .r{ background:var(--seg-retr); } .stApp .latbar .g{ background:var(--seg-gen); }
.stApp .latbar .w{ background:var(--seg-rw); }

.stApp .srccard{ border-left:3px solid var(--accent); background:var(--surface-2);
  border-radius:8px; padding:8px 12px; margin:6px 0; }
.stApp .srccard .hd{ font:600 13px var(--mono); color:var(--ink); }
.stApp .srccard .snip{ font-size:12.5px; color:var(--body); margin-top:3px; }

.stApp .panel{ background:var(--surface); border:1px solid var(--border); border-radius:14px;
  padding:22px 24px; margin-top:8px; }
.stApp .panel.err{ border-color:var(--danger); background:var(--danger-bg); }
.stApp .panel h3{ margin:0 0 6px; font-size:17px; color:var(--ink); }
.stApp .panel p{ color:var(--body); font-size:13.5px; margin:4px 0; }
.stApp .panel ol{ color:var(--body); font-size:13.5px; margin:8px 0 0 18px; }
.stApp .panel .mono{ font-family:var(--mono); font-size:12.5px; color:var(--body); }

.stApp .hero{ text-align:center; padding:26px 8px 10px; }
.stApp .hero h2{ font-size:20px; color:var(--ink); margin:0 0 6px; }
.stApp .hero p{ color:var(--body); font-size:13.5px; margin:0 auto; max-width:520px; }
.stApp .hero .lbl{ font:600 11px var(--mono); text-transform:uppercase; letter-spacing:.06em;
  color:var(--muted); margin:18px 0 2px; }

.stApp .sgroup{ font:700 11px var(--mono); text-transform:uppercase; letter-spacing:.06em;
  color:var(--muted); margin:2px 0 4px; }
"""

# --- Dark-mode overrides for Streamlit's own chrome (only in dark) ------------
# Streamlit's widgets follow the config theme (light), so in dark mode they are
# restyled here. Charts are drawn per theme (see chart_theme); dataframes draw on a
# canvas CSS can't recolour, so they are inverted (the same hues, darker).
_DARK_CHROME = """
/* Near-black, with a faint green glow at the top. */
.stApp{ background:radial-gradient(ellipse 70% 320px at 50% 0, rgba(20,187,131,0.09), transparent),
  var(--bg) !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"]{ background:transparent !important; }
section[data-testid="stSidebar"]{ background:var(--sidebar-bg); border-right:1px solid var(--border); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
[data-testid="stMarkdownContainer"], .stMarkdown{ color:var(--ink); }
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5{ color:var(--ink) !important; }
[data-testid="stMetricValue"]{ color:var(--ink) !important; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *{ color:var(--body) !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *{ color:var(--body) !important; }
[data-testid="stHeader"] button, [data-testid="stHeader"] svg{ color:var(--ink); }
/* 1.66+ keyboard "Skip to main content" link (shown on focus). */
[data-testid="stSkipToContent"]{ background:var(--surface) !important; color:var(--ink) !important;
  border:1px solid var(--accent) !important; }
/* Material icons hard-code the light theme's colour on every glyph. */
.stApp [data-testid="stIconMaterial"]{ color:var(--ink) !important; }

/* Inputs, selects, textareas, number inputs, chat input */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
[data-baseweb="select"] > div{ background:var(--surface) !important; border-color:var(--border) !important; }
input, textarea{ background:var(--surface) !important; color:var(--ink) !important;
  -webkit-text-fill-color:var(--ink); caret-color:var(--ink) !important; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]{
  background:var(--surface) !important; color:var(--ink) !important; }
[data-baseweb="select"] *{ color:var(--ink) !important; }
/* 1.66+ draws the select as a react-aria ComboBox (no baseweb wrapper). */
[data-testid="stSelectbox"] [class*="ComboBox"] > div{ background:var(--surface) !important;
  border-color:var(--border) !important; }
/* Radio buttons: an unselected circle is drawn on the light panel colour. */
[data-testid="stRadioOption"]:has(input:not(:checked)) > div > div:first-child{
  background:var(--surface) !important; border-color:var(--muted) !important; }
/* ...and in older Streamlit (baseweb radios). */
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:not(:checked)) > div:first-child,
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:not(:checked)) > div:first-child > div{
  background:var(--surface) !important; border-color:var(--muted) !important; }
/* The chart/dataframe hover toolbar (fullscreen, download). */
[data-testid="stElementToolbar"], [data-testid="stElementToolbarButtonContainer"],
[data-testid="stElementToolbarButton"]{ background:var(--surface) !important; }
[data-testid="stElementToolbar"] button, [data-testid="stElementToolbar"] svg{
  color:var(--ink) !important; fill:var(--ink) !important; }
/* Chart hover tooltips (Vega). */
#vg-tooltip-element{ background:var(--surface) !important; color:var(--ink) !important;
  border:1px solid var(--border) !important; }
#vg-tooltip-element td.key{ color:var(--muted) !important; }
input::placeholder, textarea::placeholder{
  color:var(--muted) !important; -webkit-text-fill-color:var(--muted) !important; opacity:1 !important; }

/* Secondary buttons + download button: card surface; the border turns green on hover.
   The primary button keeps its gradient. */
.stApp [data-testid="stBaseButton-secondary"], .stDownloadButton > button,
[data-testid="stFileUploaderDropzone"] button{
  background:var(--surface) !important; color:var(--ink) !important; border:1px solid var(--border) !important; }
.stApp [data-testid="stBaseButton-secondary"] p, .stDownloadButton > button p{ color:var(--ink) !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover, .stDownloadButton > button:hover,
[data-testid="stFileUploaderDropzone"] button:hover{ border-color:var(--accent) !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover p, .stDownloadButton > button:hover p{
  color:var(--primary) !important; }

/* The pinned bottom bar + the chat-input box. */
[data-testid="stBottom"] > div{ background:var(--bg) !important; }
[data-testid="stChatInput"], [data-testid="stChatInput"] div{ background:var(--surface) !important; }
[data-testid="stChatInput"] textarea{ background:var(--surface) !important; color:var(--ink) !important; }

/* Inline code */
.stApp code{ background:var(--code-bg) !important; color:var(--primary) !important; }

/* Bordered containers, expanders, chat bubbles, uploader, forms */
[data-testid="stVerticalBlockBorderWrapper"]{ border-color:var(--border) !important; }
[data-testid="stExpander"], [data-testid="stExpander"] details{
  background:var(--surface) !important; border-color:var(--border) !important; }
[data-testid="stExpander"] summary{ background-color:transparent !important; }
[data-testid="stExpander"] summary:hover{ background-color:rgba(20,187,131,0.10) !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{ color:var(--ink) !important; }
[data-testid="stChatMessage"]{ background:var(--surface) !important; }
[data-testid^="stChatMessageAvatar"]{ background:var(--surface-2) !important;
  border:1px solid var(--border) !important; }
[data-testid^="stChatMessageAvatar"], [data-testid^="stChatMessageAvatar"] *{
  color:var(--primary) !important; fill:var(--primary) !important; }
[data-testid="stForm"]{ background:var(--surface) !important; border-color:var(--border) !important; }
[data-testid="stFileUploaderDropzone"]{ background:var(--surface-2) !important; }
[data-testid="stFileUploaderFile"]{ background:var(--surface) !important;
  border:1px solid var(--border) !important; border-radius:8px !important; }
hr{ border-color:var(--border) !important; }

/* Tabs */
.stApp [data-baseweb="tab"], .stApp [data-testid="stTab"]{ color:var(--muted); }
.stApp [data-baseweb="tab-border"]{ background-color:var(--border) !important; }
/* The tab bar's overflow arrows fade into the light theme's white. */
.stApp [data-testid="stTabsScrollRight"]{
  background-image:linear-gradient(to right, rgba(6,8,7,0), var(--bg) 40%) !important; }
.stApp [data-testid="stTabsScrollLeft"]{
  background-image:linear-gradient(to left, rgba(6,8,7,0), var(--bg) 40%) !important; }
.stApp [data-testid^="stTabsScroll"] svg{ color:var(--ink) !important; fill:var(--ink) !important; }

/* Alerts (st.info / warning / error / success) draw on light-theme tints. */
[data-testid="stAlertContainer"]{ background:var(--surface-2) !important; }
[data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] *{ color:var(--info) !important; }
[data-testid="stAlertContentWarning"], [data-testid="stAlertContentWarning"] *{ color:var(--warn) !important; }
[data-testid="stAlertContentError"], [data-testid="stAlertContentError"] *{ color:var(--danger) !important; }
[data-testid="stAlertContentSuccess"], [data-testid="stAlertContentSuccess"] *{ color:var(--success) !important; }
[data-testid="stAlertContainer"] code{ color:var(--ink) !important; }

/* Spinner, progress bar */
.stApp [data-testid="stSpinnerIcon"]{ border-color:var(--border) !important;
  border-top-color:var(--ink) !important; }
.stApp [data-testid="stProgressBarTrack"]{ background-color:var(--border) !important; }

/* Dataframes draw on a canvas in the light theme's colours: invert them (hues kept). */
[data-testid="stDataFrame"]{ filter:invert(0.92) hue-rotate(180deg); }

/* ---- Portal overlays (rendered outside .stApp, on the light base theme) ---- */
[data-testid="stSelectboxVirtualDropdown"],
[data-baseweb="popover"] [role="listbox"]{
  background:var(--surface) !important; border:1px solid var(--border) !important; }
[data-baseweb="popover"] [role="option"], [data-baseweb="popover"] [role="option"] *,
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] *{
  color:var(--ink) !important; }
/* The dropdown's own panel (1.58 wraps the listbox in light divs). */
[data-baseweb="popover"], [data-baseweb="popover"] div, [data-baseweb="popover"] ul{
  background-color:var(--surface) !important; }
[data-testid="stSelectboxVirtualDropdown"] button{ background:transparent !important; }
[data-baseweb="popover"] [role="option"]{ background:var(--surface) !important; }
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"]{
  background:var(--surface-2) !important; }
[data-baseweb="tooltip"] div, [data-testid="stTooltipContent"]{
  background-color:var(--surface) !important; border-color:var(--border) !important; }
[data-baseweb="tooltip"] div, [data-testid="stTooltipContent"], [data-testid="stTooltipContent"] *{
  color:var(--ink) !important; }
[data-testid="stToast"]{ background:var(--surface) !important; border:1px solid var(--border) !important; }
[data-testid="stToast"], [data-testid="stToast"] *{ color:var(--ink) !important; }
/* st.code(...) blocks */
[data-testid="stCode"]{ background:var(--code-bg) !important; border:1px solid var(--border) !important;
  border-radius:8px !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] span{
  background:transparent !important; color:var(--ink) !important; }
/* The JSON viewer has no dark palette: invert it, keeping the hues. */
[data-testid="stJson"]{ filter:invert(0.9) hue-rotate(180deg); }

/* Chrome autofill repaints the field near-white with dark text; force it back. */
input:-webkit-autofill, input:-webkit-autofill:hover, input:-webkit-autofill:focus{
  -webkit-text-fill-color:var(--ink) !important; caret-color:var(--ink) !important;
  -webkit-box-shadow:0 0 0 1000px var(--surface) inset !important; }

/* Dark scrollbars (Chromium) */
::-webkit-scrollbar{ width:11px; height:11px; }
::-webkit-scrollbar-track{ background:var(--bg); }
::-webkit-scrollbar-thumb{ background:var(--border); border-radius:999px; border:2px solid var(--bg); }
::-webkit-scrollbar-thumb:hover{ background:var(--muted); }
[data-testid="stSidebar"] ::-webkit-scrollbar-track{ background:var(--sidebar-bg); }
"""


def inject_theme(mode: str) -> None:
    """Inject the full stylesheet for the given theme ('light' | 'dark'). Call it
    first on the page, before any other element, so nothing renders unstyled."""
    vars_css = _DARK_VARS if mode == "dark" else _LIGHT_VARS
    chrome = _DARK_CHROME if mode == "dark" else ""
    st.markdown(f"<style>{vars_css}\n{_STRUCT}\n{_TYPE}\n{_COMPONENTS}\n{chrome}</style>",
                unsafe_allow_html=True)


def is_dark() -> bool:
    """True when the session is in dark mode (the default)."""
    return bool(st.session_state.get("dark_mode", True))


# --- Charts --------------------------------------------------------------------
# Vega charts can't read CSS variables, so each theme gets its own colours: series
# in the greens (#0F9E6E light / #14BB83 dark), and axis/legend text that clears
# 4.5:1 on the page background.
_CHART_INK = {
    False: {"label": "#4D5F55", "title": "#0F1A14", "grid": "#DCE7E1",
            "series": ["#0F9E6E", "#1D64A8", "#A3540B", "#6B4FB0", "#B42318"],
            "warn": "#A3540B"},
    True: {"label": "#8A9B90", "title": "#E8F0EB", "grid": "#1F2823",
           "series": ["#14BB83", "#7CC4F0", "#F0A04B", "#B9A6FF", "#FF7B72"],
           "warn": "#F0A04B"},
}


def chart_colors() -> dict:
    """The chart palette for the current theme (series, labels, grid)."""
    return _CHART_INK[is_dark()]


def chart_theme(chart):
    """Apply the current theme's fonts and colours to an Altair chart."""
    ink = chart_colors()
    axis = dict(labelColor=ink["label"], titleColor=ink["title"], gridColor=ink["grid"],
                domainColor=ink["grid"], tickColor=ink["grid"], labelFont="JetBrains Mono",
                titleFont="Inter", labelFontSize=11, titleFontSize=12, titleFontWeight=600)
    return (chart.configure(background="transparent", font="Inter")
            .configure_view(stroke=None)
            .configure_axis(**axis)
            .configure_legend(labelColor=ink["label"], titleColor=ink["title"],
                              labelFont="JetBrains Mono", titleFont="Inter",
                              labelFontSize=11, titleFontSize=12))


def show_chart(chart, height: int) -> None:
    """Render an Altair chart themed for the current mode (zoom/pan + tooltips kept)."""
    st.altair_chart(chart_theme(chart.properties(height=height).interactive()),
                    use_container_width=True, theme=None)


def use_wide(max_px: int = 1280) -> None:
    """Widen the reading column for data-dense dashboard pages."""
    st.markdown(f"<style>.block-container{{max-width:{max_px}px !important;}}</style>",
                unsafe_allow_html=True)


def invalidate_cache() -> None:
    """Force /health and /metrics to refetch on the next run."""
    st.session_state.health = None
    st.session_state.metrics = None


def auth_headers() -> dict:
    """X-API-Key header for the API's protected endpoints (/query, /ingest,
    /upload). Empty when API_KEY is unset, so keyless/local use is unchanged."""
    return {"X-API-Key": API_KEY} if API_KEY else {}


def get_health() -> dict | None:
    """Fetch /health once per run cycle; None means the API is unreachable."""
    if st.session_state.get("health") is None:
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            r.raise_for_status()
            st.session_state.health = r.json()
        except requests.RequestException as exc:  # noqa: BLE001
            st.session_state.health = "__error__"
            st.session_state.health_err = str(exc)
    h = st.session_state.get("health")
    return None if h == "__error__" else h


def get_metrics() -> dict:
    """Fetch /metrics once per run cycle (best-effort)."""
    if st.session_state.get("metrics") is None:
        try:
            r = requests.get(f"{API_URL}/metrics", timeout=5)
            r.raise_for_status()
            st.session_state.metrics = r.json()
        except requests.RequestException:  # noqa: BLE001
            st.session_state.metrics = {}
    return st.session_state.get("metrics") or {}


# A fenced block or an inline code span (group 2 / group 3 hold the code itself).
_CODE_RE = re.compile(r"(`{3,})(.*?)\1|`([^`\n]+)`", re.DOTALL)
_MD_SPECIAL_RE = re.compile(r"[\\`*_~$\[\]:]")


def _entity(m: re.Match) -> str:
    """A character as an HTML entity, so Markdown shows it instead of acting on it."""
    return f"&#{ord(m.group())};"


def escape_math(text: str) -> str:
    """Escape `$` outside code: Streamlit reads "$0 ... $49" as a LaTeX formula, which
    garbles prices. For Markdown rendered without unsafe_allow_html."""
    out, pos = [], 0
    for m in _CODE_RE.finditer(text):
        out += [text[pos:m.start()].replace("$", "\\$"), m.group()]
        pos = m.end()
    return "".join([*out, text[pos:].replace("$", "\\$")])


def answer_html(answer: str, citations: list[dict]) -> str:
    """XSS-safe Markdown + HTML for an answer: everything is escaped, the literal [n]
    citation markers are tinted, and `$` stays a dollar sign.

    Markdown (bold, lists) still renders. Code is emitted as an escaped <code> element:
    inside a Markdown code span the entities would show up literally ("&lt;key&gt;").
    """
    def prose(text: str) -> str:
        safe = html.escape(text, quote=False).replace("$", "&#36;").replace("`", "&#96;")
        for c in citations:
            marker = f"[{c['n']}]"
            safe = safe.replace(marker, f'<span class="cite">{marker}</span>')
        return safe

    def code(m: re.Match) -> str:
        body = m.group(2) if m.group(1) else m.group(3)
        if m.group(1) and "\n" in body:   # a real fenced block (first line = language)
            body = html.escape(body.split("\n", 1)[1].rstrip(), quote=False)
            return f"\n\n<pre><code>{body}</code></pre>\n\n"
        body = _MD_SPECIAL_RE.sub(_entity, html.escape(body.strip(), quote=False))
        return f"<code>{body}</code>"

    out, pos = [], 0
    for m in _CODE_RE.finditer(answer):
        out += [prose(answer[pos:m.start()]), code(m)]
        pos = m.end()
    return "".join([*out, prose(answer[pos:])])


def error_detail(resp: requests.Response) -> str:
    """Human-readable error text from an API response (string or 422 list `detail`)."""
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"
    if isinstance(detail, list):
        return "; ".join(str(e.get("msg", e)) if isinstance(e, dict) else str(e)
                         for e in detail)
    return str(detail)


def _banner(pills: str = "", tagline: bool = True) -> str:
    """The page banner: a terminal window (dark in both themes) with the brand."""
    sub = ('<div class="sub">Grounded answers over your indexed docs — with visible '
           'citations and per-query cost, latency &amp; token observability.</div>'
           if tagline else "")
    pills_html = f'<div class="pills">{pills}</div>' if pills else ""
    return (
        '<div class="hero-term"><div class="bar"><i></i><i></i><i></i>'
        '<span>rag-knowledge-assistant</span></div><div class="body">'
        '<div class="cmd"><b>$</b> ./ask --cited</div>'
        f'<div class="title">{BRAND_MARK}Knowledge&nbsp;<em>Assistant</em></div>'
        f"{sub}{pills_html}</div></div>"
    )


def render_header() -> None:
    """Brand banner + live status pills (shared across pages)."""
    health = get_health()
    if health is not None:
        pills = (
            '<span class="pill"><span class="dot ok"></span>Connected</span>'
            f'<span class="pill">backend:{html.escape(str(health.get("vector_backend", "?")))}</span>'
            f'<span class="pill">llm:{html.escape(str(health.get("llm_provider", "?")))}</span>'
            f'<span class="pill">mode:{html.escape(str(health.get("retrieval_mode", "?")))}</span>'
            f'<span class="pill">{int(health.get("indexed_chunks", 0))} chunks</span>'
        )
    else:
        pills = '<span class="pill"><span class="dot off"></span>Offline</span>'
    st.markdown(_banner(pills), unsafe_allow_html=True)


def require_auth() -> None:
    """Gate a page behind the shared APP_PASSWORD.

    No-op when APP_PASSWORD is unset (local dev). Otherwise an unauthenticated
    visitor gets a centered password prompt and the page halts; one success
    unlocks every gated page for the browser session. Call this at the very top
    of the pages that should be protected (not the public Guide page).
    """
    if not APP_PASSWORD or st.session_state.get("authed"):
        return
    st.markdown(_banner(tagline=False), unsafe_allow_html=True)
    st.markdown("#### :material/lock: Sign in")
    st.caption("This area is password-protected. Enter the access password to continue — "
               "or open the **Guide** page, which is public.")
    with st.form("login_form", clear_on_submit=False):
        pw = st.text_input("Password", type="password", placeholder="Access password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Incorrect password. Try again.")
    st.stop()


def logout_button() -> None:
    """Render a Log out button (call inside a sidebar context) when signed in."""
    if APP_PASSWORD and st.session_state.get("authed"):
        if st.button(":material/logout: Log out", use_container_width=True):
            st.session_state.authed = False
            st.rerun()


def series_chart(df, x: str, cols: list[str], colors: list[str], mark: str = "line"):
    """A multi-series chart from wide columns (like st.line_chart(y=[...], color=[...]))."""
    long = df[[x, *cols]].melt(id_vars=x, var_name="series", value_name="value")
    base = alt.Chart(long)
    chart = base.mark_area(opacity=0.7) if mark == "area" else base.mark_line()
    return chart.encode(
        x=alt.X(x, title=x),
        y=alt.Y("value:Q", title=None, stack=True if mark == "area" else None),
        color=alt.Color("series:N", scale=alt.Scale(domain=cols, range=colors), title=None),
        tooltip=[alt.Tooltip(x), alt.Tooltip("series:N"), alt.Tooltip("value:Q")],
    )
