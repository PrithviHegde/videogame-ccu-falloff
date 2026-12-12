"""DATA 511 | Steam Player Observatory

How quickly do players leave a big game after launch? A guided look at the
first 180 days after release for a few well-known Steam games. Two tabs: an
interactive dashboard (this file) and a scrollable Data Story (storyboard.py,
with its stories listed in stories.py).

Run:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Data: processed/launch_daily.parquet, built by build_launch_data.py from
SteamDB chart exports. "Players" is each day's peak number of people playing
at the same time (concurrent players), NOT unique users or retention.
"""
from __future__ import annotations

import colorsys
from contextlib import nullcontext
from datetime import date
from functools import partial
from html import escape
from pathlib import Path
import math
from textwrap import shorten, wrap
import types

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from comparison_chart import render_comparison_chart
import dashboard_sidebar as sidebar
import storyboard
SIDEBAR_WIDTH = 360
st.set_page_config(
    page_title="Steam Player Observatory | DATA 511",
    page_icon="🎮",
    layout="wide",
    # Sidebar width in px (Streamlit's default is ~300). A number also means it
    # starts open on desktop and collapsed on phones.
    initial_sidebar_state=SIDEBAR_WIDTH,
)

DATA_PATH = Path(__file__).resolve().parent / "processed" / "launch_daily.parquet"
INFO_PATH = Path(__file__).resolve().parent / "data" / "game_info.csv"
PEAKS_PATH = Path(__file__).resolve().parent / "data" / "peak_annotations.csv"
NOT_GENRES = {"Free To Play", "Early Access"}   # business models, not genres
MODES = ["Single-player", "Multiplayer", "Both"]
ANY_GENRE, ANY_TYPE = "All genres", "All game types"
GAME_TYPES = [ANY_TYPE, "Single-player", "Multiplayer"]
REVIEWED = {"yes", "y", "true", "1", "x", "✓", "✔", "ok", "looks good"}   # "Looks Good?" answers

MAX_DAYS = 180           # data loaded and plotted; the slider zooms within it
MIN_DAYS = 14
SMOOTH_DAYS = 7          # rolling average that evens out weekend bumps
CHART_HEIGHT = "clamp(400px, min(50dvh, var(--op-chart-available, 100dvh)), 680px)"
STRIP_ROW = 38            # px per game in the stage bars under a multi-game chart (fits 2 lines of 15 px names)
STRIP_ROW_MANY = 26       # ... with more than STRIP_FULL_ROWS games, so the page still fits
STRIP_FULL_ROWS = 4
PANEL_MIN_HEIGHT = 350   # minimum chart height per row of small multiples
PANEL_ROW_GAP = 92       # clearance for panel headers and axis labels
PANEL_STACK_WIDTH = 580
STAGE_COMPACT_WIDTH = 500
STAGE_COMPACT_MARGIN = 113
STAGE_LABEL_MIN_MARGIN = 96
STAGE_LABEL_MAX_MARGIN = 200   # long names wrap to two lines before they squeeze the chart
STAGE_LABEL_EXTRA_SPACE = 28  # stage icon and space between label and bar
STAGE_LABEL_FONT_SIZE = 15   # game names beside the stage bars (were 12 px: too small)
STAGE_LABEL_CHAR_WIDTH = 8   # average character width at that font size (Figtree)
PANEL_NAMES = {72850: "Skyrim", 2623190: "Oblivion Remastered"}
TAIL_DAYS = 30           # the settled level is the average of the last 30 days
LAUNCH_WEEK = 7          # "launch week" = days 0-6
LATE_PEAK_DAY = 14       # a 7-day-average top on or after this day counts as growth first
GROWS_PEAK_DAY = 60      # top this late (or ending above launch week) = "Grows"
MIN_FALLOFF_PCT = 25     # smaller drops after the top are not called a falloff

# Steam's store colors. Text and grid on the navy background:
INK = "#c7d5e0"          # Steam's body text
MUTED = "#8f98a0"        # Steam's secondary text
TICK = "#aab7c4"         # axis tick labels: ~7:1 contrast on the navy background (MUTED is ~5:1)
GRID = "#24364a"
HEADING = "#ffffff"
PANEL = "#16202d"        # Steam's content panels
FONT = "Figtree, Arial, sans-serif"
DISPLAY_FONT = "'Barlow Condensed', Figtree, sans-serif"
# Categorical colors shared by the dashboard and Storyboard.
PALETTE = ["#1a9fff", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#5ba32b", "#9887ef", "#eb6263"]
MAX_GAMES = len(PALETTE)
# The sidebar's "Launch price and game type are draft fields" warning. Off for the
# presentation (Dec 10, 2026): the values are mostly checked, though the CSV's
# "Looks Good?" column isn't filled in yet. Set to True to show it again.
SHOW_DRAFT_WARNING = False
STEAM_CAPSULE_ROOT = "https://shared.fastly.steamstatic.com/store_item_assets/steam/apps"
# Current small capsule paths from Steam's Store metadata where the default URL
# is missing or doesn't contain the current artwork.
STEAM_CAPSULE_FILES = {
    2623190: "4efc3257aabd776d4624da40146fb021d1ef5b38/capsule_231x87.jpg",
    2807960: "d7ae078e0a543a97ff5a5d72165999535b0b1cdc/capsule_231x87.jpg",
    3241660: "be0c8d662bb4c8749736fd8fe336bc5d27bb3618/capsule_231x87_alt_assets_3.jpg",
    3527290: "1844964d7a353e50eb3cc979ea922729d8c1b0ad/capsule_231x87.jpg",
    4704690: "18d14b8bd834e30a6a25df5ccd7f0a6e644f1577/capsule_231x87.jpg",
}
# Stage colors follow Steam's review colors: blue = positive (growth),
# orange-red = negative (falloff), gold = mixed (settled).
GROWTH_INK = "#66c0f4"
GROWTH_TINT = "rgba(102,192,244,.06)"
FALLOFF_INK = "#f08c5c"
FALLOFF_TINT = "rgba(224,112,63,.07)"
SETTLED_INK = "#cbb48a"
SETTLED_TINT = "rgba(185,160,116,.05)"
FALLS_OFF, LATE_PEAK, GROWS = "Falls off", "Peaks late", "Grows"
SHAPE_ICON = {FALLS_OFF: "↘", LATE_PEAK: "↗↘", GROWS: "↗"}
PCT = "% of peak"
PLAYERS = "Players"
SINCE_RELEASE = "Days since release"
CALENDAR = "Calendar date"
AVERAGE, DAILY_PEAK = "7-day average", "Daily peak"
COMPARISON_INK = "#e4edf5"
COMPARISON_LINE = "#8aaabd"

st.markdown(
    """
    <style>
    [data-testid="stApp"]{color:#c7d5e0;
      background:radial-gradient(ellipse 90% 55% at 55% -12%, rgba(62,126,167,.28) 0%, rgba(27,40,56,0) 70%), #1b2838}
    [data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:transparent}
    /* The chart comes first: narrow side padding (Streamlit's is ~5rem) and a wide cap. */
    .block-container{max-width:1400px;padding:1.4rem 2rem 1rem}
    [data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.75rem}
    .block-container:has(.op-hero){
      --op-panel-bg:#16202d;--op-panel-border:#2a3f55;--op-panel-radius:.5rem;
      --op-panel-padding:clamp(.65rem,1.2vw,.95rem);--op-panel-shadow:0 3px 12px rgba(7,13,22,.24);
      --op-hero-gap:14px
    }
    .block-container:has(.op-hero) > [data-testid="stVerticalBlock"]{gap:.65rem}
    h1,h2,h3,h4{color:#ffffff!important;letter-spacing:-.01em}
    div[data-testid="stVerticalBlockBorderWrapper"]{
      background:#16202d;border:1px solid rgba(255,255,255,.06)!important;
      border-radius:4px!important;box-shadow:0 1px 0 rgba(0,0,0,.25)
    }
    [data-testid="stCaptionContainer"] p{color:#8f98a0;font-size:.92rem}
    /* Streamlit's header strip (with its toolbar: Deploy, the ⋮ menu) is invisible
       but sits on top of the page: anything scrolled under it, such as the story
       cards, stopped taking clicks. Let clicks through, except on its own buttons. */
    [data-testid="stHeader"],[data-testid="stToolbar"]{pointer-events:none}
    [data-testid="stHeader"] button,[data-testid="stHeader"] a,
    [data-testid="stHeader"] [role="button"],
    [data-testid="stToolbar"] button,[data-testid="stToolbar"] a,
    [data-testid="stToolbar"] [role="button"]{pointer-events:auto}
    /* The sidebar's « (collapse) button: centered over the filter button below it,
       instead of ~12 px to its left. */
    [data-testid="stSidebarCollapseButton"]{transform:translateX(12px)}
    .op-mast{display:flex;align-items:center;gap:12px;padding:0 0 10px;margin-bottom:0;
      border-bottom:1px solid #2a3f55}
    .op-logo{width:38px;height:38px;flex:none}
    .op-word{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:1.75rem;font-weight:700;
      letter-spacing:.06em;text-transform:uppercase;color:#ffffff;line-height:1}
    .op-word span{color:#1a9fff;margin-left:.3em}
    [data-testid="stMarkdownContainer"]:has(> .op-mast){margin-bottom:0!important}
    .op-hero{font-family:'Barlow Condensed',Figtree,sans-serif;
      font-size:clamp(1.875rem,1.125rem + 2.65vw,3rem);font-weight:700;
      color:#ffffff;line-height:1.08;letter-spacing:.005em;margin:-.5rem 0 0;text-wrap:balance}
    .block-container:has(.op-hero) .op-hero{padding-bottom:var(--op-hero-gap)}
    [data-testid="stMarkdownContainer"]:has(> .op-hero){margin-bottom:0!important}
    .op-name{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:2.1rem;color:#ffffff;
      font-weight:700;letter-spacing:.005em;line-height:1.15}
    /* Data Story: each story is one article; sections are separated by a rule. */
    .op-section{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:1.75rem;color:#ffffff;
      font-weight:700;line-height:1.15;border-top:1px solid #2a3f55;padding-top:1.4rem;margin-top:1.2rem}
    [data-testid="stMarkdownContainer"]:has(> .op-section){margin-bottom:0!important}
    [data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label{font-size:1rem!important;
      color:#c7d5e0!important}
    [data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-size:1.02rem}
    [data-testid="stMarkdownContainer"]:has(> .op-name){margin-bottom:0!important}
    .op-pick{font-size:1.15rem;font-weight:700;color:#ffffff;line-height:1.2}
    [data-testid="stMarkdownContainer"]:has(> .op-pick){margin-bottom:0!important}
    .st-key-chart_box,.op-card{
      background:var(--op-panel-bg);border:1px solid var(--op-panel-border);
      border-radius:var(--op-panel-radius);padding:var(--op-panel-padding);box-shadow:var(--op-panel-shadow)
    }
    .op-axis{min-width:0;margin:0;padding:0;border:0}
    .op-axis legend{padding:0}
    .op-axis-options{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
    .op-axis-options label{
      position:relative;display:grid;place-items:center;
      border:1px solid #2a3f55;background:#1b2838
    }
    .op-axis-options label:first-child{border-radius:4px 0 0 4px}
    .op-axis-options label:last-child{border-inline-start:0;border-radius:0 4px 4px 0}
    .op-axis-options input{position:absolute;opacity:0;width:1px;height:1px}
    .op-axis-options label:has(input:checked){
      border-color:#1a9fff;background:rgba(26,159,255,.1)
    }
    .op-axis-options label:has(input:disabled){color:#8f98a0;cursor:not-allowed}
    .op-axis-options label:has(input:focus-visible){outline:2px solid #1a9fff;outline-offset:2px}
    .op-axis-note{margin:.25rem 0 0;color:#8f98a0;font-size:.85rem;line-height:1.3}
    .st-key-chart_box .st-key-strip{margin-top:-.75rem}
    .op-stages{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr) auto minmax(0,1fr);
      gap:10px;align-items:stretch;margin:0}
    /* Streamlit pulls markdown up by -1rem at the bottom, which made the cards
       overlap the chart box below; cancel it for the cards row only. */
    [data-testid="stMarkdownContainer"]:has(> .op-stages){
      margin-bottom:0!important;container:stage-cards / inline-size
    }
    .op-card{border-top:2px solid var(--accent);min-width:0;padding-block:10px 12px}
    .op-head{display:flex;align-items:center;gap:8px;font-size:.92rem;font-weight:700;color:#a7b3bf;
      text-transform:uppercase;letter-spacing:.06em}
    .op-num{display:inline-flex;align-items:center;justify-content:center;width:21px;height:21px;
      border-radius:3px;background:var(--accent);color:#0b141d;font-size:.8rem;font-weight:800;
      letter-spacing:0}
    .op-value{display:flex;align-items:baseline;flex-wrap:wrap;gap:0 .5rem;margin-top:.4rem}
    .op-big{font-size:clamp(1.55rem,1.25rem + .7vw,2rem);font-weight:800;
      color:#ffffff;letter-spacing:-.02em;line-height:1.1}
    .op-unit{font-size:1rem;color:#a7b3bf;font-weight:500;line-height:1.3}
    /* Falloff shown like a Steam discount badge. */
    .op-sale{display:inline-block;background:#4c6b22;color:#beee11;padding:1px 10px 2px;
      border-radius:2px;font-size:.9em}
    .op-arrow{align-self:center;color:#3d5a76;font-size:1.2rem}
    .op-ab-panel{background:#192635;
      border:1px solid var(--op-panel-border);border-radius:6px;padding:6px 10px}
    .op-ab-header{display:flex;align-items:center;flex-wrap:wrap;gap:3px 10px;margin-bottom:4px}
    .op-ab-title{margin:0;padding:0;font-size:1rem;line-height:1.3}
    .op-ab-context{display:flex;align-items:center;gap:6px;margin-inline-start:auto;
      color:#a7b3bf;font-size:.82rem}
    .op-ab-help{position:relative}
    .op-ab-help summary{display:grid;place-items:center;list-style:none;width:20px;height:20px;
      border:1px solid #53687d;border-radius:50%;color:#c7d5e0;cursor:pointer}
    .op-ab-help summary::-webkit-details-marker{display:none}
    .op-ab-tooltip{position:absolute;z-index:2;inset-inline-end:0;top:calc(100% + 4px);
      width:min(16rem,70vw);padding:7px 9px;background:#16202d;border:1px solid #53687d;
      border-radius:6px;box-shadow:var(--op-panel-shadow);color:#c7d5e0;line-height:1.4}
    .op-ab-hint{margin:5px 0 0;color:#a7b3bf;font-size:.82rem;line-height:1.3}
    .op-ab-table-wrap{overflow-x:auto}
    .op-ab-results{width:100%;border-collapse:collapse;color:#b9c8d6;font-size:.87rem;
      line-height:1.35;font-variant-numeric:tabular-nums}
    .op-ab-results th,.op-ab-results td{
      padding:4px clamp(.3rem,1vw,.65rem);border-bottom:1px solid #2a3f55;
      text-align:right;white-space:nowrap
    }
    .op-ab-results th{font-weight:600}
    .op-ab-results th small{display:block;color:#a7b3bf;font-size:.75rem;font-weight:400}
    .op-ab-results th:first-child{text-align:left;white-space:normal}
    .op-ab-results tbody th{border-left:3px solid var(--game-color);color:#e4edf5}
    .op-ab-results .op-ab-change{color:#fff;font-weight:700}
    .op-ab-help summary:focus-visible,.op-ab-table-wrap:focus-visible{
      outline:2px solid #1a9fff;outline-offset:2px
    }
    section[data-testid="stSidebar"]{background:#171a21;border-right:1px solid #0e1116}
    [data-testid="stSidebarHeader"]{height:2.25rem;min-height:0;padding:.5rem 1rem 0;margin:0}
    [data-testid="stSidebarUserContent"]{padding-top:0}
    section[data-testid="stSidebar"] hr{margin:.5rem 0 .25rem;border-color:#2a3f55}
    /* Tabs styled like Steam's store navigation. */
    [data-testid="stTabs"] [role="tablist"]{gap:6px;border-bottom:1px solid #2a3f55}
    [data-testid="stTabs"] [role="tab"],[data-testid="stTabs"] [role="tab"] *{
      text-transform:uppercase;letter-spacing:.08em;font-size:.95rem!important;font-weight:700}
    [data-testid="stTabs"] [role="tab"]{color:#8f98a0;padding:0 14px 6px}
    [data-testid="stTabs"] [role="tab"]:first-child{padding-left:0}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] *{color:#ffffff}
    @container stage-cards (max-width:34rem){
      .op-stages{grid-template-columns:minmax(0,1fr);gap:.4rem}
      .op-arrow{display:none}
      .op-card{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);align-items:center;gap:.5rem}
      .op-value{justify-content:flex-end;text-align:right;margin-top:0}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------ data ------------------------------

def add_smoothing(df: pd.DataFrame, window: int = SMOOTH_DAYS) -> pd.DataFrame:
    """Add a centred rolling average and % of peak, per game.

    Peak is the highest single day in the data (the first MAX_DAYS days), so
    zooming the window never rescales the lines. Missing days stay missing.
    """
    df = df.sort_values(["appid", "day"]).copy()
    g = df.groupby("appid")["players"]
    df["smooth"] = g.transform(
        lambda s: s.rolling(window, center=True, min_periods=window // 2 + 1).mean()
    )
    peak = g.transform("max").replace(0, np.nan)
    df["pct"] = 100 * df["players"] / peak
    df["smooth_pct"] = 100 * df["smooth"] / peak
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Loading player history…")
def load_data(mtime: int) -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df = df.loc[df["day"] < MAX_DAYS]
    # Keep the game order from build_launch_data.GAMES (first game = default).
    df["order"] = df.groupby("appid", sort=False).ngroup()
    return add_smoothing(df).sort_values(["order", "day"]).reset_index(drop=True)


def split_list(value) -> list[str]:
    """'Action|RPG' -> ['Action', 'RPG']; blank -> []."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [part.strip() for part in str(value).split("|") if part.strip()]


def prepare_info(info: pd.DataFrame) -> pd.DataFrame:
    """Game details for the filters, indexed by AppID.

    genres_override (filled by hand) replaces Steam's genres when it's set.
    "Free To Play" and "Early Access" are dropped: they're business models,
    not genres (free games are found with the launch-price filter).
    """
    info = info.copy()
    override = info.get("genres_override", pd.Series(index=info.index, dtype=object))
    genres = override.where(override.map(lambda v: bool(split_list(v))), info["genres"])
    info["genre_list"] = genres.map(lambda v: [g for g in split_list(v) if g not in NOT_GENRES])
    info["publisher_list"] = info["publishers"].map(split_list)
    info["year"] = pd.to_datetime(info["release_date"]).dt.year
    info["launch_price_usd"] = pd.to_numeric(info["launch_price_usd"], errors="coerce")
    # Ticked off in the team's review sheet ("Looks Good?" column).
    looks_good = info.get("Looks Good?", pd.Series(index=info.index, dtype=object))
    info["reviewed"] = looks_good.map(lambda v: str(v).strip().casefold() in REVIEWED)
    return info.set_index("appid")


@st.cache_data(show_spinner=False)
def load_info(mtime: int | None) -> pd.DataFrame:
    """data/game_info.csv, prepared for filtering; empty if the file is missing."""
    if mtime is None:
        return pd.DataFrame()
    return prepare_info(pd.read_csv(INFO_PATH))


# A peak flag's hover box wraps its reason at this many characters per line;
# reasons should fit in FLAG_REASON_LINES lines (tests/test_story.py checks).
FLAG_REASON_WIDTH = 64
FLAG_REASON_LINES = 2

PEAK_OUT_COLS = [
    "appid", "day", "peak_date", "label", "reason", "source",
    "players", "pct", "smooth", "smooth_pct", "isHumanVerified",
]


def is_verified(value: object, truthy: set[str] = REVIEWED) -> bool:
    """True when `isHumanVerified` has been checked off (e.g. True, 'Yes', '1')."""
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().casefold() in truthy


def parse_peak_date(value: object) -> pd.Timestamp:
    """Parse ISO ('2025-01-10') or SteamDB ('10 January 2025', '10 Jan 2025') dates."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    text = str(value).strip()
    if not text:
        return pd.NaT
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y"):
        ts = pd.to_datetime(text, format=fmt, errors="coerce")
        if pd.notna(ts):
            return ts
    return pd.NaT


def prepare_peaks(raw: pd.DataFrame, data: pd.DataFrame,
                  reviewed: set[str] = REVIEWED,
                  verified_only: bool = True) -> pd.DataFrame:
    """Resolve peak marker rows onto each game's 180-day curve.

    Supports both SteamDB marker rows (date like '10 January 2025' + optional
    peak_30d like '644,269') and custom rows (ISO date or day + optional
    snap_days, reason, source). Unverified rows (`isHumanVerified` not checked)
    are hidden when `verified_only=True`, and rows outside [0, max_day] are ignored.
    """
    if raw.empty or data.empty or not {"appid", "label"} <= set(raw.columns):
        return pd.DataFrame(columns=PEAK_OUT_COLS)
    if "smooth" not in data.columns or "pct" not in data.columns:
        data = add_smoothing(data)

    max_day = int(data["day"].max())
    by_game = {int(a): g.set_index("day") for a, g in data.groupby("appid")}
    starts = data.loc[data["day"].eq(0)].set_index("appid")["date"].to_dict()
    rows = []

    for rec in raw.to_dict("records"):
        verified = is_verified(rec.get("isHumanVerified"), reviewed)
        if verified_only and not verified:
            continue

        appid_num = pd.to_numeric(rec.get("appid"), errors="coerce")
        if pd.isna(appid_num) or int(appid_num) not in by_game or int(appid_num) not in starts:
            continue
        appid = int(appid_num)
        label = "" if pd.isna(rec.get("label")) else str(rec.get("label")).strip()
        if not label:
            continue

        ts = parse_peak_date(rec.get("date"))
        day_num = pd.to_numeric(rec.get("day"), errors="coerce")
        if pd.notna(ts):
            base_day = int((ts - starts[appid]).days)
        elif pd.notna(day_num):
            base_day = int(round(float(day_num)))
        else:
            continue
        if not (0 <= base_day <= max_day):
            continue

        g = by_game[appid]
        snap = pd.to_numeric(rec.get("snap_days"), errors="coerce")
        p30_raw = rec.get("peak_30d")
        p30 = (pd.to_numeric(str(p30_raw).replace(",", "").strip(), errors="coerce")
               if p30_raw is not None and not pd.isna(p30_raw) else np.nan)

        anchor = base_day
        if pd.notna(snap):
            s = max(0, int(round(float(snap))))
            if s > 0:
                win = g.loc[max(0, base_day - s):min(max_day, base_day + s), "players"].dropna()
                if len(win):
                    anchor = int(win.idxmax())
        elif pd.notna(p30):
            win30 = g.loc[base_day:min(max_day, base_day + 29), "players"].dropna()
            exact = win30[win30.round() == round(float(p30))]
            if len(exact):
                anchor = int(exact.index[0])
            else:
                win7 = g.loc[base_day:min(max_day, base_day + 7), "players"].dropna()
                if len(win7):
                    anchor = int(win7.idxmax())

        if anchor not in g.index:
            continue
        pt = g.loc[anchor]
        if pd.isna(pt["players"]) and pd.isna(pt["smooth"]):
            continue

        reason = "" if pd.isna(rec.get("reason")) else str(rec.get("reason")).strip()
        source = "" if pd.isna(rec.get("source")) else str(rec.get("source")).strip()
        rows.append({
            "appid": appid,
            "day": anchor,
            "peak_date": pt["date"],
            "label": label,
            "reason": reason,
            "source": source,
            "players": float(pt["players"]) if pd.notna(pt["players"]) else np.nan,
            "pct": float(pt["pct"]) if pd.notna(pt["pct"]) else np.nan,
            "smooth": float(pt["smooth"]) if pd.notna(pt["smooth"]) else np.nan,
            "smooth_pct": float(pt["smooth_pct"]) if pd.notna(pt["smooth_pct"]) else np.nan,
            "isHumanVerified": verified,
        })

    if not rows:
        return pd.DataFrame(columns=PEAK_OUT_COLS)
    return pd.DataFrame(rows, columns=PEAK_OUT_COLS).sort_values(["appid", "day"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_peaks(mtime: int | None) -> pd.DataFrame:
    """data/peak_annotations.csv; empty if the file is missing."""
    if mtime is None:
        return pd.DataFrame()
    return pd.read_csv(PEAKS_PATH)


def filter_games(info: pd.DataFrame, genres=(), publishers=(), modes=(),
                 years: tuple | None = None, prices: tuple | None = None) -> set[int]:
    """AppIDs matching every active filter. A game matches a genre or publisher
    filter if it has any of the chosen ones. None or empty = filter not used."""
    keep = pd.Series(True, index=info.index)
    if genres:
        keep &= info["genre_list"].map(lambda gs: bool(set(gs) & set(genres)))
    if publishers:
        keep &= info["publisher_list"].map(lambda ps: bool(set(ps) & set(publishers)))
    if modes:
        keep &= info["main_mode"].isin(modes)
    if years:
        keep &= info["year"].between(*years)
    if prices:
        keep &= info["launch_price_usd"].between(*prices)   # unknown price: excluded
    return set(info.index[keep])


def filter_args(genre: str, game_type: str, years, prices, year_span: tuple,
                price_span: tuple) -> dict:
    """filter_games() arguments for the sidebar's current values; filters left
    at their defaults are not applied."""
    return dict(
        genres=[genre] if genre != ANY_GENRE else (),
        modes=[game_type, "Both"] if game_type != ANY_TYPE else (),   # "Both" fits either
        years=tuple(years) if tuple(years) != tuple(year_span) else None,
        prices=tuple(prices) if tuple(prices) != tuple(price_span) else None,
    )


def option_counts(info: pd.DataFrame, args: dict, field: str, options: list[str]) -> dict:
    """How many games each option would show, given the other active filters
    (like the counts next to filters on shopping sites)."""
    counts = {}
    for option in options:
        trial = dict(args)
        trial[field] = [option, "Both"] if field == "modes" else [option]
        counts[option] = len(filter_games(info, **trial))
    return counts


def leveling_off_day(smooth: pd.Series) -> int | None:
    """Day the decline flattens out (the "knee" of the curve).

    On the smoothed curve from its peak to the end of the data, this is the day
    that sits furthest below a straight line from the peak to the last day
    (the Kneedle method). It doesn't depend on the smoothing much: changing the
    average from 5 to 14 days moves it by a few days at most.
    """
    s = smooth.dropna()
    if len(s) < 4:
        return None
    seg = s.loc[s.idxmax():]
    if len(seg) < 4 or seg.max() == seg.min():
        return None
    x = np.linspace(0, 1, len(seg))
    y = (seg.to_numpy() - seg.min()) / (seg.max() - seg.min())
    gap = (1 - x) - y
    if gap.max() <= 0:
        return None
    return int(seg.index[int(np.argmax(gap))])


def game_stages(game: pd.DataFrame, tail: int = TAIL_DAYS, late_peak_day: int = LATE_PEAK_DAY,
                grows_peak_day: int = GROWS_PEAK_DAY) -> dict:
    """Shape and stages for one game, from its full data.

    Shape (on the 7-day average):
      - "Falls off": busiest in the first two weeks, then declines.
      - "Peaks late": climbs for 2-8 weeks, then declines.
      - "Grows": busiest after ~2 months, or ends above its launch week.

    Stages:
      - Growth: from launch to the top of the 7-day average, if that's 2+ weeks in.
      - Falloff: from the top to the leveling-off day, if the game lost at
        least MIN_FALLOFF_PCT% on the way.
      - Settled / end: the average daily peak over the last `tail` days,
        i.e. where the game ends up.

    "End vs launch week" (last `tail` days vs days 0-6) works for every shape,
    so games that collapse and games that take off sit on one scale.

    Computed once on all MAX_DAYS days, so nothing moves with the window slider.
    """
    game = game.sort_values("day")
    smooth = game.set_index("day")["smooth"]
    top = game["players"].max()
    peak_row = game.loc[game["players"].idxmax()]
    last_day = int(game["day"].max())
    tail_start = last_day - tail + 1
    launch_week = game.loc[game["day"] < LAUNCH_WEEK, "players"].mean()
    end = game.loc[game["day"] >= tail_start, "players"].mean()
    top_day = int(smooth.idxmax())                # top of the 7-day average
    end_vs_launch = 100 * end / launch_week if launch_week > 0 else np.nan

    if top_day >= grows_peak_day or end >= launch_week:
        shape = GROWS
    elif top_day >= late_peak_day:
        shape = LATE_PEAK
    else:
        shape = FALLS_OFF

    out = {
        "shape": shape,
        "peak": top,
        "peak_day": int(peak_row["day"]),
        "peak_date": peak_row["date"],
        "launch_week": launch_week,
        "has_growth": top_day >= late_peak_day,
        "growth_day": top_day,
        "growth_top": smooth.max(),
        "growth_x": smooth.max() / launch_week if launch_week > 0 else np.nan,
        "falloff_start": top_day,
        "has_falloff": False,
        "knee": None,
        "lost_pct": None,
        "falloff_days": None,
        "half_life_days": None,
        "settled": end,
        "settled_pct": 100 * end / top,
        "end_vs_launch": end_vs_launch,
        "last_day": last_day,
        "tail_start": tail_start,
    }
    knee = leveling_off_day(smooth)
    if knee is None or knee <= top_day:
        return out
    kept = smooth[knee] / smooth[top_day]
    lost = 100 * (1 - kept)
    if lost < MIN_FALLOFF_PCT:
        return out
    out.update(
        has_falloff=True,
        knee=knee,
        lost_pct=lost,
        falloff_days=knee - top_day,
        # Kept for the "halves every N days" wording we may switch to later.
        half_life_days=(knee - top_day) * math.log(0.5) / math.log(kept) if 0 < kept < 1 else None,
    )
    return out


def compact(n: float) -> str:
    """67,401 -> '67k', 2,415,714 -> '2.4M'."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{n:.0f}"


def change_text(ratio: float) -> str:
    """1.95 -> '+95%', 4.2 -> '4.2×'."""
    return f"{ratio:.1f}×" if ratio >= 2 else f"+{100 * (ratio - 1):.0f}%"


def up_text(ratio: float) -> str:
    """Card headline: 1.28 -> 'Up 28%', 5.3 -> 'Up 5.3×'."""
    return f"Up {ratio:.1f}×" if ratio >= 2 else f"Up {100 * (ratio - 1):.0f}%"


def vs_launch_text(pct: float) -> str:
    """Where a game ends up, compared with its launch week."""
    return f"{pct / 100:.1f}× launch week" if pct >= 200 else f"{pct:.0f}% of launch week"


def growth_text(s: dict) -> str:
    ratio = s["growth_x"]
    return (f"up {ratio:.1f}× by day {s['growth_day']}" if ratio >= 2
            else f"up {100 * (ratio - 1):.0f}% by day {s['growth_day']}")


def falloff_text(s: dict) -> str:
    return f"lost {s['lost_pct']:.0f}% in {s['falloff_days']} days"


def settled_text(s: dict) -> str:
    return f"≈ {compact(s['settled'])} players ({vs_launch_text(s['end_vs_launch'])})"


def shape_summary(s: dict) -> str:
    """One line per game: shape, then its stages, then where it ends up."""
    parts = []
    if s["has_growth"]:
        parts.append(growth_text(s))
    if s["has_falloff"]:
        parts.append(falloff_text(s))
    parts.append(f"ends at {vs_launch_text(s['end_vs_launch'])}")
    return f"{SHAPE_ICON[s['shape']]} {s['shape']}: " + ", ".join(parts)


# ----------------------------- charts -----------------------------

def day_label(day: int) -> str:
    return "Launch day" if day == 0 else f"Day {day} after launch"


def hover_text(game: pd.DataFrame, name: str) -> list[str]:
    return [
        f"<b>{escape(name)}</b><br>{day_label(r.day)} ({r.date:%b %d, %Y})<br>"
        f"Peak that day: {r.players:,.0f} players ({r.pct:.0f}% of top)<br>"
        f"7-day average: {r.smooth:,.0f} ({r.smooth_pct:.0f}%)"
        for r in game.itertuples()
    ]


def to_x(game: pd.DataFrame, day: float, axis: str):
    """Position of a day number on the chosen axis."""
    if axis == SINCE_RELEASE:
        return day
    return game["date"].iloc[0] + pd.Timedelta(float(day), unit="D")


def x_range(data: pd.DataFrame, ids: list[int], axis: str, days: int):
    if axis == CALENDAR:
        sel = data.loc[data["appid"].isin(ids)]
        start = sel.loc[sel["day"].eq(0), "date"].min()
        end = sel.loc[sel["day"].eq(days - 1), "date"].max()
        # Same padding as the days axis ([-1, days]): one day before day 0 and one
        # after the last day, so switching axes doesn't resize the curve.
        return [start - pd.Timedelta(1, unit="D"), end + pd.Timedelta(1, unit="D")]
    return [-1, days]


def style_axes(fig: go.Figure, units: str, **where) -> None:
    fig.update_xaxes(showline=True, linecolor=GRID, gridcolor=GRID, zeroline=False,
                     tickfont=dict(color=TICK, size=14), **where)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TICK, size=14),
                     rangemode="tozero", ticksuffix="%" if units == PCT else "",
                     range=[0, 105] if units == PCT else None, **where)


def activity_columns(units: str) -> tuple[str, str]:
    return ("pct", "smooth_pct") if units == PCT else ("players", "smooth")


def compare_activity(data: pd.DataFrame, ids: list[int], axis: str,
                     endpoints: tuple[int | date, int | date], units: str, curve: str) -> pd.DataFrame:
    """Compare the plotted values at two exact X coordinates for each game."""
    x_col = "date" if axis == CALENDAR else "day"
    coordinates = [pd.Timestamp(point) for point in endpoints] if axis == CALENDAR else list(endpoints)
    raw, smooth = activity_columns(units)
    value_col = raw if curve == DAILY_PEAK else smooth
    selected = data.loc[data["appid"].isin(ids) & data[x_col].isin(coordinates)]
    values = selected.pivot(index="appid", columns=x_col, values=value_col)
    result = values.reindex(index=ids, columns=coordinates)
    result.columns = ["A", "B"]
    result["Change"] = result["B"] - result["A"]
    if units == PLAYERS:
        result["Change (%)"] = 100 * result["Change"] / result["A"].replace(0, np.nan)
    return result


def dim_stage_markers(fig: go.Figure, opacity: float) -> None:
    """Fade the dashed and dotted stage lines to `opacity`, keeping the focus
    fading: a line already fainter than REFERENCE_OPACITY stays that much fainter."""
    for shape in fig.layout.shapes:
        if shape.type == "line" and shape.line.dash in ("dash", "dot"):
            scale = (shape.opacity / REFERENCE_OPACITY
                     if shape.opacity is not None and shape.opacity < REFERENCE_OPACITY else 1)
            shape.opacity = opacity * scale


def comparison_day_label(point: int | date, release_date: date | None) -> str:
    day = (point - release_date).days if release_date is not None else point
    return f"Day {day}"


def label_comparison_zoom(fig: go.Figure, endpoints: tuple[int | date, int | date],
                          release_date: date | None) -> None:
    """Label the zoom edges, or mark the center of a single-day selection."""
    points = sorted(set(endpoints))
    for index, point in enumerate(points):
        label = comparison_day_label(point, release_date)
        if len(points) == 1:
            fig.add_shape(xref="x", yref="y domain", y0=0, y1=1, type="line", x0=point, x1=point,
                          name=label, layer="below", opacity=.8,
                          line=dict(color=COMPARISON_LINE, width=1, dash="longdash"))
        anchor = "left" if index == 0 and len(points) == 2 else "right"
        fig.add_annotation(
            xref="x", yref="y domain", x=point, y=1, text=label,
            xanchor=anchor, xshift=4 if anchor == "left" else -4,
            yanchor="top", yshift=-4,
            bgcolor="rgba(22,32,45,.85)", borderpad=1, showarrow=False,
            font=dict(color=COMPARISON_INK, size=13, weight=600),
        )


def comparison_box_range(box: dict, axis: str, bounds: tuple[int | date, int | date]
                         ) -> tuple[int | date, int | date] | None:
    """Snap the box's X edges to whole days without reading Y or selected points."""
    x = box.get("x")
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        return None
    try:
        if axis == CALENDAR:
            dates = [pd.Timestamp(value, unit="ms") if isinstance(value, (int, float))
                     else pd.Timestamp(value) for value in x]
            points = [(value + pd.Timedelta(12, unit="h")).date() for value in dates]
        else:
            points = [math.floor(float(value) + .5) for value in x]
    except (TypeError, ValueError, OverflowError):
        return None
    if any(pd.isna(point) for point in points):
        return None
    lower, upper = bounds
    a, b = sorted(min(upper, max(lower, point)) for point in points)
    return a, b


def base_layout(fig: go.Figure, height: int | None) -> None:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK, size=14),
        margin=dict(l=10, r=10, t=12, b=6), height=height, hovermode="closest",
        # Light hover card with dark text, like Steam's game hover cards.
        hoverlabel=dict(bgcolor="#c6d4df", bordercolor="#c6d4df",
                        font=dict(color="#1b2838", family=FONT, size=14)),
        # Legends in one place on every chart: top left, above the plot.
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", title=""),
        # No transition animation: when a game is added, the chart changes size and
        # content at once, and Plotly's animation then leaves it half-redrawn
        # (lines cut off, axis in the wrong place).
        uirevision="keep",
        hoverdistance=HOVER_REACH,
    )


def tint(hex_color: str, alpha: float) -> str:
    """'#1a9fff', .13 -> 'rgba(26,159,255,0.13)'."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def desaturate_flag_colors(hex_color: str, sat_scale: float = 0.60,
                           fill_light: float = 0.32) -> tuple[str, str]:
    """Return (fill_hex, stroke_hex) matching `hex_color` with slightly lower saturation
    and darkened fill so white badge text stays crisp on every palette slot."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    fl = min(l, fill_light) if l > fill_light else l * 0.85 + fill_light * 0.15
    fr, fg, fb = colorsys.hls_to_rgb(h, fl, s * sat_scale)
    sr, sg, sb = colorsys.hls_to_rgb(h, min(max(l, 0.45), 0.62), s * (sat_scale + 0.08))
    fill_hex = f"#{int(round(fr * 255)):02x}{int(round(fg * 255)):02x}{int(round(fb * 255)):02x}"
    stroke_hex = f"#{int(round(sr * 255)):02x}{int(round(sg * 255)):02x}{int(round(sb * 255)):02x}"
    return fill_hex, stroke_hex


def assign_game_colors(picked: list[int], previous: dict[int, str]) -> dict[int, str]:
    """Preserve colors for still-selected games and assign free slots in palette order."""
    reserved = {appid: previous[appid] for appid in picked if appid in previous}
    used = set(reserved.values())
    available = iter(color for color in PALETTE if color not in used)
    return {appid: reserved[appid] if appid in reserved else next(available) for appid in picked}


# Focus, with several games on one chart: clicking a game's line (or its stage
# bar) draws it bold and fades the others; clicking anywhere else shows them all.
NORMAL = dict(width=2.5, opacity=1)
FOCUSED = dict(width=3.5, opacity=1)
FADED = dict(width=2, opacity=.22)
DASHBOARD_DAILY_OPACITY = .47
# How close (px) the pointer must be to a line to hover or click it.
HOVER_REACH = 12
# Plotly reports the point nearest the pointer, not the nearest line. One point
# per day is too sparse where a line drops steeply (neighbouring days can be 40+
# px apart, and another game's point may be nearer), so each clickable line gets
# invisible points every quarter day.
HIT_STEP = .25
_HIDDEN = dict(marker=dict(opacity=0))


def add_hit_points(fig: go.Figure, game: pd.DataFrame, y_col: str, axis: str,
                   text: list[str], tag: int, legendgroup: str | None = None) -> None:
    """Invisible, clickable points along one game's line, every HIT_STEP days,
    carrying the game's AppID. Their hover text is the nearest day's."""
    days = game["day"].to_numpy(dtype=float)
    y = game[y_col].to_numpy(dtype=float)
    fine = np.arange(days[0], days[-1] + 1e-9, HIT_STEP)
    lo = np.clip(np.searchsorted(days, fine, side="right") - 1, 0, len(days) - 1)
    hi = np.clip(lo + 1, 0, len(days) - 1)
    keep = ~(np.isnan(y[lo]) | np.isnan(y[hi]))           # no points across data gaps
    fine = fine[keep]
    fine_y = np.interp(fine, days, np.nan_to_num(y))
    x = (fine if axis == SINCE_RELEASE
         else game["date"].iloc[0] + pd.to_timedelta(fine - days[0], unit="D"))
    nearest = np.clip(np.rint(fine - days[0]).astype(int), 0, len(text) - 1)
    fig.add_trace(go.Scatter(
        x=x, y=fine_y, mode="markers", marker=dict(size=4, opacity=0), showlegend=False,
        legendgroup=legendgroup,
        customdata=[tag] * len(fine), text=[text[i] for i in nearest],
        hovertemplate="%{text}<extra></extra>", selected=_HIDDEN, unselected=_HIDDEN,
    ))


def add_game(fig: go.Figure, game: pd.DataFrame, name: str, color: str, units: str,
             axis: str, show_daily: bool, legend: bool, fill_average: bool,
             legend_name: str | None = None, emphasize_daily: bool = False,
             look: dict | None = None, tag: int | None = None,
             legendgroup: str | None = None, daily_opacity: float = .35, **where) -> None:
    """One game's lines. `emphasize_daily` swaps which of its two lines is thick.
    With several games on one chart, `look` (width, opacity) sets the game's
    weight for focus, and `tag` (its AppID) makes its lines clickable: a click
    near them reports it back (see on_focus)."""
    raw, smooth = activity_columns(units)
    x = game["date"] if axis == CALENDAR else game["day"]
    text = hover_text(game, name)
    legend_group = legendgroup if legendgroup is not None else (name if legend and show_daily else None)
    look = look or NORMAL
    front = dict(width=look["width"], opacity=look["opacity"])
    back = dict(width=1, opacity=.35 * look["opacity"])
    daily_back = dict(back, opacity=daily_opacity * look["opacity"])
    daily_look, average_look = (front, back) if emphasize_daily else (daily_back, front)
    # Clickable lines: hover and clicks go to the hit points instead. The lines
    # still carry the AppID, for clicks on the game's name in the legend.
    hover = (dict(hoverinfo="skip", customdata=[tag] * len(game)) if tag is not None else {})
    if show_daily:
        fig.add_trace(go.Scatter(
            x=x, y=game[raw], mode="lines", name=f"{name} · daily peak",
            line=dict(color=color, width=daily_look["width"]),
            opacity=daily_look["opacity"], connectgaps=False,
            text=text, hovertemplate="%{text}<extra></extra>", showlegend=False,
            legendgroup=legend_group, **hover,
        ), **where)
    fig.add_trace(go.Scatter(
        x=x, y=game[smooth], mode="lines", name=legend_name or name, connectgaps=False,
        line=dict(color=color, width=average_look["width"]),
        opacity=average_look["opacity"], text=text,
        # Keep the soft fill under the average for charts with one game per plot.
        fill="tozeroy" if fill_average else None, fillcolor=tint(color, .13),
        hovertemplate="%{text}<extra></extra>", showlegend=legend, legendgroup=legend_group,
        **hover,
    ), **where)
    if tag is not None:
        # Along the 7-day average in both emphasis modes: the daily line stays
        # within a few pixels of it, and the chart is otherwise the same.
        add_hit_points(fig, game, smooth, axis, text, tag, legendgroup=legend_group)


def add_stage_bands(fig: go.Figure, game: pd.DataFrame, s: dict, units: str, axis: str,
                    days: int, labels: bool, xref: str = "x", yref: str = "y") -> None:
    """Shade each stage: growth, falloff, settled.

    Labels go where the curve isn't: growth labels top-left (a rising curve
    starts low), falloff and settled labels top-right of their bands (a falling
    curve ends low), and a grower's end label bottom-right (it ends high).
    """
    end = s["last_day"] + 0.5
    paper = f"{yref} domain"     # 0 = bottom of this plot, 1 = top

    def band(x0, x1, tint):
        fig.add_shape(type="rect", xref=xref, yref=paper, x0=to_x(game, x0, axis),
                      x1=to_x(game, x1, axis), y0=0, y1=1, fillcolor=tint,
                      line_width=0, layer="below")

    def label(day, text, color, right, top=True):
        fig.add_annotation(
            x=to_x(game, day, axis), y=0.97 if top else 0.04, xref=xref, yref=paper,
            xanchor="right" if right else "left", yanchor="top" if top else "bottom",
            showarrow=False, align="right" if right else "left", text=text,
            font=dict(size=14, color=color), xshift=-8 if right else 8,
        )

    if s["has_growth"]:
        band(-0.5, s["growth_day"], GROWTH_TINT)
        if labels:
            label(0, f"<b>GROWTH</b><br>{growth_text(s)}", GROWTH_INK, right=False)

    if s["has_falloff"]:
        start, knee = s["falloff_start"], s["knee"]
        band(start, knee, FALLOFF_TINT)
        band(knee, end, SETTLED_TINT)
        fig.add_shape(type="line", xref=xref, yref=paper, x0=to_x(game, knee, axis),
                      x1=to_x(game, knee, axis), y0=0, y1=1,
                      line=dict(color=SETTLED_INK, width=1.3, dash="dash"))
        if labels:
            # Keep the falloff label inside the visible window when it's zoomed in.
            label(min(knee, days - 1), f"<b>FALLOFF</b><br>{falloff_text(s)}",
                  FALLOFF_INK, right=True)
            if days - 1 - knee >= 35:   # only when the settled band has room in the window
                label(knee, f"<b>SETTLED</b> from day {knee}<br>{settled_text(s)}",
                      SETTLED_INK, right=False)
    else:
        if labels and days - 1 >= s["tail_start"]:
            label(days - 1, f"<b>DAYS {s['tail_start']}–{s['last_day']}</b><br>{settled_text(s)}",
                  SETTLED_INK, right=True, top=False)


def turning_day(s: dict) -> int | None:
    """The day that links a game's curve to its stage bar: where the falloff
    levels off, or where a growing game peaks."""
    if s["has_falloff"]:
        return s["knee"]
    if s["has_growth"]:
        return s["growth_day"]
    return None


REFERENCE_LINE = dict(width=1.5, dash="dot")
REFERENCE_OPACITY = .55     # see-through, so it never hides the text in the bars


def strip_left_margin(ids: list[int], names: dict) -> int:
    """Reserve room for the full-size game names in Data Story."""
    return int(min(290, 7 * max(len(names[i]) for i in ids) + 44))


def dashboard_stage_labels(ids: list[int], names: dict, max_margin: int = STAGE_LABEL_MAX_MARGIN
                           ) -> tuple[dict[int, list[str]], int]:
    """Fit at most two label lines and return the left margin shared by both plots."""
    line_limit = (max_margin - STAGE_LABEL_EXTRA_SPACE) // STAGE_LABEL_CHAR_WIDTH
    labels = {appid: wrap(names[appid], width=line_limit, max_lines=2, placeholder="…")
              for appid in ids}
    longest = max(len(line) for lines in labels.values() for line in lines)
    left = longest * STAGE_LABEL_CHAR_WIDTH + STAGE_LABEL_EXTRA_SPACE
    return labels, max(STAGE_LABEL_MIN_MARGIN, min(max_margin, left))


def strip_height(ids: list[int], labels: dict[int, list[str]] | None = None) -> int:
    """Height (px) of the stage bars chart."""
    full_rows = len(ids) <= STRIP_FULL_ROWS or (labels and any(len(lines) > 1 for lines in labels.values()))
    row = STRIP_ROW if full_rows else STRIP_ROW_MANY
    return row * len(ids) + 58


def stage_strip(data: pd.DataFrame, ids: list[int], stages: dict, names: dict, colors: dict,
                days: int, left: int, labels: dict[int, list[str]] | None = None,
                focus: int | None = None) -> go.Figure:
    """One bar per game on the days axis: ↗ growth, ↘ falloff, then where it ends up.
    With a game in focus, the other games' bars fade, as their lines do above."""
    fig = go.Figure()
    ticktext = []
    for pos, appid in enumerate(reversed(ids)):   # first game on top
        s, name, color = stages[appid], names[appid], colors[appid]
        end = s["last_day"] + 1
        end_label = f"≈ {compact(s['settled'])} · {vs_launch_text(s['end_vs_launch'])}"
        segments = []
        if s["has_growth"]:
            segments.append((0, s["growth_day"], f"↗ {change_text(s['growth_x'])}", .45,
                             f"Growth: {growth_text(s)}"))
        else:
            segments.append((0, s["falloff_start"], "", .15,
                             f"Launch: peak {s['peak']:,.0f} players on day {s['peak_day']}"))
        if s["has_falloff"]:
            start, knee = s["falloff_start"], s["knee"]
            segments += [
                (start, knee, f"↘ −{s['lost_pct']:.0f}% in {s['falloff_days']}d", .85,
                 f"Falloff: {falloff_text(s)} (days {start}–{knee})"),
                (knee, end, end_label, .25, f"Settled from day {knee}: {settled_text(s)}"),
            ]
        else:
            rest_start = s["growth_day"] if s["has_growth"] else s["falloff_start"]
            if s["has_growth"] and end - rest_start < 40:
                # No room after the growth: show where it ends up on the growth bar.
                x0, x1, text, alpha, hover = segments[0]
                segments[0] = (x0, x1, f"{text} · ends {vs_launch_text(s['end_vs_launch'])}",
                               alpha, f"{hover}; days {s['tail_start']}–{s['last_day']}: "
                                      f"{settled_text(s)}")
            segments.append((rest_start, end, end_label if end - rest_start >= 40 else "", .25,
                             f"Days {s['tail_start']}–{s['last_day']}: {settled_text(s)}"))
        label = "<br>".join(map(escape, labels[appid])) if labels is not None else name
        ticktext.append(f"{label}  {SHAPE_ICON[s['shape']]}")
        for x0, x1, text, alpha, hover in segments:
            if x1 <= x0:
                continue
            fig.add_trace(go.Bar(
                x=[x1 - x0], base=[x0], y=[pos], orientation="h",
                marker=dict(color=color, opacity=alpha, line_width=0),
                text=[text], textposition="inside", insidetextanchor="middle",
                textfont=dict(size=13, color="#FFFFFF" if alpha > .5 else INK),
                hovertemplate=(f"<b>{escape(name)}</b> · {escape(s['shape'])}<br>"
                               f"{escape(hover)}<extra></extra>"),
                showlegend=False, width=.78, customdata=[appid],
                opacity=FADED["opacity"] * 1.5 if faded(appid, focus) else 1,
            ))
    # Reference lines: continue each game's dotted line from the chart above
    # down to the edge of its bar segment. Rows are bottom-up in reversed(ids).
    rows = len(ids)
    for pos, appid in enumerate(reversed(ids)):
        day = turning_day(stages[appid])
        if day is None:
            continue
        bar_top = (pos + .39 + .5) / rows          # top edge of this row's bar, in plot fractions
        # Starts above the plot (y0 > 1) so it meets the line coming down from the chart above.
        fig.add_shape(type="line", xref="x", yref="paper", x0=day, x1=day, y0=1.3, y1=bar_top,
                      line=dict(color=colors[appid], **REFERENCE_LINE), layer="above",
                      opacity=reference_opacity(appid, focus))
    fig.update_yaxes(range=[-.5, rows - .5], tickvals=list(range(rows)), ticktext=ticktext)
    base_layout(fig, strip_height(ids, labels))
    fig.update_layout(barmode="overlay", uniformtext=dict(minsize=9, mode="hide"),
                      margin=dict(l=left, r=10, t=4, b=6))
    fig.update_yaxes(showgrid=False, zeroline=False, automargin=False,
                     tickfont=dict(color=INK, size=STAGE_LABEL_FONT_SIZE if labels is not None else 14))
    fig.update_xaxes(showgrid=False, showline=True, linecolor=GRID, zeroline=False,
                     tickfont=dict(color=TICK, size=14), range=x_range(data, ids, SINCE_RELEASE, days),
                     title=SINCE_RELEASE)
    # The bars are for clicking, not dragging: with chart clicks on, Streamlit
    # switches dragging to "pan", which slid the bars out of view.
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def add_peak_flags(fig: go.Figure, game: pd.DataFrame, game_peaks: pd.DataFrame | None,
                   name: str, color: str, units: str, axis: str, days: int,
                   show_daily: bool, placed_days: list[int] | None = None,
                   legendgroup: str | None = None, faded_game: bool = False,
                   tag: int | None = None,
                   xref: str = "x", yref: str = "y", **where) -> bool:
    """Draw compact flag badges ('⚑ Label') with pointer lines above annotated peaks.

    Returns True if at least one flag falls inside the visible `days` window.
    """
    if game_peaks is None or game_peaks.empty or game.empty:
        return False
    vis = game_peaks.loc[game_peaks["day"] < days]
    if vis.empty:
        return False

    placed = placed_days if placed_days is not None else []
    flag_fill, flag_stroke = desaturate_flag_colors(color)
    ann_name = f"peak_{legendgroup}" if legendgroup else None
    dot_opacity = .25 if faded_game else 1.0
    added = False
    for p in vis.itertuples():
        if show_daily:
            primary = p.pct if units == PCT else p.players
            fallback = p.smooth_pct if units == PCT else p.smooth
            y_val = primary if pd.notna(primary) else fallback
        else:
            y_val = p.smooth_pct if units == PCT else p.smooth
        if pd.isna(y_val):
            continue

        x_val = to_x(game, p.day, axis)
        head = f"<b>{escape(name)} · ⚑ {escape(p.label)}</b>"
        count_txt = f" · {p.players:,.0f} peak players" if pd.notna(p.players) else ""
        stats = f"{day_label(int(p.day))} ({p.peak_date:%b %d, %Y}){count_txt}"
        if p.reason:
            wrapped = "<br>".join(escape(line) for line in wrap(p.reason, width=FLAG_REASON_WIDTH))
            tip = f"{head}<br>{stats}<br>{wrapped}"
        else:
            tip = f"{head}<br>{stats}"

        marker_style = dict(size=7, color=flag_stroke, opacity=dot_opacity,
                            line=dict(width=1.5, color=HEADING))
        fig.add_trace(go.Scatter(
            x=[x_val], y=[y_val], mode="markers", showlegend=False,
            legendgroup=legendgroup,
            customdata=[tag] if tag is not None else None,
            marker=marker_style,
            selected=dict(marker=dict(opacity=dot_opacity)),
            unselected=dict(marker=dict(opacity=dot_opacity)),
            hovertemplate=f"{tip}<extra></extra>",
        ), **where)
        if units == PLAYERS:
            # Invisible headroom point in the same legendgroup so Plotly autorange
            # leaves room for the flag badge even after isolating a trace via legend.
            pad_mult = 1.24 if where else 1.18
            fig.add_trace(go.Scatter(
                x=[x_val], y=[float(y_val) * pad_mult], mode="markers", showlegend=False,
                legendgroup=legendgroup, hoverinfo="skip", marker=dict(size=1, opacity=0),
                selected=_HIDDEN, unselected=_HIDDEN,
            ), **where)

        near = sum(1 for d in placed if abs(d - int(p.day)) <= 18)
        placed.append(int(p.day))
        ay = -24 - 22 * (near % 2)
        if p.day <= max(8, int(0.08 * days)):
            xanchor = "left"
        elif p.day >= days - max(10, int(0.10 * days)):
            xanchor = "right"
        else:
            xanchor = "center"

        fig.add_annotation(
            name=ann_name,
            x=x_val, y=y_val, xref=xref, yref=yref,
            text=f"<b>⚑ {escape(p.label)}</b>",
            opacity=.28 if faded_game else 1.0,
            showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=flag_stroke,
            ax=0, ay=ay, xanchor=xanchor, yanchor="bottom",
            bgcolor=tint(flag_fill, .62), bordercolor=flag_stroke, borderwidth=1.5, borderpad=4,
            font=dict(size=13, color=HEADING, family=FONT),
            hovertext=tip,
            hoverlabel=dict(bgcolor="#c6d4df", bordercolor="#c6d4df",
                            font=dict(color="#1b2838", family=FONT, size=13)),
        )
        added = True
    return added


BACKGROUND = "background"     # customdata of the click catcher


def add_click_catcher(fig: go.Figure, data: pd.DataFrame, ids: list[int], units: str,
                      axis: str, days: int, has_flags: bool = False) -> None:
    """One invisible bar behind the lines, covering the whole plot, so a click on
    empty space reaches the app too (Plotly only reports clicks on points, and a
    bar is one). Lines still win the hover and the click wherever they're near
    the pointer. The y range is fixed here, so the bar can't stretch the axis."""
    x0, x1 = x_range(data, ids, axis, days)
    if units == PCT:
        top = 118 if has_flags else 105
    else:
        top = data.loc[data["appid"].isin(ids), "players"].max() * (1.18 if has_flags else 1.05)
        fig.update_yaxes(range=[0, top])
    span = x1 - x0
    width = span.total_seconds() * 1000 if axis == CALENDAR else span   # dates: milliseconds
    fig.add_trace(go.Bar(
        x=[x0 + span / 2], y=[top], width=[width], base=0, customdata=[BACKGROUND],
        marker=dict(color="rgba(0,0,0,0)", line_width=0), hoverinfo="none",
        showlegend=False, selected=_HIDDEN, unselected=_HIDDEN,
    ))
    fig.data = (fig.data[-1],) + fig.data[:-1]       # behind everything else


def faded(appid: int, focus: int | None) -> bool:
    return focus is not None and appid != focus


def reference_opacity(appid: int, focus: int | None) -> float:
    return REFERENCE_OPACITY * (.35 if faded(appid, focus) else 1)


def trend_chart(data: pd.DataFrame, ids: list[int], stages: dict, colors: dict, names: dict,
                units: str, axis: str, days: int, left: int | None = None,
                labels: dict[int, list[str]] | None = None, curve: str | None = None,
                show_stage_labels: bool = True, focus: int | None = None,
                clickable: bool = False, peaks: pd.DataFrame | None = None,
                dashboard: bool = False) -> go.Figure:
    """The line chart. It has no fixed height: it stretches to the bottom of the
    window (see the chart box on the page). With several games on the days axis,
    the stage bars are a separate chart below it (`stage_strip`), lined up through
    the shared left margin `left`.

    With several games, `focus` is the game drawn bold, with the others faded.
    `clickable` makes the lines and the background report clicks (see on_focus)."""
    single = len(ids) == 1
    strip = left is not None
    # With several games, a legend names each line (top left, above the chart);
    # clicking a name focuses that game. Full names, on one line each. The
    # dashboard names its games in a title above the chart instead (chart_title).
    legend = not single and not dashboard
    fig = go.Figure()
    # The focused game is drawn last, so it's on top; legendrank keeps the legend order.
    for appid in sorted(ids, key=lambda a: a == focus):
        legend_name = None
        look = FOCUSED if appid == focus else FADED if faded(appid, focus) else NORMAL
        add_game(fig, data.loc[data["appid"].eq(appid)], names[appid], colors[appid],
                 units, axis, show_daily=single or curve is not None, legend=legend,
                 fill_average=single, legend_name=legend_name, emphasize_daily=curve == DAILY_PEAK,
                 daily_opacity=DASHBOARD_DAILY_OPACITY if dashboard else .35,
                 look=look, tag=appid if clickable else None, legendgroup=str(appid))
        for trace in fig.data:
            if trace.legendrank is None and trace.showlegend:
                trace.legendrank = 1000 + ids.index(appid)
    if single:
        appid = ids[0]
        add_stage_bands(fig, data.loc[data["appid"].eq(appid)], stages[appid],
                        units, axis, days, labels=show_stage_labels)
    placed_days: list[int] = []
    has_flags = False
    flag_daily = single or curve == DAILY_PEAK
    if peaks is not None and not peaks.empty:
        for appid in sorted(ids, key=lambda a: a == focus):
            gp = peaks.loc[peaks["appid"].eq(appid)]
            if add_peak_flags(fig, data.loc[data["appid"].eq(appid)], gp, names[appid],
                              colors[appid], units, axis, days, show_daily=flag_daily,
                              placed_days=placed_days, legendgroup=str(appid),
                              faded_game=faded(appid, focus),
                              tag=appid if clickable else None):
                has_flags = True
    base_layout(fig, None)
    style_axes(fig, units)
    if has_flags and units == PCT:
        fig.update_yaxes(range=[0, 118], tickvals=[0, 20, 40, 60, 80, 100])
    if clickable:
        add_click_catcher(fig, data, ids, units, axis, days, has_flags=has_flags)
    fig.update_xaxes(range=x_range(data, ids, axis, days),
                     title=SINCE_RELEASE if axis == SINCE_RELEASE and not strip else None)
    fig.update_yaxes(title="Share of peak players" if units == PCT else "Players online at once")
    if strip:
        # The stage bars below carry the days axis; this chart's bottom edge meets
        # them, and each game's dotted reference line runs from its curve down into
        # its bar (see stage_strip).
        fig.update_xaxes(showticklabels=False, title=None, ticks="")
        fig.update_layout(margin=dict(l=left, r=10, t=12, b=10))
        fig.update_yaxes(automargin=False)
        y_col = "smooth_pct" if units == PCT else "smooth"
        for appid in ids:
            s = stages[appid]
            day = turning_day(s)
            game = data.loc[data["appid"].eq(appid)].set_index("day")
            if day is None or day not in game.index or pd.isna(game.loc[day, y_col]):
                continue
            y = game.loc[day, y_col]
            # Runs past the bottom edge (y0 < 0) into the margin, so it meets the
            # line in the stage bars below without a gap.
            fig.add_shape(type="line", xref="x", yref="paper", x0=day, x1=day, y0=-.2, y1=1,
                          line=dict(color=colors[appid], **REFERENCE_LINE), layer="below",
                          opacity=reference_opacity(appid, focus))
            what = (f"levels off on day {day}, after losing {s['lost_pct']:.0f}% from its peak"
                    if s["has_falloff"] else f"peaks on day {day}")
            fig.add_trace(go.Scatter(
                x=[day], y=[y], mode="markers", showlegend=False, customdata=[appid],
                marker=dict(size=16, color=colors[appid], opacity=0),   # hover target only
                hovertemplate=f"<b>{escape(names[appid])}</b><br>{escape(what)}<extra></extra>",
            ))
    return fig


def headline_text(s: dict) -> tuple[str, str]:
    """The one number a panel title shows, and its color."""
    if s["has_falloff"]:
        return f"−{s['lost_pct']:.0f}% in {s['falloff_days']} days", FALLOFF_INK
    if s["has_growth"]:
        return f"up {change_text(s['growth_x'])} by day {s['growth_day']}", GROWTH_INK
    return "", INK


def small_multiples(data: pd.DataFrame, ids: list[int], stages: dict, colors: dict,
                    names: dict, units: str, axis: str, days: int,
                    dashboard: bool = False, curve: str = AVERAGE,
                    peaks: pd.DataFrame | None = None) -> go.Figure:
    """One panel per game. No fixed height: it stretches to the window like the
    line chart (see the chart box on the page)."""
    ncols = 2
    nrows = math.ceil(len(ids) / ncols)
    titles = None
    if not dashboard:
        # Data Story uses the compact, inline headings.
        titles = []
        for i in ids:
            text, color = headline_text(stages[i])
            titles.append(f"<b>{escape(names[i])}</b>"
                          + (f"   <span style='color:{color}'>{escape(text)}</span>" if text else ""))
        top, bottom = 44, 10
        vertical_spacing = .14 if nrows > 1 else .1
    else:
        top, bottom = 68, 48
        # Leave room for the next header and the preceding row's x tick labels.
        min_plot_height = PANEL_MIN_HEIGHT * nrows - top - bottom
        vertical_spacing = PANEL_ROW_GAP / min_plot_height if nrows > 1 else 0
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles,
                        vertical_spacing=vertical_spacing, horizontal_spacing=.07)
    for i, appid in enumerate(ids):
        r, c = divmod(i, ncols)
        where = dict(row=r + 1, col=c + 1)
        game = data.loc[data["appid"].eq(appid)]
        add_game(fig, game, names[appid], colors[appid], units, axis,
                 show_daily=True, legend=False, fill_average=True,
                 daily_opacity=DASHBOARD_DAILY_OPACITY if dashboard else .35,
                 emphasize_daily=curve == DAILY_PEAK, legendgroup=str(appid), **where)
        n = r * ncols + c + 1
        suffix = "" if n == 1 else str(n)
        add_stage_bands(fig, game, stages[appid], units, axis, days, labels=False,
                        xref=f"x{suffix}", yref=f"y{suffix}")
        style_axes(fig, units, **where)
        fig.update_xaxes(range=x_range(data, [appid], axis, days), **where)
        if axis == SINCE_RELEASE and r == nrows - 1:
            fig.update_xaxes(title=SINCE_RELEASE, **where)
        if dashboard:
            title = PANEL_NAMES.get(appid, names[appid])
            compact_title = shorten(title, width=24, placeholder="…")
            lines = wrap(title, width=13, max_lines=2, placeholder="…")
            wrapped_title = "<br>".join(map(escape, lines))
            summary, color = headline_text(stages[appid])
            separator = " in " if stages[appid]["has_falloff"] else " by "
            metric, joiner, detail = summary.partition(separator)
            stats = (
                f'<span style="color:{color};font-weight:600">{escape(metric)}</span>'
                f'<span style="color:{MUTED};font-size:13px">{escape(joiner + detail)}</span>'
            )
            header = dict(y=1, xref=f"x{suffix} domain", yref=f"y{suffix} domain",
                          yanchor="bottom", showarrow=False)
            # Keep these in groups of three for the responsive styles below.
            fig.add_annotation(**header, x=0, xanchor="left", yshift=5,
                               text=f"<b>{escape(compact_title)}</b>", font=dict(size=20, color=HEADING))
            fig.add_annotation(**header, x=0, xanchor="left", yshift=24, align="left",
                               text=f"<b>{wrapped_title}</b>", font=dict(size=16, color=HEADING), opacity=0)
            fig.add_annotation(**header, x=1, xanchor="right", yshift=5,
                               text=stats, font=dict(size=16))
    base_layout(fig, None)
    fig.update_layout(margin=dict(l=10, r=10, t=top, b=bottom))
    if titles is not None:
        for i, ann in enumerate(fig.layout.annotations[:len(ids)]):
            suffix = "" if i == 0 else str(i + 1)
            ann.update(x=fig.layout[f"xaxis{suffix}"].domain[0], xanchor="left", align="left",
                       font=dict(size=17, color=HEADING, family=FONT))
    # Add peak flags after all panel header annotations so data-index offsets stay intact.
    if peaks is not None and not peaks.empty:
        for i, appid in enumerate(ids):
            r, c = divmod(i, ncols)
            where = dict(row=r + 1, col=c + 1)
            n = r * ncols + c + 1
            suffix = "" if n == 1 else str(n)
            game = data.loc[data["appid"].eq(appid)]
            gp = peaks.loc[peaks["appid"].eq(appid)]
            if add_peak_flags(
                fig, game, gp, names[appid], colors[appid], units, axis, days,
                show_daily=True, legendgroup=str(appid),
                xref=f"x{suffix}", yref=f"y{suffix}", **where,
            ) and units == PCT:
                fig.update_yaxes(range=[0, 124], tickvals=[0, 50, 100], **where)
    return fig


def stacked_panel_layout(figure: go.Figure, count: int) -> dict:
    """Move the existing dashboard axes and their annotations into one column."""
    layout = figure.layout.to_plotly_json()
    margins = layout["margin"]
    plot_height = PANEL_MIN_HEIGHT * count - margins["t"] - margins["b"]
    spacing = PANEL_ROW_GAP / plot_height if count > 1 else 0
    grid = make_subplots(rows=count, cols=1, vertical_spacing=spacing)
    for index in range(count):
        suffix = "" if index == 0 else str(index + 1)
        for axis in (f"xaxis{suffix}", f"yaxis{suffix}"):
            layout[axis]["domain"] = grid.layout[axis].domain
        if index < count - 1:
            layout[f"xaxis{suffix}"].pop("title", None)
    return layout


# ------------------------------ page ------------------------------

def comparison_bounds(data: pd.DataFrame, axis: str, days: int) -> tuple[int | date, int | date]:
    if axis == CALENDAR:
        dates = data.loc[data["day"].lt(days), "date"]
        return dates.min().date(), dates.max().date()
    return 0, days - 1


def store_comparison_selection(axis: str, bounds: tuple[int | date, int | date]) -> None:
    """A drag across the chart: compare its two edges (days A and B) and zoom in."""
    state = st.session_state
    endpoints = comparison_box_range({"x": state["trend"]["interval"]}, axis, bounds)
    if endpoints is not None:
        state.setdefault("comparison_ranges", {})[axis] = endpoints


def on_focus(target, focus_key: str = "focus") -> None:
    """A click with several games on one chart. Lines, legend names and stage bars
    carry their game's AppID; the background carries BACKGROUND. Clicking a game
    brings it into focus (clicking it again undoes that); clicking anywhere else
    shows all. `focus_key` is where the focused game is kept (one per chart)."""
    if isinstance(target, list):
        target = target[0] if target else None
    if target in (None, BACKGROUND) or st.session_state.get(focus_key) == int(target):
        st.session_state[focus_key] = None
    else:
        st.session_state[focus_key] = int(target)


def focus_from_chart(chart_key: str = "trend", focus_key: str = "focus") -> None:
    """A click on a line chart (the chart component's "focus" event)."""
    on_focus((st.session_state.get(chart_key) or {}).get("focus"), focus_key)


def focus_from_strip(strip_key: str = "strip", focus_key: str = "focus") -> None:
    """A click on the stage bars (a Plotly point selection)."""
    points = (st.session_state.get(strip_key) or {}).get("selection", {}).get("points", [])
    on_focus(points[0].get("customdata") if points else None, focus_key)


def reset_comparison_zoom(axis: str) -> None:
    """A double-click: drop the comparison and zoom back out."""
    st.session_state.setdefault("comparison_ranges", {}).pop(axis, None)


def zoom_comparison(figure: go.Figure, endpoints: tuple[int | date, int | date]) -> None:
    """Use the table's exact endpoints, with a one-day view for a single point."""
    a, b = sorted(endpoints)
    if a == b:
        if isinstance(a, date):
            a = b = pd.Timestamp(a)
            padding = pd.Timedelta(12, unit="h")
        else:
            padding = .5
        a, b = a - padding, b + padding
    figure.update_xaxes(range=[a, b])


def comparison_range(axis: str, bounds: tuple[int | date, int | date]
                     ) -> tuple[int | date, int | date] | None:
    """Days A and B of the comparison on this axis, kept within the chart window;
    None until the user drags across the chart (there's no default comparison)."""
    saved = st.session_state.setdefault("comparison_ranges", {})
    if axis not in saved:
        return None
    lower, upper = bounds
    a, b = saved[axis]
    saved[axis] = (min(upper, max(lower, a)), min(upper, max(lower, b)))
    return saved[axis]


def show_comparison(result: pd.DataFrame, names: dict, colors: dict,
                    endpoints: tuple[int | date, int | date], units: str, curve: str,
                    release_date: date | None) -> None:
    def formatted(value, spec: str, suffix: str = "") -> str:
        return "—" if pd.isna(value) else f"{value:{spec}}".replace("-", "−") + suffix

    labels = [comparison_day_label(point, release_date) for point in endpoints]
    if release_date is not None:
        labels = [f"{label}<small>{point.isoformat()}</small>" for label, point in zip(labels, endpoints)]
    if units == PCT:
        explanation = "pp means percentage points. A dash indicates a missing endpoint."
    else:
        explanation = ("Percent change is relative to A. "
                       "A dash indicates a missing endpoint or a percentage change from zero.")
    header = ('<div class="op-ab-header">'
              '<h2 id="op-ab-title" class="op-ab-title">Player Activity Comparison</h2>'
              f'<div class="op-ab-context"><span class="op-ab-basis">{curve}</span>'
              '<details class="op-ab-help"><summary aria-label="How the comparison is calculated">?</summary>'
              f'<div class="op-ab-tooltip">Change is B − A. {explanation}</div>'
              '</details></div></div>')
    precision, suffix = (".1f", "%") if units == PCT else (",.0f", "")
    rows = []
    for appid, row in result.iterrows():
        a_value = formatted(row["A"], precision, suffix)
        b_value = formatted(row["B"], precision, suffix)
        if units == PCT:
            change = formatted(row["Change"], "+.1f", " pp")
        else:
            change = formatted(row["Change"], "+,.0f", " CCU")
            if pd.notna(row["Change"]):
                change += f' ({formatted(row["Change (%)"], "+.1f", "%")})'
        rows.append(f'<tr style="--game-color:{colors[appid]}"><th scope="row">{escape(names[appid])}</th>'
                    f'<td>{a_value}</td><td>{b_value}</td><td class="op-ab-change">{change}</td></tr>')
    headings = "".join(f'<th scope="col">{text}</th>' for text in ("Game name", *labels, "Change"))
    st.html(f'<section class="op-ab-panel" aria-labelledby="op-ab-title">{header}'
            '<div class="op-ab-table-wrap" role="region" aria-label="Comparison results" tabindex="0">'
            f'<table class="op-ab-results"><thead><tr>{headings}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></section>'
            '<p class="op-ab-hint">Drag to compare and zoom · Double-click to reset.</p>')


def stage_cards(s: dict, accent: str) -> str:
    """Three cards in reading order: a heading, then a big number with its context
    on the same line. Extra detail is in each card's hover tooltip."""
    def card(num: int, title: str, big: str, unit: str, color: str, tip: str) -> str:
        return (f'<div class="op-card" style="--accent:{color}" title="{escape(tip)}">'
                f'<div class="op-head"><span class="op-num">{num}</span>{title}</div>'
                f'<div class="op-value"><span class="op-big">{big}</span>'
                f'<span class="op-unit">{unit}</span></div></div>')

    arrow = '<div class="op-arrow">→</div>'
    d = s["peak_date"]
    tail = f"days {s['tail_start']}–{s['last_day']}"
    end_tip = f"Average daily peak over {tail}"
    if s["shape"] == GROWS:
        growth_tip = f"7-day average grew to ≈ {s['growth_top']:,.0f} by day {s['growth_day']}"
        if s["has_falloff"]:
            growth_tip += f", then lost {s['lost_pct']:.0f}% by day {s['knee']}"
        cards = [
            card(1, "Launch week", f"{s['launch_week']:,.0f}", "players",
                 accent, "Average daily peak over days 0–6"),
            card(2, "Growth", change_text(s["growth_x"]), f"by day {s['growth_day']}",
                 GROWTH_INK, growth_tip),
            card(3, tail.capitalize(), f"≈ {s['settled']:,.0f}", vs_launch_text(s["end_vs_launch"]),
                 SETTLED_INK, end_tip),
        ]
    else:
        if s["shape"] == LATE_PEAK:
            first = card(1, "Climb", change_text(s["growth_x"]), f"by day {s['growth_day']}",
                         GROWTH_INK, f"From launch week to ≈ {s['growth_top']:,.0f} (7-day average)")
        else:
            first = card(1, "Launch peak", f"{s['peak']:,.0f}", f"on day {s['peak_day']}",
                         accent, f"Most players at once: {d:%b} {d.day}, {d.year}")
        if s["has_falloff"]:
            second = card(2, "Falloff", f'<span class="op-sale">−{s["lost_pct"]:.0f}%</span>',
                          f"in {s['falloff_days']} days",
                          FALLOFF_INK, f"Leveling off on day {s['knee']}")
        else:
            second = card(2, "Falloff", "—", "no clear leveling-off", FALLOFF_INK,
                          "No clear leveling-off within 180 days")
        cards = [first, second,
                 card(3, "Settled", f"≈ {s['settled']:,.0f}", vs_launch_text(s["end_vs_launch"]),
                      SETTLED_INK, end_tip)]
    return f'<div class="op-stages">{arrow.join(cards)}</div>'


LOGO = (
    '<svg class="op-logo" viewBox="0 0 38 38" aria-hidden="true">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#47bfff"/><stop offset="1" stop-color="#1a44c2"/></linearGradient></defs>'
    '<rect width="38" height="38" rx="5" fill="url(#g)"/>'
    '<polyline points="7,10 13,12 17,22 23,26 31,28" fill="none" stroke="#fff" stroke-width="3" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
st.markdown(f'<div class="op-mast">{LOGO}<div class="op-word">Player<span>Falloff</span></div></div>',
            unsafe_allow_html=True)

# Sync Plotly layout annotations (`name="peak_<appid>"`) with legend toggling /
# double-click isolation so hiding a game's line in the legend hides its flags too.
st.html(
    """<div class="op-flag-sync"></div>
    <style>[data-testid="stElementContainer"]:has(.op-flag-sync){display:none!important}</style>
    <script>
    (function () {
      function syncPlot(gd) {
        var data = gd._fullData || gd.data || [];
        var anns = (gd._fullLayout && gd._fullLayout.annotations) ||
                   (gd.layout && gd.layout.annotations) || [];
        if (!anns.length) return;
        var groupVis = {};
        for (var i = 0; i < data.length; i++) {
          var tr = data[i];
          if (!tr || !tr.legendgroup) continue;
          var vis = tr.visible !== false && tr.visible !== "legendonly";
          if (tr.showlegend) {
            groupVis[tr.legendgroup] = vis;
          } else if (!(tr.legendgroup in groupVis)) {
            groupVis[tr.legendgroup] = vis;
          }
        }
        for (var j = 0; j < anns.length; j++) {
          var a = anns[j];
          var name = a && (a.name || (a._input && a._input.name));
          if (typeof name !== "string" || name.indexOf("peak_") !== 0) continue;
          var grp = name.slice(5);
          if (!(grp in groupVis)) continue;
          var show = !!groupVis[grp];
          var nodes = gd.querySelectorAll('.infolayer g.annotation[data-index="' + j + '"]');
          for (var k = 0; k < nodes.length; k++) {
            nodes[k].style.display = show ? "" : "none";
          }
        }
      }

      function bindPlots() {
        var plots = document.querySelectorAll(".js-plotly-plot");
        for (var i = 0; i < plots.length; i++) {
          var gd = plots[i];
          if (!gd.__opFlagSyncBound && typeof gd.on === "function") {
            gd.__opFlagSyncBound = true;
            var handler = (function (el) {
              return function () {
                syncPlot(el);
                requestAnimationFrame(function () { syncPlot(el); });
              };
            })(gd);
            gd.on("plotly_restyle", handler);
            gd.on("plotly_afterplot", handler);
          }
          if (gd._fullLayout) syncPlot(gd);
        }
      }

      bindPlots();
      if (!window.__opFlagSyncObserver) {
        window.__opFlagSyncObserver = new MutationObserver(bindPlots);
        window.__opFlagSyncObserver.observe(document.body, { childList: true, subtree: true });
      }
    })();
    </script>""",
    unsafe_allow_javascript=True,
)

def change_view() -> None:
    if st.session_state["view"] == "Data Story":
        st.session_state["game_picker"] = False


@st.cache_data(show_spinner=False)
def launch_stages(data: pd.DataFrame) -> dict:
    return {appid: game_stages(game) for appid, game in data.groupby("appid", sort=False)}


def view_ready(container, view: str) -> None:
    container.html(f'<span data-op-view-ready="{view}" aria-hidden="true"></span>')


st.html(Path(__file__).with_name("view_transition.css"))
transition_script = Path(__file__).with_name("view_transition.js").read_text(encoding="utf-8")
st.html(f'<style>[data-testid="stElementContainer"]:has(.op-view-transition){{display:none}}</style>'
        f'<span class="op-view-transition"></span><script>{transition_script}</script>',
        unsafe_allow_javascript=True)
tab_dashboard, tab_story = st.tabs(["Interactive", "Data Story"], key="view", on_change=change_view,
                                   bind="query-params")

data = load_data(DATA_PATH.stat().st_mtime_ns)
names = data.drop_duplicates("appid").set_index("appid")["game"].to_dict()
game_ids = list(names)
stages = launch_stages(data)
FILTER_KEYS = ["f_price", "f_year", "f_genre", "f_mode"]
state = st.session_state

if tab_story.open:
    # Save dashboard values while the Interactive widgets are unmounted.
    if "dashboard_state" not in state:
        keys = ("games", *FILTER_KEYS, "game_filters", "days", "units", "axis", "layout", "curve")
        state["dashboard_state"] = {key: state[key] for key in keys if key in state}
    with tab_story:
        # storyboard.py needs this file's chart helpers; importing app.py there would rerun it.
        storyboard.render(types.SimpleNamespace(**globals()), data, names, stages)
    view_ready(tab_story, "story")
    st.stop()

# Write the saved values before creating the widgets so Streamlit sends them to the browser.
state.update(state.pop("dashboard_state", {}))
# Interactive sidebar styles are emitted only on the Interactive tab.
st.html("""
    <style>
    .st-key-game_picker button[aria-haspopup="dialog"]{
      height:2.5rem;min-height:2.5rem;padding:0;padding-inline:12px 8px;
      border:1px solid #2a3f55;border-radius:4px;background:#223449;color:#F1F5F9;
      text-align:left
    }
    .st-key-game_picker button[aria-haspopup="dialog"]:enabled{border-color:#659bc5;background:#253e54}
    .st-key-game_controls:has([data-guide-picker]) .st-key-game_picker button[aria-expanded="false"]:enabled{
      outline:1px solid #80c5f5;
      box-shadow:0 0 7px 2px rgba(102,192,244,.42)
    }
    @media (prefers-reduced-motion:no-preference){
      .st-key-game_controls:has([data-guide-picker]) .st-key-game_picker button[aria-expanded="false"]:enabled{
        animation:game-picker-breathe 2.8s ease-in-out infinite
      }
      @keyframes game-picker-breathe{
        50%{box-shadow:0 0 10px 3px rgba(102,192,244,.73)}
      }
    }
    [data-testid="stSidebar"] .st-key-about_data[data-testid="stVerticalBlock"]{
      margin-block-start:var(--about-chart-gap,0px)
    }
    .st-key-game_picker button[aria-haspopup="dialog"]:focus-visible{border-color:#66c0f4}
    .st-key-game_picker button[aria-haspopup="dialog"] > div{
      width:100%;justify-content:space-between;margin-inline-end:0
    }
    .st-key-game_picker button[aria-haspopup="dialog"] > div > div:first-child{
      flex:1;min-width:0;justify-content:flex-start
    }
    /* The stretched popover supplies the trigger width as its minimum. Stop
       intrinsic content width from widening the panel beyond that minimum. */
    [role="dialog"]:has(.st-key-game_picker_content){
      width:min-content;contain:inline-size;padding:.25rem .25rem 8px;
      border-color:#2a3f55;border-radius:4px;background:#1b2838
    }
    [role="dialog"] .st-key-game_picker_content{row-gap:10px}
    .st-key-game_query [data-testid="stTextInputRootElement"]{height:2rem}
    .st-key-game_query input{padding-block:.25rem;font-size:.875rem}
    .st-key-game_query input::placeholder{color:#a7b3bf;opacity:1}
    .st-key-game_results button{
      height:42px;min-height:42px;justify-content:flex-start;gap:10px;padding:0 12px;
      border:0;border-radius:3px;color:#F1F5F9;font-weight:500;text-align:left
    }
    /* Background images keep failed loads in the same slot without a broken-image icon. */
    .st-key-game_results button::before{
      content:"";flex:0 0 80px;height:30px;border-radius:3px;
      background:#2a3f55 var(--op-game-capsule,none) center / contain no-repeat
    }
    /* Streamlit centers the label div and its nested flex span by default. */
    .st-key-game_results button > div{flex:1;width:auto;min-width:0;justify-content:flex-start}
    :is(.st-key-game_picker button[aria-haspopup="dialog"],.st-key-game_results button) [data-has-shortcut]{
      width:100%;min-width:0;justify-content:flex-start
    }
    :is(.st-key-game_picker button[aria-haspopup="dialog"],.st-key-game_results button) p{
      font-size:.975rem;font-weight:500;line-height:1.25;text-align:left
    }
    .st-key-game_results button p{
      display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;
      white-space:normal;overflow:hidden
    }
    .st-key-game_results button:is(:hover,:focus-visible){background:#223449;color:#f4f7fa}
    .st-key-game_results button:focus-visible{outline:1px solid #66c0f4;outline-offset:-2px}
    .st-key-game_controls .st-key-selected_games{gap:0}
    .st-key-selected_games :is(.st-key-selected_games_header,[class*="st-key-selected_game_row_"]){
      display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:.3rem;min-height:29px
    }
    .st-key-selected_games [class*="st-key-selected_game_row_"]{min-height:31px}
    .st-key-selected_games [data-testid="stElementContainer"]{min-width:0}
    .st-key-selected_games .op-selected-games-count{
      color:#bdcad7;font-size:.8125rem;font-weight:500;letter-spacing:.05em;white-space:nowrap
    }
    .st-key-selected_games .op-selected-game-title{
      margin:0;border-inline-start:3px solid var(--op-game-color);padding-inline-start:.5rem;
      overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:.98rem;font-weight:500;
      line-height:1.3rem;color:#f4f7fa
    }
    .st-key-selected_games .op-selected-game-hidden{display:flex;align-items:center;gap:6px}
    .st-key-selected_games .op-selected-game-hidden .op-selected-game-title{
      color:#a9b6c4;border-inline-start-color:color-mix(in srgb,var(--op-game-color) 50%,transparent)
    }
    .st-key-selected_games .op-visibility-icon{
      flex:0 0 14px;overflow:hidden;color:#97a6b6;font:14px/1 "Material Symbols Rounded"
    }
    .st-key-selected_games .op-selected-visibility,.st-key-active_filters .op-filter-match-count{
      margin:0;color:#a9b6c4;font-size:.8rem;line-height:1.35
    }
    .st-key-selected_games .op-selected-visibility{margin-top:4px}
    .st-key-selected_games [class*="st-key-selected_game_row_"]:hover{background:rgba(126,156,185,.08)}
    .st-key-selected_games button{
      height:28px;min-height:28px;min-width:0;padding:0 .3rem;color:#a7b3bf
    }
    .st-key-selected_games_header button{color:#bdcad7}
    .st-key-selected_games_header button p{font-size:.8625rem;font-weight:500;color:inherit}
    .st-key-selected_games [class*="st-key-selected_game_row_"] button{width:28px;position:relative}
    /* Keep the game's name in the remove button's accessible label. */
    .st-key-selected_games [class*="st-key-selected_game_row_"] button [data-testid="stMarkdownContainer"]{
      position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap
    }
    .st-key-selected_games [class*="st-key-selected_game_row_"] button::after{content:"×";font-size:1.1rem}
    .st-key-selected_games button:not(:disabled):is(:hover,:focus-visible){color:#e4edf5;background:#223449}
    /* Share the native pills label row with the reset action and retain its help icon. */
    .st-key-active_filters[data-testid="stVerticalBlock"]{
      display:grid;grid-template-columns:minmax(0,1fr);row-gap:5px
    }
    .st-key-active_filters > :is(.st-key-chips,.st-key-clear_filters){grid-area:1 / 1;min-width:0}
    .st-key-active_filters > .st-key-clear_filters{width:auto;align-self:start;justify-self:end}
    .st-key-active_filters .st-key-chips [data-testid="stWidgetLabel"]{
      min-height:24px;margin:0 0 4px;padding-inline-end:6.5rem
    }
    .st-key-active_filters .st-key-chips [data-testid="stWidgetLabel"] p{
      color:#cbd7e3!important;font-size:.83rem;font-weight:600
    }
    .st-key-active_filters .st-key-clear_filters button{
      display:flex;align-items:center;min-height:24px;padding:0 4px;color:#a9c9e7
    }
    .st-key-active_filters .st-key-clear_filters button p{font-size:.8rem;color:inherit}
    .st-key-active_filters [data-testid="stButtonGroup"] > [role="radiogroup"]{
      flex-wrap:wrap;gap:4px 6px
    }
    .st-key-active_filters button[data-variant="pills"]{
      height:auto;min-height:25px;min-width:24px;max-width:100%;padding:0 8px;
      border-radius:999px;background:#223449;color:#e4edf5
    }
    .st-key-active_filters button[data-variant="pills"] p{
      display:flex;align-items:center;gap:4px;font-size:.8rem;line-height:1.25;
      color:inherit;white-space:normal;overflow-wrap:anywhere
    }
    .st-key-active_filters button[data-variant="pills"] [role="img"][aria-label="close icon"]{
      flex:none;font-size:13px!important;line-height:1;color:#b9cadb
    }
    .st-key-active_filters button[data-variant="pills"]:is(:hover,:focus-visible){
      border-color:#6484a2;background:#2a4057
    }
    /* Share the slider's label row with the range pill so native help stays on the label. */
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range){
      display:grid;grid-template-columns:minmax(0,1fr);min-width:0
    }
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range) > [data-testid="stElementContainer"]{
      grid-area:1 / 1;min-width:0
    }
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range) > [data-testid="stElementContainer"]:has(.op-range-value){
      width:auto;justify-self:end;align-self:start;pointer-events:none
    }
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range) [data-testid="stWidgetLabel"]{
      min-height:1.5rem;margin-bottom:.75rem;padding-inline-end:var(--op-range-pill-space,4.6rem);
      overflow-wrap:anywhere
    }
    .st-key-game_controls .st-key-f_price_range{--op-range-pill-space:4rem}
    :is(.st-key-game_controls,.st-key-dashboard_days) .op-range-value{
      display:block;margin-top:.1rem;padding:.15rem .45rem;border-radius:999px;
      background:#223449;color:#a7b3bf;font-size:.75rem;line-height:1rem;white-space:nowrap
    }
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range) [data-testid="stSliderTickBar"]{display:none}
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range) [data-testid="stSliderThumbValue"]{
      top:auto;bottom:calc(100% + .3rem)
    }
    .st-key-game_controls :is(.st-key-f_year_range,.st-key-f_price_range)
      :not([data-dragging],[data-focus-visible]) > [data-testid="stSliderThumbValue"]{visibility:hidden}
    :is(.st-key-game_controls,.st-key-display_settings) [data-testid="stWidgetLabel"] p,
    .st-key-display_settings .op-axis legend{
      font-size:.92rem!important;font-weight:600;line-height:1.3;color:#d2dce6!important
    }
    .stApp:has([data-testid="stExpandSidebarButton"]) .block-container:has(.op-hero) .op-mast{
      padding-inline-start:38px
    }
    /* Header row: the title centered over the chart, the (?) button on the right;
       an empty first column the same width keeps the title truly centered. */
    .st-key-chart_toolbar[data-testid="stHorizontalBlock"]{
      display:grid;grid-template-columns:42px minmax(0,1fr) 42px;align-items:center;column-gap:8px;
      padding-block:0;margin-block:0
    }
    .st-key-chart_toolbar > :first-child{grid-column:2}
    .st-key-chart_toolbar > :last-child{grid-column:3}
    .op-chart-title{display:flex;flex-wrap:wrap;justify-content:center;align-items:center;
      gap:8px 18px;margin:0;padding:4px 0 2px;line-height:1.1}
    .op-title-game{display:inline-flex;align-items:center;gap:12px;min-width:0}
    .op-title-game img{height:38px;aspect-ratio:231/87;object-fit:cover;border-radius:4px;
      box-shadow:0 2px 8px rgba(7,13,22,.45),0 0 0 1px rgba(255,255,255,.08);flex:none}
    .op-title-name{font-family:'Barlow Condensed',Figtree,sans-serif;font-weight:700;
      font-size:2rem;letter-spacing:.01em;color:var(--op-game-color);white-space:nowrap}
    .op-title-vs{font-family:Figtree,sans-serif;font-size:.95rem;font-weight:600;color:#8f98a0;
      text-transform:uppercase;letter-spacing:.06em}
    .op-chart-title-few .op-title-game img{height:32px}
    .op-chart-title-few .op-title-name{font-size:1.6rem}
    .op-chart-title-many .op-title-game{gap:8px}
    .op-chart-title-many .op-title-game img{height:24px}
    .op-chart-title-many .op-title-name{font-size:1.3rem}
    .op-ab-hint-below{text-align:right;margin:2px 4px 0!important}
    .st-key-chart_toolbar .op-ab-hint{margin:0}
    @media (width <= 640px){
      .op-title-name{font-size:1.35rem!important}
      .op-title-game img{height:24px!important}
    }
    .st-key-chart_toolbar button[aria-haspopup="dialog"]{
      position:relative;display:grid;place-items:center;width:100%;padding:0;
      color:#a7b3bf;background:transparent;border:0
    }
    .st-key-chart_toolbar button[aria-haspopup="dialog"]:is(:hover,:focus-visible,[aria-expanded="true"]){
      color:#66c0f4;background:transparent
    }
    .st-key-chart_toolbar button[aria-haspopup="dialog"]:focus-visible{outline-offset:-2px}
    /* Retain the native popover's accessible name without sizing the row to its text and chevron. */
    .st-key-chart_toolbar button[aria-haspopup="dialog"] > div{
      position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap
    }
    /* Same circle, question mark, and stroke as the sidebar's Metric help icon. */
    .st-key-chart_toolbar button[aria-haspopup="dialog"]::before{
      content:"";width:20px;height:20px;background:currentColor;
      mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cpath d='M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3M12 17h.01'/%3E%3C/svg%3E") center/contain no-repeat
    }
    @media (width < 1650px) {
      /* Leave room for Streamlit's fixed menu when the chart scrolls to the top. */
      .st-key-chart_toolbar > :last-child{margin-inline-end:3rem}
    }
    @media (width <= 768px) {
      .block-container:has(.op-hero){padding-inline:clamp(10px,2.5vw,24px)}
    }
    @media (width <= 360px) {
      .block-container:has(.op-hero) .op-word{font-size:1.4rem;min-width:0;overflow-wrap:anywhere}
    }
    </style>
    """)
st.html(Path(__file__).with_name("dashboard_responsive.css"))

tab_dashboard.markdown(
    '<div class="op-hero">How fast do players leave after launch?</div>',
    unsafe_allow_html=True,
)

info = load_info(INFO_PATH.stat().st_mtime_ns if INFO_PATH.is_file() else None)

if len(info):
    sub = info.loc[[i for i in game_ids if i in info.index]]
    all_genres = sorted({g for gs in sub["genre_list"] for g in gs})
    year_span = (int(sub["year"].min()), int(sub["year"].max()))
    top_price = sub["launch_price_usd"].max()
    price_span = (0, int(math.ceil((top_price if pd.notna(top_price) else 70) / 10) * 10))
    DEFAULTS = {"f_price": price_span, "f_year": year_span, "f_genre": ANY_GENRE, "f_mode": ANY_TYPE}


def clear_filters() -> None:
    """Reset every filter. Values are set explicitly: removing a slider's key
    leaves the old handles on screen."""
    st.session_state.update(DEFAULTS)
    st.session_state["chips"] = None


def remove_chip() -> None:
    """Clicking an active-filter chip resets that one filter."""
    key = st.session_state.get("chips")
    if key in DEFAULTS:
        st.session_state[key] = DEFAULTS[key]
    st.session_state["chips"] = None


def mark(label: str, changed: bool) -> str:
    """A colored dot on a filter's label while it's in use."""
    return f"{label} :blue[●]" if changed else label


def range_filter(label: str, bounds: tuple[int, int], *, key: str, changed: bool,
                 step: int = 1, format: str = "%d", help: str | None = None) -> None:
    with st.container(key=f"{key}_range", gap=None):
        low, high = st.slider(mark(label, changed), *bounds, key=key,
                              step=step, format=format, help=help)
        st.html(f'<span class="op-range-value">{format % low}–{format % high}</span>',
                width="content")


DEFINITIONS = """
**Launch peak**: the most people playing at the same time, and the day it happened.

**Growth** (games that grow first): from launch to the busiest point.

**Falloff**: from the busiest point to where the decline levels off, i.e. where the
curve bends from falling fast to nearly flat. Shown as the share of players lost and
how many days it took.

**Settled**: where the game ends up: the average daily peak over days 150–179,
compared with launch week (days 0–6).

*Players* are each day's peak number of people playing at the same time. The thick
line is a 7-day average, which evens out weekends.

**Concurrent players are not retention.** A falling curve means fewer people playing
at the same moment, not necessarily fewer people who still play: someone who plays
less often still counts as a player. It shows how interest in a game moves over time.
"""

def select_game(appid: int) -> None:
    state = st.session_state
    selected = state["games"]
    if appid not in selected and len(selected) < MAX_GAMES:
        state["games"] = [*selected, appid]
        if len(state["games"]) == MAX_GAMES:
            state["game_picker"] = False


def capsule_url(appid: int) -> str:
    """The game's small Steam store image (231x87)."""
    return f"{STEAM_CAPSULE_ROOT}/{appid}/{STEAM_CAPSULE_FILES.get(appid, 'capsule_231x87.jpg')}"


def chart_title(ids: list[int], names: dict, colors: dict) -> str:
    """The chart's title: each game's Steam image and name, the name in its line
    color, so the title doubles as the key to the lines. Centered above the chart."""
    size = "one" if len(ids) == 1 else "few" if len(ids) == 2 else "many"
    games = []
    for appid in ids:
        games.append(
            f'<span class="op-title-game" style="--op-game-color:{colors[appid]}">'
            f'<img src="{capsule_url(appid)}" alt="" loading="lazy">'
            f'<span class="op-title-name">{escape(names[appid])}</span></span>')
    joiner = '<span class="op-title-vs">vs</span>' if size == "few" else ""
    return (f'<h2 class="op-chart-title op-chart-title-{size}" aria-label="'
            f'{escape(", ".join(names[a] for a in ids))}">{joiner.join(games)}</h2>')


def game_capsule_styles(appids: list[int]) -> str:
    """Give each native game button its official Steam CDN image."""
    rules = []
    for appid in appids:
        filename = STEAM_CAPSULE_FILES.get(appid, "capsule_231x87.jpg")
        url = f"{STEAM_CAPSULE_ROOT}/{appid}/{filename}"
        rules.append(f'.st-key-game_results .st-key-add_game_{appid}{{--op-game-capsule:url("{url}")}}')
    return "<style>" + "\n".join(rules) + "</style>"


@st.fragment
def game_picker_results(options: list[int], names: dict[int, str]) -> None:
    query = st.text_input("Search games", key="game_query", type="search", live=True,
                          placeholder="Search games…", label_visibility="collapsed",
                          persist_state="session").strip().casefold()
    matches = [appid for appid in options if query in names[appid].casefold()]
    if not matches:
        st.caption("No games match your search." if options else
                   "No unselected games match the current filters.")
        return

    height = 8 * 42 if len(matches) > 8 else "content"
    with st.container(key="game_results", height=height, border=False, gap=None, autoscroll=False):
        for appid in matches:
            if st.button(names[appid], key=f"add_game_{appid}", type="tertiary",
                         width="stretch", wrap=False, on_click=select_game, args=(appid,)):
                # Search reruns only this fragment. A pick also updates the dashboard.
                st.rerun()


def remove_game(appid: int) -> None:
    st.session_state["games"] = [game for game in st.session_state["games"] if game != appid]


def clear_games() -> None:
    st.session_state["games"] = []


# Retain selections from sessions that previously stored them in the multiselect.
picked = list(dict.fromkeys(appid for appid in state.get("games", game_ids[:1]) if appid in names))
picked = picked[:MAX_GAMES]
state["games"] = picked
colors = assign_game_colors(picked, state.get("dashboard_game_colors", {}))
state["dashboard_game_colors"] = colors

# Filters narrow additions and plotted games. The list retains every selection.
shown = game_ids
if len(info):
    for key, default in DEFAULTS.items():
        state.setdefault(key, default)
    # The selectboxes send their formatted labels. Keep the underlying choice
    # when another filter changes the count shown beside that choice.
    for key, options in (("f_genre", [ANY_GENRE, *all_genres]), ("f_mode", GAME_TYPES)):
        value = state[key]
        if isinstance(value, str) and value not in options:
            value = value.rsplit(" (", 1)[0]
        state[key] = value if value in options else DEFAULTS[key]
    args = filter_args(state["f_genre"], state["f_mode"], state["f_year"], state["f_price"],
                       year_span, price_span)
    changed = {"f_price": args["prices"] is not None, "f_year": args["years"] is not None,
               "f_genre": bool(args["genres"]), "f_mode": bool(args["modes"])}
    if any(changed.values()):
        allowed = filter_games(sub, **args)
        shown = [appid for appid in game_ids if appid in allowed]

visible = set(shown)
ids = [appid for appid in picked if appid in visible]
if not info.empty:
    st.html(Path(__file__).with_name("explorer_toolbar.css"))

with st.sidebar.container(key="game_controls", gap="small"):
    sidebar.explorer_heading(len(picked))
    options = sorted((appid for appid in shown if appid not in picked),
                     key=lambda appid: names[appid].casefold())
    toolbar = (st.container(key="explorer_toolbar", horizontal=True, wrap=False, gap="xsmall",
                            vertical_alignment="center") if not info.empty else nullcontext())
    with toolbar:
        picker = st.popover("Add games", icon=":material/search:", key="game_picker", width="stretch", wrap=False,
                            disabled=len(picked) >= MAX_GAMES, on_change="rerun")
        if picker.open and len(picked) < MAX_GAMES:
            if options:
                st.html(game_capsule_styles(options))
            with picker, st.container(key="game_picker_content", gap=None):
                game_picker_results(options, names)
        if not info.empty:
            sidebar.explorer_filter_button(sum(changed.values()))

    if not info.empty:
        filter_slot = st.container(key="explorer_toolbar_panel", gap="xsmall")

    with st.container(key="selected_games", gap=None):
        with st.container(key="selected_games_header", gap=None):
            st.html(f'<div class="op-selected-games-count">SELECTED · {len(picked)}/{MAX_GAMES}</div>')
            st.button("Clear all", key="clear_games", type="tertiary", width="content",
                      disabled=not picked, on_click=clear_games)
        for appid in picked:
            name = escape(names[appid])
            hidden = appid not in visible
            description = "Hidden by the current filters"
            tooltip = f"{name} · {description}" if hidden else name
            title = (f'<div class="op-selected-game-title" title="{tooltip}" '
                     f'style="--op-game-color:{colors[appid]}">{name}</div>')
            if hidden:
                title = (f'<div class="op-selected-game-hidden" title="{tooltip}">'
                         f'{title}<span class="op-visibility-icon" role="img" aria-label="{description}">'
                         'visibility_off</span></div>')
            with st.container(key=f"selected_game_row_{appid}", gap=None):
                st.html(title)
                st.button(f"Remove {names[appid]}", key=f"remove_game_{appid}", type="tertiary",
                          width="content", on_click=remove_game, args=(appid,))
        hidden_count = len(picked) - len(ids)
        if hidden_count:
            st.html(f'<p class="op-selected-visibility" role="status">'
                    f'{len(ids)} shown · {hidden_count} hidden by filters</p>')

    if len(info):
        with filter_slot, st.expander("Game Filters", expanded=False, key="game_filters",
                                     on_change="rerun"):
            range_filter("Release year", year_span, key="f_year", changed=changed["f_year"])
            range_filter("Launch price", price_span, key="f_price", changed=changed["f_price"],
                         step=5, format="$%d", help="Price on Steam at release; $0 = free to play.")
            genre_counts = option_counts(sub, args, "genres", all_genres)
            st.selectbox(mark("Genre", changed["f_genre"]), [ANY_GENRE] + all_genres, key="f_genre",
                         format_func=lambda g: g if g == ANY_GENRE else f"{g} ({genre_counts[g]})")
            type_counts = option_counts(sub, args, "modes", GAME_TYPES[1:])
            st.selectbox(mark("Game type", changed["f_mode"]), GAME_TYPES, key="f_mode",
                         format_func=lambda t: t if t == ANY_TYPE else f"{t} ({type_counts[t]})",
                         help="The game's main way to play, checked by the team. "
                              "Games that are both count in either.")
            if SHOW_DRAFT_WARNING:
                sidebar.show_filter_warning(int(sub["reviewed"].sum()), len(sub))

        if any(changed.values()):
            values = {
                "f_genre": state["f_genre"], "f_mode": state["f_mode"],
                "f_price": f"${state['f_price'][0]}–${state['f_price'][1]}",
                "f_year": f"{state['f_year'][0]}–{state['f_year'][1]}",
            }
            with filter_slot, st.container(key="active_filters", gap=None):
                st.pills("Active filters", [key for key in values if changed[key]], key="chips",
                         on_change=remove_chip, help="Click a filter to remove it.",
                         format_func=lambda key: f"{values[key]} :material/close:")
                st.button("Reset filters", key="clear_filters", on_click=clear_filters,
                          type="tertiary", width="content")
                st.html(f'<p class="op-filter-match-count" role="status">'
                        f'{len(shown)} of {len(game_ids)} games match</p>')


# ---- Chart controls ----
state.setdefault("days", MAX_DAYS)
state.setdefault("units", PCT)
state.setdefault("curve", AVERAGE)
calendar_available = len(ids) == 1
# Send the saved choice to the browser when the single-game widget remounts.
axis = state.get("axis", SINCE_RELEASE) if calendar_available else SINCE_RELEASE
state["axis"] = axis
layout = "One chart"
with st.sidebar.container(key="display_settings", gap="small"):
    st.html('<h2 class="op-side-heading">Display Settings</h2>')
    units = st.segmented_control("Metric", [PCT, PLAYERS], required=True, key="units", width="stretch",
                                 format_func=lambda unit: "% of Peak" if unit == PCT else unit,
                                 help="100% is the game's busiest day.")
    curve = st.segmented_control("Curve", [AVERAGE, DAILY_PEAK], required=True, key="curve", width="stretch",
                                 format_func=lambda series: "7-Day Average" if series == AVERAGE else "Daily Peak")
    days = sidebar.days_slider(MIN_DAYS, MAX_DAYS)
    if calendar_available:
        axis = st.segmented_control(
            "Time axis", [SINCE_RELEASE, CALENDAR], required=True, key="axis", width="stretch",
            format_func=lambda a: "Since Release" if a == SINCE_RELEASE else "Calendar Date")
    else:
        # Streamlit can only disable the entire group, so use native radios here.
        st.html("""
            <fieldset class="op-axis" aria-describedby="op-axis-note">
              <legend>Time axis</legend>
              <div class="op-axis-options">
                <label><input type="radio" name="time-axis" checked>Since Release</label>
                <label><input type="radio" name="time-axis" disabled>Calendar Date</label>
              </div>
              <p class="op-axis-note" id="op-axis-note">Calendar Date is available with one game selected.</p>
            </fieldset>
            """)
    if len(ids) > 1:
        layout = st.segmented_control(
            "Layout", ["One chart", "Side by side"], required=True, key="layout", width="stretch",
            default=None if "layout" in state else "One chart", persist_state="session",
            format_func=lambda value: "Combined Chart" if value == "One chart" else "Separate Charts"
        ) or "One chart"

sidebar.show_about_data(MAX_DAYS)

if not ids:
    tab_dashboard.info("Your selected games are hidden by the current filters. Change a filter or click “Reset filters”."
                       if picked else
                       "Pick a game in the sidebar to start." if shown
                       else "No games match the current filters. Remove a filter or click “Reset filters”.")
    view_ready(tab_dashboard, "dashboard")
    st.stop()

if len(ids) == 1:
    tab_dashboard.markdown(stage_cards(stages[ids[0]], colors[ids[0]]), unsafe_allow_html=True)

with tab_dashboard.container(border=True, key="chart_box"):
    # A–B comparison (One chart only): none until the user drags across the chart;
    # then a table of days A and B above it, and the chart zooms to them.
    endpoints = None
    if layout == "One chart":
        selected = data.loc[data["appid"].isin(ids)]
        bounds = comparison_bounds(selected, axis, days)
        endpoints = comparison_range(axis, bounds)
        release_date = selected.loc[selected["day"].eq(0), "date"].min().date() if axis == CALENDAR else None

    with st.container(key="chart_toolbar", horizontal=True, wrap=False, gap="xsmall"):
        # Side by side titles each panel already, so the header names games only
        # on the single chart.
        st.html(chart_title(ids, names, colors) if layout == "One chart" else "<span></span>")
        with st.popover("What do the stages mean?", type="tertiary", width=42, help="What do the stages mean?"):
            st.markdown(DEFINITIONS)
    if endpoints is not None:
        result = compare_activity(selected, ids, axis, endpoints, units, curve)
        show_comparison(result, names, colors, endpoints, units, curve, release_date)

    strip = len(ids) > 1 and layout == "One chart" and axis == SINCE_RELEASE
    comparison_labels, left = dashboard_stage_labels(ids, names) if strip else (None, None)
    raw_peaks = load_peaks(PEAKS_PATH.stat().st_mtime_ns if PEAKS_PATH.is_file() else None)
    peaks = prepare_peaks(raw_peaks, data.loc[data["appid"].isin(ids)], REVIEWED)
    config = {"displayModeBar": False, "doubleClick": "reset", "responsive": True}
    several = len(ids) > 1
    if st.session_state.get("focus") not in ids or not several or layout != "One chart":
        st.session_state["focus"] = None      # the focused game was removed
    focus = st.session_state["focus"]
    if layout == "One chart":
        figure = trend_chart(data, ids, stages, colors, names, units, axis, days, left,
                             labels=comparison_labels, curve=curve,
                             # Stage text sits where the A–B day labels go when zoomed.
                             show_stage_labels=endpoints is None,
                             focus=focus, clickable=several, peaks=peaks, dashboard=True)
        if strip:
            # Use matching fixed margins in the trend and Stage Bars.
            shared_margin = dict(l=left, r=18, autoexpand=False)
            figure.update_layout(margin=shared_margin)
            if not figure.layout.annotations:
                figure.update_layout(margin_t=8)
        if len(ids) == 1:
            # Reserve the same space for ticks and titles in both time-axis modes.
            figure.update_layout(margin=dict(l=82, r=18, t=12, b=64, pad=0, autoexpand=False))
            figure.update_xaxes(title_text=axis, title_standoff=12, automargin=False, tickangle=0)
            figure.update_yaxes(title_standoff=12, automargin=False)
            if axis == CALENDAR:
                # Keep date ticks on one line so they don't move the title.
                figure.update_xaxes(tickformatstops=[
                    dict(dtickrange=["M1", None], value="%b %Y"),
                    dict(dtickrange=[86_400_000, "M1"], value="%b %-d, %Y"),
                ])
    else:
        # Plotly positions annotations in panel coordinates but does not wrap them
        # to the browser width. Switch title variants using the actual chart width.
        selector = ".st-key-chart_box .st-key-trend"
        wide_titles = ", ".join(f'.annotation[data-index="{3 * i}"]' for i in range(len(ids)))
        narrow_titles = ", ".join(f'.annotation[data-index="{3 * i + 1}"]' for i in range(len(ids)))
        st.html(f"""<style>
            {selector} {{ container-type: inline-size; }}
            @container (max-width: 780px) {{
                {selector} :is({wide_titles}) {{ opacity: 0 !important; }}
                {selector} :is({narrow_titles}) {{ opacity: 1 !important; }}
            }}
            </style>""")
        figure = small_multiples(data, ids, stages, colors, names, units, axis, days,
                                 dashboard=True, curve=curve, peaks=peaks)
    # Override the shared chart styling here so Data Story keeps its own grid.
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(showgrid=True, gridcolor="rgba(143,152,160,.15)", gridwidth=.5)
    if units == PCT:
        # Values already use a 0–100 scale. Plotly ignores suffixes on array ticks.
        for yaxis in figure.select_yaxes():
            yaxis.update(ticksuffix="%", showticksuffix="all")
            if yaxis.tickvals is not None:
                yaxis.ticktext = [f"{value:g}%" for value in yaxis.tickvals]
    zoomed = endpoints is not None
    if layout == "One chart":
        if zoomed:
            dim_stage_markers(figure, .12)
            zoom_comparison(figure, endpoints)
            label_comparison_zoom(figure, endpoints, release_date)
        figure.update_layout(dragmode="select", selectdirection="h")
        narrow_trend = None
        if strip:
            compact_labels, compact_left = dashboard_stage_labels(ids, names, STAGE_COMPACT_MARGIN)
            compact_layout = figure.layout.to_plotly_json()
            compact_layout["margin"]["l"] = compact_left
            narrow_trend = dict(layout=compact_layout, height=CHART_HEIGHT, max_width=STAGE_COMPACT_WIDTH)
        elif not zoomed and figure.layout.annotations:
            compact_layout = figure.layout.to_plotly_json()
            for annotation in compact_layout["annotations"]:
                if annotation["showarrow"]:
                    continue
                # Keep stage text within the plot when its day falls near an edge.
                heading, _, detail = annotation["text"].partition("<br>")
                settled = heading.startswith("<b>SETTLED")
                right = settled or annotation["xanchor"] == "right"
                annotation.update(xref="paper", x=int(right), xanchor="right" if right else "left",
                                  align="right" if right else "left", xshift=-6 if right else 6,
                                  text="<br>".join([heading, *wrap(detail, width=24)]))
                if settled:
                    annotation.update(y=.04, yanchor="bottom")
            narrow_trend = dict(layout=compact_layout, height=CHART_HEIGHT, max_width=STAGE_COMPACT_WIDTH)
        render_comparison_chart(figure, config, CHART_HEIGHT, zoomed, narrow=narrow_trend,
                                fit_viewport=True,
                                on_interval=partial(store_comparison_selection, axis, bounds),
                                on_reset=partial(reset_comparison_zoom, axis),
                                on_focus=focus_from_chart if several else None)
    else:
        rows = math.ceil(len(ids) / 2)
        height = f"max({PANEL_MIN_HEIGHT * rows}px, 50dvh)"
        stacked = dict(layout=stacked_panel_layout(figure, len(ids)),
                       height=f"{PANEL_MIN_HEIGHT * len(ids)}px", max_width=PANEL_STACK_WIDTH)
        render_comparison_chart(figure, config, height, zoomed=False, narrow=stacked)
    if strip:
        strip_figure = stage_strip(data, ids, stages, names, colors, days, left,
                                   labels=comparison_labels, focus=focus)
        # Reserve room for the day ticks and title with automatic margins disabled.
        strip_figure.update_layout(margin=dict(shared_margin, b=50), dragmode=False)
        strip_figure.update_xaxes(fixedrange=True)
        strip_figure.update_yaxes(fixedrange=True)
        if zoomed:
            dim_stage_markers(strip_figure, .12)
            strip_figure.update_xaxes(range=figure.layout.xaxis.range)
        # Like the line chart, dispatch a click with the game's AppID.
        compact_layout = strip_figure.layout.to_plotly_json()
        compact_layout["margin"]["l"] = compact_left
        compact_layout["yaxis"]["ticktext"] = [
            f"{'<br>'.join(map(escape, compact_labels[appid]))}  {SHAPE_ICON[stages[appid]['shape']]}"
            for appid in reversed(ids)
        ]
        compact_strip = dict(layout=compact_layout, height=f"{strip_height(ids, compact_labels)}px",
                             max_width=STAGE_COMPACT_WIDTH)
        render_comparison_chart(strip_figure, config, f"{strip_height(ids, comparison_labels)}px",
                                zoomed=False, key="strip", narrow=compact_strip,
                                on_focus=partial(focus_from_chart, chart_key="strip"))
    if layout == "One chart" and endpoints is None:
        st.html('<p class="op-ab-hint op-ab-hint-below">Drag across the chart to compare two points in time.</p>')

view_ready(tab_dashboard, "dashboard")
