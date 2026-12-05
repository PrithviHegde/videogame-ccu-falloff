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
from html import escape
from pathlib import Path
import math
import textwrap
import types

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import storyboard
st.set_page_config(
    page_title="Steam Player Observatory | DATA 511",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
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
CHART_TOP_ONE_GAME = 520   # px taken by everything above and below the chart, with the stage cards
CHART_TOP_SEVERAL = 442    # ... without them (several games)
CHART_MIN_HEIGHT = 300     # the chart never gets shorter than this
CHART_HEIGHT = 350       # one game (px); with several, the line chart is shorter and
STRIP_ROW = 34            # px per game in the stage bars under a multi-game chart
TAIL_DAYS = 30           # the settled level is the average of the last 30 days
LAUNCH_WEEK = 7          # "launch week" = days 0-6
LATE_PEAK_DAY = 14       # a 7-day-average top on or after this day counts as growth first
GROWS_PEAK_DAY = 60      # top this late (or ending above launch week) = "Grows"
MIN_FALLOFF_PCT = 25     # smaller drops after the top are not called a falloff

# Steam's store colors. Text and grid on the navy background:
INK = "#c7d5e0"          # Steam's body text
MUTED = "#8f98a0"        # Steam's secondary text
GRID = "#24364a"
HEADING = "#ffffff"
PANEL = "#16202d"        # Steam's content panels
FONT = "Figtree, Arial, sans-serif"
DISPLAY_FONT = "'Barlow Condensed', Figtree, sans-serif"
# One color per game, in this fixed order. Validated for color-blind separation
# and contrast on the navy background (dataviz palette checks); slot 1 is Steam blue.
PALETTE = ["#1a9fff", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#5ba32b", "#9887ef", "#eb6263"]
MAX_GAMES = len(PALETTE)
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

st.markdown(
    """
    <style>
    [data-testid="stApp"]{color:#c7d5e0;
      background:radial-gradient(ellipse 90% 55% at 55% -12%, rgba(62,126,167,.28) 0%, rgba(27,40,56,0) 70%), #1b2838}
    [data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:transparent}
    .block-container{max-width:1200px;padding-top:1.4rem;padding-bottom:1rem}
    [data-testid="stMain"] [data-testid="stVerticalBlock"]{gap:.75rem}
    h1,h2,h3,h4{color:#ffffff!important;letter-spacing:-.01em}
    div[data-testid="stVerticalBlockBorderWrapper"]{
      background:#16202d;border:1px solid rgba(255,255,255,.06)!important;
      border-radius:4px!important;box-shadow:0 1px 0 rgba(0,0,0,.25)
    }
    [data-testid="stCaptionContainer"] p{color:#8f98a0;font-size:.92rem}
    /* Streamlit's top toolbar (Deploy, menu) is a transparent strip across the top
       60px; it swallowed clicks on the tab labels. Let clicks through its empty part. */
    [data-testid="stToolbar"]{pointer-events:none}
    [data-testid="stToolbar"] button,[data-testid="stToolbar"] a,
    [data-testid="stToolbar"] [role="button"]{pointer-events:auto}
    .op-mast{display:flex;align-items:center;gap:12px;padding:0 0 10px;margin-bottom:0;
      border-bottom:1px solid #2a3f55}
    .op-logo{width:38px;height:38px;flex:none}
    .op-word{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:1.75rem;font-weight:700;
      letter-spacing:.06em;text-transform:uppercase;color:#ffffff;line-height:1}
    .op-word span{color:#1a9fff;margin-left:.3em}
    [data-testid="stMarkdownContainer"]:has(> .op-mast){margin-bottom:0!important}
    .op-hero{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:3rem;font-weight:700;
      color:#ffffff;line-height:1.05;letter-spacing:.005em;margin:-10px 0 0}
    [data-testid="stMarkdownContainer"]:has(> .op-hero){margin-bottom:0!important}
    .op-name{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:2.1rem;color:#ffffff;
      font-weight:700;letter-spacing:.005em;line-height:1.15}
    [data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label{font-size:1rem!important;
      color:#c7d5e0!important}
    [data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-size:1.02rem}
    [data-testid="stMarkdownContainer"]:has(> .op-name){margin-bottom:0!important}
    .op-pick{font-size:1.15rem;font-weight:700;color:#ffffff;line-height:1.2}
    .op-picksub{font-size:.95rem;color:#8f98a0;margin-top:2px}
    [data-testid="stMarkdownContainer"]:has(> .op-pick){margin-bottom:0!important}
    .st-key-chart_box .st-key-strip{margin-top:-.75rem}
    .op-stages{display:flex;flex-wrap:wrap;gap:10px;align-items:stretch;margin:0}
    /* Streamlit pulls markdown up by -1rem at the bottom, which made the cards
       overlap the chart box below; cancel it for the cards row only. */
    [data-testid="stMarkdownContainer"]:has(> .op-stages){margin-bottom:0!important}
    .op-card{flex:1 1 200px;background:#16202d;border:1px solid rgba(255,255,255,.06);
      border-top:3px solid var(--accent);border-radius:4px;padding:10px 16px 12px}
    .op-head{display:flex;align-items:center;gap:8px;font-size:.92rem;font-weight:700;color:#a7b3bf;
      text-transform:uppercase;letter-spacing:.06em}
    .op-num{display:inline-flex;align-items:center;justify-content:center;width:21px;height:21px;
      border-radius:3px;background:var(--accent);color:#0b141d;font-size:.8rem;font-weight:800;
      letter-spacing:0}
    .op-value{display:flex;align-items:baseline;flex-wrap:wrap;gap:0 10px;margin-top:8px}
    .op-big{font-size:2.05rem;font-weight:800;color:#ffffff;letter-spacing:-.02em;line-height:1.1}
    .op-unit{font-size:1.08rem;color:#a7b3bf;font-weight:500}
    /* Falloff shown like a Steam discount badge. */
    .op-sale{display:inline-block;background:#4c6b22;color:#beee11;padding:1px 10px 2px;
      border-radius:2px;font-size:1.85rem}
    .op-arrow{align-self:center;color:#3d5a76;font-size:1.2rem}
    section[data-testid="stSidebar"]{background:#171a21;border-right:1px solid #0e1116}
    [data-testid="stSidebarHeader"]{height:2.25rem;min-height:0;padding:.5rem 1rem 0;margin:0}
    [data-testid="stSidebarUserContent"]{padding-top:0}
    section[data-testid="stSidebar"] hr{margin:.5rem 0 .25rem;border-color:#2a3f55}
    .op-side{font-family:'Barlow Condensed',Figtree,sans-serif;font-size:1.7rem;font-weight:700;
      color:#ffffff;letter-spacing:.03em;text-transform:uppercase;line-height:1.15;
      padding-bottom:10px;border-bottom:1px solid #2a3f55;margin:0 0 8px}
    /* Tabs styled like Steam's store navigation. */
    [data-testid="stTabs"] [role="tablist"]{gap:6px;border-bottom:1px solid #2a3f55}
    [data-testid="stTabs"] [role="tab"],[data-testid="stTabs"] [role="tab"] *{
      text-transform:uppercase;letter-spacing:.08em;font-size:.95rem!important;font-weight:700}
    [data-testid="stTabs"] [role="tab"]{color:#8f98a0;padding:0 14px 6px}
    [data-testid="stTabs"] [role="tab"]:first-child{padding-left:0}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] *{color:#ffffff}
    @media (max-width:640px){.op-arrow{display:none}}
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
    return game["date"].iloc[0] + pd.Timedelta(days=float(day))


def x_range(data: pd.DataFrame, ids: list[int], axis: str, days: int):
    if axis == CALENDAR:
        sel = data.loc[data["appid"].isin(ids)]
        start = sel.loc[sel["day"].eq(0), "date"].min()
        end = sel.loc[sel["day"].eq(days - 1), "date"].max()
        return [start - pd.Timedelta(days=3), end + pd.Timedelta(days=3)]
    return [-1, days]


def style_axes(fig: go.Figure, units: str, **where) -> None:
    fig.update_xaxes(showline=True, linecolor=GRID, gridcolor=GRID, zeroline=False,
                     tickfont=dict(color=MUTED, size=13), **where)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED, size=13),
                     rangemode="tozero", ticksuffix="%" if units == PCT else "",
                     range=[0, 105] if units == PCT else None, **where)


def base_layout(fig: go.Figure, height: int | None) -> None:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK, size=14),
        margin=dict(l=10, r=10, t=12, b=6), height=height, hovermode="closest",
        # Light hover card with dark text, like Steam's game hover cards.
        hoverlabel=dict(bgcolor="#c6d4df", bordercolor="#c6d4df",
                        font=dict(color="#1b2838", family=FONT, size=14)),
        legend=dict(orientation="h", y=-0.15, x=0, title=""),
        # No transition animation: when a game is added, the chart changes size and
        # content at once, and Plotly's animation then leaves it half-redrawn
        # (lines cut off, axis in the wrong place).
        uirevision="keep",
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


def assign_colors(selected: list[int], previous: dict[int, int], slots: int) -> dict[int, int]:
    """Palette slot per selected game. A game keeps its slot while it stays
    selected, so adding or removing a game never repaints the others; a new
    game takes the lowest free slot."""
    kept = {a: k for a, k in previous.items() if a in selected and k < slots}
    free = [k for k in range(slots) if k not in kept.values()]
    for appid in selected:
        if appid not in kept and free:
            kept[appid] = free.pop(0)
    return kept


def add_game(fig: go.Figure, game: pd.DataFrame, name: str, color: str, units: str,
             axis: str, show_daily: bool, legend: bool,
             legendgroup: str | None = None, **where) -> None:
    raw, smooth = ("pct", "smooth_pct") if units == PCT else ("players", "smooth")
    x = game["date"] if axis == CALENDAR else game["day"]
    text = hover_text(game, name)
    if show_daily:
        fig.add_trace(go.Scatter(
            x=x, y=game[raw], mode="lines", name=f"{name} · daily peak",
            line=dict(color=color, width=1), opacity=.35, connectgaps=False,
            text=text, hovertemplate="%{text}<extra></extra>", showlegend=False,
            legendgroup=legendgroup,
        ), **where)
    fig.add_trace(go.Scatter(
        x=x, y=game[smooth], mode="lines", name=name, connectgaps=False,
        line=dict(color=color, width=2.5), text=text,
        # With the daily line shown (one game per chart), a soft fill under the
        # average, like Steam's own player-count graphs.
        fill="tozeroy" if show_daily else None, fillcolor=tint(color, .13),
        hovertemplate="%{text}<extra></extra>", showlegend=legend,
        legendgroup=legendgroup,
    ), **where)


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
    """Left margin (px) that fits the longest game name in the stage bars; the
    line chart above uses the same margin so both share one days axis."""
    return int(min(290, 7 * max(len(names[i]) for i in ids) + 44))


def stage_strip(data: pd.DataFrame, ids: list[int], stages: dict, names: dict, colors: dict,
                days: int, left: int) -> go.Figure:
    """One bar per game on the days axis: ↗ growth, ↘ falloff, then where it ends up."""
    fig = go.Figure()
    for appid in reversed(ids):          # first game on top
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
        label = f"{name}  {SHAPE_ICON[s['shape']]}"
        for x0, x1, text, alpha, hover in segments:
            if x1 <= x0:
                continue
            fig.add_trace(go.Bar(
                x=[x1 - x0], base=[x0], y=[label], orientation="h",
                marker=dict(color=color, opacity=alpha, line_width=0),
                text=[text], textposition="inside", insidetextanchor="middle",
                textfont=dict(size=13, color="#FFFFFF" if alpha > .5 else INK),
                hovertemplate=(f"<b>{escape(name)}</b> · {escape(s['shape'])}<br>"
                               f"{escape(hover)}<extra></extra>"),
                showlegend=False, width=.78,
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
                      opacity=REFERENCE_OPACITY)
    fig.update_yaxes(range=[-.5, rows - .5])
    base_layout(fig, STRIP_ROW * len(ids) + 58)
    fig.update_layout(barmode="overlay", uniformtext=dict(minsize=9, mode="hide"),
                      margin=dict(l=left, r=10, t=4, b=6))
    fig.update_yaxes(showgrid=False, automargin=False, tickfont=dict(color=INK, size=14))
    fig.update_xaxes(showgrid=False, showline=True, linecolor=GRID, zeroline=False,
                     tickfont=dict(color=MUTED, size=13), range=x_range(data, ids, SINCE_RELEASE, days),
                     title=SINCE_RELEASE)
    return fig


def add_peak_flags(fig: go.Figure, game: pd.DataFrame, game_peaks: pd.DataFrame | None,
                   name: str, color: str, units: str, axis: str, days: int,
                   show_daily: bool, placed_days: list[int] | None = None,
                   legendgroup: str | None = None,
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
            wrapped = "<br>".join(escape(line) for line in textwrap.wrap(p.reason, width=64))
            tip = f"{head}<br>{stats}<br>{wrapped}"
        else:
            tip = f"{head}<br>{stats}"

        fig.add_trace(go.Scatter(
            x=[x_val], y=[y_val], mode="markers", showlegend=False,
            legendgroup=legendgroup,
            marker=dict(size=7, color=flag_stroke, line=dict(width=1.5, color=HEADING)),
            hovertemplate=f"{tip}<extra></extra>",
        ), **where)
        if units == PLAYERS:
            # Invisible headroom point in the same legendgroup so Plotly autorange
            # leaves room for the flag badge even after isolating a trace via legend.
            pad_mult = 1.24 if where else 1.18
            fig.add_trace(go.Scatter(
                x=[x_val], y=[float(y_val) * pad_mult], mode="markers", showlegend=False,
                legendgroup=legendgroup, hoverinfo="skip", marker=dict(size=1, opacity=0),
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
            showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=flag_stroke,
            ax=0, ay=ay, xanchor=xanchor, yanchor="bottom",
            bgcolor=tint(flag_fill, .62), bordercolor=flag_stroke, borderwidth=1.5, borderpad=4,
            font=dict(size=12, color=HEADING, family=FONT),
            hovertext=tip,
            hoverlabel=dict(bgcolor="#c6d4df", bordercolor="#c6d4df",
                            font=dict(color="#1b2838", family=FONT, size=13)),
        )
        added = True
    return added


def trend_chart(data: pd.DataFrame, ids: list[int], stages: dict, colors: dict, names: dict,
                units: str, axis: str, days: int, left: int | None = None,
                peaks: pd.DataFrame | None = None) -> go.Figure:
    """The line chart. It has no fixed height: it stretches to the bottom of the
    window (see the chart box on the page). With several games on the days axis,
    the stage bars are a separate chart below it (`stage_strip`), lined up through
    the shared left margin `left`."""
    single = len(ids) == 1
    strip = left is not None
    fig = go.Figure()
    for appid in ids:
        add_game(fig, data.loc[data["appid"].eq(appid)], names[appid], colors[appid],
                 units, axis, show_daily=single, legend=not single and not strip,
                 legendgroup=str(appid))
    if single:
        add_stage_bands(fig, data.loc[data["appid"].eq(appid)], stages[appid],
                        units, axis, days, labels=True)
    placed_days: list[int] = []
    has_flags = False
    if peaks is not None and not peaks.empty:
        for appid in ids:
            gp = peaks.loc[peaks["appid"].eq(appid)]
            if add_peak_flags(fig, data.loc[data["appid"].eq(appid)], gp, names[appid],
                              colors[appid], units, axis, days, show_daily=single,
                              placed_days=placed_days, legendgroup=str(appid)):
                has_flags = True
    base_layout(fig, None)
    style_axes(fig, units)
    if has_flags and units == PCT:
        fig.update_yaxes(range=[0, 118], tickvals=[0, 20, 40, 60, 80, 100])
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
                          opacity=REFERENCE_OPACITY)
            what = (f"levels off on day {day}, after losing {s['lost_pct']:.0f}% from its peak"
                    if s["has_falloff"] else f"peaks on day {day}")
            fig.add_trace(go.Scatter(
                x=[day], y=[y], mode="markers", showlegend=False,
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
                    peaks: pd.DataFrame | None = None) -> go.Figure:
    """One panel per game. No fixed height: it stretches to the window like the
    line chart (see the chart box on the page)."""
    ncols = 2
    nrows = math.ceil(len(ids) / ncols)
    titles = []
    for i in ids:
        text, color = headline_text(stages[i])
        titles.append(f"<b>{escape(names[i])}</b>"
                      + (f"   <span style='color:{color}'>{escape(text)}</span>" if text else ""))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles,
                        vertical_spacing=.14 if nrows > 1 else .1, horizontal_spacing=.07)
    # Left-align panel titles immediately before any peak flag annotations are added.
    for i, ann in enumerate(fig.layout.annotations[:len(ids)]):
        suffix = "" if i == 0 else str(i + 1)
        ann.update(x=fig.layout[f"xaxis{suffix}"].domain[0], xanchor="left",
                   font=dict(size=17, color=HEADING, family=FONT))
    for i, appid in enumerate(ids):
        r, c = divmod(i, ncols)
        where = dict(row=r + 1, col=c + 1)
        game = data.loc[data["appid"].eq(appid)]
        add_game(fig, game, names[appid], colors[appid], units, axis,
                 show_daily=True, legend=False, legendgroup=str(appid), **where)
        n = r * ncols + c + 1
        suffix = "" if n == 1 else str(n)
        add_stage_bands(fig, game, stages[appid], units, axis, days, labels=False,
                        xref=f"x{suffix}", yref=f"y{suffix}")
        gp = peaks.loc[peaks["appid"].eq(appid)] if peaks is not None and not peaks.empty else None
        panel_flagged = add_peak_flags(
            fig, game, gp, names[appid], colors[appid], units, axis, days,
            show_daily=True, legendgroup=str(appid),
            xref=f"x{suffix}", yref=f"y{suffix}", **where,
        )
        style_axes(fig, units, **where)
        if panel_flagged and units == PCT:
            fig.update_yaxes(range=[0, 124], tickvals=[0, 50, 100], **where)
        fig.update_xaxes(range=x_range(data, [appid], axis, days), **where)
        if axis == SINCE_RELEASE and r == nrows - 1:
            fig.update_xaxes(title=SINCE_RELEASE, **where)
    base_layout(fig, None)
    fig.update_layout(margin=dict(l=10, r=10, t=44, b=10))
    return fig


# ------------------------------ page ------------------------------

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

tab_dashboard, tab_story = st.tabs(["Interactive", "Data Story"], key="view", on_change="rerun",
                                   bind="query-params")

data = load_data(DATA_PATH.stat().st_mtime_ns)
names = data.drop_duplicates("appid").set_index("appid")["game"].to_dict()
game_ids = list(names)
colors = {}   # set once the games are picked (see assign_colors)
stages = {appid: game_stages(data.loc[data["appid"].eq(appid)]) for appid in game_ids}

if tab_story.open:
    # The dashboard below runs outside the tabs, so it (and its sidebar) is skipped here.
    with tab_story:
        # storyboard.py needs this file's chart helpers; importing app.py there would rerun it.
        storyboard.render(types.SimpleNamespace(**globals()), data, names, stages)
    st.stop()

st.markdown(
    '<div class="op-hero">How fast do players leave after launch?</div>',
    unsafe_allow_html=True,
)

info = load_info(INFO_PATH.stat().st_mtime_ns if INFO_PATH.is_file() else None)
FILTER_KEYS = ["f_price", "f_year", "f_genre", "f_mode"]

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
    key = st.session_state.get("chip_keys", {}).get(st.session_state.get("chips"))
    if key:
        st.session_state[key] = DEFAULTS[key]
    st.session_state["chips"] = None


def mark(label: str, changed: bool) -> str:
    """A colored dot on a filter's label while it's in use."""
    return f"{label} :blue[●]" if changed else label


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
"""

if "games" not in st.session_state:
    st.session_state["games"] = game_ids[:1]

# ---- Sidebar: game search first, then the filters ----
shown = game_ids
with st.sidebar:
    st.markdown('<div class="op-side">Filter games</div>', unsafe_allow_html=True)
    if len(info):
        state = st.session_state
        for key, default in DEFAULTS.items():      # first load
            state.setdefault(key, default)
        args = filter_args(state["f_genre"], state["f_mode"], state["f_year"], state["f_price"],
                           year_span, price_span)
        changed = {"f_price": args["prices"] is not None, "f_year": args["years"] is not None,
                   "f_genre": bool(args["genres"]), "f_mode": bool(args["modes"])}
        if any(changed.values()):
            allowed = filter_games(sub, **args)
            shown = [i for i in game_ids if i in allowed]

    # Picked games stay on the chart even if they don't match the filters:
    # filters only narrow the list of games you can add.
    picked = st.session_state.get("games") or []
    options = [i for i in game_ids if i in shown or i in picked]
    count = (f"{len(shown)} of {len(game_ids)} match the filters" if len(shown) < len(game_ids)
             else f"All {len(game_ids)} games")
    st.markdown(f'<div class="op-pick">Select games</div><div class="op-picksub">{count}</div>',
                unsafe_allow_html=True)
    ids = st.multiselect("Select games", options=options, key="games", format_func=names.get,
                         max_selections=MAX_GAMES,
                         label_visibility="collapsed",
                         placeholder="Search for a game to add…" if shown
                         else "No games match the filters")

    if len(info):
        chips = {}
        if changed["f_genre"]:
            chips[state["f_genre"]] = "f_genre"
        if changed["f_mode"]:
            chips[state["f_mode"]] = "f_mode"
        if changed["f_price"]:
            chips[f"${state['f_price'][0]}–${state['f_price'][1]}"] = "f_price"
        if changed["f_year"]:
            chips[f"{state['f_year'][0]}–{state['f_year'][1]}"] = "f_year"
        if chips:
            state["chip_keys"] = chips
            st.pills("Active filters", list(chips), key="chips", on_change=remove_chip,
                     format_func=lambda c: f"{c}  ✕", help="Click a filter to remove it.")
            st.button("Clear all filters", key="clear_filters", on_click=clear_filters,
                      width="stretch")
        st.divider()
        st.slider(mark("Launch price", changed["f_price"]), *price_span, step=5, key="f_price",
                  format="$%d", help="Price on Steam at release; $0 = free to play.")
        st.slider(mark("Release year", changed["f_year"]), *year_span, key="f_year")
        genre_counts = option_counts(sub, args, "genres", all_genres)
        st.selectbox(mark("Genre", changed["f_genre"]), [ANY_GENRE] + all_genres, key="f_genre",
                     format_func=lambda g: g if g == ANY_GENRE else f"{g} ({genre_counts[g]})")
        type_counts = option_counts(sub, args, "modes", GAME_TYPES[1:])
        st.selectbox(mark("Game type", changed["f_mode"]), GAME_TYPES, key="f_mode",
                     format_func=lambda t: t if t == ANY_TYPE else f"{t} ({type_counts[t]})",
                     help="The game's main way to play, checked by the team. "
                          "Games that are both count in either.")
        unreviewed = int((~sub["reviewed"]).sum())
        if unreviewed:
            st.caption(f"⚠️ Launch prices and game types are drafts: the team has "
                       f"checked {len(sub) - unreviewed} of {len(sub)} games so far.")

# ---- Chart controls ----
with st.container(border=True):
    days_col, units_col, axis_col = st.columns([2.4, 2, 2.4], gap="large",
                                               vertical_alignment="bottom")
    with days_col:
        days = st.slider("Days after release", min_value=MIN_DAYS, max_value=MAX_DAYS,
                         value=MAX_DAYS, step=1, key="days")
    with units_col:
        units = st.segmented_control(
            "Values as", [PCT, PLAYERS], default=PCT, required=True, key="units", width="stretch",
            help="% of peak puts games of different sizes on the same scale: "
                 "100% is the game's busiest day.")
    with axis_col:
        axis = st.segmented_control(
            "Time axis", [SINCE_RELEASE, CALENDAR], default=SINCE_RELEASE, required=True,
            key="axis", width="stretch",
            format_func=lambda a: "Since release" if a == SINCE_RELEASE else "Calendar")

if not ids:
    st.info("Pick a game in the sidebar to start." if shown
            else "No games match these filters. Remove one, or click “Clear all filters”.")
    st.stop()

ids = [i for i in game_ids if i in ids]  # keep a stable order
slots = assign_colors(ids, st.session_state.get("color_slots", {}), len(PALETTE))
st.session_state["color_slots"] = slots
colors = {appid: PALETTE[k] for appid, k in slots.items()}

if len(ids) == 1:
    cards_col, info_col = st.columns([11, 1], vertical_alignment="center", gap="small")
    cards_col.markdown(stage_cards(stages[ids[0]], colors[ids[0]]), unsafe_allow_html=True)
    with info_col.popover("Info", icon=":material/info:", type="tertiary",
                          help="What do these numbers mean?"):
        st.markdown(DEFINITIONS)

# The line chart reaches down to the bottom of the window, whatever its size: its
# height is the window height minus what sits above and below it (title, controls,
# the stage cards for one game, the stage bars for several), with a minimum so it
# never gets cramped. Plotly fills that space ("responsive" also refits it when the
# window is resized).
layout = st.session_state.get("layout", "One chart") if len(ids) > 1 else "One chart"
strip = len(ids) > 1 and layout == "One chart" and axis == SINCE_RELEASE
if True:   # every view stretches to the bottom of the window
    above = (CHART_TOP_ONE_GAME if len(ids) == 1
             else CHART_TOP_SEVERAL + (STRIP_ROW * len(ids) + 58 if strip else 0))
    least = CHART_MIN_HEIGHT if layout == "One chart" else 300 * math.ceil(len(ids) / 2)
    height = f"max({least}px, calc(100vh - {above}px))"
    st.html("<style>"
            # Doubled class names: more specific than Streamlit's own height rules.
            # Streamlit gives the chart a fixed "flex: 0 0 450px" slot; replace its size.
            f".st-key-chart_box .st-key-trend.st-key-trend{{flex:0 0 {height}!important;"
            f"height:{height}!important}}"
            ".st-key-chart_box .st-key-trend .stFullScreenFrame.stFullScreenFrame,"
            ".st-key-chart_box .st-key-trend .stPlotlyChart.stPlotlyChart,"
            ".st-key-chart_box .st-key-trend .js-plotly-plot.js-plotly-plot,"
            ".st-key-chart_box .st-key-trend .plot-container.plot-container"
            "{height:100%!important}</style>")

raw_peaks = load_peaks(PEAKS_PATH.stat().st_mtime_ns if PEAKS_PATH.is_file() else None)
peaks = prepare_peaks(raw_peaks, data.loc[data["appid"].isin(ids)], REVIEWED)

with st.container(border=True, key="chart_box"):
    if len(ids) > 1:
        toggle_col, info_col = st.columns([11, 1], vertical_alignment="center", gap="small")
        with toggle_col:
            layout = st.segmented_control("Layout", ["One chart", "Side by side"],
                                          default="One chart", required=True, key="layout",
                                          label_visibility="collapsed")
        with info_col.popover("Info", icon=":material/info:", type="tertiary",
                              help="What do the stages mean?"):
            st.markdown(DEFINITIONS)
    config = {"displaylogo": False, "responsive": True}
    if layout == "One chart":
        left = strip_left_margin(ids, names) if strip else None
        st.plotly_chart(trend_chart(data, ids, stages, colors, names, units, axis, days, left, peaks=peaks),
                        width="stretch", config=config, key="trend")
        if strip:
            st.plotly_chart(stage_strip(data, ids, stages, names, colors, days, left),
                            width="stretch", config=config, key="strip")
    else:
        st.plotly_chart(small_multiples(data, ids, stages, colors, names, units, axis, days, peaks=peaks),
                        width="stretch", config=config, key="trend")
