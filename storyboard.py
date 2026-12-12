"""The Data Story tab: each story is one scrolling article, with a takeaway
box under every chart (concise by default on ranking stories, or full multi-part
writeups when `concise_writeups=False` as on Story 3).

`lib` is the app module (app.py). It's passed in, not imported, because app.py
is the page script: importing it here would run the whole page again. Only
the helpers that need `lib` take it; the rest (flag layout, event
preparation, text) are plain functions that can be tested alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from functools import partial
from pathlib import Path
from textwrap import wrap
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import multiplayer_story
import narratives
from stories import HISTORY, HISTORY_COMPARE_SLIDE, MONTHLY, RANKING, SOON, STORIES, Story

ROOT = Path(__file__).resolve().parent
EVENTS_PATH = ROOT / "data" / "story_events.csv"
HISTORY_PATH = ROOT / "processed" / "history.parquet"
STORY_NAV_LABELS = {
    "singleplayer": "Singleplayer Top 5",
    "multiplayer_longevity": "Multiplayer Longevity",
    "peaks": "Peaks + Falloffs",
    "friendslop": "Friendslop",
    "free": "Free Games Falloff",
}

# Chart sizes for the article. A chart plus its heading should fit in one
# laptop screen (~55-60% of it), so ~520 px tall (~2.5:1 at the article's
# ~1,300 px width). Chart text is a step below the 16 px body text (85-90%),
# so it supports the writeup instead of competing with it.
CHART_HEIGHT = 520
PANEL_ROW_HEIGHT = 280    # per row of small multiples
STRIP_ROW = 40            # per game in the stage bars
TICK_SIZE, TITLE_SIZE, TEXT_SIZE, NAME_SIZE = 14, 15, 14, 15
TICK_COLOR = "#aab7c4"    # same as app.TICK: tick labels with ~7:1 contrast
HISTORY_HEIGHT = 520
CHART_CONFIG = {"displayModeBar": False, "responsive": True}   # no toolbar, as on the dashboard
# Event flags on a history chart look like the peak flags in the ranking stories: a
# '⚑ Label' badge on a short pointer line from the curve. Badges that would
# overlap are lifted to the next row.
FLAG_ROW_PX = 26          # how much higher each row of flag badges sits
FLAG_BASE_PX = 26         # pointer length for the lowest row
CAPTION_CHAR_PX = 7.4     # rough width of one badge character (12 px bold)
FLAG_PAD_PX = 14          # badge padding and border, both sides together
PLOT_WIDTH_PX = 1100      # assumed width of the plot, to keep badges from overlapping
CAPTION_EDGE = 0.08       # badges this close to a side of the plot grow inward
LINEAR, LOG = "Linear", "Log"


@dataclass
class Slide:
    title: str
    figs: list[go.Figure]
    body: str = ""                      # the writeup: paragraphs of markdown
    notes: str = ""                     # optional small print under body
    scale: tuple[str, str] | None = None   # (session key, default) for a linear/log switch
    content: Callable[[], None] | None = None   # draws the section itself (Multiplayer Longevity)
    id: str | int | None = None         # slide key for story.writeups overrides


@dataclass
class Ctx:
    lib: Any
    data: pd.DataFrame
    names: dict
    stages: dict
    ids: list[int]
    colors: dict
    days: int
    peaks: pd.DataFrame | None = None
    focus: int | None = None      # the game clicked into focus (as on the dashboard)
    concise: bool = True

    @property
    def clickable(self) -> bool:
        return len(self.ids) > 1

    def name(self, appid: int) -> str:
        return self.names[appid]

    def peak_text(self, appid: int) -> str:
        return self.lib.compact(self.stages[appid]["peak"])


# Marks on a figure (layout.meta) for show_chart: a line chart where clicking a
# game focuses it, and the stage bars under it, which do the same.
FOCUS_CHART, FOCUS_STRIP = "focus-chart", "focus-strip"


# ----------------------------- text -----------------------------

def join_names(items: list[str]) -> str:
    """['A', 'B', 'C'] -> 'A, B, and C'."""
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def prose(*paragraphs: str) -> str:
    """Paragraphs of markdown, with empty ones left out."""
    return "\n\n".join(p.strip() for p in paragraphs if p and p.strip())


def day_text(day: int) -> str:
    return "launch day" if day == 0 else f"day {day}"


def date_text(d: pd.Timestamp) -> str:
    return f"{d:%b} {d.day}, {d.year}"


def peak_line(game_name: str, p: Any, single_game: bool = False) -> str:
    """One peak flag's line in a full (non-concise) slide writeup."""
    who = f"⚑ {p.label}" if single_game else f"⚑ {game_name} — {p.label}"
    count = f" · {p.players:,.0f} players" if pd.notna(p.players) else ""
    head = f"**{who}** ({day_text(int(p.day))}, {date_text(p.peak_date)}{count})"
    link = f" [source]({p.source})" if str(p.source).startswith("http") else ""
    if p.reason:
        return f"{head}: {p.reason}{link}"
    return f"{head}.{link}"


def peak_highlights(c: Ctx, appids: list[int] | None = None) -> list[str]:
    """One writeup paragraph per annotated peak visible on the slide."""
    if c.peaks is None or c.peaks.empty:
        return []
    shown = c.ids if appids is None else appids
    sub = c.peaks.loc[c.peaks["appid"].isin(shown) & (c.peaks["day"] < c.days)]
    if sub.empty:
        return []
    single = len(shown) == 1
    order = {a: idx for idx, a in enumerate(shown)}
    sub = sub.assign(_ord=sub["appid"].map(order)).sort_values(["_ord", "day"])
    return [peak_line(c.name(int(p.appid)), p, single_game=single) for p in sub.itertuples()]


def resolve_writeup(auto: str, slide_id: str | int | None,
                    writeups: dict[str | int, str]) -> str:
    """Return the bespoke override for `slide_id` (expanding `{auto}` if used),
    or `auto` when no override is configured."""
    if slide_id is None or slide_id not in writeups:
        return auto.strip()
    custom = writeups[slide_id]
    if "{auto}" in custom:
        return custom.replace("{auto}", auto.strip()).strip()
    return custom.strip()


# ----------------------------- ranking slides -----------------------------

def ranked_bars(c: Ctx, values: dict, texts: dict, axis_title: str, suffix: str = "%",
                ref: float | None = None, ticks: list[int] | None = None) -> go.Figure:
    """One horizontal bar per game, longest on top."""
    lib = c.lib
    order = sorted(values, key=values.get)           # Plotly draws the first bar at the bottom
    fig = go.Figure(go.Bar(
        x=[values[i] for i in order], y=[c.name(i) for i in order], orientation="h",
        marker=dict(color=[c.colors[i] for i in order]),
        text=[texts[i] for i in order], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{text}<extra></extra>", width=.6,
    ))
    lib.base_layout(fig, max(260, 70 * len(order) + 70))
    top = max(max(values.values()), ref or 0)
    fig.update_layout(margin=dict(l=10, r=40, t=12, b=6))
    fig.update_xaxes(range=[0, top * 1.35 + 1], title=axis_title, ticksuffix=suffix, tickvals=ticks,
                     gridcolor=lib.GRID, zeroline=False, tickfont=dict(color=lib.MUTED))
    fig.update_yaxes(showgrid=False, automargin=True, tickfont=dict(color=lib.INK, size=13))
    if ref is not None:
        fig.add_shape(type="line", x0=ref, x1=ref, y0=0, y1=1, yref="paper",
                      line=dict(color=lib.INK, width=1.3, dash="dash"))
    return fig


def launches(c: Ctx) -> Slide:
    lib = c.lib
    ranked = sorted(c.ids, key=lambda i: -c.stages[i]["peak"])
    fig = lib.trend_chart(c.data, c.ids, c.stages, c.colors, c.names, lib.PLAYERS,
                          lib.SINCE_RELEASE, c.days, peaks=c.peaks,
                          focus=c.focus, clickable=c.clickable)
    fig.update_layout(height=CHART_HEIGHT, meta=FOCUS_CHART if c.clickable else None)
    top = ranked[0]
    first = (f"**{c.name(top)}** had the biggest crowd, with {c.stages[top]['peak']:,.0f} players "
             f"at once on {day_text(c.stages[top]['peak_day'])}.")
    if len(ranked) > 1:
        small = ranked[-1]
        first += (f" That is {c.stages[top]['peak'] / c.stages[small]['peak']:.1f}× the peak of "
                  f"**{c.name(small)}** ({c.peak_text(small)}), the smallest of the group.")
    late = [f"**{c.name(i)}**" for i in ranked if c.stages[i]["peak_day"] >= lib.LAUNCH_WEEK]
    second = (f"{join_names(late)} didn't reach {'its' if len(late) == 1 else 'their'} busiest day "
              "until after launch week." if late
              else "Every game hit its busiest day within launch week (days 0–6).")
    takeaway = f"{first} {second}"
    if c.concise:
        body = takeaway
    else:
        third = ("The lines show each game's 7-day average of its daily peak players, so they sit a "
                 "little below the single-day peaks quoted above; the biggest launches sit highest.")
        body = prose(takeaway, third, *peak_highlights(c))
    return Slide("How big were the launches?", [fig], body, id="launches")


def same_scale(c: Ctx) -> Slide:
    lib = c.lib
    several = len(c.ids) > 1
    # The names next to the bars are bigger in the article (NAME_SIZE vs the
    # dashboard's 14 px), so their margin grows with them.
    left = round(lib.strip_left_margin(c.ids, c.names) * NAME_SIZE / 14) if several else None
    fig = lib.trend_chart(c.data, c.ids, c.stages, c.colors, c.names, lib.PCT,
                          lib.SINCE_RELEASE, c.days, left, peaks=c.peaks,
                          focus=c.focus, clickable=c.clickable)
    fig.update_layout(height=CHART_HEIGHT - (60 if several else 0),
                      meta=FOCUS_CHART if c.clickable else None)
    figs = [fig]
    if several:
        strip = lib.stage_strip(c.data, c.ids, c.stages, c.names, c.colors, c.days, left,
                                focus=c.focus)
        strip.update_layout(meta=FOCUS_STRIP, dragmode=False)   # bars are for clicking
        figs.append(strip)
    falling = [i for i in c.ids if c.stages[i]["has_falloff"]]
    best = max(c.ids, key=lambda i: c.stages[i]["end_vs_launch"])
    if falling:
        worst = max(falling, key=lambda i: c.stages[i]["lost_pct"])
        first = (f"Once every game is measured against its own busiest day, **{c.name(worst)}** "
                 f"fell hardest ({lib.falloff_text(c.stages[worst])}), while **{c.name(best)}** held "
                 f"on best, ending at {lib.vs_launch_text(c.stages[best]['end_vs_launch'])}.")
    else:
        first = (f"**{c.name(best)}** held on best, ending at "
                 f"{lib.vs_launch_text(c.stages[best]['end_vs_launch'])}.")
    second = ""
    if len(falling) == len(c.ids) > 1:
        lost, spans = [c.stages[i]["lost_pct"] for i in c.ids], [c.stages[i]["falloff_days"] for i in c.ids]
        second = (f"All {len(c.ids)} lost at least {min(lost):.0f}% of their players before the curve "
                  f"levelled off, which took between {min(spans)} and {max(spans)} days.")
    takeaway = f"{first} {second}".strip()
    if c.concise:
        body = takeaway
    else:
        third = ("The bars under the chart mark each game's stages on the same days axis: growth, "
                 "falloff, then the level it settles at." if several else "")
        body = prose(takeaway, third, *peak_highlights(c))
    return Slide("Same scale: how fast did players leave?", figs, body, id="same_scale")


def falloff(c: Ctx) -> Slide:
    lib = c.lib
    lost = {i: (c.stages[i]["lost_pct"] if c.stages[i]["has_falloff"] else 0.0) for i in c.ids}
    texts = {i: (f"−{lost[i]:.0f}% in {c.stages[i]['falloff_days']} days"
                 if c.stages[i]["has_falloff"] else "no clear falloff") for i in c.ids}
    fig = ranked_bars(c, lost, texts, "Players lost from the busiest point to the leveling-off point",
                      ticks=list(range(0, 101, 20)))
    falling = [i for i in c.ids if c.stages[i]["has_falloff"]]
    first = ""
    if len(falling) > 1:
        most, least = max(falling, key=lost.get), min(falling, key=lost.get)
        quick = min(falling, key=lambda i: c.stages[i]["falloff_days"])
        first = (f"The steepest falloff belongs to **{c.name(most)}** ({texts[most]}) and the gentlest "
                 f"to **{c.name(least)}** ({texts[least]}); **{c.name(quick)}** levelled off fastest, "
                 f"after {c.stages[quick]['falloff_days']} days.")
    elif falling:
        first = f"**{c.name(falling[0])}** lost {texts[falling[0]][1:]}."
    steady = [f"**{c.name(i)}**" for i in c.ids if i not in falling]
    second = (f"{join_names(steady)} had no clear falloff: under {lib.MIN_FALLOFF_PCT}% lost, or "
              "still growing." if steady else "")
    takeaway = f"{first} {second}".strip()
    if c.concise:
        body = takeaway
    else:
        third = ("Each bar is the share of players a game lost between its busiest point and the day its "
                 "decline levelled off, the bend where the curve stops falling fast; the label adds how "
                 "many days that took.")
        body = prose(takeaway, third)
    return Slide("How much did each game lose?", [fig], body, id="falloff")


def settled(c: Ctx) -> Slide:
    lib = c.lib
    pct = {i: c.stages[i]["end_vs_launch"] for i in c.ids}
    texts = {i: f"{pct[i]:.0f}% of launch week · ≈ {lib.compact(c.stages[i]['settled'])} players"
             for i in c.ids}
    fig = ranked_bars(c, pct, texts, "Players at the end vs. launch week", ref=100)
    best, worst = max(c.ids, key=pct.get), min(c.ids, key=pct.get)
    first = f"**{c.name(best)}** held on best, settling at {texts[best]}."
    if worst != best:
        first += f" **{c.name(worst)}** kept the least, at {texts[worst]}."
    above = [f"**{c.name(i)}**" for i in c.ids if pct[i] >= 100]
    second = (f"{join_names(above)} ended above launch-week levels." if above else "")
    takeaway = f"{first} {second}".strip()
    if c.concise:
        body = takeaway
    else:
        s0 = c.stages[c.ids[0]]
        third = (f"The bars compare each game's average daily peak over days {s0['tail_start']}–"
                 f"{s0['last_day']} with launch week (days 0–6). The dashed line marks 100%: the same "
                 "crowd as launch week.")
        body = prose(takeaway, third)
    return Slide("Where did they settle?", [fig], body, id="settled")


def one_by_one(c: Ctx) -> Slide:
    lib = c.lib
    fig = lib.small_multiples(c.data, c.ids, c.stages, c.colors, c.names, lib.PLAYERS,
                              lib.SINCE_RELEASE, c.days, peaks=c.peaks)
    fig.update_layout(height=PANEL_ROW_HEIGHT * -(-len(c.ids) // 2))
    runs = [f"**{c.name(i)}** went from a peak of {c.peak_text(i)} to a settled level of about "
            f"{lib.compact(c.stages[i]['settled'])}" for i in c.ids]
    first = "; ".join(runs) + "."
    if c.concise:
        body = first
    else:
        second = ("Each game is on its own vertical scale here, in real player counts, so compare the "
                  "shapes rather than the heights. Its stages are shaded: growth in blue, falloff in "
                  "orange, settled in tan.")
        body = prose(first, second, *peak_highlights(c))
    return Slide("One game at a time", [fig], body, id="one_by_one")


def ranking_slides(c: Ctx) -> list[Callable[[], Slide]]:
    return [lambda: launches(c), lambda: same_scale(c), lambda: falloff(c),
            lambda: settled(c), lambda: one_by_one(c)]


# ------------------------------ history slides ------------------------------

@dataclass
class HCtx:
    lib: Any
    history: pd.DataFrame
    ids: list[int]
    names: dict
    colors: dict
    events: pd.DataFrame
    log_games: frozenset
    concise: bool = False

    def series(self, appid: int) -> pd.DataFrame:
        return self.history[self.history["appid"].eq(appid)].sort_values("date")


def caption_anchor(fraction: float) -> str:
    """Captions near an edge of the plot grow inward so they aren't cut off."""
    return "left" if fraction < CAPTION_EDGE else "right" if fraction > 1 - CAPTION_EDGE else "center"


def caption_rows(fractions: list[float], captions: list[str], width_px: float = PLOT_WIDTH_PX,
                 char_px: float = CAPTION_CHAR_PX, gap_px: float = 10, pad_px: float = 0) -> list[int]:
    """The row (0 = lowest) each caption goes on so that none overlaps another.

    `fractions` are the events' positions across the plot (0 to 1), in date order.
    A caption goes on the lowest row where it clears the last caption already there.
    """
    ends: list[float] = []          # right edge (px) of the last caption on each row
    rows = []
    for fraction, caption in zip(fractions, captions):
        width, x = len(caption) * char_px + pad_px, fraction * width_px
        anchor = caption_anchor(fraction)
        start = x if anchor == "left" else x - width if anchor == "right" else x - width / 2
        for row, end in enumerate(ends):
            if start >= end + gap_px:
                break
        else:
            row = len(ends)
            ends.append(float("-inf"))
        ends[row] = start + width
        rows.append(row)
    return rows


def prepare_events(raw: pd.DataFrame, history: pd.DataFrame, reviewed: set[str]) -> pd.DataFrame:
    """Events that fall inside each game's data, with a `reviewed` flag and `y`, the
    game's peak in the month (or day) of the event."""
    cols = ["appid", "date", "type", "title", "caption", "source", "notes"]
    empty = pd.DataFrame(columns=cols + ["reason", "reviewed", "y"])
    if raw.empty or not set(cols) <= set(raw.columns) or history.empty:
        return empty
    ev = raw.copy()
    ev["reason"] = ev["reason"].fillna("").astype(str) if "reason" in ev else ""
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce")
    ev = ev[ev["date"].notna() & ev["appid"].isin(history["appid"])].copy()
    bounds = history.groupby("appid")["date"].agg(["min", "max"])
    month_end = bounds["max"] + pd.offsets.MonthEnd(0)
    keep = [bounds.loc[a, "min"] <= d <= month_end[a] for a, d in zip(ev["appid"], ev["date"])]
    ev = ev[keep].copy()
    good = ev["Looks Good?"] if "Looks Good?" in ev else pd.Series("", index=ev.index)
    ev["reviewed"] = good.map(lambda v: str(v).strip().casefold() in reviewed)
    by_game = {a: g.set_index("date")["players"].sort_index() for a, g in history.groupby("appid")}
    ev["y"] = [by_game[a].asof(d) for a, d in zip(ev["appid"], ev["date"])]
    return ev.sort_values(["appid", "date"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_events(mtime: int | None) -> pd.DataFrame:
    """data/story_events.csv; empty if the file is missing."""
    return pd.read_csv(EVENTS_PATH) if mtime is not None else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_history(mtime: int | None) -> pd.DataFrame:
    """processed/history.parquet; empty if the file is missing."""
    return pd.read_parquet(HISTORY_PATH) if mtime is not None else pd.DataFrame()


def flag_point(s: pd.DataFrame, r: narratives.Run, when: pd.Timestamp, monthly: bool,
               log: bool) -> tuple[pd.Timestamp, float]:
    """Where an event's flag sits. Monthly charts: on the point of the month whose
    peak the writeup quotes (narratives.event_month), so chart and text agree.
    Daily charts: on the line at the event's date."""
    measured = narratives.event_month(r, when) if monthly else None
    if measured:
        return measured
    return pd.Timestamp(when), curve_height(s, when, log)


def curve_height(s: pd.DataFrame, when: pd.Timestamp, log: bool) -> float:
    """Where the drawn line passes at `when` (between two points, the straight
    segment Plotly draws: straight in log space on a log axis)."""
    x = s["date"].astype("int64").to_numpy()
    y = s["players"].to_numpy(dtype=float)
    t = pd.Timestamp(when).value
    if log:
        return float(10 ** np.interp(t, x, np.log10(y)))
    return float(np.interp(t, x, y))


def flag_tip(name: str, e: Any, r: narratives.Run, width: int) -> str:
    """The hover box of an event flag, in the peak flags' format (reason wrapped at `width`)."""
    head = f"<b>{escape(name)} · ⚑ {escape(e.caption)}</b>"
    m0 = e.date.to_period("M").to_timestamp()
    peak = r.get(f"{m0:%Y-%m}")
    stats = f"{date_text(e.date)} · {e.type}" + (f" · {peak:,.0f} peak players that month" if peak else "")
    lines = [head, stats] + [escape(t) for t in wrap(e.reason or e.title, width=width)]
    return "<br>".join(lines)


def history_figure(c: HCtx, appid: int, log: bool) -> go.Figure:
    """One game's whole history with its events marked as flags, the same way
    Stories 1 and 2 mark their peaks: a dot on the curve, a pointer line and a
    '⚑ Label' badge, with the details in the hover box."""
    lib = c.lib
    s, ev = c.series(appid), c.events[c.events["appid"].eq(appid)]
    monthly = s["granularity"].iloc[0] == "monthly"
    name, color = c.names[appid], c.colors[appid]
    span = max((s["date"].max() - s["date"].min()).days, 1)
    pad = pd.to_timedelta(span * 0.02, unit="D")
    x0, x1 = s["date"].min() - pad, s["date"].max() + pad
    period = "month" if monthly else "day"

    hover = [f"<b>{escape(name)}</b><br>{d:%B %Y}<br>Peak that {period}: {p:,.0f} players at once"
             if monthly else f"<b>{escape(name)}</b><br>{date_text(d)}<br>Peak that day: {p:,.0f} players"
             for d, p in zip(s["date"], s["players"])]
    fig = go.Figure(go.Scatter(
        x=s["date"], y=s["players"], mode="lines+markers" if monthly else "lines", name=name,
        line=dict(color=color, width=2.6), marker=dict(size=4, color=color),
        text=hover, hovertemplate="%{text}<extra></extra>", showlegend=False,
    ))

    run = narratives.Run(s)
    fill, stroke = lib.desaturate_flag_colors(color)
    points = [flag_point(s, run, d, monthly, log) for d in ev["date"]]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    fractions = [((x - x0) / (x1 - x0)) for x in xs]
    rows = caption_rows(fractions, [f"⚑ {t}" for t in ev["caption"]], pad_px=FLAG_PAD_PX, gap_px=8)
    tips = [flag_tip(name, e, run, lib.FLAG_REASON_WIDTH) for e in ev.itertuples()]
    if len(ev):
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", showlegend=False, text=tips,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(size=7, color=stroke, line=dict(width=1.5, color=lib.HEADING))))
    for e, x, y, row, frac, tip in zip(ev.itertuples(), xs, ys, rows, fractions, tips):
        fig.add_annotation(                     # on a log axis, annotations take log10(y)
            x=x, y=np.log10(y) if log else y, xref="x", yref="y",
            text=f"<b>⚑ {escape(e.caption)}</b>",
            showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=stroke,
            ax=0, ay=-(FLAG_BASE_PX + FLAG_ROW_PX * row), xanchor=caption_anchor(frac), yanchor="bottom",
            bgcolor=lib.tint(fill, .62), bordercolor=stroke, borderwidth=1.5, borderpad=4,
            font=dict(size=13, color=lib.HEADING, family=lib.FONT), hovertext=tip,
            hoverlabel=dict(bgcolor="#c6d4df", bordercolor="#c6d4df",
                            font=dict(color="#1a2029", family=lib.FONT, size=13)))

    # Headroom so the highest badges stay inside the chart: the tallest flag needs
    # its pointer plus a badge (~24 px) above the top of the curve.
    margin_t, margin_b = 12, 56
    plot_h = HISTORY_HEIGHT - margin_t - margin_b
    need = (FLAG_BASE_PX + FLAG_ROW_PX * max(rows, default=0) + 30) if len(ev) else 12
    room = min(need / plot_h, 0.6)
    top, bottom = float(s["players"].max()), float(s["players"].min())
    if log:
        lo, hi = np.log10(bottom) - 0.05, np.log10(top)
        y_range = [lo, hi + (hi - lo) * room / (1 - room)]
    else:
        y_range = [0, top / (1 - room)]

    lib.base_layout(fig, HISTORY_HEIGHT)
    fig.update_layout(margin=dict(l=10, r=14, t=margin_t, b=margin_b))
    fig.update_xaxes(range=[x0, x1], showline=True, linecolor=lib.GRID, gridcolor=lib.GRID,
                     zeroline=False, tickfont=dict(color=lib.MUTED))
    fig.update_yaxes(title=f"Peak players at once, per {period}", gridcolor=lib.GRID, zeroline=False,
                     tickfont=dict(color=lib.MUTED), type="log" if log else "linear", range=y_range)
    return fig


def source_notes(monthly: bool, extra: list[tuple[str, str]]) -> str:
    unit = ("Each point is the most players online at once during that "
            f"{'month' if monthly else 'day'}, from {'SteamCharts' if monthly else 'SteamDB'}. "
            "Hover a ⚑ flag for details.")
    cited = " · ".join(f"[{label}]({url})" for label, url in extra)
    return prose(unit, f"Also cited: {cited}." if cited else "")


def writeup_markdown(w: narratives.Writeup, moments: list[str]) -> str:
    """'In short', the key moments and the trend, as short labelled blocks."""
    parts = [f"**In short:** {w.summary}"]
    if moments:
        parts.append("**Key moments**\n\n" + "\n".join(f"- {m}" for m in moments))
    if w.trend:
        parts.append(f"**{w.trend_label}**\n\n" + "\n".join(f"- {t}" for t in w.trend))
    return "\n\n".join(parts)


def game_history(c: HCtx, appid: int) -> Slide:
    s = c.series(appid)
    name = c.names[appid]
    key = f"scale_{appid}"
    default = LOG if appid in c.log_games else LINEAR
    log = st.session_state.get(key, default) == LOG
    run = narratives.Run(s)
    w = narratives.write(appid, name, run)
    if c.concise:
        body, notes = f"**In short:** {w.summary}", ""
    else:
        ev = c.events[c.events["appid"].eq(appid)]
        moments = [narratives.moment(run, e) for e in ev.itertuples()]
        body = writeup_markdown(w, moments)
        notes = source_notes(s["granularity"].iloc[0] == "monthly", narratives.SOURCES.get(appid, []))
    return Slide(narratives.TITLES.get(appid, name), [history_figure(c, appid, log)], body, notes,
                 scale=(key, default), id=appid)


def compare_games(c: HCtx) -> Slide:
    lib = c.lib
    runs = {c.names[a]: narratives.Run(c.series(a)) for a in c.ids}
    fig = go.Figure()
    for a in c.ids:
        run = runs[c.names[a]]
        m = run.monthly
        years = [(d - m.index[0]).days / 365.25 for d in m.index]
        share = 100 * m / m.max()
        fig.add_trace(go.Scatter(
            x=years, y=share, mode="lines", name=c.names[a], line=dict(color=c.colors[a], width=2.6),
            text=[f"<b>{escape(c.names[a])}</b><br>{d:%B %Y}<br>{v:.0f}% of its best month"
                  for d, v in zip(m.index, share)], hovertemplate="%{text}<extra></extra>"))
    lib.base_layout(fig, CHART_HEIGHT)
    fig.update_layout(margin=dict(l=10, r=14, t=12, b=6))
    fig.update_xaxes(title="Years since the game's chart begins", gridcolor=lib.GRID, zeroline=False,
                     tickfont=dict(color=lib.MUTED))
    fig.update_yaxes(title="Share of the game's best month", ticksuffix="%", range=[0, 105],
                     gridcolor=lib.GRID, zeroline=False, tickfont=dict(color=lib.MUTED))
    w = narratives.compare(runs)
    if c.concise:
        body, notes = f"**In short:** {w.summary}", ""
    else:
        body = writeup_markdown(w, [])
        notes = ("Each line starts at the game's first month on its chart: Skyrim's data begins in July "
                 "2012, eight months after release, and Red Dead Online's with its standalone launch.")
    return Slide("Side by side: against each game's best month", [fig], body, notes,
                 id=HISTORY_COMPARE_SLIDE)


def history_slides(c: HCtx) -> list[Callable[[], Slide]]:
    slides = [lambda a=a: game_history(c, a) for a in c.ids]
    if len(c.ids) > 1:
        slides.append(lambda: compare_games(c))
    return slides


# ------------------------------- page -------------------------------

def article_style(fig: go.Figure) -> None:
    """Bigger text for the article's charts (the dashboard keeps its own sizes),
    and taller rows in the stage bars."""
    fig.update_xaxes(tickfont_size=TICK_SIZE, tickfont_color=TICK_COLOR, title_font_size=TITLE_SIZE)
    fig.update_yaxes(tickfont_size=TICK_SIZE, tickfont_color=TICK_COLOR, title_font_size=TITLE_SIZE)
    fig.update_layout(legend_font_size=TEXT_SIZE)
    fig.update_traces(textfont_size=TEXT_SIZE, selector=dict(type="bar"))
    if fig.layout.meta == FOCUS_STRIP:
        rows = len(fig.layout.yaxis.tickvals or ()) or len({t.y[0] for t in fig.data})
        fig.update_layout(height=STRIP_ROW * rows + 70)
        fig.update_yaxes(tickfont_size=NAME_SIZE)


def show_chart(lib: Any, fig: go.Figure, key: str, focus_key: str) -> None:
    """One slide chart. Line charts with several games use the dashboard's chart
    component, so clicking a line or a legend name focuses that game and clicking
    empty space undoes it; their stage bars focus a game too."""
    article_style(fig)
    if fig.layout.meta == FOCUS_CHART:
        fig.update_layout(dragmode="zoom")
        lib.render_comparison_chart(
            fig, CHART_CONFIG | {"doubleClick": "reset"}, f"{fig.layout.height}px", False,
            on_focus=partial(lib.focus_from_chart, key, focus_key), key=key)
    elif fig.layout.meta == FOCUS_STRIP:
        st.plotly_chart(fig, width="stretch", height=fig.layout.height, config=CHART_CONFIG,
                        key=key, on_select=partial(lib.focus_from_strip, key, focus_key),
                        selection_mode="points")
    else:
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG, key=key)


def conclusion_slide(story: Story) -> Slide:
    return Slide(story.conclusion_title.strip() or "Conclusion", [], story.conclusion.strip())


def show_article(story: Story, builders: list[Callable[[], Slide]], lib: Any = None) -> None:
    """The whole story as one scrolling article: each section is its heading and
    its chart(s) (or standalone conclusion text when a slide has body text)."""
    all_builders = list(builders)
    if story.conclusion and story.conclusion.strip():
        all_builders.append(lambda: conclusion_slide(story))
    for n, build in enumerate(all_builders):
        slide = build()
        with st.container(key=f"section_{story.id}_{n}"):
            st.markdown(f'<div class="op-section">{escape(slide.title)}</div>',
                        unsafe_allow_html=True)
            if slide.content is not None:
                slide.content()
                continue
            if slide.scale:
                st.segmented_control("Scale", [LINEAR, LOG], default=slide.scale[1], required=True,
                                     key=slide.scale[0], persist_state="session",
                                     help="Log spaces the heights by ratio, so a "
                                     "climb from 1,000 to 10,000 looks as big as 10,000 to 100,000.")
            for k, fig in enumerate(slide.figs):
                show_chart(lib, fig, f"story_{story.id}_{n}_{k}", f"focus_{story.id}")
            body = resolve_writeup(slide.body, slide.id, story.writeups)
            keep_notes = (slide.id is None or slide.id not in story.writeups
                          or "{auto}" in story.writeups[slide.id])
            notes = slide.notes if (keep_notes and body) else ""
            if body or notes:
                with st.container(border=True):
                    if body:
                        st.markdown(body)
                    if notes:
                        st.caption(notes)


def render(lib: Any, data: pd.DataFrame, names: dict, stages: dict) -> None:
    """The whole tab. `data`, `names` and `stages` cover the 180-day launch data for every game."""
    by_id = {s.id: s for s in STORIES}
    # Preserve the selected slot for sessions with one of the superseded IDs.
    replacement = {"multiplayer": "multiplayer_longevity", "updates": "peaks"}.get(st.session_state.get("story"))
    if replacement:
        st.session_state["story"] = replacement
    st.html(ROOT / "story_navigation.css")
    with st.container(key="story_nav", gap=None):
        picked = st.segmented_control(
            "Story", list(by_id), default=STORIES[0].id, required=True, key="story",
            format_func=lambda story_id: STORY_NAV_LABELS.get(story_id, by_id[story_id].label),
            label_visibility="collapsed", width="stretch", persist_state="session",
        )
    story = by_id[picked]
    st.markdown(f'<div class="op-name">{escape(story.title)}</div>', unsafe_allow_html=True)
    st.markdown(story.intro)

    if story.kind == MONTHLY:
        try:
            monthly = multiplayer_story.load_monthly(multiplayer_story.MONTHLY_PATH)
        except (OSError, ValueError) as exc:
            st.info(f"Multiplayer Longevity needs a readable processed/multiplayer_monthly.parquet. {exc}")
            return
        if monthly.empty:
            st.info("No complete SteamCharts months are available in processed/multiplayer_monthly.parquet.")
            return
        builders = [lambda title=title, content=content: Slide(title, [], "", content=content)
                    for title, content in multiplayer_story.sections(monthly, lib, CHART_CONFIG)]
        show_article(story, builders, lib)
        return

    if story.kind == SOON:
        st.info("This story isn't set up yet. Give it a list of games in `stories.py` "
                "(and a kind) when the team has decided what it covers.")
        return

    if story.kind == HISTORY:
        history = load_history(HISTORY_PATH.stat().st_mtime_ns if HISTORY_PATH.is_file() else None)
        have = set(history["appid"]) if len(history) else set()
        how = ("Add their SteamDB exports or SteamCharts rows and run build_history_data.py "
               "(see “Deep-dive data” in the README).")
    else:
        have, how = set(names), "Add their SteamDB exports and rebuild (see “Adding a game” in the README)."
    ids = [a for a in story.games if a in have]
    missing = [n for a, n in story.games.items() if a not in have]
    if missing:
        st.warning(f"Waiting for player data on {join_names(missing)}. {how}",
                   icon=":material/hourglass_top:")
    if not ids:
        return

    colors = {a: lib.PALETTE[i % len(lib.PALETTE)] for i, a in enumerate(story.games)}
    if story.kind == RANKING:
        raw_peaks = lib.load_peaks(lib.PEAKS_PATH.stat().st_mtime_ns if lib.PEAKS_PATH.is_file() else None)
        peaks = lib.prepare_peaks(raw_peaks, data[data["appid"].isin(ids)], lib.REVIEWED)
        focus_key = f"focus_{story.id}"
        if st.session_state.get(focus_key) not in ids:
            st.session_state[focus_key] = None
        c = Ctx(lib, data, names, stages, ids, colors, int(data["day"].max()) + 1, peaks=peaks,
                focus=st.session_state[focus_key], concise=story.concise_writeups)
        builders = ranking_slides(c)
    else:
        raw = load_events(EVENTS_PATH.stat().st_mtime_ns if EVENTS_PATH.is_file() else None)
        events = prepare_events(raw, history[history["appid"].isin(ids)], lib.REVIEWED)
        hc = HCtx(lib, history, ids, story.games, colors, events, story.log_games,
                  concise=story.concise_writeups)
        builders = history_slides(hc)
    show_article(story, builders, lib)
