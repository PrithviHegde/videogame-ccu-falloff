"""The Data Story tab: a scrollable series of pages for each story, with a
writeup under every chart.

`lib` is the app module (app.py). It's passed in, not imported, because app.py
is the page script: importing it here would run the whole page again. Only
the helpers that need `lib` take it; the rest (event windows, text) are plain
functions that can be tested alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from functools import partial
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import multiplayer_story
from stories import EVENTS, MONTHLY, RANKING, SOON, STORIES, Story

EVENTS_PATH = Path(__file__).resolve().parent / "data" / "story_events.csv"
STORY_NAV_LABELS = {
    "singleplayer": "Singleplayer Top 5",
    "multiplayer_longevity": "Multiplayer Longevity",
    "updates": "Peaks + Falloffs",
    "friendslop": "Friendslop",
    "free": "Free Games Falloff",
}
EVENT_WINDOW = 7          # days compared before and after an event
EVENT_MIN_DAYS = 4        # days with data needed on each side
# Chart sizes for the article. A chart plus its heading should fit in one
# laptop screen (~55-60% of it), so ~520 px tall (~2.5:1 at the article's
# ~1,300 px width). Chart text is a step below the 16 px body text (85-90%),
# so it supports the writeup instead of competing with it.
CHART_HEIGHT = 520
PANEL_ROW_HEIGHT = 280    # per row of small multiples
STRIP_ROW = 40            # per game in the stage bars
TICK_SIZE, TITLE_SIZE, TEXT_SIZE, NAME_SIZE = 14, 15, 14, 15
CHART_CONFIG = {"displayModeBar": False, "responsive": True}   # no toolbar, as on the dashboard


@dataclass
class Slide:
    title: str
    figs: list[go.Figure]
    body: str                 # the writeup, as markdown
    content: Callable[[], None] | None = None


@dataclass
class Ctx:
    lib: Any
    data: pd.DataFrame
    names: dict
    stages: dict
    ids: list[int]
    colors: dict
    days: int
    events: pd.DataFrame | None = None
    peaks: pd.DataFrame | None = None
    focus: int | None = None      # the game clicked into focus (as on the dashboard)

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


def writeup(looking_at: str, highlights: list[str]) -> str:
    bullets = "\n".join(f"- {h}" for h in highlights)
    return f"**What you're looking at:** {looking_at}\n\n**Highlights:**\n\n{bullets}"


def day_text(day: int) -> str:
    return "launch day" if day == 0 else f"day {day}"


def date_text(d: pd.Timestamp) -> str:
    return f"{d:%b} {d.day}, {d.year}"


def peak_line(game_name: str, p: Any, single_game: bool = False) -> str:
    """One peak flag's bullet in a slide writeup."""
    who = f"⚑ {p.label}" if single_game else f"⚑ {game_name} — {p.label}"
    count = f" · {p.players:,.0f} players" if pd.notna(p.players) else ""
    head = f"**{who}** ({day_text(int(p.day))}, {date_text(p.peak_date)}{count})"
    link = f" [source]({p.source})" if str(p.source).startswith("http") else ""
    if p.reason:
        return f"{head}: {p.reason}{link}"
    return f"{head}.{link}"


def peak_highlights(c: Ctx, appids: list[int] | None = None) -> list[str]:
    """Writeup bullets for any annotated peaks visible on the slide."""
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


# ------------------------------ events ------------------------------

def event_effect(players: pd.Series, day: int, window: int = EVENT_WINDOW,
                 min_days: int = EVENT_MIN_DAYS) -> tuple[float, float, float] | None:
    """Average daily peak in the `window` days before an event and from the event
    day on, and the change in %. `players` is indexed by day. None if either side
    has fewer than `min_days` days with data (e.g. an event in the first days)."""
    before = players.loc[max(day - window, 0):day - 1].dropna()
    after = players.loc[day:day + window - 1].dropna()
    if len(before) < min_days or len(after) < min_days or before.mean() <= 0:
        return None
    b, a = float(before.mean()), float(after.mean())
    return b, a, 100 * (a / b - 1)


def prepare_events(raw: pd.DataFrame, data: pd.DataFrame, reviewed: set[str]) -> pd.DataFrame:
    """Events that fall inside a game's data window, with their day number and
    the before/after player averages (NaN where the window is too short)."""
    cols = ["appid", "date", "type", "title", "source", "notes"]
    if raw.empty or not set(cols) <= set(raw.columns):
        return pd.DataFrame(columns=cols + ["day", "before", "after", "change_pct", "reviewed"])
    ev = raw.copy()
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce")
    start = data.loc[data["day"].eq(0)].set_index("appid")["date"]
    ev = ev[ev["date"].notna() & ev["appid"].isin(start.index)].copy()
    ev["day"] = (ev["date"] - ev["appid"].map(start)).dt.days
    ev = ev[ev["day"].between(0, int(data["day"].max()))].copy()
    good = ev["Looks Good?"] if "Looks Good?" in ev else pd.Series("", index=ev.index)
    ev["reviewed"] = good.map(lambda v: str(v).strip().casefold() in reviewed)
    players = {a: g.set_index("day")["players"] for a, g in data.groupby("appid")}
    effects = [event_effect(players[a], int(d)) for a, d in zip(ev["appid"], ev["day"])]
    for i, col in enumerate(["before", "after", "change_pct"]):
        ev[col] = [e[i] if e else float("nan") for e in effects]
    return ev.sort_values(["appid", "date"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_events(mtime: int | None) -> pd.DataFrame:
    """data/story_events.csv; empty if the file is missing."""
    if mtime is None:
        return pd.DataFrame()
    return pd.read_csv(EVENTS_PATH)


# ------------------------------ charts ------------------------------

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


# ----------------------------- ranking slides -----------------------------

def launches(c: Ctx) -> Slide:
    lib = c.lib
    ranked = sorted(c.ids, key=lambda i: -c.stages[i]["peak"])
    fig = lib.trend_chart(c.data, c.ids, c.stages, c.colors, c.names, lib.PLAYERS,
                          lib.SINCE_RELEASE, c.days, peaks=c.peaks,
                          focus=c.focus, clickable=c.clickable)
    fig.update_layout(height=CHART_HEIGHT, meta=FOCUS_CHART if c.clickable else None)
    top = ranked[0]
    points = [f"**{c.name(top)}** had the biggest crowd: {c.stages[top]['peak']:,.0f} players "
              f"at once, on {day_text(c.stages[top]['peak_day'])}."]
    if len(ranked) > 1:
        small = ranked[-1]
        ratio = c.stages[top]["peak"] / c.stages[small]["peak"]
        points.append(f"That is {ratio:.1f}× the peak of **{c.name(small)}** "
                      f"({c.peak_text(small)}), the smallest of the group.")
    late = [f"**{c.name(i)}** (day {c.stages[i]['peak_day']})" for i in ranked
            if c.stages[i]["peak_day"] >= lib.LAUNCH_WEEK]
    points.append(f"{join_names(late)} didn't reach their busiest day until after launch week."
                  if late else "Every game hit its busiest day within launch week (days 0–6).")
    points += peak_highlights(c)
    body = writeup(
        "Each line is a game's 7-day average of its daily peak players (the most people playing "
        "at the same time), from release day to day 180. Bigger launches sit higher.", points)
    return Slide("How big were the launches?", [fig], body)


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
    points = []
    if falling:
        worst = max(falling, key=lambda i: c.stages[i]["lost_pct"])
        points.append(f"**{c.name(worst)}** fell hardest after its busiest point: "
                      f"{lib.falloff_text(c.stages[worst])}.")
    best = max(c.ids, key=lambda i: c.stages[i]["end_vs_launch"])
    points.append(f"**{c.name(best)}** held on best: it ends at "
                  f"{lib.vs_launch_text(c.stages[best]['end_vs_launch'])}.")
    points += [f"**{c.name(i)}**: {lib.shape_summary(c.stages[i])}" for i in c.ids]
    points += peak_highlights(c)
    body = writeup(
        "The same lines as % of each game's own busiest day, so big and small games share one "
        "scale. The bars underneath mark each game's stages on the same days axis: growth ↗, "
        "falloff ↘, then where it settles.", points)
    return Slide("Same scale: how fast did players leave?", figs, body)


def falloff(c: Ctx) -> Slide:
    lib = c.lib
    lost = {i: (c.stages[i]["lost_pct"] if c.stages[i]["has_falloff"] else 0.0) for i in c.ids}
    texts = {i: (f"−{lost[i]:.0f}% in {c.stages[i]['falloff_days']} days"
                 if c.stages[i]["has_falloff"] else "no clear falloff") for i in c.ids}
    fig = ranked_bars(c, lost, texts, "Players lost from the busiest point to the leveling-off point",
                      ticks=list(range(0, 101, 20)))
    falling = [i for i in c.ids if c.stages[i]["has_falloff"]]
    points = []
    if len(falling) > 1:
        most, least = max(falling, key=lost.get), min(falling, key=lost.get)
        points.append(f"The steepest falloff: **{c.name(most)}**, {texts[most]}.")
        points.append(f"The gentlest: **{c.name(least)}**, {texts[least]}.")
        quick = min(falling, key=lambda i: c.stages[i]["falloff_days"])
        points.append(f"**{c.name(quick)}** levelled off fastest, after "
                      f"{c.stages[quick]['falloff_days']} days.")
    elif falling:
        points.append(f"**{c.name(falling[0])}**: {texts[falling[0]]}.")
    steady = [c.name(i) for i in c.ids if i not in falling]
    if steady:
        points.append(f"{join_names([f'**{n}**' for n in steady])} had no clear falloff: "
                      f"under {lib.MIN_FALLOFF_PCT}% lost, or still growing.")
    body = writeup(
        "How much of the crowd each game lost between its busiest point and the day its decline "
        "levels off (the bend where the curve stops falling fast). The label also gives how many "
        "days that took.", points)
    return Slide("How much did each game lose?", [fig], body)


def settled(c: Ctx) -> Slide:
    lib = c.lib
    pct = {i: c.stages[i]["end_vs_launch"] for i in c.ids}
    texts = {i: f"{pct[i]:.0f}% of launch week · ≈ {lib.compact(c.stages[i]['settled'])} players"
             for i in c.ids}
    s0 = c.stages[c.ids[0]]
    fig = ranked_bars(c, pct, texts, "Players at the end vs. launch week", ref=100)
    best, worst = max(c.ids, key=pct.get), min(c.ids, key=pct.get)
    points = [f"**{c.name(best)}** held on best, at {texts[best]}."]
    if worst != best:
        points.append(f"**{c.name(worst)}** kept the least, at {texts[worst]}.")
    above = [f"**{c.name(i)}**" for i in c.ids if pct[i] >= 100]
    if above:
        points.append(f"{join_names(above)} ended above launch-week levels.")
    body = writeup(
        f"Where each game ends up: the average daily peak over days {s0['tail_start']}–"
        f"{s0['last_day']}, compared with launch week (days 0–6). The dashed line is 100%: "
        "the same crowd as launch week.", points)
    return Slide("Where did they settle?", [fig], body)


def one_by_one(c: Ctx) -> Slide:
    lib = c.lib
    fig = lib.small_multiples(c.data, c.ids, c.stages, c.colors, c.names, lib.PLAYERS,
                              lib.SINCE_RELEASE, c.days, peaks=c.peaks)
    fig.update_layout(height=PANEL_ROW_HEIGHT * -(-len(c.ids) // 2))
    points = [f"**{c.name(i)}**: peak {c.peak_text(i)} → settled ≈ "
              f"{lib.compact(c.stages[i]['settled'])}" for i in c.ids]
    points += peak_highlights(c)
    body = writeup(
        "Each game on its own scale, in real player counts, with its stages shaded: growth (blue), "
        "falloff (red), settled (green). Note that the vertical scales differ from chart to chart.",
        points)
    return Slide("One game at a time", [fig], body)


def ranking_slides(c: Ctx) -> list[Callable[[], Slide]]:
    return [lambda: launches(c), lambda: same_scale(c), lambda: falloff(c),
            lambda: settled(c), lambda: one_by_one(c)]


# ----------------------------- event slides -----------------------------

def event_note(notes: Any) -> str:
    """The team's note on an event, without the 'DRAFT' marker; '' if nothing is left."""
    text = "" if pd.isna(notes) else str(notes).strip()
    if text.upper().startswith("DRAFT"):
        text = text[5:].lstrip(":; ").strip()
    return f" *{text}*" if text else ""


def event_line(n: int, e: Any) -> str:
    """One event's bullet in the writeup, numbered like its marker on the chart."""
    head = f"**{n}. {e.title}** ({e.type}, {day_text(e.day)}, {date_text(e.date)})"
    link = f" [source]({e.source})" if str(e.source).startswith("http") else ""
    note = event_note(e.notes)
    if pd.isna(e.change_pct):
        return f"{head}: too close to the edge of the data to compare.{link}{note}"
    return (f"{head}: average daily peak went from {e.before:,.0f} in the {EVENT_WINDOW} days "
            f"before to {e.after:,.0f} in the {EVENT_WINDOW} days from the event "
            f"({e.change_pct:+.0f}%).{link}{note}")


def game_events(c: Ctx, appid: int) -> Slide:
    lib = c.lib
    ev = c.events[c.events["appid"].eq(appid)]
    fig = lib.trend_chart(c.data, [appid], c.stages, c.colors, c.names, lib.PLAYERS,
                          lib.SINCE_RELEASE, c.days, peaks=c.peaks)
    fig.update_layout(height=CHART_HEIGHT, margin=dict(l=10, r=10, t=34, b=6))
    for n, e in enumerate(ev.itertuples(), 1):
        fig.add_shape(type="line", x0=e.day, x1=e.day, y0=0, y1=1, yref="paper",
                      line=dict(color=lib.INK, width=1.3, dash="dot"))
        fig.add_annotation(x=e.day, y=1, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"<b>{n}</b>", font=dict(size=13, color=lib.INK),
                           hovertext=f"{e.title} ({date_text(e.date)})")
    points = [event_line(n, e) for n, e in enumerate(ev.itertuples(), 1)]
    points += peak_highlights(c, [appid])
    points.append("Sales, weekends and news move player counts too, so this shows what happened "
                  "around each event, not proof that it caused the change.")
    body = writeup(
        f"**{c.name(appid)}**'s 7-day average of daily peak players over its first 180 days. "
        "Numbered dotted lines mark the events listed below.", points)
    return Slide(f"{c.name(appid)}: updates, DLC and mods", [fig], body)


def all_events(c: Ctx) -> Slide:
    lib = c.lib
    ev = c.events.dropna(subset=["change_pct"]).reset_index(drop=True)
    labels = {i: f"{c.name(a)}: {t}" for i, (a, t) in enumerate(zip(ev["appid"], ev["title"]))}
    values = dict(ev["change_pct"].items())
    texts = {i: f"{v:+.0f}%" for i, v in values.items()}
    order = sorted(values, key=values.get)           # Plotly draws the first bar at the bottom
    fig = go.Figure(go.Bar(
        x=[values[i] for i in order], y=[labels[i] for i in order], orientation="h",
        marker=dict(color=[c.colors[ev["appid"][i]] for i in order]),
        text=[texts[i] for i in order], textposition="outside",
        cliponaxis=False, hovertemplate="<b>%{y}</b><br>%{text}<extra></extra>", width=.6,
    ))
    lib.base_layout(fig, max(300, 46 * len(ev) + 90))
    fig.update_layout(margin=dict(l=10, r=40, t=12, b=6))
    fig.update_xaxes(title=f"Change in average daily peak, {EVENT_WINDOW} days before vs. after",
                     ticksuffix="%", gridcolor=lib.GRID, zerolinecolor=lib.INK,
                     tickfont=dict(color=lib.MUTED))
    fig.update_yaxes(showgrid=False, automargin=True, tickfont=dict(color=lib.INK, size=12))
    up = int((ev["change_pct"] > 0).sum())
    top, bottom = ev["change_pct"].idxmax(), ev["change_pct"].idxmin()
    points = [f"Players were up after {up} of {len(ev)} events."]
    points.append(f"The biggest rise: **{labels[top]}** ({texts[top]}).")
    if bottom != top:
        points.append(f"The biggest drop: **{labels[bottom]}** ({texts[bottom]}).")
    body = writeup(
        f"Every event on the previous pages in one chart: the change in each game's average daily "
        f"peak from the {EVENT_WINDOW} days before an event to the {EVENT_WINDOW} days from it on.",
        points)
    return Slide("All events compared", [fig], body)


def event_slides(c: Ctx) -> list[Callable[[], Slide]]:
    with_events = [a for a in c.ids if c.events["appid"].eq(a).any()]
    slides = [lambda a=a: game_events(c, a) for a in with_events]
    if c.events["change_pct"].notna().any():
        slides.append(lambda: all_events(c))
    return slides


# ------------------------------- page -------------------------------

def article_style(fig: go.Figure) -> None:
    """Bigger text for the article's charts (the dashboard keeps its own sizes),
    and taller rows in the stage bars."""
    fig.update_xaxes(tickfont_size=TICK_SIZE, title_font_size=TITLE_SIZE)
    fig.update_yaxes(tickfont_size=TICK_SIZE, title_font_size=TITLE_SIZE)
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


def show_article(story: Story, builders: list[Callable[[], Slide]], lib: Any = None) -> None:
    """The whole story as one scrolling article: each section (a former page) is
    its heading, its chart(s), then its writeup, one after another."""
    for n, build in enumerate(builders):
        slide = build()
        with st.container(key=f"section_{story.id}_{n}"):
            st.markdown(f'<div class="op-section">{escape(slide.title)}</div>',
                        unsafe_allow_html=True)
            if slide.content is not None:
                slide.content()
                continue
            for k, fig in enumerate(slide.figs):
                show_chart(lib, fig, f"story_{story.id}_{n}_{k}", f"focus_{story.id}")
            with st.container(border=True):
                st.markdown(slide.body)


def render(lib: Any, data: pd.DataFrame, names: dict, stages: dict) -> None:
    """The whole tab. `names` and `stages` are keyed by AppID for every game in `data`."""
    by_id = {s.id: s for s in STORIES}
    # Sessions that still point to the retired story should open its replacement.
    if st.session_state.get("story") == "multiplayer":
        st.session_state["story"] = "multiplayer_longevity"
    st.html(Path(__file__).with_name("story_navigation.css"))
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

    ids = [a for a in story.games if a in names]
    missing = [n for a, n in story.games.items() if a not in names]
    if missing:
        st.warning(f"Waiting for player data on {join_names(missing)}. Add their SteamDB exports "
                   "and rebuild (see “Adding a game” in the README).", icon=":material/hourglass_top:")
    if not ids:
        return

    colors = {a: lib.PALETTE[i % len(lib.PALETTE)] for i, a in enumerate(story.games)}
    raw_peaks = lib.load_peaks(lib.PEAKS_PATH.stat().st_mtime_ns if lib.PEAKS_PATH.is_file() else None)
    peaks = lib.prepare_peaks(raw_peaks, data[data["appid"].isin(ids)], lib.REVIEWED)
    focus_key = f"focus_{story.id}"
    if st.session_state.get(focus_key) not in ids:
        st.session_state[focus_key] = None
    c = Ctx(lib, data, names, stages, ids, colors, int(data["day"].max()) + 1, peaks=peaks,
            focus=st.session_state[focus_key])
    if story.kind == RANKING:
        builders = ranking_slides(c)
    else:
        raw = load_events(EVENTS_PATH.stat().st_mtime_ns if EVENTS_PATH.is_file() else None)
        c.events = prepare_events(raw, data[data["appid"].isin(ids)], lib.REVIEWED)
        builders = event_slides(c)
        if c.events["appid"].nunique() < len(ids):
            quiet = [c.name(a) for a in ids if not c.events["appid"].eq(a).any()]
            st.caption(f"No events yet for {join_names(quiet)}: add rows to data/story_events.csv.")
        unchecked = int((~c.events["reviewed"].astype(bool)).sum())
        if unchecked:
            st.caption(f"⚠️ Event dates are drafts: the team has checked "
                       f"{len(c.events) - unchecked} of {len(c.events)} so far.")
    if not builders:
        st.info("No pages yet: add events for these games to data/story_events.csv.")
        return
    show_article(story, builders, lib)
