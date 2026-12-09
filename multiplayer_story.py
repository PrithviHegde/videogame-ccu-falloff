"""Monthly SteamCharts analysis and slides for Multiplayer Longevity."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from html import escape
from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
import streamlit as st

ROOT = Path(__file__).resolve().parent
MONTHLY_PATH = ROOT / "processed" / "multiplayer_monthly.parquet"
RECOVERY_EVENTS_PATH = ROOT / "data" / "pubg_recovery_events.tsv"
CCU = "Monthly Average CCU"
RELATIVE = "% of historical maximum monthly average"
PUBG, H1Z1, NEW_WORLD = 578080, 433850, 1063730
MEETS, BELOW, MISSING = "#4bc687", "#657181", "#405775"
HEATMAP_MISSING = "#43464d"
# Absolute CCU bins share these boundaries across games. A threshold starts the next bin.
HEATMAP_THRESHOLDS = (1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 1_500_000)
HEATMAP_LABELS = ("0–1K", "1K–10K", "10K–50K", "50K–100K", "100K–250K",
                  "250K–500K", "500K–1M", "1M–1.5M", "1.5M+")
HEATMAP_SUNSET = tuple(sample_colorscale("sunset", [i / 8 for i in range(9)]))


@dataclass(frozen=True)
class Game:
    name: str
    month_one: str
    color: str


GAMES = {
    730: Game("CS:GO / CS2", "2012-09", "#56b4e9"),
    570: Game("Dota 2", "2013-08", "#cc79a7"),
    PUBG: Game("PUBG", "2017-04", "#e69f00"),
    H1Z1: Game("H1Z1", "2016-03", "#f08567"),
    NEW_WORLD: Game("New World", "2021-10", "#41c7a0"),
}


def load_monthly(path: Path, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Read the curated monthly snapshot, retaining calendar months and missing values."""
    raw = pd.read_parquet(path)
    required = {"appid", "year_month", "avg_ccu", "peak_ccu", "source"}
    if not required <= set(raw.columns):
        raise ValueError(f"Missing columns: {', '.join(sorted(required - set(raw.columns)))}.")
    ids = pd.to_numeric(raw["appid"], errors="coerce")
    data = raw.loc[ids.isin(GAMES)].copy()
    data["appid"] = ids.loc[data.index].astype(int)
    data["month"] = pd.to_datetime(data["year_month"], format="%Y-%m", errors="coerce")
    if data["month"].isna().any() or data.duplicated(["appid", "month"]).any():
        raise ValueError("Use one row per game and calendar month (YYYY-MM).")
    if not data["source"].eq("SteamCharts").all():
        raise ValueError("The monthly series must use SteamCharts observations.")
    for col in ("avg_ccu", "peak_ccu"):
        numeric = pd.to_numeric(data[col], errors="coerce")
        invalid = data[col].notna() & (~np.isfinite(numeric) | numeric.lt(0))
        if invalid.any():
            raise ValueError(f"{col} must contain nonnegative numbers or blanks.")
        data[col] = numeric
    current = today if today is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    first_of_month = pd.Timestamp(current.year, current.month, 1)
    return data.loc[data["month"].lt(first_of_month)].sort_values(["appid", "month"])


def game_history(data: pd.DataFrame, appid: int) -> pd.Series:
    series = data.loc[data["appid"].eq(appid)].set_index("month")["avg_ccu"]
    # Reindex real calendar months so Plotly breaks the line at a missing row.
    return series.asfreq("MS") if not series.empty else series


def relative_activity(series: pd.Series, peak: float) -> pd.Series:
    return (series / peak) * 100 if peak > 0 else series * np.nan


def post_peak(series: pd.Series) -> pd.Series:
    observed = series.dropna()
    if observed.empty:
        return pd.Series(np.nan, index=pd.DatetimeIndex([pd.NaT] * 36))
    first = observed.idxmax() + pd.offsets.MonthBegin()
    return series.reindex(pd.date_range(first, periods=36, freq="MS"))


def threshold_counts(values: pd.Series, threshold: float) -> tuple[int, int]:
    observed = values.dropna()
    return int(observed.ge(threshold).sum()), len(observed)


def complete_mean(series: pd.Series, months: pd.DatetimeIndex) -> float:
    window = series.reindex(months)
    return float(window.mean()) if window.notna().all() else float("nan")


def latest_window(data: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.date_range(end=data["month"].max(), periods=12, freq="MS")


def recovery_extrema(series: pd.Series) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    observed = series.dropna()
    if observed.empty:
        return None, None
    after_peak = observed.loc[observed.index > observed.idxmax()]
    if after_peak.empty:
        return None, None
    low = after_peak.idxmin()
    subsequent = after_peak.loc[after_peak.index > low]
    return low, subsequent.idxmax() if not subsequent.empty else None


def recovery_ccu(value: float) -> str:
    return f"{value / 1000:,.0f}K"


def ccu(value: float) -> str:
    return f"{value:,.2f}" if pd.notna(value) else "Unavailable"


def pct(value: float) -> str:
    return f"{value:.1f}%" if pd.notna(value) else "Unavailable"


def history_trace(appid: int, series: pd.Series) -> go.Scatter:
    game = GAMES[appid]
    return go.Scatter(
        x=series.index, y=series, name=game.name, mode="lines", connectgaps=False,
        line=dict(color=game.color, width=2.5),
        hovertemplate=f"{game.name}<br>%{{x|%B %Y}}<br>{CCU}: %{{y:,.2f}}<extra></extra>",
    )


def lifecycle_months(appid: int) -> pd.DatetimeIndex:
    return pd.date_range(GAMES[appid].month_one, periods=60, freq="MS")


def lifecycle_heatmap(histories: dict[int, pd.Series]) -> go.Figure:
    absolute, tips = [], []
    names = [game.name for game in GAMES.values()]
    for appid, game in GAMES.items():
        history = histories[appid]
        months = lifecycle_months(appid)
        values = history.reindex(months)
        absolute.append(values.to_numpy())
        tips.append([
            f"<b>{game.name}</b><br>{month:%B %Y}<br>Lifecycle Month {i}<br>"
            f"{CCU}: {f'{value:,.0f}' if pd.notna(value) else 'Unavailable'}"
            for i, (month, value) in enumerate(zip(months, values), 1)
        ])
    values = np.array(absolute)
    missing = np.isnan(values)
    count = len(HEATMAP_LABELS)
    z = np.where(missing, np.nan, np.searchsorted(HEATMAP_THRESHOLDS, values, side="right"))
    colorscale = [(edge / count, color) for i, color in enumerate(HEATMAP_SUNSET) for edge in (i, i + 1)]
    colorbar = dict(title=dict(text=CCU, side="top"), orientation="h", len=1, thickness=14, xpad=0,
                    x=.5, y=-.20, yanchor="top", tickfont=dict(size=11),
                    tickvals=list(range(count)), ticktext=HEATMAP_LABELS)
    common = dict(x=list(range(1, 61)), y=names, text=tips,
                  hovertemplate="%{text}<extra></extra>", xgap=1, ygap=2, hoverongaps=False,
                  hoverlabel=dict(bgcolor="#233548", bordercolor="#536a80", font=dict(color="#e7eff7")))
    fig = go.Figure([
        go.Heatmap(z=np.where(missing, 1., np.nan), showscale=False,
                   colorscale=[[0, HEATMAP_MISSING], [1, HEATMAP_MISSING]], **common),
        go.Heatmap(z=z, zmin=-.5, zmax=count - .5, colorscale=colorscale, colorbar=colorbar, **common),
    ])
    fig.update_xaxes(title="Lifecycle month", tickvals=[1, 12, 24, 36, 48, 60])
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def fingerprint(appid: int, history: pd.Series, threshold: int) -> go.Figure:
    game = GAMES[appid]
    after = post_peak(history)
    shares = relative_activity(after, history.max())
    hits, observed = threshold_counts(shares, threshold)
    available = shares.notna()
    meets = shares.ge(threshold)
    colors = np.where(available, np.where(meets, MEETS, BELOW), MISSING)
    statuses = np.where(available, np.where(meets, f"At or above {threshold}% of peak", f"Below {threshold}% of peak"),
                        "Threshold status unavailable")
    center = pct(100 * hits / observed) if observed else "—"
    fig = go.Figure(go.Barpolar(
        theta=np.arange(36) * 10 + 5, r=[.36] * 36, base=.60, width=[9] * 36,
        marker=dict(color=colors.tolist(), line=dict(width=.5, color="rgba(18,28,40,.5)"),
                    pattern=dict(shape=np.where(available, "", "/").tolist(), fgcolor="#a5b9cc")),
        text=[
            f"<b>{game.name}</b><br>{month.strftime('%B %Y') if pd.notna(month) else 'Unavailable'}"
            f" · Month +{i}<br>{CCU}: {f'{value:,.0f}' if pd.notna(value) else 'Unavailable'}"
            f"<br>Share of historical peak: {pct(share)}<br>{status}"
            for i, (month, value, share, status) in enumerate(zip(after.index, after, shares, statuses), 1)
        ],
        hovertemplate="%{text}<extra></extra>",
        hoverlabel=dict(bgcolor="#233548", bordercolor="#536a80", font=dict(color="#e7eff7")),
    ))
    fig.update_layout(
        title=dict(text=f"<b>{game.name}</b>", x=.5, xanchor="center", font=dict(size=18)),
        polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], visible=False),
                   angularaxis=dict(rotation=90, direction="clockwise", visible=False)),
        annotations=[dict(x=.5, y=.5, xref="paper", yref="paper", showarrow=False, align="center",
                          text=f"<b>{center}</b><br><span style='font-size:14px'>{hits} / {observed} months</span>",
                          font=dict(size=25))],
    )
    return fig


def load_recovery_events() -> pd.DataFrame:
    try:
        return pd.read_csv(RECOVERY_EVENTS_PATH, sep="\t")
    except FileNotFoundError:
        return pd.DataFrame()


def recovery_events(lib, raw: pd.DataFrame) -> pd.DataFrame:
    """Select sourced, reviewed PUBG events from the Page 4 registry."""
    required = {"appid", "date", "title", "source", "notes", "Looks Good?"}
    if not required <= set(raw.columns):
        return pd.DataFrame()
    events = raw.loc[pd.to_numeric(raw["appid"], errors="coerce").eq(PUBG)
                     & raw["Looks Good?"].map(lib.is_verified)
                     & raw["title"].notna()].copy()
    month_only = events["date"].astype("string").str.fullmatch(r"\d{4}-\d{2}", na=False)
    events["date_precision"] = np.where(month_only, "month", "day")
    dates = events["date"].where(~month_only, events["date"].astype("string") + "-01")
    events["date"] = dates.map(lib.parse_peak_date)
    return events.dropna(subset=["date"]).sort_values("date")


RECOVERY_GOLD = "#F0BF5A"
RECOVERY_HIGHLIGHT = "#FFD166"
RECOVERY_TINT = "#D9A63D"
RECOVERY_EVENT_TITLES = {
    "Director Live Talk": "Community Talks",
    "Anti-ESP": "Anti-Cheat (ESP)",
    "Regional Maps": "Regional Map Rotation",
    "Xeno Point": "Xeno Point (PvE)",
}


def add_recovery_event_flag(lib, fig: go.Figure, x, y: float, label: str, tip: str,
                            fill: str, stroke: str, ax: int, ay: int, xanchor: str) -> None:
    """Draw a recovery badge anchored to its monthly CCU observation."""
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode="markers", showlegend=False,
        marker=dict(size=7, color=stroke, opacity=1.0, line=dict(width=1.5, color=lib.HEADING)),
        selected=dict(marker=dict(opacity=1.0)),
        unselected=dict(marker=dict(opacity=1.0)),
        hovertemplate=f"{tip}<extra></extra>",
    ))
    fig.add_annotation(
        x=x, y=y, xref="x", yref="y",
        text=f"<b>⚑ {escape(label)}</b>", opacity=1.0,
        showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=stroke,
        ax=ax, ay=ay, xanchor=xanchor, yanchor="bottom" if ay < 0 else "top",
        bgcolor=lib.tint(fill, .62), bordercolor=stroke, borderwidth=1.5, borderpad=4,
        font=dict(size=12, color=lib.HEADING, family=lib.FONT),
        hovertext=tip,
        hoverlabel=dict(bgcolor="#c6d4df", bordercolor="#c6d4df",
                        font=dict(color="#1b2838", family=lib.FONT, size=13)),
    )


def recovery_chart(lib, history: pd.Series, events: pd.DataFrame) -> go.Figure:
    start = pd.Timestamp("2020-01-01")
    latest = history.last_valid_index()
    months = pd.date_range(start, max(start, latest) if latest is not None else start, freq="MS")
    visible = history.reindex(months)
    avg = history.asfreq("MS").rolling(12, min_periods=12).mean().reindex(months)
    fig = go.Figure([
        history_trace(PUBG, visible),
        go.Scatter(x=avg.index, y=avg, name="Trailing 12-month mean", mode="lines",
                   connectgaps=False, line=dict(color="#c7d5e0", width=1.7, dash="dash"), opacity=.75,
                   hovertemplate="Trailing mean<br>%{x|%B %Y}<br>%{y:,.2f} CCU<extra></extra>"),
    ])
    fig.data[0].line.color = RECOVERY_GOLD
    previous_month = history.reindex(months - pd.offsets.MonthBegin())
    changes = visible - previous_month.to_numpy()
    fig.data[0].customdata = [
        f"{change:+,.0f} CCU" if pd.notna(change) else "Unavailable" for change in changes
    ]
    fig.data[0].hovertemplate = (
        f"PUBG<br>%{{x|%B %Y}}<br>{CCU}: %{{y:,.2f}}"
        "<br>Change vs. previous month: %{customdata}<extra></extra>"
    )
    fill, _ = lib.desaturate_flag_colors(RECOVERY_TINT)
    # Use the upper and lower whitespace at chart widths of 540 px and up.
    # Narrower charts retain the observation markers and show the event key below.
    placements = {
        "Free-to-Play": (-45, -45, "center"),
        "Recall & Clan": (-40, 45, "center"),
        "Director Live Talk": (-45, -65, "center"),
        "Anti-ESP": (20, 45, "left"),
        "Rondo Launch": (5, -45, "right"),
        "Regional Maps": (20, 60, "left"),
        "Erangel Classic": (25, -60, "right"),
        "Lamborghini Collab": (5, 60, "left"),
        "9th Anniversary": (5, -50, "right"),
        "Xeno Point": (25, 80, "right"),
    }
    official_titles = {
        "Regional Maps": "Regional Map Rotation (Update 28.1)",
        "Xeno Point": "New Mode: Xeno Point",
    }
    for event in events.itertuples():
        month = event.date.replace(day=1)
        value = visible.get(month)
        if pd.isna(value):
            continue
        date = (f"Event month: {month:%B %Y} (month-level evidence)" if event.date_precision == "month"
                else f"Event date: {event.date:%d %B %Y}")
        official_title = official_titles.get(event.title, event.title)
        tip = (f"<b>PUBG · ⚑ {escape(official_title)}</b><br>{date}"
               f"<br>{month:%B %Y} {CCU}: {ccu(value)}")
        factor = getattr(event, "recovery_factor", None)
        if pd.notna(factor):
            tip += f"<br>Recovery factor: {escape(factor)}"
        if pd.notna(event.notes) and event.notes:
            tip += "<br>" + "<br>".join(escape(line) for line in wrap(event.notes, width=39))
        horizontal, offset, anchor = placements.get(event.title, (0, -26, "center"))
        title = RECOVERY_EVENT_TITLES.get(event.title, event.title)
        add_recovery_event_flag(lib, fig, month, value, title, tip, fill, RECOVERY_GOLD, horizontal, offset, anchor)
    low, high = recovery_extrema(history)
    for label, month, symbol, text_position in (
        ("Post-peak low", low, "circle-open", "bottom left"),
        ("Subsequent recovery high", high, "circle", "top right"),
    ):
        if month in months:
            value = visible[month]
            fig.add_scatter(
                x=[month], y=[value], name=label, showlegend=False, mode="markers+text",
                cliponaxis=False,
                marker=dict(symbol=symbol, size=10, color=RECOVERY_GOLD, line_width=2),
                text=[f"<b>{recovery_ccu(value)}</b>"], textposition=text_position,
                textfont=dict(color=RECOVERY_HIGHLIGHT, size=12),
                hovertemplate=f"{label}<br>%{{x|%B %Y}}<br>{CCU}: %{{y:,.2f}}<extra></extra>",
            )
    # The flag layout is calibrated to the full recovery window.
    fig.update_xaxes(title="Calendar month", type="date", fixedrange=True,
                     range=[months[0], months[-1] + pd.offsets.MonthEnd()])
    top = max(1, visible.max(), avg.max()) * 1.37
    fig.update_yaxes(title=CCU, type="linear", range=[0, top], fixedrange=True)
    return fig


def story_overview(histories, plot):
    st.markdown(
        "In January 2018, PUBG averaged nearly 1.6 million concurrent players on Steam. "
        "At the time, Counter-Strike had less than a quarter of that activity.\n\n"
        "Years later, their positions have reversed."
    )

    fig = go.Figure([history_trace(a, histories[a]) for a in GAMES])
    fig.update_xaxes(title="Calendar month")
    fig.update_yaxes(title=CCU, type="linear", rangemode="tozero", fixedrange=True)
    fig.update_layout(legend=dict(itemclick=False, itemdoubleclick=False))

    plot("history", fig, 455)
    st.caption("Source: SteamCharts. Monthly Average CCU measures concurrent players on Steam. "
               "App ID 730 combines CS:GO and CS2.")
    st.markdown("What can a game's early popularity tell us about where it will be five years later?")


def story_launches(histories, plot):
    nw_first, nw_last = histories[NEW_WORLD].reindex(lifecycle_months(NEW_WORLD)[[0, -1]])
    cs_first, cs_last = histories[730].reindex(lifecycle_months(730)[[0, -1]])
    if pd.notna(nw_first) and pd.notna(cs_first):
        thousands = int(nw_first // 1_000) * 1_000
        first_display = f"over {thousands:,}" if 0 < thousands < nw_first else ccu(nw_first)
        st.markdown(f"New World averaged {first_display} concurrent players in its first full month. "
                    f"Counter-Strike: Global Offensive averaged just {round(cs_first, -3):,.0f}.\n\n"
                    "Five years later, the picture was remarkably different.")
    fig = lifecycle_heatmap(histories)
    plot("heatmap_sunset", fig, 405, margin=dict(l=68, r=18, t=18, b=117))
    note = ("Source: SteamCharts. Each cell represents one month of average concurrent players on Steam. "
            "Month 1 is the first complete post-release calendar month. Color bands use unequal CCU intervals. "
            "Dota 2 had an established player base before its official release. "
            "New World expanded to consoles in October 2024; these figures reflect Steam activity only.")
    if np.isfinite(fig.data[0].z).any():
        note += " Neutral charcoal marks unavailable observations."
    st.html(f'<small style="color:#b8c7d6;display:block;line-height:1.45">{note}</small>')
    if pd.notna(nw_last) and pd.notna(cs_last):
        next_hundred = (int(nw_last // 100) + 1) * 100
        st.markdown(f"By their 60th full month, Counter-Strike averaged around {round(cs_last, -3):,.0f} "
                    f"concurrent players, while New World had fewer than {next_hundred:,}.")
    st.markdown("Reaching a high point is one thing. Staying there is another.")


def story_after_peak(histories, plot):
    st.markdown(
        "For three years after their historical peaks, Counter-Strike and Dota 2 never fell below half "
        "of their highest monthly average player count. PUBG reached that level in only five months."
        "\n\nBut does falling far from a peak necessarily mean a game is struggling?"
    )
    st.html("""
        <style>
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold {
                align-self:center;
                max-width:24rem;
                background:#1a2939;
                border:1px solid #364f66;
                border-radius:.75rem;
                padding:.8rem .65rem .9rem;
                margin:.25rem auto
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold [data-testid="stButtonGroup"] {
                display:flex;flex-direction:column;align-items:center
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold [role="radiogroup"] {
                width:100%;max-width:15rem;justify-content:center
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold [data-testid="stWidgetLabel"] p {
                color:#f0f5fa;font-weight:650;text-align:center
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold button {
                min-width:clamp(3rem,12vw,4.5rem);
                min-height:2.6rem;
                border-color:#54738d;
                background:#263c50;
                color:#e8f1f8
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold button p {font-size:1rem;font-weight:650}
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold button:hover {border-color:#9bcdf4;background:#314e67}
            .st-key-section_multiplayer_longevity_2 .st-key-page3_threshold [data-testid="stButtonGroup"] button[data-selected] {
                border-color:#9bcdf4;
                background:#97c9ee;
                color:#102638
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_fingerprints {container-type:inline-size}
            .st-key-section_multiplayer_longevity_2 .st-key-page3_fingerprints .st-key-page3_grid {
                display:grid;
                grid-template-columns:repeat(var(--fingerprint-tracks,6),minmax(0,1fr));
                gap:.2rem .65rem
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_grid > div {
                grid-column:span 2;
                min-width:0
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_grid > div:nth-child(4) {
                grid-column:var(--fingerprint-fourth,2 / span 2)
            }
            .st-key-section_multiplayer_longevity_2 .st-key-page3_grid > div:nth-child(5) {
                grid-column:var(--fingerprint-fifth,span 2)
            }
            @container (max-width:550px) {
                .st-key-section_multiplayer_longevity_2 .st-key-page3_grid {
                    --fingerprint-tracks:4;
                    --fingerprint-fourth:span 2;
                    --fingerprint-fifth:2 / span 2
                }
            }
            @container (max-width:350px) {
                .st-key-section_multiplayer_longevity_2 .st-key-page3_grid > div:nth-child(n) {
                    grid-column:1 / -1
                }
            }
            .st-key-section_multiplayer_longevity_2 .page3-fingerprint-legend {
                display:flex;flex-wrap:wrap;justify-content:center;gap:.35rem 1rem;
                list-style:none;margin:0;padding:0;color:#b8c7d6;font-size:.82rem
            }
            .st-key-section_multiplayer_longevity_2 .page3-fingerprint-legend li {display:flex;align-items:center;gap:.4rem}
            .st-key-section_multiplayer_longevity_2 .page3-fingerprint-legend span {width:.85rem;height:.85rem;border-radius:2px}
        </style>
    """)
    with st.container(key="page3_threshold"):
        threshold = st.segmented_control(
            "Activity threshold (% of historical peak)", [25, 50, 75], default=50, required=True,
            format_func=lambda value: f"{value}%", key="mp_relative_threshold", width="stretch",
        )
    st.caption("Each segment represents one month after the historical peak, read clockwise from the top. "
               "The center shows the share of months meeting the selected threshold.")
    with st.container(key="page3_fingerprints"):
        has_missing = False
        with st.container(key="page3_grid"):
            for appid, history in histories.items():
                fig = fingerprint(appid, history, threshold)
                has_missing |= MISSING in fig.data[0].marker.color
                plot(f"ring_{appid}", fig, 214, margin=dict(l=4, r=4, t=30, b=4))
        legend = [(MEETS, f"≥ {threshold}% of peak"), (BELOW, f"< {threshold}% of peak")]
        if has_missing:
            stripe = f"repeating-linear-gradient(135deg,{MISSING} 0 4px,#a5b9cc 4px 5px)"
            legend.append((stripe, "Unavailable"))
        items = "".join(f'<li><span style="background:{color}" aria-hidden="true"></span>{escape(label)}</li>'
                        for color, label in legend)
        st.html(f'<ul class="page3-fingerprint-legend" aria-label="Fingerprint legend">{items}</ul>')
    st.html(
        '<small style="color:#b8c7d6;display:block;line-height:1.45">'
        "Source: SteamCharts. Each fingerprint covers the 36 calendar months following the game's highest "
        "observed monthly average CCU. The peak month is excluded. Thresholds are exploratory benchmarks, "
        "not industry standards. Concurrent activity does not measure individual player retention. "
        "New World expanded to consoles in October 2024. These figures reflect Steam activity only.</small>"
    )
    st.markdown("Despite its decline, PUBG still averaged over 440,000 concurrent Steam players during those three years."
                "\n\nFalling from a peak is not the same as failing.")


def recovery_drivers(pubg: pd.Series, events: pd.DataFrame) -> None:
    drivers = (
        ("Free-to-Play", "Lowering the barrier to entry",
         "Removing the upfront purchase requirement opened PUBG to a wider audience. "
         "However, the initial surge alone was not enough to sustain growth.",
         (("Free-to-Play", "Free-to-Play"),)),
        ("Continuous Innovation", "Keeping the game fresh",
         "New maps and game modes expanded the gameplay experience beyond its original formula.",
         (("Rondo Launch", "Rondo Launch"), ("Xeno Point", "Xeno Point"))),
        ("Player Experience", "Reducing gameplay barriers",
         "Revival mechanics and clan systems aimed to reduce frustration and encourage social play.",
         (("Recall & Clan", "Recall & Clan System"),)),
        ("Fair Play & Community", "Building a healthier environment",
         "Anti-cheat improvements and direct developer communication addressed longstanding player concerns.",
         (("Director Live Talk", "Community Talks"), ("Anti-ESP", "Anti-ESP"))),
        ("Returning Players", "Reconnecting with former players",
         "Classic content offered familiar experiences and reasons for former players to return.",
         (("Erangel Classic", "Erangel Classic"),)),
        ("Global & Regional Operations", "Serving different communities",
         "Regional map rotation adapted the PC experience to different player communities. "
         "PUBG's broader franchise also expanded its global reach.",
         (("Regional Maps", "Regional Map Rotation"),)),
        ("Collaborations & Events", "Renewing player interest",
         "Brand partnerships and anniversary celebrations created recurring opportunities for engagement.",
         (("Lamborghini Collab", "Lamborghini Collaboration"), ("9th Anniversary", "9th Anniversary"))),
    )
    by_title = {event.title: event for event in events.itertuples()}
    supporting_sources = {
        4: (("Anti-Cheat 2024 First Half Review", "Anti-cheat review"),),
        6: (("Director Live Talk", "KRAFTON franchise results"),),
        7: (("NewJeans Collaboration", "NewJeans collaboration"),),
    }
    stats = []
    for start, end, period in (
        ("2021-12", "2022-01", "December 2021 to January 2022"),
        ("2022-01", "2022-07", "January to July 2022"),
    ):
        initial = pubg.get(pd.Timestamp(start))
        final = pubg.get(pd.Timestamp(end))
        if pd.notna(initial) and initial > 0 and pd.notna(final):
            change = f"{100 * (final / initial - 1):+.1f}%".replace("-", "−")
            stats.append(f"<span><strong>{change}</strong> {period}</span>")

    st.markdown("### What Drove the Comeback?")
    st.markdown("Seven potential drivers behind PUBG's renewed activity.")
    sections = []
    for number, (heading, subtitle, description, examples) in enumerate(drivers, start=1):
        evidence = []
        for key, label in examples:
            event = by_title.get(key)
            if event is not None:
                evidence.append(
                    f'<li><a href="{escape(event.source)}">{escape(label)}</a>'
                    f' <time datetime="{event.date:%Y-%m}">{event.date:%B %Y}</time></li>'
                )
        links = [
            f'<a href="{escape(by_title[key].source)}">{label}</a>'
            for key, label in supporting_sources.get(number, ()) if key in by_title
        ]
        if number == 1:
            free_to_play = by_title.get("Free-to-Play")
            follow_up = getattr(free_to_play, "context_source", None)
            if pd.notna(follow_up):
                links.append(f'<a href="{escape(follow_up)}">KRAFTON follow-up</a>')
        supporting = f'<p class="recovery-driver-sources">{" · ".join(links)}</p>' if links else ""
        comparison = f'<div class="recovery-stats">{"".join(stats)}</div>' if number == 1 and stats else ""
        events_list = f'<ul class="recovery-driver-events">{"".join(evidence)}</ul>' if evidence else ""
        sections.append(
            f'<section class="recovery-driver"><span class="recovery-driver-number" aria-hidden="true">{number:02d}</span>'
            f'<div><h4>{escape(heading)}</h4><p class="recovery-driver-subtitle">{escape(subtitle)}</p>'
            f'<p>{escape(description)}</p>{comparison}{events_list}{supporting}</div></section>'
        )
    st.html(
        '<style>'
        '.st-key-section_multiplayer_longevity_3 .recovery-drivers{container-type:inline-size}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:1.75rem}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver{display:grid;grid-template-columns:2rem minmax(0,1fr);gap:.65rem;'
        'padding:.78rem 0;border-top:1px solid #344353}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver:first-child{grid-column:1/-1}'
        f'.st-key-section_multiplayer_longevity_3 .recovery-driver-number,.st-key-section_multiplayer_longevity_3 .recovery-stats strong{{color:{RECOVERY_GOLD}}}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver-number{font-weight:750;font-size:1.35rem;line-height:1.2}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver h4{color:#f2f5f7;margin:0;padding:0;font-size:1.12rem;line-height:1.2}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver p{margin:.3rem 0;line-height:1.35;font-size:.91rem}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver .recovery-driver-subtitle{color:#e8d4a6;font-weight:600;margin:.12rem 0 .35rem}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver .recovery-driver-events{margin:.4rem 0 0;padding:0;list-style:none;color:#b8c7d6}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver .recovery-driver-events li,'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver .recovery-driver-sources{font-size:.81rem;margin:.12rem 0}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver a{color:#c7d5e0;text-underline-offset:.16em;overflow-wrap:anywhere}'
        '.st-key-section_multiplayer_longevity_3 .recovery-driver time{color:#b8c7d6;white-space:normal;margin-left:.25rem}'
        '.st-key-section_multiplayer_longevity_3 .recovery-stats{display:flex;flex-wrap:wrap;gap:.25rem 1rem;color:#b8c7d6;font-size:.85rem;margin:.42rem 0}'
        '@container(max-width:580px){.recovery-driver-grid{grid-template-columns:minmax(0,1fr)}}'
        '</style>'
        f'<div class="recovery-drivers"><div class="recovery-driver-grid">{"".join(sections)}</div></div>'
        '<p style="color:#b8c7d6;font-size:.84rem;line-height:1.4;margin:.65rem 0 0">'
        "These factors offer plausible explanations for PUBG's recovery. Their individual effects on Steam player activity "
        "cannot be isolated from CCU data alone. The order reflects editorial judgment. Steam CCU counts simultaneous "
        "players and cannot identify unique players, returning players, or retention. Mobile audiences, revenue, and "
        "cosmetic sales describe separate outcomes.</p>"
    )


def recovery_event_key(events: pd.DataFrame, visible: pd.Series) -> None:
    items = []
    for event in events.itertuples():
        month = event.date.replace(day=1)
        value = visible.get(month)
        if pd.isna(value):
            continue
        date_format = "%B %Y" if event.date_precision == "month" else "%d %B %Y"
        date = event.date.strftime(date_format).lstrip("0")
        title = RECOVERY_EVENT_TITLES.get(event.title, event.title)
        factor = getattr(event, "recovery_factor", None)
        details = " · ".join(escape(part) for part in (factor, event.notes) if pd.notna(part) and part)
        items.append(
            f'<li><a href="{escape(event.source)}">{escape(title)}</a>'
            f'<span>{escape(date)} · {ccu(value)} CCU</span>'
            f'<span>{details}</span></li>'
        )
    if items:
        st.html(
            '<style>'
            '.st-key-section_multiplayer_longevity_3 .st-key-recovery_chart_view{container:recovery-chart / inline-size}'
            '.st-key-section_multiplayer_longevity_3 .st-key-recovery_chart_view .recovery-event-key{display:none}'
            '@container recovery-chart (width < 540px){'
            '.st-key-section_multiplayer_longevity_3 .st-key-recovery_chart_view .st-key-mp_plot_pubg .annotation{display:none}'
            '.st-key-section_multiplayer_longevity_3 .st-key-recovery_chart_view .recovery-event-key{display:block}'
            '}'
            '.st-key-section_multiplayer_longevity_3 .recovery-event-key h4{margin:0;font-size:1rem;padding:0}'
            '.st-key-section_multiplayer_longevity_3 .recovery-event-key ul{margin:.25rem 0 0;padding:0;list-style:none}'
            '.st-key-section_multiplayer_longevity_3 .recovery-event-key li{padding:.45rem 0;border-bottom:1px solid #344353;font-size:.85rem;line-height:1.35}'
            f'.st-key-section_multiplayer_longevity_3 .recovery-event-key a{{color:{RECOVERY_GOLD};overflow-wrap:anywhere}}'
            '.st-key-section_multiplayer_longevity_3 .recovery-event-key span{display:block;color:#b8c7d6}'
            '</style>'
            '<section class="recovery-event-key" aria-labelledby="recovery-event-key-heading">'
            '<h4 id="recovery-event-key-heading">Chart events</h4>'
            f'<ul>{"".join(items)}</ul></section>'
        )


def story_recovery(histories, lib, plot):
    pubg = histories[PUBG]
    events = recovery_events(lib, load_recovery_events())
    st.markdown("After years of declining player activity, PUBG experienced a brief rebound in 2022, "
                "followed by a more sustained recovery beginning in the second half of 2023.")

    low, high = recovery_extrema(pubg)
    if low is not None and high is not None and pubg[low] > 0:
        growth = 100 * (pubg[high] - pubg[low]) / pubg[low]
        st.html(
            '<div class="recovery-summary" style="text-align:center;padding:.15rem 0 0">'
            '<div class="recovery-metric">MAXIMUM RECOVERY</div>'
            f'<strong style="display:block;color:{RECOVERY_HIGHLIGHT};'
            f'font-size:clamp(3rem,9vw,5.5rem);line-height:.95;letter-spacing:-.04em">{growth:+.1f}%</strong>'
            '<div class="recovery-comparison" style="display:inline-grid;'
            'grid-template-columns:1fr auto 1fr;column-gap:clamp(.4rem,2vw,1rem);'
            'margin:.32rem 0 .28rem;color:#E8DCC4;font-size:clamp(1.15rem,3vw,1.5rem);line-height:1.1">'
            f'<div><strong>{recovery_ccu(pubg[low])}</strong><span>{low.strftime("%b %Y").upper()}</span></div>'
            '<span aria-hidden="true" style="color:#B1BDCA">→</span>'
            f'<div><strong>{recovery_ccu(pubg[high])}</strong><span>{high.strftime("%b %Y").upper()}</span></div></div>'
            '<div class="recovery-metric">MONTHLY AVERAGE CCU</div></div>'
            '<style>.recovery-summary .recovery-comparison div span,.recovery-summary .recovery-metric{display:block;color:#B1BDCA;'
            'font-size:.7rem;letter-spacing:.06em;line-height:1.3}'
            '.recovery-summary .recovery-comparison div span{margin-top:.12rem;white-space:nowrap}</style>'
        )
    chart_events = events
    if "scope" in events:
        chart_events = events.loc[events["scope"].isin(("chart", "both"))]
    chart = recovery_chart(lib, pubg, chart_events)
    with st.container(key="recovery_chart_view"):
        plot("pubg", chart, 516, margin=dict(l=64, r=20, t=28, b=52))
        recovery_event_key(chart_events, pubg.reindex(chart.data[0].x))
    st.html(
        '<small style="color:#b8c7d6;display:block;line-height:1.45">'
        "Source: SteamCharts monthly average concurrent players. Maximum Recovery measures the percentage "
        "increase from the lowest observed month after PUBG’s historical peak to the highest observed month "
        "after that low. The chart continues through the latest complete month. "
        "The trailing mean uses 12 consecutive observed months. "
        "The trailing 12-month mean smooths short-term fluctuations to highlight longer-term changes in player activity. "
        "Event CCU values are monthly averages.</small>"
    )
    recovery_drivers(pubg, events)
    st.markdown("**A comeback is more than a temporary surge.**\n\n"
                "Sustained activity takes more than a single successful update.")


def story_long_term(histories, window, plot):
    stats = []
    for appid, game in GAMES.items():
        series = histories[appid]
        mean = complete_mean(series, window)
        peak = series.max()
        relative = 100 * mean / peak if peak > 0 else np.nan
        stats.append((appid, game.name, mean, peak, relative, int(series.reindex(window).notna().sum())))
    st.caption(f"Shared window: {window[0]:%B %Y}–{window[-1]:%B %Y}. Games need all 12 observations "
               "to receive an average and a point. The X-axis uses a logarithmic scale.")
    fig = go.Figure()
    positions = {730: "top left", 570: "bottom left", PUBG: "middle left",
                 H1Z1: "top left", NEW_WORLD: "top right"}
    for appid, name, mean, peak, relative, _ in stats:
        if not (mean > 0 and pd.notna(relative)):
            continue
        fig.add_scatter(x=[mean], y=[relative], text=[name], name=name, mode="markers+text",
                        marker=dict(color=GAMES[appid].color, size=12),
                        textposition=positions[appid], cliponaxis=False,
                        hovertemplate=f"{name}<br>12-month mean: %{{x:,.2f}} CCU<br>"
                                      f"Historical maximum: {ccu(peak)} CCU<br>%{{y:.2f}}% of maximum<extra></extra>")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title=f"Latest 12-month mean {CCU} (log)", type="log")
    fig.update_yaxes(title=RELATIVE, range=[0, 105], ticksuffix="%")
    plot("long_term", fig, 430, margin=dict(l=65, r=44, t=18, b=55))
    st.dataframe([{"Game": name, "12-month mean CCU": ccu(mean), "Historical maximum": ccu(peak),
                   "% of maximum": pct(relative), "Observed months": f"{observed}/12"}
                  for _, name, mean, peak, relative, observed in stats], hide_index=True)
    complete = [row for row in stats if pd.notna(row[4])]
    if complete:
        _, name, mean, _, share, _ = max(complete, key=lambda row: row[2])
        st.markdown(f"**{name}** has the largest average in this window at **{ccu(mean)}** CCU "
                    f"(**{pct(share)}** of its historic high). A game's absolute audience and how close it "
                    "is to its own peak answer different questions. These five cases illustrate both measures.")


def sections(data, lib, config):
    histories = {appid: game_history(data, appid) for appid in GAMES}
    window = latest_window(data)

    def plot(key, fig, height, margin=None):
        lib.base_layout(fig, height)
        fig.update_layout(margin=margin or dict(l=52, r=16, t=30, b=56),
                          legend=dict(y=1.02, yanchor="bottom"))
        st.plotly_chart(fig, width="stretch", key=f"mp_plot_{key}", config=config)

    return [
        ("Multiplayer Games Over Time", partial(story_overview, histories, plot)),
        ("The First Five Years", partial(story_launches, histories, plot)),
        ("After the Peak", partial(story_after_peak, histories, plot)),
        ("The Art of Coming Back", partial(story_recovery, histories, lib, plot)),
        ("Beyond the Initial Hype", partial(story_long_term, histories, window, plot)),
    ]
