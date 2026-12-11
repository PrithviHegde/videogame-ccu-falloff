"""Comparative recovery charts for Multiplayer Longevity."""

from math import ceil

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

TITLE = "Beyond the First Three Years"
AFTER, FULL = "After 36 months", "Full post-peak history"
ENDPOINT_LABEL_OFFSETS = {"H1Z1": 27, "New World": -1}


def activity_label(row):
    mean, share = row["mean"], row.mean_pct
    count = f"{mean / 1000:,.0f}K" if mean >= 1000 else f"{mean:,.0f}"
    percent = f"{share:.1f}" if share >= 1 else f"{share:.2f}"
    return f"{count} CCU · {percent}%"


def post_peak_frame(series):
    observed = series.dropna()
    if observed.empty or observed.max() <= 0:
        return pd.DataFrame()
    peak = observed.idxmax()
    months = pd.date_range(peak, observed.index[-1], freq="MS")
    raw = series.reindex(months)
    # Month zero remains visible as a raw point. All smoothing windows start after it.
    mean = raw.iloc[1:].rolling(12, min_periods=12).mean().reindex(months)
    return pd.DataFrame(
        {
            "date": months.strftime("%b %Y"),
            "raw": raw.to_numpy(),
            "mean": mean.to_numpy(),
            "raw_pct": (100 * raw / raw.iloc[0]).to_numpy(),
            "mean_pct": (100 * mean / raw.iloc[0]).to_numpy(),
        }
    )


def curve(frame, game):
    return go.Scatter(
        x=frame.index.tolist(),
        y=frame["mean_pct"].tolist(),
        name=game.name,
        customdata=list(zip(frame.date, frame["mean"])),
        mode="lines",
        connectgaps=False,
        line=dict(color=game.color, width=3, dash="dash"),
        opacity=1,
        hovertemplate=(
            game.name + " · %{customdata[0]} · Month %{x}<br>"
            "Trailing 12-month mean: %{customdata[1]:,.2f} CCU<br>%{y:.3f}% of peak<extra></extra>"
        ),
    )


def observation_marker(month, row, game, *, low=False):
    return go.Scatter(
        x=[month],
        y=[row.mean_pct],
        mode="markers",
        marker=dict(size=9, color=game.color, symbol="circle-open" if low else "circle"),
        name=game.name,
        hovertemplate=f"{game.name} · {row.date}<br>Month {month} · "
        f"Trailing 12-month mean: {row['mean']:,.2f} CCU<br>{row.mean_pct:.3f}% of peak<extra></extra>",
    )


def comparison(frames, games, window=AFTER):
    first_month = 0 if window == FULL else 36
    fig = go.Figure()
    mean = "mean_pct"
    maximum_month = max(f.index[-1] for f in frames.values())
    for key, full in frames.items():
        game = games[key]
        f = full.loc[first_month:]
        if f.empty:
            continue
        fig.add_trace(curve(f, game))
        if pd.notna(f[mean].iloc[-1]):
            fig.add_trace(observation_marker(f.index[-1], f.iloc[-1], game))
            fig.add_annotation(
                x=f.index[-1],
                y=f[mean].iloc[-1],
                text=f"{game.name} · {activity_label(f.iloc[-1])}",
                showarrow=False,
                xanchor="center" if game.name == "New World" else "right",
                xshift=8,
                yshift=ENDPOINT_LABEL_OFFSETS.get(game.name, 12),
                yanchor="top" if game.name == "New World" else "middle",
                font=dict(color=game.color, size=13),
                bgcolor="#1a2533" if window == FULL and key == 578080 else "rgba(0,0,0,0)",
            )
    fig.update_xaxes(
        title=dict(text="Months since historical maximum", standoff=0, font=dict(size=14)),
        range=[first_month, maximum_month + 2],
        tick0=first_month,
        dtick=12,
        ticklabelstandoff=17,
    )
    visible_max = max(
        (f.loc[first_month:, mean].max() for f in frames.values() if f.loc[first_month:, mean].notna().any()),
        default=0,
    )
    step = 5 if visible_max <= 25 else 10
    fig.update_yaxes(
        title="12-month average (% of peak)",
        type="linear",
        ticksuffix="%",
        range=[0, max(step, ceil(visible_max * 1.10 / step) * step)],
        dtick=step,
    )
    if window == FULL:
        fig.add_vrect(x0=0, x1=36, fillcolor="#8ea1b3", opacity=0.12, line_width=0, layer="below")
        fig.add_vline(x=36, line_dash="dash", line_color="#8ea1b3")
        fig.add_annotation(
            x=0,
            xshift=4,
            y=1,
            yref="paper",
            text="First 36 months",
            xanchor="left",
            yanchor="bottom",
            showarrow=False,
        )
    pubg = frames.get(578080)
    if pubg is not None and pubg["mean"].notna().any():
        month = pubg["mean"].idxmin()
        if month >= first_month:
            low = pubg.loc[month]
            fig.add_trace(observation_marker(month, low, games[578080], low=True))
            fig.add_annotation(
                x=month,
                y=low.mean_pct,
                text=f"{activity_label(low)}<br><span style='color:#bcc8d4'>Post-peak low</span>",
                showarrow=False,
                xanchor="center",
                yanchor="bottom" if window == FULL else "top",
                yshift=9 if window == FULL else -9,
                align="center",
                font=dict(color=games[578080].color, size=12),
                bgcolor="#1a2533",
            )
    fig.update_layout(showlegend=False)
    return fig


def show(histories, games, focus, plot):
    st.markdown("**Can games rebuild their audience after years of decline?**")
    st.write(
        "PUBG, H1Z1, and New World each fell below half their highest monthly average "
        "within the first 36 months after their peak. Their paths diverged in the years that followed."
    )
    frames = {k: post_peak_frame(histories[k]) for k in focus}
    frames = {k: f for k, f in frames.items() if not f.empty}
    if not frames:
        st.info("No observed post-peak histories available.")
        return
    st.html("""<style>
      .st-key-mp_recovery_header .mp-rolling-key {
        display:flex;align-items:center;gap:.45rem;
        color:#bfceda;font-size:.81rem;line-height:1.25;
      }
      .st-key-mp_recovery_header .mp-rolling-key::before {
        content:"";flex:0 0 1.65rem;border-top:2px dashed #9baabb;
      }
      .st-key-mp_recovery_chart [role="radiogroup"] {justify-content:flex-start;flex-wrap:wrap}
      .st-key-mp_recovery_chart [role="radiogroup"] button {
        min-height:2.15rem;padding:.25rem .6rem;
        border-color:#364f66;background:#1a2939;color:#d2dce6;
      }
      .st-key-mp_recovery_chart [role="radiogroup"] button p {font-size:.81rem}
      .st-key-mp_recovery_chart [role="radiogroup"] button:hover {border-color:#9bcdf4;background:#314e67}
      .st-key-mp_recovery_chart [role="radiogroup"] button[data-selected] {
        border-color:#9bcdf4;background:#97c9ee;color:#102638;
      }
    </style>""")
    with st.container(key="mp_recovery_chart", gap=None):
        with st.container(key="mp_recovery_header", horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", gap="xsmall"):
            window = st.segmented_control(
                "Post-peak observation window",
                [AFTER, FULL],
                default=AFTER,
                required=True,
                key="mp_observation_window",
                persist_state="session",
                width="content",
                label_visibility="collapsed",
            )
            st.html('<span class="mp-rolling-key">Trailing 12-month average</span>', width="content")
        plot(
            "recovery_compare",
            comparison(frames, games, window),
            410,
            margin=dict(l=66, r=24, t=34, b=62),
        )
    st.caption(
        "Source: SteamCharts monthly average CCU. Month zero is the first highest observed monthly average. "
        "Each mean requires 12 consecutive observed months after that peak. Lines end at each game's last "
        "observation; aligned months can represent different calendar dates. "
        "P3's fixed 50% benchmark sets the game selection in both views. Month 36 averages months 25–36 "
        "and the first eligible average ends at month 12. New World expanded to consoles in October 2024. "
        "These counts cover Steam."
    )
    pubg = frames.get(578080)
    if pubg is not None and pd.notna(pubg["mean"].iloc[-1]):
        bottom = pubg.loc[pubg["mean"].idxmin()]
        st.write(
            f"PUBG's post-peak 12-month mean reached a low of {bottom['mean']:,.0f} CCU "
            f"in the window ending {bottom.date}. In the final window it averaged "
            f"{pubg['mean'].iloc[-1]:,.0f} CCU ({pubg.mean_pct.iloc[-1]:.1f}% of its record month)."
        )
    st.markdown(
        "H1Z1 rebounded from a very small base, and New World saw temporary increases. "
        "PUBG's longer rise also rebuilt a substantial absolute Steam audience. "
        "**What might explain PUBG's different trajectory?**"
    )
