"""Independent monthly calculations and the Multiplayer Longevity flow."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from plotly.colors import sample_colorscale
from streamlit.testing.v1 import AppTest

import multiplayer_story as mp

APP = str(Path(__file__).resolve().parents[1] / "app.py")
STORY = "multiplayer_longevity"


def game_series(start, values):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float)


def test_monthly_loader_preserves_gaps_and_drops_incomplete_calendar_month(tmp_path):
    path = tmp_path / "monthly.parquet"
    pd.DataFrame([
        (570, "2025-01", 100.5, 200, "SteamCharts"),
        (570, "2025-03", None, 300, "SteamCharts"),
        (570, "2025-04", 204.0, 300, "SteamCharts"),
        (570, "2025-05", 900, 1000, "SteamCharts"),
        (1, "2025-03", 400, 600, "SteamCharts"),
    ], columns=["appid", "year_month", "avg_ccu", "peak_ccu", "source"]).to_parquet(path, index=False)
    data = mp.load_monthly(path, today=pd.Timestamp("2025-05-12"))
    history = mp.game_history(data, 570)
    assert set(data.appid) == {570}
    assert history.index.equals(pd.date_range("2025-01", "2025-04", freq="MS"))
    assert history.isna().tolist() == [False, True, True, False]
    assert history.dropna().tolist() == [100.5, 204.0]
    assert data["peak_ccu"].tolist() == [200, 300, 300]


def test_monthly_loader_rejects_duplicate_observations(tmp_path):
    path = tmp_path / "monthly.parquet"
    row = (570, "2024-01", 100, 200, "SteamCharts")
    pd.DataFrame([row, row], columns=["appid", "year_month", "avg_ccu", "peak_ccu", "source"]).to_parquet(
        path, index=False,
    )
    with pytest.raises(ValueError, match="one row per game"):
        mp.load_monthly(path)


def test_heatmap_aligns_month_one_and_shows_whole_ccu():
    histories = {
        a: game_series(game.month_one, [1234.67, np.nan, 100])
        for a, game in mp.GAMES.items()
    }
    missing, observed = mp.lifecycle_heatmap(histories).data
    assert list(observed.x) == list(range(1, 61))
    assert list(observed.y) == [game.name for game in mp.GAMES.values()]
    assert observed.z[0][0] == 1 and observed.z[0][2] == 0
    assert np.isnan(observed.z[0][1]) and missing.z[0][1] == 1
    assert "August 2013" in observed.text[1][0] and "Lifecycle Month 1" in observed.text[1][0]
    assert "October 2021" in observed.text[-1][0]
    assert observed.text[0][0] == "<b>CS:GO / CS2</b><br>September 2012<br>Lifecycle Month 1<br>Monthly Average CCU: 1,235"
    assert "Unavailable" in missing.text[0][1]


def test_absolute_heatmap_uses_discrete_shared_bins():
    values = [0, 1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 1_500_000]
    histories = {a: game_series(game.month_one, values) for a, game in mp.GAMES.items()}
    missing, heatmap = mp.lifecycle_heatmap(histories).data
    for row in heatmap.z:
        assert list(row[:9]) == list(range(9))
    assert [heatmap.zmin, heatmap.zmax] == [-.5, 8.5]
    assert list(heatmap.colorbar.ticktext)[2:6] == ["10K–50K", "50K–100K", "100K–250K", "250K–500K"]
    assert heatmap.colorbar.ticktext[-1] == "1.5M+"
    assert heatmap.colorbar.orientation == "h"
    for i in range(0, len(heatmap.colorscale), 2):
        assert heatmap.colorscale[i][1] == heatmap.colorscale[i + 1][1]
    assert len({color for _, color in heatmap.colorscale}) == 9
    assert missing.z[0][9] == 1 and np.isnan(heatmap.z[0][9])
    assert missing.colorscale[0][1] not in {color for _, color in heatmap.colorscale}


def test_fingerprint_excludes_peak_and_missing_months_from_threshold_counts():
    series = game_series("2021-01", [20, 100, 51, np.nan, 48, 50, 0])
    after = mp.post_peak(series)
    assert len(after) == 36 and after.index[0] == pd.Timestamp("2021-03-01")
    assert mp.threshold_counts(mp.relative_activity(after, series.max()), 50) == (2, 4)
    assert mp.threshold_counts(after, 51) == (1, 4)
    fig = mp.fingerprint(730, series, threshold=50)
    assert len(fig.data[0].theta) == 36 and fig.layout.polar.angularaxis.direction == "clockwise"
    assert list(fig.data[0].marker.color[:5]) == ["#4bc687", mp.MISSING, mp.BELOW, "#4bc687", mp.BELOW]
    assert fig.data[0].marker.pattern.shape[1] == "/"
    center = fig.layout.annotations[0].text
    assert "2 / 4" in center and "months" in center and "%" not in center   # months only, no %
    assert "March 2021 · Month +1" in fig.data[0].text[0]
    assert "Threshold status unavailable" in fig.data[0].text[1]
    assert "Below 50% of peak" in fig.data[0].text[2]
    assert "At or above 50% of peak" in fig.data[0].text[3]


def test_recovery_extrema_use_full_history_and_follow_the_peak():
    series = game_series("2019-09", [1, 100, 10, np.nan, 50, 40])
    assert mp.recovery_extrema(series) == (pd.Timestamp("2019-11-01"), pd.Timestamp("2020-01-01"))
    assert mp.recovery_extrema(series.iloc[:3]) == (pd.Timestamp("2019-11-01"), None)


def test_recovery_chart_uses_trailing_mean_and_calendar_annotations(app):
    history = game_series("2019-01", np.arange(48) + 100).drop(pd.Timestamp("2021-05-01"))
    events = pd.DataFrame({
        "appid": [mp.PUBG] * 4, "date": ["2021-01-15", "2021-05-01", "2021-02-02", "4 March 2021"],
        "title": ["Verified update", "Missing month", "Draft", "Verified map"],
        "source": ["https://pubg.com"] * 4, "notes": [""] * 4, "Looks Good?": [True, True, "", True],
    })
    fig = mp.recovery_chart(app, history, mp.recovery_events(app, events))
    assert list(fig.data[0].x[[0, -1]]) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-01")]
    assert fig.data[1].y[0] == np.mean(np.arange(1, 13) + 100)
    assert fig.data[1].y[12] == np.mean(np.arange(13, 25) + 100)
    assert fig.data[0].customdata[12] == "+1 CCU"
    assert fig.data[0].customdata[17] == "Unavailable"
    assert "Change vs. previous month" in fig.data[0].hovertemplate
    assert np.isnan(fig.data[1].y[16:28]).all() and np.isfinite(fig.data[1].y[28])
    assert [trace.x[0] for trace in fig.data[2:]] == [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-03-01")]
    assert [trace.y[0] for trace in fig.data[2:]] == [124, 126]
    assert "Event date: 15 January 2021" in fig.data[2].hovertemplate
    assert "January 2021 Monthly Average CCU: 124.00" in fig.data[2].hovertemplate
    assert fig.layout.yaxis.type == "linear" and fig.layout.yaxis.fixedrange and fig.layout.yaxis.range[0] == 0
    assert len(mp.recovery_chart(app, history, pd.DataFrame()).data) == 2


def open_story():
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["view"] = "Data Story"
    at.run()
    return at.button_group(key="story").set_value(STORY).run()


def test_missing_monthly_snapshot_is_isolated_to_the_new_story(monkeypatch, tmp_path):
    monkeypatch.setattr(mp, "MONTHLY_PATH", tmp_path / "missing.parquet")
    at = open_story()
    assert not at.exception
    assert any("processed/multiplayer_monthly.parquet" in item.value for item in at.info)
    at.button_group(key="story").set_value("singleplayer").run()
    assert not at.exception and at.get("plotly_chart")


def test_all_monthly_sections_and_controls_use_deployment_snapshot(monkeypatch):
    load_monthly = mp.load_monthly

    def read_snapshot(path):
        return load_monthly(path, today=pd.Timestamp("2026-12-01"))

    monkeypatch.setattr(mp, "load_monthly", read_snapshot)
    at = open_story()
    section_names = [
        "Multiplayer Games Over Time",
        "The First Five Years",
        "After the Peak",
        "Beyond the First Three Years",
        "The Art of Coming Back",
    ]
    assert [node.value for node in at.markdown if 'class="op-section"' in node.value] == [
        f'<div class="op-section">{name}</div>' for name in section_names
    ]
    assert not [button for button in at.button if button.key and button.key.startswith(("prev_", "next_"))]
    assert [node.value for node in at.caption if node.value.startswith("Page ")] == []

    def figures():
        assert not at.exception and not at.error
        return [json.loads(node.proto.spec) for node in at.get("plotly_chart")]

    initial_figures = figures()
    assert [figure["layout"].get("height") for figure in initial_figures] == [None, 405, 214, 214, 214, 214, 214, 410, None]
    overview, heatmap = initial_figures[:2]
    assert {t["name"] for t in overview["data"]} == {g.name for g in mp.GAMES.values()}
    assert not at.multiselect
    assert {group.key for group in at.button_group} == {"story", "mp_relative_threshold", "mp_observation_window"}
    overview_text = " ".join(node.value for node in at.markdown)
    assert "Multiplayer Games Over Time" in overview_text
    intro = "In January 2018, PUBG averaged nearly 1.6 million concurrent players on Steam."
    question = "What can a game's early popularity tell us about where it will be five years later?"
    page = list(at.main)
    intro_index = next(i for i, node in enumerate(page) if node.type == "markdown" and intro in node.value)
    chart_index = next(i for i, node in enumerate(page) if node.type == "plotly_chart")
    question_index = next(i for i, node in enumerate(page) if node.type == "markdown" and question in node.value)
    assert intro_index < chart_index < question_index
    assert "Years later, their positions have reversed." in overview_text
    assert any("Monthly Average CCU measures concurrent players on Steam" in node.value for node in at.caption)
    yaxis = overview["layout"]["yaxis"]
    assert yaxis["type"] == "linear" and yaxis["rangemode"] == "tozero" and yaxis["fixedrange"]
    legend = overview["layout"]["legend"]
    assert legend["itemclick"] is False and legend["itemdoubleclick"] is False
    data = mp.load_monthly(mp.MONTHLY_PATH)
    pubg = mp.game_history(data, mp.PUBG).dropna()
    cs = mp.game_history(data, 730).dropna()
    assert not overview["layout"].get("annotations")
    assert not overview["layout"].get("shapes")
    jan_2018 = pd.Timestamp("2018-01-01")
    assert round(pubg.loc[jan_2018] / 1_000_000, 1) == 1.6
    assert cs.loc[jan_2018] < pubg.loc[jan_2018] / 4
    latest_common = pubg.index.intersection(cs.index).max()
    assert cs.loc[latest_common] > pubg.loc[latest_common]

    page_text = " ".join(node.value for node in at.markdown)
    trace = heatmap["data"][1]
    assert trace["colorbar"]["ticktext"][-1] == "1.5M+"
    assert [color for _, color in trace["colorscale"][::2]] == sample_colorscale("sunset", [i / 8 for i in range(9)])
    assert len(trace["text"]) == 5 and all(len(row) == 60 for row in trace["text"])
    assert all("Unavailable" not in cell for row in trace["text"] for cell in row)
    notes = " ".join(node.proto.body for node in at.get("html"))
    assert "New World expanded to consoles in October 2024" in notes
    assert "Neutral charcoal marks" not in notes
    assert {group.key for group in at.button_group} == {"story", "mp_relative_threshold", "mp_observation_window"}
    assert "The First Five Years" in page_text
    assert "over 410,000" in page_text and "just 16,000" in page_text
    assert "around 374,000" in page_text and "fewer than 500" in page_text
    assert "Reaching a high point is one thing. Staying there is another." in page_text
    assert "1,584,887" in str(heatmap["data"][1]["text"])
    assert "3,236,027" not in str(heatmap["data"][1]["text"])

    threshold = at.button_group(key="mp_relative_threshold")
    assert threshold.value == 50
    assert threshold.options == ["25%", "50%", "75%"]
    assert not at.selectbox and not at.expander
    page_text = " ".join(node.value for node in at.markdown)
    assert "After the Peak" in page_text
    assert "PUBG remained at or above that level in only five of the following 36 months." in page_text
    assert "over 440,000" in page_text
    assert not any(label in page_text for label in ("Palette A", "Palette B", "Sunset Violet", "Sunset Rose"))
    assert abs(mp.post_peak(pubg).mean() - 441174.19) < .01
    expected = {50: [36, 36, 5, 2, 0], 25: [36, 36, 14, 3, 1], 75: [29, 18, 2, 1, 0]}
    for target, counts in expected.items():
        if target != 50:
            at.button_group(key="mp_relative_threshold").set_value(target).run()
        current = figures()
        rings = current[2:7]
        assert len(rings) == 5
        assert current[:2] == initial_figures[:2] and current[7:] == initial_figures[7:]
        legends = [node.proto.body for node in at.get("html") if 'aria-label="Fingerprint legend"' in node.proto.body]
        assert len(legends) == 1
        legend = legends[0]
        assert "#4bc687" in legend and "#657181" in legend
        assert f"≥ {target}% of peak" in legend and f"&lt; {target}% of peak" in legend
        assert "Unavailable" not in legend
        for ring, game, hits in zip(rings, mp.GAMES.values(), counts):
            trace = ring["data"][0]
            assert trace["type"] == "barpolar"
            assert len(trace["text"]) == 36
            assert all(f"Month +{month}<br>" in tip for month, tip in enumerate(trace["text"], 1))
            assert f"<b>{game.name}</b>" in trace["text"][0]
            assert trace["marker"]["color"].count("#4bc687") == hits
            assert trace["marker"]["color"].count("#657181") == 36 - hits
            center = ring["layout"]["annotations"][0]["text"]
            assert f"{hits} / 36" in center and "months" in center and "%" not in center

    recovery = initial_figures[8]
    assert recovery["data"][0]["line"]["color"] == "#F0BF5A"
    assert "shapes" not in recovery["layout"]
    assert not at.expander and {group.key for group in at.button_group} == {"story", "mp_relative_threshold", "mp_observation_window"}
    note = " ".join(node.proto.body for node in at.get("html"))
    assert "GROWTH FROM POST-PEAK LOW" in note and note.count("+150.0%") == 1
    assert "<strong>141K</strong><span>NOV 2021</span>" in note
    assert "<strong>353K</strong><span>APR 2026</span>" in note
    assert "MONTHLY AVERAGE CCU" in note
    assert "The trailing 12-month mean smooths short-term fluctuations to highlight longer-term changes in player activity." in note
    assert recovery["data"][1]["name"] == "Trailing 12-month mean"
    assert recovery["data"][1]["line"]["dash"] == "dash"
    assert "height" not in recovery["layout"]
    assert recovery["layout"]["xaxis"]["fixedrange"]
    assert recovery["layout"]["yaxis"]["type"] == "linear" and recovery["layout"]["yaxis"]["range"][0] == 0
    events = [
        ("Free-to-Play", "2022-01-01", "Event date: 12 January 2022", "Economic Accessibility"),
        ("Recall & Clan", "2023-05-01", "Event date: 17 May 2023", "Player Experience"),
        ("Community Talks", "2023-08-01", "Event month: August 2023 (month-level evidence)", "Community Engagement"),
        ("Anti-Cheat (ESP)", "2023-09-01", "Event month: September 2023 (month-level evidence)", "Anti-Cheat"),
        ("Rondo Launch", "2023-12-01", "Event date: 06 December 2023", "Content Innovation"),
        ("Regional Map Rotation", "2024-02-01", "Event date: 07 February 2024", "Regional Operations"),
        ("Erangel Classic", "2024-05-01", "Event date: 14 May 2024", "Returning Players"),
        ("Lamborghini Collab", "2024-07-01", "Event date: 10 July 2024", "Brand Collaboration"),
        ("9th Anniversary", "2026-03-01", "Event date: 11 March 2026", "Live Events"),
        ("Xeno Point (PvE)", "2026-04-01", "Event date: 08 April 2026", "Gameplay Innovation"),
    ]
    assert len(recovery["data"]) == 14 and len(recovery["layout"]["annotations"]) == 10
    low, high = recovery["data"][-2:]
    assert low["x"][0][:10] == "2021-11-01" and low["y"] == [141261.19]
    assert high["x"][0][:10] == "2026-04-01" and high["y"] == [353167.38]
    assert [marker["marker"]["symbol"] for marker in (low, high)] == ["circle-open", "circle"]
    assert [marker["text"] for marker in (low, high)] == [["<b>141K</b>"], ["<b>353K</b>"]]
    assert all(not marker["showlegend"] for marker in (low, high))
    assert recovery["data"][0]["x"][-1][:10] == "2026-11-01"
    for (label, month, date, factor), marker, flag in zip(
        events, recovery["data"][2:-2], recovery["layout"]["annotations"], strict=True,
    ):
        assert flag["text"] == f"<b>⚑ {label.replace('&', '&amp;')}</b>" and flag["showarrow"]
        assert flag["bordercolor"] == recovery["data"][0]["line"]["color"]
        assert flag["x"][:10] == marker["x"][0][:10] == month
        assert flag["y"] == marker["y"][0] == pubg.loc[pd.Timestamp(month)]
        assert date in marker["hovertemplate"]
        assert f"Recovery factor: {factor}" in marker["hovertemplate"]
        assert f"Monthly Average CCU: {flag['y']:,.2f}" in marker["hovertemplate"]
        assert ("Event date:" in marker["hovertemplate"]) == ("Event date:" in date)
        assert "620,000" not in marker["hovertemplate"]
    context = " ".join(node.value for node in at.markdown)
    assert "What May Have Driven the Comeback?" in context
    assert "Seven potential drivers behind PUBG's renewed activity." in context
    assert "A comeback is more than a temporary surge." in context
    assert "Sustained activity takes more than a single successful update." in context
    assert note.count('class="recovery-driver"') == 7
    assert all(heading in note for heading in (
        "Continuous Innovation", "Player Experience", "Fair Play &amp; Community",
        "Returning Players", "Global &amp; Regional Operations", "Collaborations &amp; Events",
    ))
    assert all(stat in note for stat in ("+57.7%", "−26.9%"))
    assert all(url in note for url in ("https://pubg.com/en/news/7282", "https://pubg.com/en/news/7584"))
    assert "cannot be isolated from CCU data alone" in note
    key = next(node.proto.body for node in at.get("html") if 'class="recovery-event-key"' in node.proto.body)
    assert key.count("<li>") == 10
    assert "August 2023 · 180,372.90 CCU" in key
    assert "September 2023 ·" in key
    assert "7 February 2024 ·" in key

    assert "What lasts beyond launch?" in context
    assert context.index("cannot isolate") < context.index("Seven potential drivers")


def test_post_peak_windows_against_raw_snapshot():
    from math import fsum
    from multiplayer_recovery import post_peak_frame

    raw = pd.read_parquet(mp.MONTHLY_PATH)
    assert len(raw) == 655
    for k in mp.GAMES:
        game = raw[raw.appid == k].sort_values("year_month")
        values = dict(zip(pd.PeriodIndex(game.year_month, freq="M"), game.avg_ccu))
        peak = max(values, key=values.get)
        s = pd.Series(game.avg_ccu.to_list(), index=pd.to_datetime(game.year_month))
        frame = post_peak_frame(s)
        for month, row in frame.iterrows():
            date = peak + month
            assert row.raw == values[date]
            assert row.raw_pct == pytest.approx(100*row.raw/values[peak])
            if month < 12:
                assert pd.isna(row["mean"])
            else:
                expected = fsum(values[date-i] for i in range(12))/12
                assert row["mean"] == pytest.approx(expected)
                assert row.mean_pct == pytest.approx(100*expected/values[peak])
        dropped = post_peak_frame(s.drop((peak+25).to_timestamp()))
        assert dropped.loc[25:36, "mean"].isna().all()
        assert pd.notna(dropped.loc[37, "mean"])


def test_production_observation_windows_and_fixed_p3_selection():
    from multiplayer_recovery import AFTER, FULL

    at = open_story()
    assert not at.selectbox
    assert all(node.proto.popover.label != "Story previews" for node in at.get("popover"))
    for threshold in [25, 75]:
        at.button_group(key="mp_relative_threshold").set_value(threshold).run()
        assert not at.exception
        figures = [json.loads(node.proto.spec) for node in at.get("plotly_chart")]
        comparison, pubg = figures[-2:]
        assert {line["name"] for line in comparison["data"]} == {"PUBG","H1Z1","New World"}
        lines = [trace for trace in comparison["data"] if trace["mode"] == "lines"]
        assert [max(line["x"]) for line in lines] == [106,112,61]
        assert all(line["x"][0] == 36 for line in lines)
        assert len(pubg["layout"]["annotations"]) == 10
    focused = comparison
    control = at.button_group(key="mp_observation_window")
    assert control.value == AFTER
    assert control.proto.label == "Post-peak observation window"
    assert any('class="mp-rolling-key">Trailing 12-month average' in node.proto.body
               for node in at.get("html"))
    control.set_value(FULL).run()
    full = json.loads(at.get("plotly_chart")[-2].proto.spec)
    assert full["layout"]["xaxis"]["range"][0] == 0
    assert focused["layout"]["xaxis"]["tick0"] == 36
    assert full["layout"]["xaxis"]["dtick"] == focused["layout"]["xaxis"]["dtick"] == 12
    assert full["layout"]["yaxis"]["range"][1] > focused["layout"]["yaxis"]["range"][1]
    shade, guide = full["layout"]["shapes"]
    assert (shade["x0"], shade["x1"], guide["x0"], guide["line"]["dash"]) == (0, 36, 36, "dash")
    assert any(item["text"] == "First 36 months" for item in full["layout"]["annotations"])
    full_lines, focused_lines = (
        [trace for trace in figure["data"] if trace["mode"] == "lines"] for figure in (full, focused)
    )
    for context, focus in zip(full_lines, focused_lines, strict=True):
        assert context["line"]["dash"] == focus["line"]["dash"] == "dash"
        assert context["y"][:12] == [None] * 12 and context["y"][12] is not None
        assert context["x"][36:] == focus["x"]
        assert context["y"][36:] == focus["y"]
    for figure in (full, focused):
        assert figure["layout"]["yaxis"]["title"]["text"] == "12-month average (% of peak)"
        markers = [trace for trace in figure["data"] if trace["mode"] == "markers"]
        assert [trace["marker"]["symbol"] for trace in markers] == ["circle"] * 3 + ["circle-open"]
        low = markers[-1]
        assert low["x"] == [47]
        assert "Dec 2021" in low["hovertemplate"] and "177,918.28 CCU" in low["hovertemplate"]
        label = next(item for item in figure["layout"]["annotations"] if "Post-peak low" in item["text"])
        assert (label["x"], label["y"], label["showarrow"]) == (47, low["y"][0], False)
        assert label["xanchor"] == label["align"] == "center"
    at.button_group(key="mp_relative_threshold").set_value(50).run()
    assert at.button_group(key="mp_observation_window").value == FULL
    at.button_group(key="story").set_value("singleplayer").run()
    at.button_group(key="story").set_value(STORY).run()
    assert at.button_group(key="mp_observation_window").value == FULL
