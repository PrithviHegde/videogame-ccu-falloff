"""Smoke tests: does the app load, and do the main controls work?

These run the real app.py against processed/launch_daily.parquet.
They don't check that the numbers are right, only that nothing crashes
and no red error box is shown.
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def assert_healthy(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def assert_calendar_unavailable(at: AppTest) -> None:
    assert at.session_state["axis"] == "Days since release"
    assert all(group.label != "Time axis" for group in at.button_group)
    control = next(item.proto.body for item in at.get("html") if 'class="op-axis"' in item.proto.body)
    assert '<input type="radio" name="time-axis" checked>Since release' in control
    assert '<input type="radio" name="time-axis" disabled>Calendar' in control
    assert "Calendar date is available with one game selected." in control


def radio(at: AppTest, label: str):
    return next(r for r in at.radio if r.label == label)


def open_app(clear_filters: bool = False) -> AppTest:
    # Filters start open; clear_filters is kept so older tests read the same.
    return AppTest.from_file(APP_FILE, default_timeout=120).run()


# AppIDs in processed/launch_daily.parquet, in build_launch_data.GAMES order.
ALL_GAMES = [1245620, 1091500, 2358720, 377160, 72850]
# How many games the app has (grows as games are added).
N_GAMES = pd.read_parquet(Path(APP_FILE).parent / "processed" / "launch_daily.parquet",
                          columns=["appid"])["appid"].nunique()


def test_default_view_one_game_180_days():
    at = open_app()
    assert_healthy(at)
    assert at.multiselect(key="games").value == [ALL_GAMES[0]]
    assert at.slider(key="days").value == 180
    assert not at.button_group(key="axis").proto.disabled
    assert at.button_group(key="axis").options == ["Since release", "Calendar"]
    cards = " ".join(m.value for m in at.markdown)
    for stage in ("Launch", "Falloff", "Settled"):   # single-game stage cards
        assert stage in cards


def test_comparing_all_games_both_layouts():
    at = open_app(clear_filters=True)
    at.multiselect(key="games").set_value(ALL_GAMES).run()
    for layout in ("One chart", "Side by side"):
        at.button_group(key="layout").set_value(layout).run()
        assert_healthy(at)
        for chart in at.get("plotly_chart"):
            config = json.loads(chart.proto.config)
            assert config["displayModeBar"] is False
            assert config["doubleClick"] == "reset"


def test_long_game_name_stays_compact_in_comparisons():
    at = open_app()
    at.multiselect(key="games").set_value([ALL_GAMES[0], 2623190]).run()
    assert_healthy(at)
    name = "The Elder Scrolls IV: Oblivion Remastered"
    wrapped = "The Elder Scrolls IV:<br>Oblivion Remastered"
    trend, strip = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
    assert trend["layout"]["margin"]["l"] == strip["layout"]["margin"]["l"] <= 180
    assert trend["layout"]["xaxis"]["range"] == strip["layout"]["xaxis"]["range"]
    assert any(label.startswith(wrapped) for label in strip["layout"]["yaxis"]["ticktext"])
    bars = [bar for bar in strip["data"] if name in bar["hovertemplate"]]
    assert any("Falloff:" in bar["hovertemplate"] for bar in bars)

    trace = next(trace for trace in trend["data"] if trace.get("name") == name)
    assert name in trace["text"][0]
    assert trace["line"]["color"] == bars[0]["marker"]["color"]

    at.multiselect(key="games").set_value([*ALL_GAMES[:2], 72850, 2623190]).run()
    at.button_group(key="layout").set_value("Side by side").run()
    assert_healthy(at)
    panels = json.loads(at.get("plotly_chart")[0].proto.spec)
    layout = panels["layout"]
    titles = layout["annotations"][::3]
    narrow_titles = layout["annotations"][1::3]
    summaries = layout["annotations"][2::3]
    assert {ann["text"] for ann in titles} == {
        "<b>Elden Ring</b>", "<b>Cyberpunk 2077</b>",
        "<b>Skyrim</b>", "<b>Oblivion Remastered</b>",
    }
    assert len(summaries) == len(narrow_titles) == len(titles) == 4
    assert any(ann["text"] == "<b>Oblivion<br>Remastered</b>" for ann in narrow_titles)
    for title, narrow_title, summary in zip(titles, narrow_titles, summaries):
        for attr in ("y", "xref", "yref", "yanchor"):
            assert title[attr] == summary[attr] == narrow_title[attr]
        assert title["x"] == 0 and title["xanchor"] == "left"
        assert summary["x"] == 1 and summary["xanchor"] == "right"
        assert title["yshift"] == summary["yshift"] < narrow_title["yshift"]
        assert narrow_title["opacity"] == 0
    assert any("color:#f08c5c;font-weight:600" in ann["text"] and
               "color:#8f98a0;font-size:12px" in ann["text"] and " days</span>" in ann["text"]
               for ann in summaries)

    for axis in ("x", "y"):
        domains = [layout[f"{axis}axis{suffix}"]["domain"] for suffix in ("", "2", "3", "4")]
        widths = [end - start for start, end in domains]
        assert widths == pytest.approx([widths[0]] * 4)
    assert layout["margin"]["l"] == 10
    assert any(shape["xref"] == "x2" for shape in layout["shapes"])
    assert any(name in trace["text"][0] for trace in panels["data"])


@pytest.mark.parametrize(("units", "days"), [("% of peak", 180), ("Players", 14)])
def test_single_game_time_axes_use_the_same_plot_margins(units, days):
    at = open_app()
    at.button_group(key="units").set_value(units)
    at.slider(key="days").set_value(days)
    at.run()
    release = json.loads(at.get("plotly_chart")[0].proto.spec)["layout"]

    at.button_group(key="axis").set_value("Calendar date").run()
    assert_healthy(at)
    assert at.button_group(key="axis").value == "Calendar date"
    calendar = json.loads(at.get("plotly_chart")[0].proto.spec)["layout"]
    assert release["margin"] == calendar["margin"]
    assert release["margin"]["autoexpand"] is False
    assert release["xaxis"]["title"]["text"] == "Days since release"
    assert calendar["xaxis"]["title"]["text"] == "Calendar date"
    for axis in ("xaxis", "yaxis"):
        assert release[axis]["automargin"] is calendar[axis]["automargin"] is False
        assert release[axis]["title"]["standoff"] == calendar[axis]["title"]["standoff"]


def test_calendar_axis_resets_when_adding_games_and_stays_reset_when_removing_them():
    at = open_app()
    at.button_group(key="axis").set_value("Calendar date").run()
    at.toggle(key="compare_ab").set_value(True).run()
    assert at.date_input

    at.multiselect(key="games").set_value(ALL_GAMES[:2]).run()
    assert_healthy(at)
    assert_calendar_unavailable(at)
    assert not at.date_input
    assert at.number_input(key="compare_day_a")
    trend, strip = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
    assert trend["layout"]["xaxis"]["range"] == strip["layout"]["xaxis"]["range"] == [-1, 180]

    at.multiselect(key="games").set_value(ALL_GAMES[:1]).run()
    assert_healthy(at)
    axis = at.button_group(key="axis")
    assert not axis.proto.disabled
    assert axis.value == "Days since release"
    assert axis.proto.set_value
    at.button_group(key="axis").set_value("Calendar date").run()
    assert_healthy(at)
    assert at.button_group(key="axis").value == "Calendar date"
    assert at.date_input


@pytest.mark.parametrize(("layout", "axis", "game_count"), [
    ("One chart", "Days since release", 1),
    ("One chart", "Days since release", 2),
    ("One chart", "Calendar date", 1),
    ("Side by side", "Days since release", 2),
])
def test_curve_emphasis_changes_only_line_styling(layout, axis, game_count):
    at = open_app()
    at.multiselect(key="games").set_value(ALL_GAMES[:game_count])
    at.button_group(key="axis").set_value(axis)
    at.run()
    if game_count > 1:
        at.button_group(key="layout").set_value(layout).run()
    assert_healthy(at)
    assert at.button_group(key="curve").value == "7-day average"
    average = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]

    at.button_group(key="curve").set_value("Daily peak").run()
    assert_healthy(at)
    daily = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
    average_lines = [trace for trace in average[0]["data"] if trace["mode"] == "lines"]
    daily_lines = [trace for trace in daily[0]["data"] if trace["mode"] == "lines"]
    assert len(average_lines) == len(daily_lines) == game_count * 2
    for peak, smooth in zip(average_lines[::2], average_lines[1::2]):
        assert peak["name"].endswith(" · daily peak")
        assert peak["line"]["color"] == smooth["line"]["color"]
        assert peak["text"] == smooth["text"]
        if smooth["showlegend"]:
            assert not peak["showlegend"]
            assert peak["legendgroup"] == smooth["legendgroup"]
    for index, (before, after) in enumerate(zip(average_lines, daily_lines)):
        faint = (1, .35)
        prominent = (2.5, 1)
        expected = (faint, prominent) if index % 2 == 0 else (prominent, faint)
        assert (before["line"].pop("width"), before.pop("opacity")) == expected[0]
        assert (after["line"].pop("width"), after.pop("opacity")) == expected[1]
    assert average == daily


def test_optional_day_comparison_preserves_chart_data_and_marks_each_panel():
    at = open_app()
    at.multiselect(key="games").set_value(ALL_GAMES[:2]).run()
    assert not at.toggle(key="compare_ab").value
    assert not any("op-ab-results" in node.proto.body and "<li" in node.proto.body for node in at.get("html"))
    chart, strip = [json.loads(item.proto.spec) for item in at.get("plotly_chart")]

    at.toggle(key="compare_ab").set_value(True).run()
    at.number_input(key="compare_day_a").set_value(5)
    at.number_input(key="compare_day_b").set_value(12)
    at.run()
    assert_healthy(at)
    comparison_chart, comparison_strip = [json.loads(item.proto.spec) for item in at.get("plotly_chart")]
    assert comparison_chart["data"] == chart["data"]
    for softened, original in zip(comparison_strip["layout"]["shapes"], strip["layout"]["shapes"]):
        assert softened["opacity"] < original["opacity"]
        softened["opacity"] = original["opacity"]
    assert comparison_strip == strip
    results = next(node.proto.body for node in at.get("html") if "<ul class=\"op-ab-results\"" in node.proto.body)
    assert results.count("<li ") == 2
    assert " pp" in results
    assert chart["layout"].get("dragmode") is None
    assert comparison_chart["layout"]["dragmode"] == "select"
    assert comparison_chart["layout"]["selectdirection"] == "h"
    assert 'class="op-ab-interval">Day 5 → Day 12</h2>' in results
    assert '<span class="op-ab-basis">7-day average</span>' in results
    assert '<div class="op-ab-tooltip">Change is B − A. pp means percentage points.' in results
    assert all(shape["opacity"] == .25 for shape in comparison_chart["layout"]["shapes"]
               if shape.get("line", {}).get("dash") == "dot")
    shade, *markers = comparison_chart["layout"]["shapes"][len(chart["layout"]["shapes"]):]
    assert (shade["type"], shade["x0"], shade["x1"], shade["layer"]) == ("rect", 5, 12, "below")
    assert [(shape["x0"], shape["name"]) for shape in markers] == [(5, "A"), (12, "B")]
    assert all(shape["layer"] == "below" and shape["line"]["dash"] == "solid" for shape in markers)
    assert results.index("--game-color:#1a9fff") < results.index("--game-color:#e76624")

    at.button_group(key="layout").set_value("Side by side").run()
    at.number_input(key="compare_day_b").set_value(5).run()
    assert_healthy(at)
    panels = json.loads(at.get("plotly_chart")[0].proto.spec)
    markers = [shape for shape in panels["layout"]["shapes"] if shape.get("name") == "A/B"]
    assert {(shape["xref"], shape["x0"], shape["name"]) for shape in markers} == {
        ("x", 5, "A/B"), ("x2", 5, "A/B"),
    }
    results = next(node.proto.body for node in at.get("html") if "<ul class=\"op-ab-results\"" in node.proto.body)
    assert results.count("+0.0 pp") == 2

    at.session_state["view"] = "Data Story"
    at.run()
    assert not at.toggle
    at.session_state["view"] = "Interactive"
    at.run()
    assert_healthy(at)
    assert at.toggle(key="compare_ab").value
    assert at.number_input(key="compare_day_b").value == 5
    at.toggle(key="compare_ab").set_value(False).run()
    assert not any("<ul class=\"op-ab-results\"" in node.proto.body for node in at.get("html"))
    at.button_group(key="layout").set_value("One chart").run()
    assert [json.loads(item.proto.spec) for item in at.get("plotly_chart")] == [chart, strip]


def test_narrow_comparison_labels_stay_inside_each_edge():
    at = open_app()
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak").run()
    original = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert any("FALLOFF" in ann["text"] for ann in original["layout"]["annotations"])
    stage_bands = [shape for shape in original["layout"]["shapes"] if shape["type"] == "rect"]
    at.toggle(key="compare_ab").set_value(True).run()
    for a, b, anchor in [(0, 1, "left"), (178, 179, "right")]:
        at.number_input(key="compare_day_a").set_value(a)
        at.number_input(key="compare_day_b").set_value(b)
        at.run()
        assert_healthy(at)
        layout = json.loads(at.get("plotly_chart")[0].proto.spec)["layout"]
        labels = layout["annotations"]
        assert [(ann["text"], ann["x"], ann["xanchor"]) for ann in labels] == [
            ("A", a, anchor), ("B", b, anchor),
        ]
        assert labels[0]["yshift"] > labels[1]["yshift"]
        assert all(ann["y"] == 1 and ann["yanchor"] == "top" for ann in labels)
        assert layout["shapes"][:len(stage_bands)] == stage_bands
    at.toggle(key="compare_ab").set_value(False).run()
    assert json.loads(at.get("plotly_chart")[0].proto.spec) == original


def test_calendar_comparison_uses_exact_dates_and_daily_ccu():
    at = open_app()
    at.button_group(key="axis").set_value("Calendar date")
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak")
    at.run()
    at.toggle(key="compare_ab").set_value(True).run()
    at.date_input(key="compare_date_a").set_value(date(2022, 2, 24))
    at.date_input(key="compare_date_b").set_value(date(2022, 2, 25))
    at.run()
    assert_healthy(at)
    result = next(node.proto.body for node in at.get("html") if "<ul class=\"op-ab-results\"" in node.proto.body)
    assert "CCU (" in result and "%)" in result
    assert result.count("<li ") == 1
    assert '<strong>Elden Ring</strong><span class="op-ab-values">—' not in result
    assert 'class="op-ab-interval">2022-02-24 → 2022-02-25</h2>' in result
    assert '<span class="op-ab-basis">Daily peak</span>' in result
    chart = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert [shape["x0"] for shape in chart["layout"]["shapes"] if shape.get("name") in ("A", "B")] == [
        "2022-02-24", "2022-02-25",
    ]


def test_comparison_summary_is_above_chart_and_previews_large_selections():
    at = open_app()
    at.toggle(key="compare_ab").set_value(True).run()
    at.number_input(key="compare_day_a").set_value(85)
    at.number_input(key="compare_day_b").set_value(105)
    at.run()
    assert_healthy(at)
    nodes = list(at.main)
    result_index = next(i for i, node in enumerate(nodes)
                        if node.type == "html" and '<ul class="op-ab-results"' in node.proto.body)
    assert result_index < next(i for i, node in enumerate(nodes) if node.type == "plotly_chart")
    summary = nodes[result_index].proto.body
    assert summary.count("<li ") == 1
    assert 'class="op-ab-interval">Day 85 → Day 105</h2>' in summary
    assert '</section><p class="op-ab-hint">' in summary

    games = [*ALL_GAMES, 1086940, 1716740, 2623190]
    for count in (3, 4, 8):
        at.multiselect(key="games").set_value(games[:count]).run()
        assert_healthy(at)
        summary = next(node.proto.body for node in at.get("html") if '<ul class="op-ab-results"' in node.proto.body)
        preview, _, more = summary.partition('<details class="op-ab-more">')
        assert preview.count("<li ") == 3
        assert more.count("<li ") == count - 3
        if count > 3:
            assert f"<summary>Show {count - 3} more result" in more


@pytest.mark.parametrize("games", [[], ALL_GAMES[1:2], ALL_GAMES[1:3]])
def test_dashboard_settings_survive_a_story_tab_visit(games):
    at = open_app()
    at.multiselect(key="games").set_value(games).run()
    at.slider(key="f_price").set_value((0, 20))
    at.slider(key="f_year").set_value((2015, 2020))
    at.selectbox(key="f_genre").set_value("Sports")
    at.selectbox(key="f_mode").set_value("Multiplayer")
    at.slider(key="days").set_value(30)
    at.button_group(key="units").set_value("Players")
    if len(games) == 1:
        at.button_group(key="axis").set_value("Calendar date")
    at.button_group(key="curve").set_value("Daily peak")
    if len(games) > 1:
        at.button_group(key="layout").set_value("Side by side")
    at.run()

    at.session_state["view"] = "Data Story"
    at.run()
    assert_healthy(at)
    assert at.button_group(key="story")
    assert not at.multiselect
    at.run()  # Staying in Data Story for another rerun also keeps the dashboard state.

    at.session_state["view"] = "Interactive"
    at.run()
    assert_healthy(at)
    picker = at.multiselect(key="games")
    assert picker.value == games
    if games:
        # The browser remounts the picker with no previous widget state.
        assert picker.proto.set_value
        assert list(picker.proto.raw_values) == picker.values
    assert at.slider(key="f_price").value == (0, 20)
    assert at.slider(key="f_year").value == (2015, 2020)
    assert at.selectbox(key="f_genre").value == "Sports"
    assert at.selectbox(key="f_mode").value == "Multiplayer"
    assert at.slider(key="days").value == 30
    assert at.button_group(key="units").value == "Players"
    if len(games) == 1:
        axis = at.button_group(key="axis")
        assert axis.value == "Calendar date"
        assert not axis.proto.disabled
    else:
        assert_calendar_unavailable(at)
    assert at.button_group(key="curve").value == "Daily peak"
    if len(games) > 1:
        assert at.button_group(key="layout").value == "Side by side"
    assert bool(at.get("plotly_chart")) == bool(games)


def test_no_games_selected():
    at = open_app()
    at.button_group(key="axis").set_value("Calendar date").run()
    at.multiselect(key="games").set_value([]).run()
    assert_healthy(at)
    assert at.info
    assert_calendar_unavailable(at)
    at.multiselect(key="games").set_value(ALL_GAMES[:1]).run()
    assert_healthy(at)
    assert not at.button_group(key="axis").proto.disabled
    assert at.button_group(key="axis").value == "Days since release"


def test_filters_start_open_and_list_every_game():
    at = open_app()
    assert_healthy(at)
    assert at.selectbox(key="f_genre").value == "All genres"
    assert at.slider(key="f_price").value == (0, 70)
    assert len(at.multiselect(key="games").options) == N_GAMES
    assert not at.button                                         # no "Clear all" until a filter is on


def test_filters_never_drop_picked_games():
    at = open_app()                                              # Elden Ring picked
    at.selectbox(key="f_genre").set_value("Sports").run()        # Elden Ring isn't Sports
    assert_healthy(at)
    games = at.multiselect(key="games")
    assert games.value == [1245620]                              # still on the chart
    assert set(games.options) == {"Elden Ring", "Rocket League"} # picked + the one match
    assert f"1 of {N_GAMES} match the filters" in " ".join(m.value for m in at.sidebar.markdown)


def test_genre_counts_follow_other_filters():
    at = open_app()
    genre = at.selectbox(key="f_genre")
    assert any(o.startswith("RPG (") for o in genre.options)
    at.selectbox(key="f_mode").set_value("Multiplayer").run()
    rpg = next(o for o in at.selectbox(key="f_genre").options if o.startswith("RPG ("))
    assert rpg in ("RPG (2)", "RPG (3)")                         # multiplayer RPGs only


def test_filters_narrow_the_game_list():
    at = open_app()
    at.selectbox(key="f_mode").set_value("Multiplayer").run()
    assert_healthy(at)
    options = at.multiselect(key="games").options
    assert "Factorio" in options                  # "Both" counts as multiplayer too
    assert "Skyrim" not in " ".join(options)


def test_clear_all_resets_every_filter_including_sliders():
    at = open_app()
    at.slider(key="f_price").set_value((0, 0)).run()             # free games only
    at.slider(key="f_year").set_value((2020, 2022)).run()
    at.selectbox(key="f_mode").set_value("Single-player").run()
    assert_healthy(at)
    assert any("No games match" in i.value for i in at.info) or at.multiselect(key="games").value
    at.button(key="clear_filters").click().run()
    assert_healthy(at)
    assert at.slider(key="f_price").value == (0, 70)
    assert at.slider(key="f_year").value[0] <= 2011
    assert at.selectbox(key="f_mode").value == "All game types"
    assert len(at.multiselect(key="games").options) == N_GAMES
