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
COMPARISON_TABLE = '<table class="op-ab-results">'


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


def chart_payloads(at: AppTest) -> list[dict]:
    return [
        json.loads(node.proto.json) if node.type == "bidi_component" else
        {"figure": json.loads(node.proto.spec), "config": json.loads(node.proto.config)}
        for node in at if node.type in ("bidi_component", "plotly_chart")
    ]


def chart_specs(at: AppTest) -> list[dict]:
    return [payload["figure"] for payload in chart_payloads(at)]


def assert_dashboard_grid(layout: dict) -> None:
    for name, axis in layout.items():
        if name.startswith("xaxis"):
            assert axis["showgrid"] is False
        if name.startswith("yaxis"):
            assert axis["showgrid"] is True
            assert axis["gridcolor"] == "rgba(143,152,160,.15)"
            assert axis["gridwidth"] == .5


def comparison_event(at: AppTest, event: str, value) -> None:
    # AppTest has no browser interaction API for custom components.
    chart = at.get("bidi_component")[0].proto
    widgets = at._tree.get_widget_states()
    widgets.widgets.add(id=f"$$STREAMLIT_INTERNAL_KEY_{chart.id}__events",
                        json_trigger_value=json.dumps([{"event": event, "value": value}]))
    at._run(widgets)


def drag_comparison(at: AppTest, start: float | str, end: float | str) -> None:
    comparison_event(at, "interval", [start, end])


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
        assert_dashboard_grid(chart_specs(at)[0]["layout"])
        for chart in chart_payloads(at):
            config = chart["config"]
            assert config["displayModeBar"] is False
            assert config["doubleClick"] == "reset"


def test_long_game_name_stays_compact_in_comparisons():
    at = open_app()
    at.multiselect(key="games").set_value([ALL_GAMES[0], 2623190]).run()
    assert_healthy(at)
    name = "The Elder Scrolls IV: Oblivion Remastered"
    wrapped = "The Elder Scrolls IV:<br>Oblivion Remastered"
    trend, strip = chart_specs(at)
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
    panels = chart_specs(at)[0]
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
        assert title["font"]["size"] == 20
        assert narrow_title["font"]["size"] == summary["font"]["size"] == 16
    assert any("color:#f08c5c;font-weight:600" in ann["text"] and
               "color:#8f98a0;font-size:13px" in ann["text"] and " days</span>" in ann["text"]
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
    release = chart_specs(at)[0]["layout"]

    at.button_group(key="axis").set_value("Calendar date").run()
    assert_healthy(at)
    assert at.button_group(key="axis").value == "Calendar date"
    calendar = chart_specs(at)[0]["layout"]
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
    drag_comparison(at, "2022-02-28", "2022-03-13")

    at.multiselect(key="games").set_value(ALL_GAMES[:2]).run()
    assert_healthy(at)
    assert_calendar_unavailable(at)
    trend, strip = chart_specs(at)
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
    chart = chart_specs(at)[0]
    assert [ann["text"] for ann in chart["layout"]["annotations"]] == ["Day 4", "Day 17"]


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
    average = chart_specs(at)

    at.button_group(key="curve").set_value("Daily peak").run()
    assert_healthy(at)
    daily = chart_specs(at)
    average_lines = [trace for trace in average[0]["data"] if trace.get("mode") == "lines"]
    daily_lines = [trace for trace in daily[0]["data"] if trace.get("mode") == "lines"]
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


def test_day_comparison_defaults_to_one_chart_and_resumes_after_layout_switch():
    at = open_app()
    at.multiselect(key="games").set_value(ALL_GAMES[:2]).run()
    assert not any(toggle.label == "Compare A–B" for toggle in at.toggle)
    assert not at.number_input and not at.date_input
    original = chart_specs(at)[0]
    assert original["layout"]["dragmode"] == "select"
    assert not original["layout"].get("annotations")
    assert all(not shape.get("name", "").startswith("Day ") for shape in original["layout"]["shapes"])

    drag_comparison(at, 4.9, 12.1)
    assert_healthy(at)
    trend = chart_specs(at)[0]
    assert trend["data"] == original["data"]
    layout = trend["layout"]
    assert layout["selectdirection"] == "h"
    assert layout["xaxis"]["range"] == chart_specs(at)[1]["layout"]["xaxis"]["range"] == [5, 12]
    results = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
    assert results.count('<th scope="row">') == 2
    for heading in ("Game name", "Day 5", "Day 12", "Change"):
        assert f'<th scope="col">{heading}</th>' in results
    assert '<span class="op-ab-basis">7-day average</span>' in results
    assert "pp means percentage points" in results
    assert [(ann["x"], ann["text"]) for ann in layout["annotations"]] == [(5, "Day 5"), (12, "Day 12")]
    assert all(not shape.get("name", "").startswith("Day ") for shape in layout["shapes"])
    assert all(shape["layer"] == "below" and shape["type"] == "line" for shape in layout["shapes"])
    assert results.index("--game-color:#1a9fff") < results.index("--game-color:#e76624")

    at.run()
    assert chart_specs(at)[0] == trend
    at.session_state["view"] = "Data Story"
    at.run()
    at.session_state["view"] = "Interactive"
    at.run()
    assert_healthy(at)
    assert chart_specs(at)[0] == trend

    at.button_group(key="layout").set_value("Side by side").run()
    assert_healthy(at)
    panels = chart_specs(at)[0]
    assert "dragmode" not in panels["layout"]
    assert not any(shape.get("name", "").startswith("Day ") for shape in panels["layout"]["shapes"])
    assert not any(COMPARISON_TABLE in item.proto.body for item in at.get("html"))
    assert not at.get("plotly_chart")[0].proto.selection_mode
    at.button_group(key="layout").set_value("One chart").run()
    assert chart_specs(at)[0] == trend

    drag_comparison(at, 4.8, 5.2)
    layout = chart_specs(at)[0]["layout"]
    assert layout["xaxis"]["range"] == [4.5, 5.5]
    assert [ann["text"] for ann in layout["annotations"]] == ["Day 5"]
    marker = next(shape for shape in layout["shapes"] if shape.get("name") == "Day 5")
    assert marker["x0"] == marker["x1"] == 5
    assert marker["line"] == {"color": "#8aaabd", "dash": "longdash", "width": 1}
    results = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
    assert results.count('<td class="op-ab-change">+0.0 pp</td>') == 2


def test_narrow_comparison_labels_stay_inside_each_edge():
    at = open_app()
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak").run()
    original = chart_specs(at)[0]
    stage_bands = [shape for shape in original["layout"]["shapes"] if shape["type"] == "rect"]
    assert stage_bands
    for a, b in [(0, 1), (178, 179)]:
        drag_comparison(at, a, b)
        assert_healthy(at)
        zoomed = chart_specs(at)[0]["layout"]
        assert zoomed["xaxis"]["range"] == [a, b]
        assert [ann["text"] for ann in zoomed["annotations"]] == [f"Day {a}", f"Day {b}"]
        assert [ann["xanchor"] for ann in zoomed["annotations"]] == ["left", "right"]
        assert all(ann["y"] == 1 and ann["yanchor"] == "top" for ann in zoomed["annotations"])
        comparison_event(at, "reset", True)
        layout = chart_specs(at)[0]["layout"]
        assert layout["xaxis"]["range"] == [-1, 180]
        assert not layout.get("annotations")
        assert layout["shapes"] == original["layout"]["shapes"]
        assert layout["shapes"][:len(stage_bands)] == stage_bands
        assert [shape for shape in layout["shapes"] if shape["type"] == "rect"] == stage_bands


def test_calendar_comparison_uses_exact_dates_and_daily_ccu():
    at = open_app()
    at.button_group(key="axis").set_value("Calendar date")
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak")
    at.run()
    drag_comparison(at, "2022-02-23 21:00", "2022-02-25 08:00")
    assert_healthy(at)
    assert at.session_state["comparison_ranges"]["Calendar date"] == (date(2022, 2, 24), date(2022, 2, 25))
    result = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
    assert '<th scope="col">Change</th>' in result and " CCU (" in result and "%)" in result
    assert result.count('<th scope="row">') == 1
    assert '<th scope="row">Elden Ring</th><td>—' not in result
    for day, point in enumerate(("2022-02-24", "2022-02-25")):
        assert f'<th scope="col">Day {day}<small>{point}</small></th>' in result
    assert '<span class="op-ab-basis">Daily peak</span>' in result
    chart = chart_specs(at)[0]
    assert chart["layout"]["xaxis"]["range"] == ["2022-02-24", "2022-02-25"]
    assert [(ann["x"], ann["text"]) for ann in chart["layout"]["annotations"]] == [
        ("2022-02-24", "Day 0"), ("2022-02-25", "Day 1"),
    ]


def test_comparison_zoom_tracks_new_drags_and_stays_reset_after_reruns():
    at = open_app()
    full = chart_specs(at)[0]
    drag_comparison(at, 42, 67)
    first = chart_specs(at)[0]
    assert first["data"] == full["data"]
    assert first["layout"]["xaxis"]["range"] == [42, 67]
    assert first["layout"]["yaxis"] == full["layout"]["yaxis"]
    assert_dashboard_grid(first["layout"])
    stage_lines = [shape for shape in first["layout"]["shapes"]
                   if shape.get("line", {}).get("dash") in ("dash", "dot")]
    assert stage_lines and all(shape["opacity"] == .12 for shape in stage_lines)

    drag_comparison(at, 48, 51)
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak").run()
    zoomed = chart_specs(at)[0]["layout"]
    assert zoomed["xaxis"]["range"] == [48, 51]
    table_before = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
    assert "Drag to compare and zoom · Double-click to reset." in table_before

    comparison_event(at, "reset", True)
    assert_healthy(at)
    full_players = chart_specs(at)[0]["layout"]
    assert full_players["xaxis"]["range"] == [-1, 180]
    assert zoomed["yaxis"] == full_players["yaxis"]
    assert table_before in [node.proto.body for node in at.get("html")]
    at.button_group(key="units").set_value("% of peak").run()
    reset = chart_specs(at)[0]["layout"]
    assert reset["xaxis"]["range"] == [-1, 180]
    assert reset["yaxis"]["range"] == [0, 105]
    assert not reset.get("annotations")
    assert reset["shapes"] == full["layout"]["shapes"]


def test_comparison_summary_is_above_chart_and_shows_all_games():
    at = open_app()
    drag_comparison(at, 85, 105)
    assert_healthy(at)
    nodes = list(at.main)
    result_index = next(i for i, node in enumerate(nodes)
                        if node.type == "html" and COMPARISON_TABLE in node.proto.body)
    assert result_index < next(i for i, node in enumerate(nodes) if node.type == "bidi_component")
    summary = nodes[result_index].proto.body
    assert summary.count('<th scope="row">') == 1
    assert '>Player Activity Comparison</h2>' in summary
    assert '<th scope="col">Day 85</th>' in summary
    assert '<th scope="col">Day 105</th>' in summary
    assert '<td class="op-ab-change">−2.5 pp</td>' in summary

    games = [*ALL_GAMES, 1086940, 1716740, 2623190]
    for count in (3, 4, 8):
        at.multiselect(key="games").set_value(games[:count]).run()
        assert_healthy(at)
        summary = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
        assert summary.count('<th scope="row">') == count
        assert summary.split("<tbody>")[1].count("<details") == 0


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
    assert bool(chart_payloads(at)) == bool(games)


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
    all_rpg = int(next(o for o in genre.options if o.startswith("RPG (")).split("(")[1].rstrip(")"))
    at.selectbox(key="f_mode").set_value("Multiplayer").run()
    mp_rpg = int(next(o for o in at.selectbox(key="f_genre").options if o.startswith("RPG (")).split("(")[1].rstrip(")"))
    assert 0 < mp_rpg < all_rpg                                  # multiplayer RPGs only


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
