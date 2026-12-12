"""Smoke tests: does the app load, and do the main controls work?

These run the real app.py against processed/launch_daily.parquet.
They don't check that the numbers are right, only that nothing crashes
and no red error box is shown.
"""
import json
from datetime import date
from html import escape
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import send_chart_event, switch_primary_tab
import dashboard_sidebar
from app import PALETTE  # the game colors, in the order games get them

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
COMPARISON_TABLE = '<table class="op-ab-results">'


def assert_healthy(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def assert_calendar_unavailable(at: AppTest) -> None:
    assert at.session_state["axis"] == "Days since release"
    assert all(group.label != "Time axis" for group in at.button_group)
    control = next(item.proto.body for item in at.get("html") if 'class="op-axis"' in item.proto.body)
    assert "disabled>Calendar" in control                  # shown, but greyed out
    assert "one game" in control                           # with a note saying why


def open_app() -> AppTest:
    return AppTest.from_file(APP_FILE, default_timeout=120).run()


def open_game_picker(at: AppTest) -> None:
    # AppTest can set the popover's public state, but cannot click its trigger.
    at.session_state["game_picker"] = True
    at.run()


def game_options(at: AppTest) -> list[str]:
    return [button.label for button in at.sidebar.button if button.key and button.key.startswith("add_game_")]


def game_picker(at: AppTest):
    return next(node.proto.popover for node in at.sidebar.get("popover") if node.proto.popover.label == "Add games")


def test_game_picker_onboarding_lasts_until_first_open():
    at = open_app()

    def guided():
        return any(' data-guide-picker data-games=' in node.proto.body for node in at.sidebar.get("html"))

    assert guided()
    at.sidebar.button(key="explorer_filters_button").click().run()
    assert guided()
    open_game_picker(at)
    assert not guided()
    at.session_state["game_picker"] = False
    at.run()
    assert not guided()
    assert at.session_state["games"] == [ELDEN]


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
    send_chart_event(at, event, value)


def drag_comparison(at: AppTest, start: float | str, end: float | str) -> None:
    comparison_event(at, "interval", [start, end])


# AppIDs in processed/launch_daily.parquet, in build_launch_data.GAMES order.
ALL_GAMES = [1245620, 1091500, 2358720, 377160, 72850]
ELDEN, MARVEL, APEX = 1245620, 2767030, 1172470
# How many games the app has (grows as games are added).
N_GAMES = pd.read_parquet(Path(APP_FILE).parent / "processed" / "launch_daily.parquet",
                          columns=["appid"])["appid"].nunique()


def test_default_view_one_game_180_days():
    at = open_app()
    assert_healthy(at)
    assert at.session_state["games"] == [ALL_GAMES[0]]
    assert at.slider(key="days").value == 180
    assert not at.button_group(key="axis").proto.disabled
    assert at.button_group(key="axis").options == ["Since Release", "Calendar Date"]
    cards = " ".join(m.value for m in at.markdown)
    for stage in ("Launch", "Falloff", "Settled"):   # single-game stage cards
        assert stage in cards


def test_multiplayer_story_games_are_selectable_in_dashboard():
    at = open_app()
    games = {570: "Dota 2", 433850: "H1Z1 / Z1 Battle Royale", 1063730: "New World"}
    assert at.session_state["games"] == [ELDEN]
    for appid, name in games.items():
        at.button(key="clear_games").click().run()
        open_game_picker(at)
        at.text_input(key="game_query").set_value(name.split(" / ")[0]).run()
        assert name in game_options(at)
        at.button(key=f"add_game_{appid}").click().run()
        assert at.session_state["games"] == [appid]
        at.button_group(key="axis").set_value("Calendar date").run()
        assert_healthy(at)
        assert list(line_colors(chart_specs(at)[0])) == [name]

    at.button(key="clear_games").click().run()
    open_game_picker(at)
    at.text_input(key="game_query").set_value("").run()
    group = [730, 578080, *games]
    for appid in group:
        at.button(key=f"add_game_{appid}").click().run()
    assert at.session_state["games"] == group
    assert_calendar_unavailable(at)
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak").run()
    drag_comparison(at, 14, 30)
    assert_healthy(at)
    summary = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
    assert all(name in summary for name in games.values())

    at.button_group(key="layout").set_value("Side by side")
    at.button_group(key="units").set_value("% of peak")
    at.button_group(key="curve").set_value("7-day average").run()
    assert_healthy(at)
    assert set(games.values()) <= line_colors(chart_specs(at)[0]).keys()
    at.selectbox(key="f_genre").set_value("Strategy")
    at.slider(key="f_year").set_value((2013, 2013))
    at.slider(key="f_price").set_value((0, 0)).run()
    assert list(line_colors(chart_specs(at)[0])) == ["Dota 2"]


def test_comparing_all_games_both_layouts():
    at = open_app()
    games = [*ALL_GAMES, MARVEL, APEX, 2623190]
    at.session_state["games"] = games
    at.run()
    combined_colors = line_colors(chart_specs(at)[0])
    assert len(set(combined_colors.values())) == len(games)
    for layout in ("One chart", "Side by side"):
        at.button_group(key="layout").set_value(layout).run()
        assert_healthy(at)
        figure = chart_specs(at)[0]
        assert_dashboard_grid(figure["layout"])
        assert line_colors(figure) == combined_colors
        for chart in chart_payloads(at):
            config = chart["config"]
            assert config["displayModeBar"] is False
            assert config["doubleClick"] == "reset"


def line_colors(figure):
    colors = {}
    for trace in figure["data"]:
        if trace.get("mode") == "lines":
            name = trace["name"].removesuffix(" · daily peak")
            color = trace["line"]["color"]
            assert colors.setdefault(name, color) == color
    return colors


def test_long_game_name_stays_compact_in_comparisons():
    at = open_app()
    at.session_state["games"] = [ALL_GAMES[0], 2623190]
    at.run()
    assert_healthy(at)
    name = "The Elder Scrolls IV: Oblivion Remastered"
    wrapped = "The Elder Scrolls IV:<br>Oblivion Remastered"
    trend, strip = chart_specs(at)
    assert trend["layout"]["margin"]["l"] == strip["layout"]["margin"]["l"] <= 200
    assert trend["layout"]["xaxis"]["range"] == strip["layout"]["xaxis"]["range"]
    assert any(label.startswith(wrapped) for label in strip["layout"]["yaxis"]["ticktext"])
    bars = [bar for bar in strip["data"] if name in bar["hovertemplate"]]
    assert any("Falloff:" in bar["hovertemplate"] for bar in bars)

    trace = next(trace for trace in trend["data"] if trace.get("name") == name)
    assert name in trace["text"][0]
    assert trace["line"]["color"] == bars[0]["marker"]["color"]

    at.session_state["games"] = [*ALL_GAMES[:2], 72850, 2623190]
    at.run()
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
    assert any(" days" in ann["text"] for ann in summaries)   # each panel's falloff number
    for axis in ("x", "y"):
        domains = [layout[f"{axis}axis{suffix}"]["domain"] for suffix in ("", "2", "3", "4")]
        widths = [end - start for start, end in domains]
        assert widths == pytest.approx([widths[0]] * 4)        # panels all the same size
    assert any(shape["xref"] == "x2" for shape in layout["shapes"])
    assert any(name in trace["text"][0] for trace in panels["data"])


def test_stage_bars_follow_visible_selection_order_and_share_plot_margins():
    at = open_app()
    assassin, oblivion = 582160, 2623190
    games = [assassin, MARVEL, oblivion, ELDEN, APEX, *ALL_GAMES[1:4]]

    def assert_combined_order(expected):
        trend, strip = chart_specs(at)
        rows = {bar["y"][0]: bar["customdata"][0] for bar in strip["data"]}
        assert [rows[row] for row in sorted(rows, reverse=True)] == expected
        assert trend["layout"]["xaxis"]["range"] == strip["layout"]["xaxis"]["range"]
        for key in ("l", "r"):
            assert trend["layout"]["margin"][key] == strip["layout"]["margin"][key]
        assert trend["layout"]["margin"]["autoexpand"] is strip["layout"]["margin"]["autoexpand"] is False
        colors = at.session_state["dashboard_game_colors"]
        assert all(bar["marker"]["color"] == colors[bar["customdata"][0]] for bar in strip["data"])
        return strip

    for count in (2, 6, 8):
        at.session_state["games"] = games[:count]
        at.run()
        strip = assert_combined_order(games[:count])
        labels = strip["layout"]["yaxis"]["ticktext"]
        # Long names wrap onto two lines at the 15 px label size.
        assert any(label.startswith("Assassin&#x27;s Creed") for label in labels)
        if count > 2:
            assert any(label.startswith("The Elder Scrolls IV:<br>Oblivion Remastered") for label in labels)

    at.button_group(key="units").set_value("Players")
    at.selectbox(key="f_genre").set_value("RPG").run()
    assert at.session_state["games"] == games
    visible = [appid for appid in games if appid not in (MARVEL, APEX)]
    assert_combined_order(visible)
    at.button(key="clear_filters").click().run()
    assert_combined_order(games)
    at.button(key=f"remove_game_{assassin}").click().run()
    assert_combined_order(games[1:])
    open_game_picker(at)
    at.button(key=f"add_game_{assassin}").click().run()
    assert_combined_order([*games[1:], assassin])


def test_percent_ticks_keep_the_existing_scale_in_every_layout():
    at = open_app()
    single = chart_specs(at)[0]["layout"]["yaxis"]
    assert single["ticksuffix"] == "%"
    assert single["range"] == [0, 105]

    at.session_state["games"] = [ELDEN, MARVEL]
    at.run()
    combined = chart_specs(at)[0]["layout"]["yaxis"]
    assert combined["range"] == [0, 118]
    assert combined["tickvals"] == [0, 20, 40, 60, 80, 100]
    assert combined["ticktext"] == ["0%", "20%", "40%", "60%", "80%", "100%"]

    at.button_group(key="layout").set_value("Side by side").run()
    separate = chart_specs(at)[0]["layout"]
    assert [separate[key]["ticksuffix"] for key in ("yaxis", "yaxis2")] == ["%", "%"]

    for layout in ("One chart", "Side by side"):
        at.button_group(key="layout").set_value(layout)
        at.button_group(key="units").set_value("Players")
        at.run()
        assert_healthy(at)
        axes = [axis for key, axis in chart_specs(at)[0]["layout"].items() if key.startswith("yaxis")]
        assert all(axis["ticksuffix"] == "" and "ticktext" not in axis for axis in axes)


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

    open_game_picker(at)
    at.button(key=f"add_game_{ALL_GAMES[1]}").click().run()
    assert_healthy(at)
    assert_calendar_unavailable(at)
    trend, strip = chart_specs(at)
    assert trend["layout"]["xaxis"]["range"] == strip["layout"]["xaxis"]["range"] == [-1, 180]

    at.button(key=f"remove_game_{ALL_GAMES[1]}").click().run()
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
    at.session_state["games"] = ALL_GAMES[:game_count]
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
        # Pairs are (daily peak, 7-day average): whichever is emphasized is the thick one.
        thick_before = index % 2 == 1
        assert (before["line"]["width"] > 1) == thick_before
        assert (after["line"]["width"] > 1) == (not thick_before)
        assert before["opacity"] == (1 if thick_before else .47)
        assert after["opacity"] == (.35 if thick_before else 1)
        for key in ("name", "x", "y"):                          # same lines, same data
            assert before[key] == after[key]
    assert average[0]["layout"] == daily[0]["layout"]           # only the lines change


def comparison_table(at: AppTest) -> str:
    return next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)


def test_no_comparison_until_you_drag():
    at = open_app()                                             # one game
    assert not any(COMPARISON_TABLE in node.proto.body for node in at.get("html"))
    texts = [ann["text"] for ann in chart_specs(at)[0]["layout"].get("annotations", [])]
    assert any("FALLOFF" in text for text in texts)             # stage text on the chart
    assert chart_specs(at)[0]["layout"]["dragmode"] == "select"  # but dragging is ready


def test_dragging_picks_days_a_and_b_and_zooms():
    at = open_app()
    at.session_state["games"] = ALL_GAMES[:2]
    at.run()
    original = chart_specs(at)[0]
    assert original["layout"]["dragmode"] == "select"          # dragging selects, not zooms
    assert not original["layout"].get("annotations")

    drag_comparison(at, 4.9, 12.1)                              # snaps to whole days
    assert_healthy(at)
    trend, strip = chart_specs(at)
    assert trend["data"] == original["data"]
    assert trend["layout"]["xaxis"]["range"] == strip["layout"]["xaxis"]["range"] == [5, 12]
    assert [ann["text"] for ann in trend["layout"]["annotations"]] == ["Day 5", "Day 12"]
    table = comparison_table(at)
    assert table.count('<th scope="row">') == 2                 # one row per game
    for heading in ("Day 5", "Day 12", "Change"):
        assert heading in table
    assert table.index("Elden Ring") < table.index("Cyberpunk 2077")   # same order as picked


def test_comparison_survives_reruns_tab_visits_and_layout_switches():
    at = open_app()
    at.session_state["games"] = ALL_GAMES[:2]
    at.run()
    drag_comparison(at, 5, 12)
    trend = chart_specs(at)[0]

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
    assert "dragmode" not in chart_specs(at)[0]["layout"]       # no A–B in side by side
    assert not any(COMPARISON_TABLE in item.proto.body for item in at.get("html"))
    at.button_group(key="layout").set_value("One chart").run()
    assert chart_specs(at)[0] == trend


def test_dragging_within_one_day_compares_that_day_with_itself():
    at = open_app()
    at.session_state["games"] = ALL_GAMES[:2]
    at.run()
    drag_comparison(at, 4.8, 5.2)
    layout = chart_specs(at)[0]["layout"]
    assert layout["xaxis"]["range"] == [4.5, 5.5]
    assert [ann["text"] for ann in layout["annotations"]] == ["Day 5"]
    assert comparison_table(at).count('<td class="op-ab-change">+0.0 pp</td>') == 2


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
        assert layout.get("annotations") == original["layout"].get("annotations")  # stage text back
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
    def stage_lines(layout):
        return [shape for shape in layout["shapes"]
                if shape.get("line", {}).get("dash") in ("dash", "dot")]
    before, after = stage_lines(full["layout"]), stage_lines(first["layout"])
    assert after and all(a["opacity"] < b.get("opacity", 1) for a, b in zip(after, before))  # dimmed

    drag_comparison(at, 48, 51)
    at.button_group(key="units").set_value("Players")
    at.button_group(key="curve").set_value("Daily peak").run()
    zoomed = chart_specs(at)[0]["layout"]
    assert zoomed["xaxis"]["range"] == [48, 51]
    table_before = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
    assert "Double-click to reset" in table_before

    comparison_event(at, "reset", True)                         # double-click: comparison gone
    assert_healthy(at)
    full_players = chart_specs(at)[0]["layout"]
    assert full_players["xaxis"]["range"] == [-1, 180]
    assert zoomed["yaxis"] == full_players["yaxis"]
    assert not any(COMPARISON_TABLE in node.proto.body for node in at.get("html"))
    at.button_group(key="units").set_value("% of peak").run()
    reset = chart_specs(at)[0]["layout"]
    assert reset["xaxis"]["range"] == [-1, 180]
    assert reset["yaxis"]["range"] == [0, 105]
    assert reset.get("annotations") == full["layout"].get("annotations")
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
        at.session_state["games"] = games[:count]
        at.run()
        assert_healthy(at)
        summary = next(node.proto.body for node in at.get("html") if COMPARISON_TABLE in node.proto.body)
        assert summary.count('<th scope="row">') == count
        assert summary.split("<tbody>")[1].count("<details") == 0


@pytest.mark.parametrize("games", [[], ALL_GAMES[1:2], ALL_GAMES[1:3]])
def test_dashboard_settings_survive_a_story_tab_visit(games):
    at = open_app()
    at.session_state["games"] = games
    at.run()
    # Filters the picked games match, so they stay on the chart.
    at.slider(key="f_price").set_value((50, 70))
    at.slider(key="f_year").set_value((2015, 2025))
    at.selectbox(key="f_genre").set_value("RPG")
    at.selectbox(key="f_mode").set_value("Single-player")
    at.slider(key="days").set_value(30)
    at.button_group(key="units").set_value("Players")
    if len(games) == 1:
        at.button_group(key="axis").set_value("Calendar date")
    at.button_group(key="curve").set_value("Daily peak")
    if len(games) > 1:
        at.button_group(key="layout").set_value("Side by side")
    at.run()
    if games:
        open_game_picker(at)
        assert game_picker(at).open

    switch_primary_tab(at, "Data Story")
    assert_healthy(at)
    assert at.button_group(key="story")
    assert not at.sidebar.children
    at.run()  # Staying in Data Story for another rerun also keeps the dashboard state.

    switch_primary_tab(at, "Interactive")
    assert_healthy(at)
    assert at.session_state["games"] == games
    assert not at.session_state["game_picker"]
    if games:
        open_game_picker(at)
        assert game_picker(at).open
        assert at.text_input(key="game_query")
        assert not any("data-guide-picker data-games=" in node.proto.body for node in at.sidebar.get("html"))
    assert [button.key for button in at.sidebar.button if button.key.startswith("remove_game_")] == [
        f"remove_game_{appid}" for appid in games
    ]
    assert at.slider(key="f_price").value == (50, 70)
    assert at.slider(key="f_year").value == (2015, 2025)
    assert at.selectbox(key="f_genre").value == "RPG"
    assert at.selectbox(key="f_mode").value == "Single-player"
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
    at.button(key=f"remove_game_{ELDEN}").click().run()
    assert_healthy(at)
    assert at.info
    assert_calendar_unavailable(at)
    open_game_picker(at)
    at.button(key=f"add_game_{ELDEN}").click().run()
    assert_healthy(at)
    assert not at.button_group(key="axis").proto.disabled
    assert at.button_group(key="axis").value == "Days since release"


def test_explorer_controls_are_in_the_sidebar_and_filters_start_closed():
    at = open_app()
    assert_healthy(at)
    assert not at.main.multiselect and not at.main.selectbox and not at.main.slider
    assert not at.main.button_group
    assert not at.session_state["game_picker"]
    assert not game_picker(at).disabled
    open_game_picker(at)
    options = game_options(at)
    assert len(options) == N_GAMES - 1
    assert "Elden Ring" not in options
    assert options == sorted(options, key=str.casefold)
    assert at.sidebar.text_input(key="game_query").label == "Search games"
    results = next(node for node in at.sidebar.get("flex_container") if node.key == "game_results")
    assert results.proto.height_config.pixel_height == 8 * 42
    capsule_styles = next(node.proto.body for node in at.get("html")
                          if "--op-game-capsule:url(" in node.proto.body)
    assert len(results.button) == len(options)
    assert all(f".st-key-game_results .st-key-{row.key}" in capsule_styles for row in results.button)
    assert f".st-key-add_game_{ELDEN}" not in capsule_styles
    controls = next(node for node in at.sidebar.get("flex_container") if node.key == "game_controls")
    assert any("SELECTED · 1/8" in node.proto.body for node in controls.get("html"))
    filters = next(expander for expander in controls.expander if expander.label == "Game Filters")
    assert not filters.proto.expanded
    assert {slider.key for slider in filters.slider} == {"f_price", "f_year"}
    assert {selectbox.key for selectbox in filters.selectbox} == {"f_genre", "f_mode"}
    assert filters.selectbox(key="f_genre").value == "All genres"
    assert filters.slider(key="f_price").value == (0, 70)
    settings = next(node for node in at.sidebar.get("flex_container") if node.key == "display_settings")
    assert any("Display Settings" in node.proto.body for node in settings.get("html"))
    assert settings.slider(key="days")
    assert {group.key for group in settings.button_group} == {"units", "axis", "curve"}
    assert all(button.key != "clear_filters" for button in at.button)


def test_dashboard_uses_production_sidebar_on_all_hosts(monkeypatch):
    monkeypatch.setattr(type(st.context), "url", property(lambda _: "https://example.org/"))
    at = open_app()
    assert_healthy(at)
    assert not at.main.button_group and not at.main.button

    blocks = {node.key: node for node in at.sidebar.get("flex_container")}
    toolbar = blocks["explorer_toolbar"]
    assert at.session_state["games"] == [ELDEN]
    assert game_picker(at).icon == ":material/search:"
    assert toolbar.proto.width_config.use_stretch
    assert toolbar.proto.flex_container.direction == toolbar.proto.flex_container.HORIZONTAL
    assert not toolbar.proto.flex_container.wrap
    assert toolbar.get("popover")[0].proto.width_config.use_stretch
    assert toolbar.button(key="explorer_filters_button").label == "Open Game Filters (no active filters)"
    assert blocks["explorer_toolbar_panel"].proto.width_config.use_stretch
    about = " ".join(node.proto.body for node in blocks["about_data"].get("html"))
    assert 'href="https://steamdb.info/"' in about
    assert "First 180 days after launch" in about
    assert "Concurrent players, not unique players or player retention." in about
    methodology = blocks["about_data"].expander[0]
    assert methodology.label == "Methodology"
    assert methodology.markdown[0].value == dashboard_sidebar.METHODOLOGY

    at.sidebar.slider(key="days").set_value(75).run()
    assert '<span class="op-range-value">75 days</span>' in [
        node.proto.body for node in at.sidebar.get("html")
    ]
    assert "First 180 days after launch" in " ".join(node.proto.body for node in at.sidebar.get("html"))


def test_draft_warning_uses_review_counts_and_hides_when_complete(monkeypatch):
    messages = []
    monkeypatch.setattr(st, "html", messages.append)
    dashboard_sidebar.show_filter_warning(7, 11)
    dashboard_sidebar.show_filter_warning(11, 11)
    assert len(messages) == 1
    assert "Launch price and game type are draft fields." in messages[0]
    assert "7 of 11 games verified" in messages[0]


def test_explorer_filter_toolbar_keeps_selection_focus_and_zoom():
    at = open_app()
    games = ALL_GAMES[:2]
    at.session_state["games"] = games
    at.slider(key="f_year").set_value((2015, 2023))
    at.slider(key="f_price").set_value((40, 70))
    at.run()
    comparison_event(at, "focus", games[1])
    drag_comparison(at, 5, 12)
    charts = chart_specs(at)
    colors = dict(at.session_state["dashboard_game_colors"])

    button = at.sidebar.button(key="explorer_filters_button")
    assert button.label == button.proto.help == "Open Game Filters (2 active filters)"
    button.click().run()
    assert_healthy(at)
    panel = at.sidebar.expander(key="game_filters")
    assert panel.proto.expanded
    assert chart_specs(at) == charts

    panel.selectbox(key="f_genre").set_value("Sports").run()
    assert at.sidebar.button(key="explorer_filters_button").label == "Close Game Filters (3 active filters)"
    assert at.sidebar.expander(key="game_filters").proto.expanded
    assert at.session_state["games"] == games
    assert at.session_state["dashboard_game_colors"] == colors
    assert any("hidden by filters" in node.proto.body for node in at.sidebar.get("html"))
    at.sidebar.button(key="explorer_filters_button").click().run()
    assert not at.sidebar.expander(key="game_filters").proto.expanded
    assert at.sidebar.selectbox(key="f_genre").value == "Sports"
    assert at.sidebar.slider(key="f_year").value == (2015, 2023)


def test_compact_game_list_add_remove_and_clear():
    at = open_app()
    open_game_picker(at)
    games = [ELDEN, MARVEL, APEX, 2623190, *ALL_GAMES[1:]]
    observed_colors = {}
    for count, appid in enumerate(games, start=1):
        if count > 1:
            at.button(key=f"add_game_{appid}").click().run()
        assert_healthy(at)
        assert at.session_state["games"] == games[:count]
        assert any(f'data-games="{count}">Game Explorer</h2>' in node.proto.body
                   for node in at.sidebar.get("html"))
        options = game_options(at)
        assert at.session_state["game_picker"] == (count < 8)
        assert len(options) == (N_GAMES - count if count < 8 else 0)
        assert game_picker(at).disabled == (count == 8)
        if count in (1, 3, 5, 8):
            assert any(f"SELECTED · {count}/8" in node.proto.body for node in at.sidebar.get("html"))
            buttons = [b for b in at.sidebar.button if b.key.startswith("remove_game_")]
            assert [b.key for b in buttons] == [f"remove_game_{game}" for game in games[:count]]
            line_map = line_colors(chart_specs(at)[0])
            for button in buttons:
                name = button.label.removeprefix("Remove ")
                color = line_map[name]
                title = escape(name)
                assert any(f'title="{title}" style="--op-game-color:{color}">{title}</div>' in node.proto.body
                           for node in at.sidebar.get("html"))
                assert name not in options
                assert observed_colors.setdefault(name, color) == color

    at.button(key=f"remove_game_{MARVEL}").click().run()
    assert_healthy(at)
    assert at.session_state["games"] == [game for game in games if game != MARVEL]
    assert not game_picker(at).disabled
    open_game_picker(at)
    assert "Marvel Rivals" in game_options(at)
    remaining_colors = {name: color for name, color in observed_colors.items() if name != "Marvel Rivals"}
    assert line_colors(chart_specs(at)[0]) == remaining_colors

    at.session_state["view"] = "Data Story"
    at.run()
    at.session_state["view"] = "Interactive"
    at.run()
    assert line_colors(chart_specs(at)[0]) == remaining_colors

    open_game_picker(at)
    at.button(key="add_game_252950").click().run()
    assert line_colors(chart_specs(at)[0]) == {
        **remaining_colors, "Rocket League": observed_colors["Marvel Rivals"],
    }

    at.button(key="clear_games").click().run()
    assert_healthy(at)
    assert at.session_state["games"] == []
    assert at.button(key="clear_games").disabled
    assert any("SELECTED · 0/8" in node.proto.body for node in at.sidebar.get("html"))
    assert any("Pick a game in the sidebar" in item.value for item in at.info)
    assert not chart_payloads(at)
    open_game_picker(at)
    assert len(game_options(at)) == N_GAMES
    at.button(key=f"add_game_{MARVEL}").click().run()
    assert line_colors(chart_specs(at)[0]) == {"Marvel Rivals": PALETTE[0]}


def test_game_picker_retains_search_through_consecutive_selections():
    at = open_app()
    open_game_picker(at)
    at.text_input(key="game_query").set_value("fALLoUt").run()
    assert game_options(at) == ["Fallout 4", "Fallout 76", "Fallout: New Vegas"]

    for appid, name in [(377160, "Fallout 4"), (1151340, "Fallout 76"), (22380, "Fallout: New Vegas")]:
        at.button(key=f"add_game_{appid}").click().run()
        assert_healthy(at)
        assert at.session_state["game_picker"]
        assert at.text_input(key="game_query").value == "fALLoUt"
        assert name not in game_options(at)
        assert name in line_colors(chart_specs(at)[0])

    assert any(item.value == "No games match your search." for item in at.caption)

    at.session_state["view"] = "Data Story"
    at.run()
    at.session_state["view"] = "Interactive"
    at.run()
    open_game_picker(at)
    assert at.text_input(key="game_query").value == "fALLoUt"


def test_filters_take_non_matching_picked_games_off_the_chart():
    at = open_app()                                              # Elden Ring picked
    at.selectbox(key="f_genre").set_value("Sports").run()        # Elden Ring isn't Sports
    assert_healthy(at)
    assert at.session_state["games"] == [ELDEN]
    open_game_picker(at)
    assert game_options(at) == ["Rocket League"]
    assert not chart_payloads(at)
    sidebar = " ".join(node.proto.body for node in at.sidebar.get("html"))
    assert f'title="Elden Ring · Hidden by the current filters" style="--op-game-color:{PALETTE[0]}"' in sidebar
    assert 'aria-label="Hidden by the current filters"' in sidebar
    assert "0 shown · 1 hidden by filters" in sidebar
    assert f"1 of {N_GAMES} games match" in sidebar
    assert any("hidden by the current filters" in item.value for item in at.info)

    at.button(key="add_game_252950").click().run()
    assert_healthy(at)
    assert at.session_state["games"] == [ELDEN, 252950]
    visible = line_colors(chart_specs(at)[0])
    assert visible == {"Rocket League": PALETTE[1]}
    assert any("1 shown · 1 hidden by filters" in node.proto.body for node in at.sidebar.get("html"))
    assert not game_options(at)
    assert any(item.value == "No unselected games match the current filters." for item in at.caption)

    at.button(key="clear_filters").click().run()
    assert line_colors(chart_specs(at)[0]) == {"Elden Ring": PALETTE[0], **visible}
    assert not any("op-selected-visibility" in node.proto.body for node in at.sidebar.get("html"))
    at.button_group(key="layout").set_value("Side by side").run()
    at.selectbox(key="f_genre").set_value("Simulation").run()
    assert not chart_payloads(at)
    at.button(key="clear_filters").click().run()
    assert at.button_group(key="layout").value == "Side by side"
    assert len(chart_specs(at)) == 1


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
    open_game_picker(at)
    options = game_options(at)
    assert options == sorted(options, key=str.casefold)
    assert "Factorio" in options                  # "Both" counts as multiplayer too
    assert "Skyrim" not in " ".join(options)


def test_reset_and_individual_filter_removal_including_sliders():
    at = open_app()
    assert not any(button.key == "clear_filters" for button in at.sidebar.button)
    at.selectbox(key="f_mode").set_value("Single-player").run()
    at.selectbox(key="f_genre").set_value("RPG").run()
    at.slider(key="f_price").set_value((0, 0)).run()             # free games only
    at.slider(key="f_year").set_value((2020, 2022)).run()
    filters = at.sidebar.expander(key="game_filters")
    pills = {node.proto.body for node in filters.get("html") if 'class="op-range-value"' in node.proto.body}
    assert pills == {'<span class="op-range-value">$0–$0</span>',
                     '<span class="op-range-value">2020–2022</span>'}
    assert_healthy(at)
    assert at.selectbox(key="f_mode").value == "Single-player"
    assert at.selectbox(key="f_genre").value == "RPG"
    chips = at.button_group(key="chips")
    assert len(chips.options) == 4
    assert any(f"0 of {N_GAMES} games match" in node.proto.body for node in at.sidebar.get("html"))
    chips.set_value("f_price").run()
    assert at.slider(key="f_price").value == (0, 70)
    assert at.slider(key="f_year").value == (2020, 2022)
    assert len(at.button_group(key="chips").options) == 3
    reset = at.button(key="clear_filters")
    assert reset.label == "Reset filters"
    reset.click().run()
    assert_healthy(at)
    assert at.slider(key="f_price").value == (0, 70)
    assert at.slider(key="f_year").value[0] <= 2011
    assert at.selectbox(key="f_mode").value == "All game types"
    open_game_picker(at)
    assert len(game_options(at)) == N_GAMES - 1
    assert any('<span class="op-range-value">$0–$70</span>' == node.proto.body
               for node in at.sidebar.get("html"))
