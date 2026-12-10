"""With several games on one chart, clicking a game's line (or its stage bar)
brings it into focus and fades the others. (One game: lines aren't clickable.)"""
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from conftest import send_chart_event

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
ELDEN, CYBERPUNK, WUKONG = 1245620, 1091500, 2358720


def chart(at: AppTest) -> dict:
    """The line chart's figure (drawn by the comparison component)."""
    return json.loads(at.get("bidi_component")[0].proto.json)["figure"]


def averages(at: AppTest) -> dict:
    """7-day average lines by game name -> (width, opacity)."""
    return {t["name"]: (t["line"]["width"], t.get("opacity", 1)) for t in chart(at)["data"]
            if t.get("mode") == "lines" and not t["name"].endswith("daily peak")}


def open_with(games: list[int]) -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.session_state["games"] = games
    at.run()
    return at


def test_one_game_lines_are_not_clickable():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    assert not json.loads(at.get("bidi_component")[0].proto.json)["clickable"]


def test_stage_bar_click_uses_the_same_focus_as_the_line_chart():
    at = open_with([WUKONG, CYBERPUNK, ELDEN])
    send_chart_event(at, "focus", CYBERPUNK, chart_index=1)
    assert at.session_state["focus"] == CYBERPUNK
    looks = averages(at)
    assert looks["Cyberpunk 2077"][0] > looks["Elden Ring"][0]
    assert looks["Black Myth: Wukong"][1] < 1

    send_chart_event(at, "focus", CYBERPUNK)
    assert at.session_state["focus"] is None
    assert len(set(averages(at).values())) == 1


def test_click_a_game_to_focus_it_and_click_again_or_elsewhere_to_undo():
    at = open_with([ELDEN, CYBERPUNK, WUKONG])
    everyone_equal = set(averages(at).values())
    assert len(everyone_equal) == 1

    send_chart_event(at, "focus", CYBERPUNK)
    looks = averages(at)
    assert looks["Cyberpunk 2077"][0] > looks["Elden Ring"][0]          # bolder
    assert looks["Elden Ring"][1] < 1 and looks["Black Myth: Wukong"][1] < 1   # others fade

    send_chart_event(at, "focus", CYBERPUNK)                            # same game again
    assert set(averages(at).values()) == everyone_equal

    send_chart_event(at, "focus", ELDEN)
    send_chart_event(at, "focus", "background")                         # empty space
    assert set(averages(at).values()) == everyone_equal
    assert not at.exception


def test_focus_cleared_when_that_game_is_removed():
    at = open_with([ELDEN, CYBERPUNK, WUKONG])
    send_chart_event(at, "focus", CYBERPUNK)
    at.button(key=f"remove_game_{CYBERPUNK}").click().run()
    assert at.session_state["focus"] is None
    assert len(set(averages(at).values())) == 1


def test_players_axis_not_stretched_by_click_catcher():
    # The invisible background that catches clicks must not raise the y axis.
    at = open_with([ELDEN, CYBERPUNK])
    at.button_group(key="units").set_value("Players").run()
    top = chart(at)["layout"]["yaxis"]["range"][1]
    data = pd.read_parquet(Path(APP_FILE).parent / "processed" / "launch_daily.parquet")
    peak = data.loc[data["appid"].isin([ELDEN, CYBERPUNK]), "players"].max()
    assert 1.0 < top / peak < 1.1                                       # the higher peak + 5%
