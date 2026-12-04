"""Clicking a line: one game swaps its daily and 7-day lines; several games
bring the clicked game into focus and fade the others."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
ELDEN, CYBERPUNK, WUKONG = 1245620, 1091500, 2358720


def chart(at: AppTest):
    """The line chart's figure, as Plotly JSON."""
    return json.loads(next(e for e in at.get("plotly_chart")).proto.spec)


def lines(fig: dict) -> dict:
    """Line traces by customdata tag -> (width, opacity)."""
    return {t["customdata"][0]: (t["line"]["width"], t.get("opacity", 1))
            for t in fig["data"] if t.get("customdata") and len(t["customdata"]) > 1}


def test_one_game_daily_line_comes_to_front():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    assert lines(chart(at)) == {"daily": (1, .35), "average": (2.5, 1)}
    at.session_state["front"] = "daily"
    at.run()
    assert lines(chart(at)) == {"daily": (2.5, 1), "average": (1, .35)}
    assert chart(at)["data"][-1]["customdata"][0] == "daily"     # drawn on top


def test_several_games_focus_one():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.multiselect(key="games").set_value([ELDEN, CYBERPUNK, WUKONG]).run()
    assert {w for w, _ in lines(chart(at)).values()} == {2.5}
    at.session_state["focus"] = CYBERPUNK
    at.run()
    looks = lines(chart(at))
    assert looks[CYBERPUNK] == (3.5, 1)
    assert looks[ELDEN][1] < .5 and looks[WUKONG][1] < .5
    assert not at.exception


def test_focus_cleared_when_that_game_is_removed():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.multiselect(key="games").set_value([ELDEN, CYBERPUNK, WUKONG]).run()
    at.session_state["focus"] = CYBERPUNK
    at.run()
    at.multiselect(key="games").set_value([ELDEN, WUKONG]).run()
    assert at.session_state["focus"] is None
    assert {w for w, _ in lines(chart(at)).values()} == {2.5}
