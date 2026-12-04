"""With several games on one chart, clicking a game's line (or its stage bar)
brings it into focus and fades the others. (One game: lines aren't clickable.)"""
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
ELDEN, CYBERPUNK, WUKONG = 1245620, 1091500, 2358720


def chart(at: AppTest) -> dict:
    """The line chart's figure (drawn by the comparison component)."""
    node = at.get("bidi_component")[0]
    return json.loads(node.proto.json)["figure"]


def click(at: AppTest, target) -> None:
    """Send the chart's "focus" event, as a click in the browser would."""
    chart_id = at.get("bidi_component")[0].proto.id
    widgets = at._tree.get_widget_states()
    widgets.widgets.add(id=f"$$STREAMLIT_INTERNAL_KEY_{chart_id}__events",
                        json_trigger_value=json.dumps([{"event": "focus", "value": target}]))
    at._run(widgets)


def averages(fig: dict) -> dict:
    """7-day average lines by game name -> (width, opacity)."""
    return {t["name"]: (t["line"]["width"], t.get("opacity", 1)) for t in fig["data"]
            if t.get("mode") == "lines" and not t["name"].endswith("daily peak")}


def open_with(games: list[int]) -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.multiselect(key="games").set_value(games).run()
    return at


def test_one_game_lines_are_not_clickable():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    fig = chart(at)
    assert not any(t.get("customdata") for t in fig["data"])
    assert not json.loads(at.get("bidi_component")[0].proto.json)["clickable"]


def test_click_focuses_a_game_and_again_unfocuses():
    at = open_with([ELDEN, CYBERPUNK, WUKONG])
    assert set(averages(chart(at)).values()) == {(2.5, 1)}
    click(at, CYBERPUNK)
    looks = averages(chart(at))
    assert looks["Cyberpunk 2077"] == (3.5, 1)
    assert looks["Elden Ring"][1] < .5 and looks["Black Myth: Wukong"][1] < .5
    click(at, CYBERPUNK)                                      # same game again
    assert set(averages(chart(at)).values()) == {(2.5, 1)}
    assert not at.exception


def test_background_click_unfocuses():
    at = open_with([ELDEN, CYBERPUNK])
    click(at, ELDEN)
    assert at.session_state["focus"] == ELDEN
    click(at, "background")
    assert at.session_state["focus"] is None
    assert chart(at)["data"][0]["customdata"] == ["background"]   # catcher, behind the lines


def test_focus_cleared_when_that_game_is_removed():
    at = open_with([ELDEN, CYBERPUNK, WUKONG])
    click(at, CYBERPUNK)
    at.multiselect(key="games").set_value([ELDEN, WUKONG]).run()
    assert at.session_state["focus"] is None
    assert set(averages(chart(at)).values()) == {(2.5, 1)}


def test_players_axis_not_stretched_by_click_catcher():
    at = open_with([ELDEN, CYBERPUNK])
    at.button_group(key="units").set_value("Players").run()
    top = chart(at)["layout"]["yaxis"]["range"][1]
    data = pd.read_parquet(Path(APP_FILE).parent / "processed" / "launch_daily.parquet")
    peak = data.loc[data["appid"].isin([ELDEN, CYBERPUNK]), "players"].max()
    assert 1.0 < top / peak < 1.1                            # the higher peak + 5%


def test_clickable_lines_have_hit_points_every_quarter_day():
    at = open_with([ELDEN, CYBERPUNK])
    hits = [t for t in chart(at)["data"] if t.get("mode") == "markers"
            and len(t.get("customdata", [])) > 1]
    assert {h["customdata"][0] for h in hits} == {ELDEN, CYBERPUNK}
    assert all(len(h["customdata"]) > 600 for h in hits)     # ~4 per day over 180 days
