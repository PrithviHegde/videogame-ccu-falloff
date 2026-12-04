"""With several games on one chart, clicking a game's line brings it into focus
and fades the others. (One game: lines aren't clickable.)"""
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
ELDEN, CYBERPUNK, WUKONG = 1245620, 1091500, 2358720


def chart(at: AppTest) -> dict:
    """The line chart's figure, as Plotly JSON."""
    return json.loads(next(iter(at.get("plotly_chart"))).proto.spec)


def lines(fig: dict) -> dict:
    """Clickable line traces by AppID -> (width, opacity)."""
    return {t["customdata"][0]: (t["line"]["width"], t.get("opacity", 1))
            for t in fig["data"]
            if t.get("mode") == "lines" and len(t.get("customdata", [])) > 1}


def open_with(games: list[int]) -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.multiselect(key="games").set_value(games).run()
    return at


def test_one_game_lines_are_not_clickable():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    assert lines(chart(at)) == {}
    assert not any(t.get("customdata") == ["background"] for t in chart(at)["data"])


def test_several_games_focus_one():
    at = open_with([ELDEN, CYBERPUNK, WUKONG])
    assert {w for w, _ in lines(chart(at)).values()} == {2.5}
    assert chart(at)["data"][0]["customdata"] == ["background"]   # click catcher, behind the lines
    at.session_state["focus"] = CYBERPUNK
    at.run()
    looks = lines(chart(at))
    assert looks[CYBERPUNK] == (3.5, 1)
    assert looks[ELDEN][1] < .5 and looks[WUKONG][1] < .5
    assert not at.exception


def test_focus_cleared_when_that_game_is_removed():
    at = open_with([ELDEN, CYBERPUNK, WUKONG])
    at.session_state["focus"] = CYBERPUNK
    at.run()
    at.multiselect(key="games").set_value([ELDEN, WUKONG]).run()
    assert at.session_state["focus"] is None
    assert {w for w, _ in lines(chart(at)).values()} == {2.5}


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
