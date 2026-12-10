"""Tests for the Data Story tab: event math, the editable files, and the page.

stories.py and data/story_events.csv are edited by hand, so some of these only
exist to fail a pull request early when an edit can't be read.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import storyboard
from build_launch_data import GAMES
from stories import EVENT_TYPES, EVENTS, MONTHLY, RANKING, SOON, STORIES

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = str(ROOT / "app.py")
EVENTS_CSV = ROOT / "data" / "story_events.csv"
PEAKS_CSV = ROOT / "data" / "peak_annotations.csv"


# ---------------------------- event math and text ----------------------------

def players(values):
    return pd.Series(values, index=range(len(values)), dtype=float)


def test_event_effect_compares_week_before_with_week_from_the_event():
    series = players([100] * 10 + [150] * 10)
    before, after, change = storyboard.event_effect(series, 10)
    assert (before, after, round(change)) == (100, 150, 50)


def test_event_effect_needs_data_on_both_sides():
    assert storyboard.event_effect(players([100] * 20), 2) is None        # too close to launch
    assert storyboard.event_effect(players([100] * 20), 18) is None       # too close to the end
    gaps = players([100] * 5 + [np.nan] * 7 + [100] * 8)
    assert storyboard.event_effect(gaps, 12) is None                      # a week with no data


def test_prepare_events_keeps_only_events_inside_the_window():
    days = pd.date_range("2022-01-01", periods=30)
    data = pd.DataFrame({"appid": 1, "day": range(30), "date": days, "players": 100.0})
    raw = pd.DataFrame({
        "appid": [1, 1, 1, 2], "date": ["2022-01-15", "2021-12-01", "2022-03-01", "2022-01-15"],
        "type": "Update", "title": ["in", "before", "after", "other game"],
        "source": "https://example.com", "notes": "", "Looks Good?": ["Yes", "", "", ""],
    })
    out = storyboard.prepare_events(raw, data, {"yes"})
    assert out["title"].tolist() == ["in"]
    assert out["day"].tolist() == [14]
    assert out["reviewed"].tolist() == [True]
    assert out["change_pct"].iloc[0] == 0


def test_prepare_events_with_no_file_is_empty_not_an_error():
    data = pd.DataFrame({"appid": [1], "day": [0], "date": [pd.Timestamp("2022-01-01")],
                         "players": [1.0]})
    assert storyboard.prepare_events(pd.DataFrame(), data, set()).empty


def test_join_names_and_event_notes():
    assert storyboard.join_names(["A"]) == "A"
    assert storyboard.join_names(["A", "B"]) == "A and B"
    assert storyboard.join_names(["A", "B", "C"]) == "A, B, and C"
    assert storyboard.event_note("DRAFT: PlayStation only") == " *PlayStation only*"
    assert storyboard.event_note("DRAFT") == ""
    assert storyboard.event_note(np.nan) == ""


# ------------------------------ hand-edited files ------------------------------

def test_stories_use_known_games():
    unknown = {a for s in STORIES for a in s.games} - set(GAMES)
    assert not unknown, f"stories.py lists AppIDs missing from GAMES in build_launch_data.py: {unknown}"
    assert len({s.id for s in STORIES}) == len(STORIES)
    assert all(s.kind in (RANKING, EVENTS, MONTHLY, SOON) for s in STORIES)


@pytest.fixture(scope="module")
def events():
    return pd.read_csv(EVENTS_CSV)


def test_event_rows_are_readable(events):
    parsed = pd.to_datetime(events["date"], format="%Y-%m-%d", errors="coerce")
    assert not parsed.isna().any(), f"date must look like 2022-02-24:\n{events[parsed.isna()]}"
    bad_type = events.loc[~events["type"].isin(EVENT_TYPES), ["title", "type"]]
    assert bad_type.empty, f"type must be one of {EVENT_TYPES}:\n{bad_type}"
    assert events["title"].notna().all() and events["title"].str.strip().ne("").all()
    assert events["source"].astype(str).str.startswith("http").all(), "every event needs a source URL"
    assert set(events["appid"]) <= set(GAMES), "event for a game that isn't in build_launch_data.GAMES"
    assert not events.duplicated(["appid", "date", "title"]).any()


def test_peak_annotation_rows_are_readable(app):
    peaks = pd.read_csv(PEAKS_CSV)
    assert "isHumanVerified" in peaks.columns, "peak_annotations.csv must include isHumanVerified"
    assert "Looks Good?" not in peaks.columns
    if peaks.empty:
        return
    assert set(peaks["appid"]) <= set(GAMES), "peak flag for a game missing from build_launch_data.GAMES"
    assert peaks["label"].notna().all() and peaks["label"].astype(str).str.strip().ne("").all()
    dates = peaks["date"].map(app.parse_peak_date)
    days = pd.to_numeric(peaks["day"], errors="coerce")
    has_when = dates.notna() | days.between(0, 179)
    assert has_when.all(), f"each peak row needs a valid date or day (0-179):\n{peaks[~has_when]}"
    from textwrap import wrap
    long = [r for r in peaks["reason"].dropna().astype(str)
            if len(wrap(r, width=app.FLAG_REASON_WIDTH)) > app.FLAG_REASON_LINES]
    assert not long, (f"reasons must fit in {app.FLAG_REASON_LINES} lines of the hover box "
                      f"(about {app.FLAG_REASON_WIDTH * app.FLAG_REASON_LINES - 10} characters):\n"
                      + "\n".join(long))
    src = peaks["source"].dropna().astype(str).str.strip()
    src = src[src.ne("")]
    assert src.str.startswith("http").all(), "non-empty source must be an http(s) URL"


# --------------------------------- the page ---------------------------------

def story_tab() -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.session_state["view"] = "Data Story"
    return at.run()


def assert_healthy(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_dashboard_is_still_the_first_tab():
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    assert_healthy(at)
    assert [t.label for t in at.tabs] == ["Interactive", "Data Story"]
    assert any(node.proto.popover.label == "Select games" for node in at.sidebar.get("popover"))
    assert {group.key for group in at.button_group} == {"units", "axis", "curve"}


def test_story_tab_shows_a_story_and_hides_the_dashboard():
    at = story_tab()
    assert_healthy(at)
    assert [group.key for group in at.button_group] == ["story"]
    assert at.button_group(key="story").value == STORIES[0].id
    assert not at.sidebar.children
    assert "What you're looking at:" in " ".join(m.value for m in at.markdown)


def test_every_story_renders():
    at = story_tab()
    assert [story.id for story in STORIES] == [
        "singleplayer", "multiplayer_longevity", "updates", "friendslop", "free",
    ]
    assert at.button_group(key="story").options == [
        "Singleplayer Top 5",
        "Multiplayer Longevity",
        "Peaks + Falloffs",
        "Friendslop",
        "Free Games Falloff",
    ]
    for story in STORIES:
        at.button_group(key="story").set_value(story.id).run()
        assert_healthy(at)
        assert at.button_group(key="story").value == story.id


def test_story_navigation_keeps_selection_on_rerun_and_tab_switch():
    at = story_tab()
    at.button_group(key="story").set_value("multiplayer_longevity").run()
    at.run()
    assert_healthy(at)
    assert at.button_group(key="story").value == "multiplayer_longevity"
    assert any('class="op-name">What Makes Multiplayer Games Last?' in node.value for node in at.markdown)
    at.query_params["view"] = "Interactive"
    at.session_state["view"] = "Interactive"
    at.run()
    assert_healthy(at)
    assert "story" not in {group.key for group in at.button_group}
    at.query_params["view"] = "Data Story"
    at.session_state["view"] = "Data Story"
    at.run()
    assert_healthy(at)
    assert at.button_group(key="story").value == "multiplayer_longevity"


def test_old_multiplayer_selection_opens_its_replacement():
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.query_params["view"] = "Data Story"
    at.session_state["story"] = "multiplayer"
    at.run()
    assert_healthy(at)
    assert at.button_group(key="story").value == "multiplayer_longevity"
    assert any('class="op-name">What Makes Multiplayer Games Last?' in node.value for node in at.markdown)


def test_story_is_one_article_with_every_section():
    at = story_tab()                                          # Story 1
    sections = [m.value for m in at.markdown if 'class="op-section"' in m.value]
    assert len(sections) >= 3                                 # all sections on one page
    writeups = [m.value for m in at.markdown if "What you're looking at:" in m.value]
    assert len(writeups) == len(sections)                     # each with its writeup
    assert not [b for b in at.button if b.key.startswith(("next_", "prev_"))]   # no pager


def test_stories_say_which_games_are_still_missing():
    at = story_tab()
    in_data = set(pd.read_parquet(ROOT / "processed" / "launch_daily.parquet", columns=["appid"])["appid"])
    for story in (s for s in STORIES if s.kind == RANKING):
        at.button_group(key="story").set_value(story.id).run()
        missing = [n for a, n in story.games.items() if a not in in_data]
        warnings = " ".join(w.value for w in at.warning)
        assert all(n in warnings for n in missing)
        assert bool(missing) == bool(at.warning)


def test_placeholder_story_has_no_pages():
    placeholders = [story for story in STORIES if story.kind == SOON]
    if not placeholders:
        pytest.skip("no placeholder stories right now")
    at = story_tab()
    at.button_group(key="story").set_value(placeholders[0].id).run()
    assert_healthy(at)
    assert at.info
    assert not [m for m in at.markdown if 'class="op-section"' in m.value]


def test_story_shows_peak_flag_highlights():
    at = story_tab()
    at.button_group(key="story").set_value("free").run()
    assert_healthy(at)
    md = " ".join(m.value for m in at.markdown)
    assert "⚑ Marvel Rivals — Season 1" in md
    assert "⚑ Marvel Rivals — Season 2" in md


def test_clicking_a_game_on_a_story_chart_focuses_it():
    import json

    from conftest import send_chart_event

    at = story_tab()                                  # Story 1, page 1: several games
    send_chart_event(at, "focus", 1091500)            # a click on Cyberpunk 2077's line or name
    assert_healthy(at)
    fig = json.loads(at.get("bidi_component")[0].proto.json)["figure"]
    widths = {t["name"]: t["line"]["width"] for t in fig["data"] if t.get("mode") == "lines"}
    assert widths["Cyberpunk 2077"] > max(w for n, w in widths.items() if n != "Cyberpunk 2077")
    send_chart_event(at, "focus", "background")       # a click on empty space
    fig = json.loads(at.get("bidi_component")[0].proto.json)["figure"]
    assert len({t["line"]["width"] for t in fig["data"] if t.get("mode") == "lines"}) == 1
