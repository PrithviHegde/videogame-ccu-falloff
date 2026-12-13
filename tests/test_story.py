"""Tests for the Data Story tab: caption layout, event preparation, the prose,
the files the team edits by hand, and the page itself.

stories.py, data/story_events.csv and data/steamcharts_monthly.csv are edited by
hand, so some of these only exist to fail a pull request early when an edit
can't be read.
"""
from dataclasses import replace
import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import narratives
import storyboard
from build_history_data import HISTORY_GAMES
from build_launch_data import GAMES
from stories import (
    EVENT_TYPES, HISTORY, HISTORY_COMPARE_SLIDE, MONTHLY, RANKING, RANKING_SLIDES, SOON, STORIES,
)

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = str(ROOT / "app.py")
EVENTS_CSV = ROOT / "data" / "story_events.csv"
PEAKS_CSV = ROOT / "data" / "peak_annotations.csv"
MONTHLY_CSV = ROOT / "data" / "steamcharts_monthly.csv"
HISTORY_FILE = ROOT / "processed" / "history.parquet"
LAUNCH_FILE = ROOT / "processed" / "launch_daily.parquet"


# ------------------------------ caption layout ------------------------------

def test_captions_far_apart_share_a_row():
    assert storyboard.caption_rows([0.1, 0.5, 0.9], ["One", "Two", "Three"]) == [0, 0, 0]


def test_close_captions_go_on_different_rows_and_never_overlap():
    fractions = [0.02, 0.20, 0.205, 0.21, 0.5, 0.505, 0.97]
    captions = ["Dawnguard expansion", "Dragonborn expansion", "Legendary Edition", "Paid mods backlash",
                "Short", "Also short", "Anniversary Edition"]
    rows = storyboard.caption_rows(fractions, captions, width_px=900, char_px=6.6, gap_px=10)
    assert rows[0] == 0 and len(set(rows[1:4])) == 3
    spans = {}
    for row, fraction, caption in zip(rows, fractions, captions):
        width, x = len(caption) * 6.6, fraction * 900
        anchor = storyboard.caption_anchor(fraction)       # edge captions grow inward
        start = x if anchor == "left" else x - width if anchor == "right" else x - width / 2
        spans.setdefault(row, []).append((start, start + width))
    for same_row in spans.values():
        same_row.sort()
        assert all(b[0] >= a[1] + 10 for a, b in zip(same_row, same_row[1:]))


# ----------------------------- event preparation -----------------------------

def monthly_history():
    dates = pd.date_range("2020-01-01", periods=12, freq="MS")
    return pd.DataFrame({"appid": 1, "game": "G", "date": dates,
                         "players": [100.0 * (i + 1) for i in range(12)], "granularity": "monthly"})


def test_prepare_events_keeps_events_inside_the_data_and_finds_the_curve_height():
    raw = pd.DataFrame({
        "appid": [1, 1, 1, 2], "date": ["2020-03-15", "2019-12-01", "2021-06-01", "2020-03-15"],
        "type": "Event", "title": ["in", "before", "after", "other game"], "caption": "c",
        "source": "https://example.com", "notes": "", "Looks Good?": ["Yes", "", "", ""],
    })
    out = storyboard.prepare_events(raw, monthly_history(), {"yes"})
    assert out["title"].tolist() == ["in"]
    assert out["reviewed"].tolist() == [True]
    assert out["y"].tolist() == [300.0]          # the March 2020 point


def test_prepare_events_with_no_file_is_empty_not_an_error():
    assert storyboard.prepare_events(pd.DataFrame(), monthly_history(), set()).empty
    assert storyboard.prepare_events(pd.DataFrame({"appid": []}), monthly_history(), set()).empty


# ----------------------------------- prose -----------------------------------

def test_prose_and_name_helpers():
    assert storyboard.prose("One.", "", "  ", "Two.") == "One.\n\nTwo."
    assert storyboard.join_names(["A"]) == "A"
    assert storyboard.join_names(["A", "B"]) == "A and B"
    assert storyboard.join_names(["A", "B", "C"]) == "A, B, and C"
    assert narratives.times(5.97, 1) == "6.0×" and narratives.times(1.6, 1) == "1.6×"
    assert narratives.times(47.4, 1) == "47×"


def test_resolve_writeup_supports_overrides_auto_token_and_hiding():
    assert storyboard.resolve_writeup("Auto text.", "launches", {}) == "Auto text."
    assert storyboard.resolve_writeup("Auto text.", "launches", {"launches": "Bespoke text."}) == "Bespoke text."
    assert (storyboard.resolve_writeup("Auto text.", "launches", {"launches": "{auto}\n\nMore detail."})
            == "Auto text.\n\nMore detail.")
    assert storyboard.resolve_writeup("Auto text.", "launches", {"launches": "   "}) == ""
    assert storyboard.resolve_writeup("Conclusion.", None, {"launches": "Ignored"}) == "Conclusion."


def test_run_turns_daily_rows_into_monthly_peaks():
    dates = pd.date_range("2022-01-30", periods=5)        # 2 days in Jan, 3 in Feb
    run = narratives.Run(pd.DataFrame({"date": dates, "players": [5.0, 9.0, 4.0, 7.0, 6.0]}))
    assert run.get("2022-01") == 9.0 and run.get("2022-02") == 7.0 and run.get("2022-03") is None
    assert run.top()[0] == 9.0 and run.low()[0] == 7.0


@pytest.fixture(scope="module")
def history():
    return pd.read_parquet(HISTORY_FILE)


def test_every_deep_dive_has_a_short_summary_and_trend_points(history):
    for appid, game in history.groupby("appid"):
        w = narratives.write(appid, game["game"].iloc[0], narratives.Run(game))
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z*])", w.summary.strip())
        assert 2 <= len(sentences) <= 4, "'In short' is a few sentences"
        assert len(w.summary) <= 480
        assert 2 <= len(w.trend) <= 4
        assert all(len(t) <= 420 for t in w.trend), "each trend point is a sentence or two"
        text = " ".join([w.summary, *w.trend])
        assert "None" not in text and "nan" not in text


def test_key_moment_lines_match_the_peak_flag_format():
    run = narratives.Run(monthly_history())          # 100, 200, ... 1,200 players, Jan-Dec 2020

    def event(date: str):
        row = pd.DataFrame([{"date": pd.Timestamp(date), "caption": "Big update",
                             "reason": "Added things.", "source": "https://example.com"}])
        return next(row.itertuples())

    assert (narratives.moment(run, event("2020-03-05")) == "**⚑ Big update** (Mar 5, 2020 · "
            "Mar peak **300**, +50% vs. Feb): Added things. [source](https://example.com)")
    # Late in a month the next month counts; with no month before, there's no change.
    assert "Apr peak **400**, 2.0× vs. Feb" in narratives.moment(run, event("2020-03-25"))
    assert "(Jan 10, 2020 · Jan peak **100**)" in narratives.moment(run, event("2020-01-10"))


def test_writers_leave_out_sentences_they_have_no_numbers_for():
    sparse = pd.DataFrame({"date": pd.to_datetime(["2020-12-01", "2021-01-01"]), "players": [900.0, 800.0]})
    for appid in narratives.WRITERS:
        narratives.write(appid, "Game", narratives.Run(sparse))      # must not raise
    assert narratives.write(999, "Other", narratives.Run(sparse))    # unknown games get a generic paragraph


def test_comparison_names_the_best_and_worst_holder(history):
    runs = {g["game"].iloc[0]: narratives.Run(g) for _, g in history.groupby("appid")}
    w = narratives.compare(runs)
    assert "has held up the most" in w.summary and "the least" in w.summary
    assert len(w.trend) == len(runs)


# ------------------------------ hand-edited files ------------------------------

def test_stories_use_known_games():
    for story in STORIES:
        known = HISTORY_GAMES if story.kind == HISTORY else GAMES
        unknown = set(story.games) - set(known)
        assert not unknown, f"{story.id}: AppIDs {unknown} are not in the build script's game list"
        assert story.kind in (RANKING, HISTORY, MONTHLY, SOON)
        valid_keys = (set(RANKING_SLIDES) if story.kind == RANKING
                      else (set(story.games) | {HISTORY_COMPARE_SLIDE}) if story.kind == HISTORY
                      else set())
        bad_keys = set(story.writeups) - valid_keys
        assert not bad_keys, f"{story.id}: invalid writeups keys {bad_keys} (valid: {valid_keys})"
    assert len({s.id for s in STORIES}) == len(STORIES)


def test_history_data_matches_the_game_list(history):
    assert set(history["appid"]) == set(HISTORY_GAMES), "rerun build_history_data.py"
    assert set(history["granularity"]) <= {"daily", "monthly"}
    assert (history["players"] > 0).all()
    assert not history.duplicated(["appid", "date"]).any()


def test_steamcharts_table_is_clean():
    table = pd.read_csv(MONTHLY_CSV)
    assert list(table.columns) == ["appid", "month", "avg_players", "peak_players"]
    assert not table.duplicated(["appid", "month"]).any()
    assert pd.to_datetime(table["month"], format="%Y-%m", errors="coerce").notna().all()
    assert (table["peak_players"] >= table["avg_players"]).all()


@pytest.fixture(scope="module")
def events():
    return pd.read_csv(EVENTS_CSV)


def test_event_rows_are_readable(events):
    parsed = pd.to_datetime(events["date"], format="%Y-%m-%d", errors="coerce")
    assert not parsed.isna().any(), f"date must look like 2022-02-24:\n{events[parsed.isna()]}"
    bad_type = events.loc[~events["type"].isin(EVENT_TYPES), ["title", "type"]]
    assert bad_type.empty, f"type must be one of {EVENT_TYPES}:\n{bad_type}"
    assert events["source"].astype(str).str.startswith("http").all(), "every event needs a source URL"
    assert set(events["appid"]) <= set(HISTORY_GAMES), "event for a game that isn't in HISTORY_GAMES"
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


def test_event_reasons_fit_the_hover_box(app, events):
    from textwrap import wrap
    assert events["reason"].notna().all(), "every event flag needs a reason"
    long = [r for r in events["reason"].astype(str)
            if len(wrap(r, width=app.FLAG_REASON_WIDTH)) > app.FLAG_REASON_LINES]
    assert not long, f"reasons must fit in {app.FLAG_REASON_LINES} lines of the hover box:\n" + "\n".join(long)


def test_captions_are_short_labels(events):
    words = events["caption"].astype(str).str.split().str.len()
    bad = events.loc[~words.between(1, 4), "caption"]
    assert bad.empty, f"captions are 1-4 words, since they sit above the chart lines:\n{bad}"


def test_events_leave_out_minor_patches(events):
    # A version number like 1.5 means a patch; a price like $4.99 does not.
    patchy = events["title"].astype(str).str.contains(r"\b(patch|hotfix)\b|(?<![$\d.])\d+\.\d+", case=False)
    assert not patchy.any(), f"minor patches stay off the charts:\n{events.loc[patchy, 'title']}"


# --------------------------------- the page ---------------------------------

def story_tab() -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=180)
    at.session_state["view"] = "Data Story"
    return at.run()


def assert_healthy(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def page_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def story_figures(at: AppTest) -> list[dict]:
    return [
        json.loads(node.proto.json)["figure"] if node.type == "bidi_component"
        else json.loads(node.proto.spec)
        for node in at if node.type in ("bidi_component", "plotly_chart")
    ]


def test_dashboard_is_still_the_first_tab():
    at = AppTest.from_file(APP_FILE, default_timeout=180).run()
    assert_healthy(at)
    assert [t.label for t in at.tabs] == ["Interactive", "Data Story"]
    assert any('class="op-hero"' in node.value for node in at.tabs[0].markdown)
    assert not at.tabs[1].children
    assert any(node.proto.popover.label == "Add games" for node in at.sidebar.get("popover"))
    assert {group.key for group in at.button_group} == {"units", "axis", "curve"}


def test_story_tab_shows_a_story_and_hides_the_dashboard():
    at = story_tab()
    assert_healthy(at)
    assert [group.key for group in at.button_group] == ["story"]
    assert at.button_group(key="story").value == STORIES[0].id
    assert not at.tabs[0].children
    assert any('class="op-name"' in node.value for node in at.tabs[1].markdown)
    assert not at.sidebar.children


def test_every_story_renders_with_its_expected_writeups():
    at = story_tab()
    assert [story.id for story in STORIES] == [
        "singleplayer", "multiplayer_longevity", "peaks", "friendslop", "free",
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
        text = page_text(at)
        if story.kind == RANKING:
            assert sections(at)
            assert "had the biggest crowd" in text
            assert "The lines show each game's 7-day average" not in text
            assert "**⚑ " not in text
            assert not re.search(r"^\s*[-*] ", text, re.M), "ranking writeups have no bullet lists"
        elif story.kind == HISTORY:
            assert text.count("**In short:**") == len(story.games) + 1
            if story.concise_writeups:
                assert "**Key moments**" not in text
            else:
                assert text.count("**Key moments**") == len(story.games)


def test_story_navigation_keeps_selection_on_rerun_and_tab_switch():
    at = story_tab()
    at.button_group(key="story").set_value("multiplayer_longevity").run()
    at.run()
    assert_healthy(at)
    assert at.button_group(key="story").value == "multiplayer_longevity"
    assert any('class="op-name">Beyond the Peak</div>' in node.value for node in at.markdown)
    assert "The Long-Term Journey of Multiplayer Games" in page_text(at)
    at.button_group(key="mp_relative_threshold").set_value(75).run()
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
    assert at.button_group(key="mp_relative_threshold").value == 75


@pytest.mark.parametrize(("previous_id", "current_id", "title"), [
    ("multiplayer", "multiplayer_longevity", "Beyond the Peak"),
    ("updates", "peaks", "Peaks and falloffs: five long stories"),
])
def test_old_story_selection_opens_its_replacement(previous_id, current_id, title):
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.query_params["view"] = "Data Story"
    at.session_state["story"] = previous_id
    at.run()
    assert_healthy(at)
    assert at.button_group(key="story").value == current_id
    assert any(f'class="op-name">{title}' in node.value for node in at.markdown)


def sections(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown if 'class="op-section"' in m.value]


def test_story_is_one_article_with_every_section():
    at = story_tab()                                          # Story 1
    assert len(sections(at)) >= 3                             # all sections on one page
    assert not [b for b in at.button if b.key.startswith(("next_", "prev_"))]   # no pager


def test_deep_dive_has_a_section_per_game_plus_a_comparison():
    at = story_tab()
    at.button_group(key="story").set_value("peaks").run()
    assert_healthy(at)
    story = next(s for s in STORIES if s.id == "peaks")
    assert len(sections(at)) == len(story.games) + 1


def test_deep_dive_marks_events_as_flags_with_no_draft_warning(events):
    at = story_tab()
    at.button_group(key="story").set_value("peaks").run()
    assert_healthy(at)
    assert not [c for c in at.caption if "drafts" in c.value]
    story = next(s for s in STORIES if s.id == "peaks")
    lines = page_text(at).count("- **⚑ ")                      # Story 3 keeps its Key moments list by default
    assert lines == int(events["appid"].isin(story.games).sum())
    badges = [a for fig in story_figures(at) for a in fig["layout"].get("annotations", [])
              if a.get("text", "").startswith("<b>⚑ ")]
    assert len(badges) == int(events["appid"].isin(story.games).sum())
    assert all(a.get("hovertext") for a in badges)


def test_flag_chart_has_a_badge_per_event_and_room_above_the_curve(app, history, events):
    appid = 1151340
    ev = storyboard.prepare_events(events, history[history["appid"].eq(appid)], set())
    c = storyboard.HCtx(app, history, [appid], {appid: "Fallout 76"}, {appid: "#1a9fff"}, ev, frozenset())
    peak = history.loc[history["appid"].eq(appid), "players"].max()
    for log in (False, True):
        fig = storyboard.history_figure(c, appid, log)
        badges = [a for a in fig.layout.annotations if a.text.startswith("<b>⚑ ")]
        assert len(badges) == len(ev)
        assert fig.layout.yaxis.range[1] > (math.log10(peak) if log else peak)


def test_log_scale_switch_works_on_a_deep_dive_section():
    at = story_tab()
    at.button_group(key="story").set_value("peaks").run()
    assert at.button_group(key="scale_275850").value == "Log"          # No Man's Sky opens on log
    assert at.button_group(key="scale_72850").value == "Linear"
    at.button_group(key="scale_275850").set_value("Linear").run()
    assert_healthy(at)


def test_stories_say_which_games_are_still_missing():
    launch = set(pd.read_parquet(LAUNCH_FILE, columns=["appid"])["appid"])
    history = set(pd.read_parquet(HISTORY_FILE, columns=["appid"])["appid"])
    at = story_tab()
    for story in (s for s in STORIES if s.kind != SOON):
        at.button_group(key="story").set_value(story.id).run()
        have = history if story.kind == HISTORY else launch
        missing = [n for a, n in story.games.items() if a not in have]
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


def test_story_shows_peak_flag_tooltips_without_below_chart_text():
    at = story_tab()
    at.button_group(key="story").set_value("free").run()
    assert_healthy(at)
    md = " ".join(m.value for m in at.markdown)
    assert "Lost Ark" in md                                    # concise chart takeaway remains
    assert "⚑ Marvel Rivals — Season 1" not in md              # peak marker lines stay out of writeups
    assert "⚑ Marvel Rivals — Season 2" not in md
    annotations = [a for fig in story_figures(at) for a in fig["layout"].get("annotations", [])]
    assert any(a.get("text") == "<b>⚑ Season 1</b>" and "Marvel Rivals · ⚑ Season 1" in a.get("hovertext", "")
               for a in annotations)
    assert any(a.get("text") == "<b>⚑ Season 2</b>" and "Marvel Rivals · ⚑ Season 2" in a.get("hovertext", "")
               for a in annotations)


def test_history_concise_opt_in_and_bespoke_writeup_overrides(monkeypatch, events):
    patched = [
        replace(
            s,
            writeups={
                "launches": "Custom launch narrative for our group.",
                "falloff": "{auto}\n\nExtra bespoke commentary on falloff.",
                "settled": "",
            },
        ) if s.id == "singleplayer"
        else replace(s, concise_writeups=True) if s.id == "peaks"
        else s
        for s in STORIES
    ]
    monkeypatch.setattr(storyboard, "STORIES", patched)

    at = story_tab()                                           # Story 1 with bespoke overrides
    assert_healthy(at)
    sp_text = page_text(at)
    assert "Custom launch narrative for our group." in sp_text
    assert "had the biggest crowd" not in sp_text              # launches auto text replaced
    assert "The steepest falloff belongs to" in sp_text        # {auto} kept on falloff
    assert "Extra bespoke commentary on falloff." in sp_text
    assert "settling at" not in sp_text                        # settled box hidden via ""

    at.button_group(key="story").set_value("peaks").run()      # Story 3 with concise_writeups=True
    assert_healthy(at)
    peaks_story = next(s for s in patched if s.id == "peaks")
    peaks_text = page_text(at)
    assert peaks_text.count("**In short:**") == len(peaks_story.games) + 1
    assert "**Key moments**" not in peaks_text
    assert "- **⚑ " not in peaks_text
    badges = [a for fig in story_figures(at) for a in fig["layout"].get("annotations", [])
              if a.get("text", "").startswith("<b>⚑ ")]
    assert len(badges) == int(events["appid"].isin(peaks_story.games).sum())


def test_story_conclusion_renders_only_when_configured():
    at = story_tab()                                  # Story 1: no conclusion configured
    assert not any(">Conclusion</div>" in s for s in sections(at))
    assert len(sections(at)) == 5

    at.button_group(key="story").set_value("free").run()   # Story 5: conclusion configured
    assert_healthy(at)
    free_sections = sections(at)
    assert len(free_sections) == 6
    assert ">Conclusion</div>" in free_sections[-1]
    assert "Free entry opens the door to massive crowds" in page_text(at)


def test_clicking_a_game_on_a_story_chart_focuses_it():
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
