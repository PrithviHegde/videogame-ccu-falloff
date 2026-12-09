"""Unit tests for the data logic, on tiny hand-made tables.

Each test builds a few rows where the right answer is obvious, then checks
that the function returns it.
"""
import importlib.util
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def build():
    spec = importlib.util.spec_from_file_location("build_launch_data", ROOT / "build_launch_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def daily(values, start="2024-01-01"):
    return pd.Series([float(v) for v in values],
                     index=pd.date_range(start, periods=len(values), freq="D"))


# ------------------------ read_steamdb_export ------------------------

def test_read_export_parses_commas_and_takes_daily_max(build, tmp_path):
    f = tmp_path / "steamdb_chart_1.csv"
    f.write_text(
        '﻿"DateTime","Players","Average Players"\n'
        '"2024-01-01 00:00:00","1,500",\n'
        '"2024-01-02 00:00:00",900,\n'
        '"2024-01-03 00:00:00",,\n'           # blank: dropped, not zero
        '"2024-01-04 00:10:00",100,90\n'      # 10-minute rows: keep the day's max
        '"2024-01-04 00:20:00",300,90\n',
        encoding="utf-8",
    )
    s = build.read_steamdb_export(f)
    assert s.to_dict() == {
        pd.Timestamp("2024-01-01"): 1500.0,
        pd.Timestamp("2024-01-02"): 900.0,
        pd.Timestamp("2024-01-04"): 300.0,
    }


def test_read_export_rejects_wrong_columns(build, tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        build.read_steamdb_export(f)


# ---------------------------- launch_day ----------------------------

def test_launch_day_is_the_release_date(build):
    s = daily([3, 900, 1000, 800], start="2024-01-01")
    assert build.launch_day(s, "2024-01-02") == pd.Timestamp("2024-01-02")


def test_launch_day_keeps_release_date_even_if_small(build):
    # A small launch (like Hollow Knight) still starts on its release date.
    s = daily([0, 40, 60, 90, 80], start="2024-01-01")
    assert build.launch_day(s, "2024-01-02") == pd.Timestamp("2024-01-02")


def test_launch_day_moves_to_next_day_when_release_date_is_empty(build):
    # Unlocked after midnight UTC: nothing recorded on the official date.
    s = daily([900, 1000, 800], start="2024-01-03")
    assert build.launch_day(s, "2024-01-02") == pd.Timestamp("2024-01-03")


def test_launch_day_moves_to_next_day_when_release_date_is_near_zero(build):
    # Like Fallout 4: a few early unlocks on the official date, launch the next day.
    s = daily([14, 450, 470, 430], start="2024-01-02")
    assert build.launch_day(s, "2024-01-02") == pd.Timestamp("2024-01-03")


# --------------------------- launch_window ---------------------------

def test_launch_window_starts_at_release_and_keeps_gaps(build):
    s = daily([1, 500, 400, 300, 200, 100])
    s = s.drop(pd.Timestamp("2024-01-05"))     # one missing day after launch
    w = build.launch_window(s, "2024-01-02", days=5)
    assert w["day"].tolist() == [0, 1, 2, 3, 4]
    assert w["date"].iloc[0] == pd.Timestamp("2024-01-02")
    assert np.isnan(w["players"].iloc[3])      # not filled in
    assert w["players"].iloc[4] == 100


# ---------------------------- check_window ----------------------------

def test_check_window_rejects_data_starting_after_release(build):
    s = daily([500, 400, 300], start="2024-01-10")
    w = build.launch_window(s, "2024-01-01", days=3)
    assert "after the release date" in build.check_window(s, w, "2024-01-01")


def test_check_window_rejects_too_many_missing_days(build, monkeypatch):
    monkeypatch.setattr(build, "MAX_MISSING_DAYS", 1)
    monkeypatch.setattr(build, "DAYS", 5)
    s = daily([500, 400, 300, 200, 100]).drop(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    w = build.launch_window(s, "2024-01-01", days=5)
    assert "no data" in build.check_window(s, w, "2024-01-01")


def test_check_window_accepts_complete_data(build):
    s = daily([500, 400, 300, 200, 100])
    w = build.launch_window(s, "2024-01-01", days=5)
    assert build.check_window(s, w, "2024-01-01") is None


# --------------------------- app: smoothing ---------------------------

def game_rows(values, appid=1):
    return pd.DataFrame({
        "appid": appid,
        "game": "Test",
        "day": range(len(values)),
        "date": pd.date_range("2024-01-01", periods=len(values), freq="D"),
        "players": [float(v) for v in values],
    })


def test_add_smoothing_pct_and_rolling_mean(app):
    out = app.add_smoothing(game_rows([100, 50, 50, 50, 50]), window=3)
    assert out["pct"].tolist() == [100, 50, 50, 50, 50]
    assert out["smooth"].iloc[1] == pytest.approx(200 / 3)   # mean of days 0-2
    assert out["smooth"].iloc[3] == pytest.approx(50)


def test_add_smoothing_keeps_games_separate(app):
    both = pd.concat([game_rows([10, 10, 10], appid=1), game_rows([1000, 500, 250], appid=2)])
    out = app.add_smoothing(both, window=3).set_index(["appid", "day"])
    assert out.loc[(1, 1), "smooth"] == pytest.approx(10)
    assert out.loc[(2, 2), "pct"] == pytest.approx(25)


# ------------------------- app: leveling-off day -------------------------

def series(values):
    return pd.Series([float(v) for v in values], index=range(len(values)))


def test_leveling_off_day_finds_the_bend(app):
    # Steep fall for 4 days, then nearly flat.
    assert app.leveling_off_day(series([100, 75, 50, 25, 10, 9, 8, 7, 6, 5])) == 4


def test_leveling_off_day_starts_from_the_peak(app):
    # Rises to a peak on day 2 first; the rise is not part of the falloff.
    assert app.leveling_off_day(series([20, 60, 100, 50, 20, 15, 12, 10, 9, 8])) == 4


def test_leveling_off_day_none_without_a_bend(app):
    assert app.leveling_off_day(series([5, 5, 5, 5, 5])) is None          # flat
    assert app.leveling_off_day(series([100, 80, 60, 40, 20, 0])) is None  # straight line


# --------------------------- app: game_stages ---------------------------

def test_game_stages_numbers(app):
    values = [80, 100, 75, 50, 25, 10, 10, 10, 10, 10]
    g = app.add_smoothing(game_rows(values), window=1)   # window 1 = no smoothing
    s = app.game_stages(g, tail=3)
    assert s["peak"] == 100 and s["peak_day"] == 1
    assert s["falloff_start"] == 1
    assert s["knee"] == 5
    assert s["falloff_days"] == 4
    assert s["lost_pct"] == pytest.approx(90)     # 100 -> 10
    assert s["tail_start"] == 7
    assert s["settled"] == pytest.approx(10)      # average of the last 3 days
    assert s["settled_pct"] == pytest.approx(10)
    assert s["half_life_days"] == pytest.approx(4 * np.log(0.5) / np.log(0.1))


def test_game_stages_settled_is_where_it_ends_up(app):
    # Still sliding after the bend: settled uses the last days, not the whole stage.
    values = [100, 50, 20, 18, 16, 14, 12, 10, 8, 6]
    g = app.add_smoothing(game_rows(values), window=1)
    s = app.game_stages(g, tail=2)
    assert s["settled"] == pytest.approx(7)       # mean of 8 and 6


def test_game_stages_flat_game_has_no_falloff(app):
    g = app.add_smoothing(game_rows([5, 5, 5, 5, 5]), window=1)
    s = app.game_stages(g, tail=2)
    assert not s["has_falloff"] and s["knee"] is None and s["lost_pct"] is None
    assert s["settled"] == pytest.approx(5)
    assert s["shape"] == app.GROWS          # ends level with its launch week


def test_game_stages_shape_falls_off(app):
    g = app.add_smoothing(game_rows([100, 90, 60, 30, 15, 10, 10, 10, 10, 10]), window=1)
    s = app.game_stages(g, tail=3, late_peak_day=3, grows_peak_day=6)
    assert s["shape"] == app.FALLS_OFF
    assert not s["has_growth"] and s["has_falloff"]


def test_game_stages_shape_peaks_late(app):
    # Climbs to day 4, then falls well below launch week.
    values = [40, 60, 80, 90, 100, 60, 30, 15, 10, 10, 10, 10]
    g = app.add_smoothing(game_rows(values), window=1)
    s = app.game_stages(g, tail=3, late_peak_day=3, grows_peak_day=8)
    assert s["shape"] == app.LATE_PEAK
    assert s["has_growth"] and s["growth_day"] == 4
    assert s["has_falloff"] and s["falloff_start"] == 4


def test_game_stages_shape_grows(app):
    values = [10, 12, 15, 20, 30, 40, 50, 60, 70, 80]
    g = app.add_smoothing(game_rows(values), window=1)
    s = app.game_stages(g, tail=2, late_peak_day=3, grows_peak_day=6)
    assert s["shape"] == app.GROWS
    assert s["has_growth"] and s["growth_day"] == 9 and not s["has_falloff"]
    launch_week = sum(values[:7]) / 7
    assert s["launch_week"] == pytest.approx(launch_week)
    assert s["end_vs_launch"] == pytest.approx(100 * 75 / launch_week)


def test_game_stages_small_dip_is_not_a_falloff(app):
    # Grows, then dips 10%: below MIN_FALLOFF_PCT, so no falloff stage.
    values = [10, 20, 40, 80, 100, 98, 95, 92, 90, 90, 90, 90]
    g = app.add_smoothing(game_rows(values), window=1)
    s = app.game_stages(g, tail=3, late_peak_day=3, grows_peak_day=6)
    assert not s["has_falloff"]


def test_change_and_vs_launch_text(app):
    assert app.change_text(1.95) == "+95%"
    assert app.change_text(4.2) == "4.2×"
    assert app.vs_launch_text(5) == "5% of launch week"
    assert app.vs_launch_text(414) == "4.1× launch week"


def test_compact_numbers(app):
    assert app.compact(950) == "950"
    assert app.compact(1_234) == "1.2k"
    assert app.compact(67_401) == "67k"
    assert app.compact(2_415_714) == "2.4M"


# ------------------------------ app: filters ------------------------------

@pytest.fixture
def info(app):
    raw = pd.DataFrame({
        "appid": [1, 2, 3, 4],
        "game": ["Solo RPG", "Shooter", "Co-op Sim", "Odd Tags"],
        "release_date": ["2015-11-10", "2020-11-04", "2020-08-14", "2024-12-05"],
        "genres": ["Action|RPG", "Action|Free To Play", "Simulation|Indie", "Racing|Strategy|Free To Play"],
        "genres_override": [None, None, "", "Action"],
        "publishers": ["Big Co|Partner", "Big Co", "Small Studio", "Other"],
        "main_mode": ["Single-player", "Multiplayer", "Both", "Multiplayer"],
        "launch_price_usd": [59.99, 0.0, 30.0, None],
    })
    return app.prepare_info(raw)


def test_prepare_info_genres(app, info):
    assert info.loc[2, "genre_list"] == ["Action"]          # "Free To Play" is not a genre
    assert info.loc[3, "genre_list"] == ["Simulation", "Indie"]   # blank override: Steam's genres
    assert info.loc[4, "genre_list"] == ["Action"]          # override replaces Steam's tags
    assert info.loc[1, "publisher_list"] == ["Big Co", "Partner"]
    assert info.loc[1, "year"] == 2015


def test_filter_games_no_filters_keeps_everything(app, info):
    assert app.filter_games(info) == {1, 2, 3, 4}


def test_filter_games_genre_and_publisher_match_any(app, info):
    assert app.filter_games(info, genres=["Action"]) == {1, 2, 4}
    assert app.filter_games(info, publishers=["Partner", "Small Studio"]) == {1, 3}


def test_filter_games_mode_year_price(app, info):
    assert app.filter_games(info, modes=["Multiplayer"]) == {2, 4}
    assert app.filter_games(info, years=(2016, 2021)) == {2, 3}
    assert app.filter_games(info, prices=(0, 0)) == {2}            # free games
    assert app.filter_games(info, prices=(0, 70)) == {1, 2, 3}     # unknown price is left out


def test_filter_games_combines_filters(app, info):
    assert app.filter_games(info, genres=["Action"], modes=["Single-player"]) == {1}


def test_reviewed_flag_from_looks_good_column(app):
    raw = pd.DataFrame({
        "appid": [1, 2, 3], "game": ["A", "B", "C"],
        "release_date": ["2020-01-01"] * 3, "genres": ["RPG"] * 3, "publishers": ["X"] * 3,
        "main_mode": ["Single-player"] * 3, "launch_price_usd": [10, 10, 10],
        "Looks Good?": ["Yes", None, "TRUE"],
    })
    info = app.prepare_info(raw)
    assert info["reviewed"].tolist() == [True, False, True]


# --------------------------- app: filter arguments ---------------------------

SPANS = dict(year_span=(2010, 2025), price_span=(0, 70))


def test_filter_args_defaults_apply_nothing(app):
    args = app.filter_args(app.ANY_GENRE, app.ANY_TYPE, (2010, 2025), (0, 70), **SPANS)
    assert args == {"genres": (), "modes": (), "years": None, "prices": None}


def test_filter_args_active_values(app):
    args = app.filter_args("RPG", "Multiplayer", (2015, 2020), (0, 30), **SPANS)
    assert args == {"genres": ["RPG"], "modes": ["Multiplayer", "Both"],
                    "years": (2015, 2020), "prices": (0, 30)}


def test_option_counts_use_the_other_filters(app, info):
    args = app.filter_args(app.ANY_GENRE, "Multiplayer", (2010, 2025), (0, 70), **SPANS)
    counts = app.option_counts(info, args, "genres", ["Action", "Simulation"])
    # Multiplayer or Both: Shooter (Action), Co-op Sim (Simulation), Odd Tags (Action).
    assert counts == {"Action": 2, "Simulation": 1}
    args = app.filter_args("Action", app.ANY_TYPE, (2010, 2025), (0, 70), **SPANS)
    assert app.option_counts(info, args, "modes", ["Single-player", "Multiplayer"]) == \
        {"Single-player": 1, "Multiplayer": 2}


# ------------------------------ app: colors ------------------------------

def test_dashboard_game_colors_reuse_available_palette_slots(app):
    ids = list(range(10, 18))
    palette = ["#1a9fff", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#5ba32b", "#9887ef", "#eb6263"]
    original = app.assign_game_colors(ids, {})
    assert original == dict(zip(ids, palette))

    remaining = ids[2:]
    assert app.assign_game_colors(remaining, original) == {appid: original[appid] for appid in remaining}
    assert app.assign_game_colors([*remaining, 18, 19], original) == {
        **{appid: original[appid] for appid in remaining}, 18: palette[0], 19: palette[1],
    }


def test_tint(app):
    assert app.tint("#1a9fff", .13) == "rgba(26,159,255,0.13)"


@pytest.fixture
def comparison_data():
    return pd.DataFrame({
        "appid": [1, 1, 2, 2, 3, 3],
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-01", "2025-02-02",
                                "2025-01-01", "2025-01-02"]),
        "day": [0, 1] * 3,
        "players": [200, 80, np.nan, 50, 0, 25],
        "smooth": [150, 90, 70, 60, 10, 15],
        "pct": [100, 40, np.nan, 100, 0, 100],
        "smooth_pct": [75, 45, 140, 120, 40, 60],
    })


@pytest.mark.parametrize(("units", "curve", "expected"), [
    ("% of peak", "Daily peak", [100, 40, -60]),
    ("% of peak", "7-day average", [75, 45, -30]),
    ("Players", "Daily peak", [200, 80, -120, -60]),
    ("Players", "7-day average", [150, 90, -60, -40]),
])
def test_comparison_uses_the_plotted_units_and_series(app, comparison_data, units, curve, expected):
    result = app.compare_activity(comparison_data, [3, 1, 2], app.SINCE_RELEASE, (0, 1), units, curve)
    assert result.index.tolist() == [3, 1, 2]
    assert result.loc[1].tolist() == expected


def test_player_comparison_keeps_missing_values_and_handles_zero_baseline(app, comparison_data):
    result = app.compare_activity(comparison_data, [2, 3], app.SINCE_RELEASE, (0, 1),
                                  app.PLAYERS, app.DAILY_PEAK)
    assert result.loc[2, "B"] == 50
    assert result.loc[2, ["A", "Change", "Change (%)"]].isna().all()
    assert result.loc[3, "Change"] == 25
    assert pd.isna(result.loc[3, "Change (%)"])


def test_calendar_comparison_matches_exact_dates_even_when_reversed(app, comparison_data):
    endpoints = (date(2025, 1, 2), date(2025, 1, 1))
    result = app.compare_activity(comparison_data, [1, 2], app.CALENDAR, endpoints,
                                  app.PLAYERS, app.DAILY_PEAK)
    assert result.loc[1].tolist() == [80, 200, 120, 150]
    assert result.loc[2].isna().all()


def test_comparison_with_identical_endpoints(app, comparison_data):
    result = app.compare_activity(comparison_data, [1, 2, 3], app.SINCE_RELEASE, (0, 0),
                                  app.PLAYERS, app.DAILY_PEAK)
    assert result.loc[1].tolist() == [200, 200, 0, 0]
    assert result.loc[2].isna().all()
    assert result.loc[3, "Change"] == 0
    assert pd.isna(result.loc[3, "Change (%)"])


def test_horizontal_box_uses_only_x_and_clamps_to_the_visible_days(app):
    box = {"x": [15.7, -0.8], "y": [105, 0], "xref": "x2"}
    assert app.comparison_box_range(box, app.SINCE_RELEASE, (0, 13)) == (0, 13)
    box["x"] = [4.6, 11.3]
    assert app.comparison_box_range(box, app.SINCE_RELEASE, (0, 13)) == (5, 11)


def test_horizontal_box_snaps_calendar_coordinates_to_dates(app):
    box = {"x": ["2022-03-24 08:15:17.1975", "2022-05-18 17:25:36.3057"]}
    assert app.comparison_box_range(box, app.CALENDAR, (date(2022, 2, 24), date(2022, 8, 22))) == (
        date(2022, 3, 24), date(2022, 5, 19),
    )


@pytest.mark.parametrize("box", [{}, {"x": []}, {"x": [0]}, {"x": [2, float("nan")]}])
def test_comparison_ignores_invalid_box_bounds(app, box):
    assert app.comparison_box_range(box, app.SINCE_RELEASE, (0, 179)) is None


# --------------------------- app: peak annotations ---------------------------

def test_parse_peak_date_accepts_iso_and_steamdb_formats(app):
    assert app.parse_peak_date("2025-01-10") == pd.Timestamp("2025-01-10")
    assert app.parse_peak_date("10 January 2025") == pd.Timestamp("2025-01-10")
    assert app.parse_peak_date("6 Dec 2024") == pd.Timestamp("2024-12-06")
    assert pd.isna(app.parse_peak_date(""))
    assert pd.isna(app.parse_peak_date(None))


def test_prepare_peaks_snaps_steamdb_and_custom_markers(app):
    # Day 0 = 2024-01-01; spike on day 5 (500) and day 12 (320).
    vals = [100, 120, 110, 105, 420, 500, 390, 150, 140, 130, 120, 280, 320, 200, 150]
    data = app.add_smoothing(game_rows(vals, appid=10))
    raw = pd.DataFrame([
        # SteamDB format: date is day 4 (Jan 5), 30-day peak is 500 on day 5
        {"appid": 10, "date": "5 January 2024", "day": None, "snap_days": None,
         "peak_30d": "500", "label": "Season 1", "reason": "Big update", "source": "",
         "isHumanVerified": True},
        # Custom row with snap_days=2 around day 11 -> snaps to day 12 (320)
        {"appid": 10, "date": "2024-01-12", "day": None, "snap_days": 2,
         "peak_30d": None, "label": "Event", "reason": "", "source": "",
         "isHumanVerified": "Yes"},
        # Unverified row -> hidden on the UI when verified_only=True
        {"appid": 10, "date": "2024-01-06", "day": None, "snap_days": None,
         "peak_30d": None, "label": "Unchecked Draft", "reason": "", "source": "",
         "isHumanVerified": False},
        # Blank verification -> also hidden on the UI
        {"appid": 10, "date": "2024-01-07", "day": None, "snap_days": None,
         "peak_30d": None, "label": "Blank Draft", "reason": "", "source": "",
         "isHumanVerified": None},
        # Outside window (after day 14) -> ignored
        {"appid": 10, "date": "15 March 2024", "day": None, "snap_days": None,
         "peak_30d": "999", "label": "Future Season", "reason": "", "source": "",
         "isHumanVerified": True},
    ])
    peaks = app.prepare_peaks(raw, data)
    assert peaks["label"].tolist() == ["Season 1", "Event"]
    assert peaks["day"].tolist() == [5, 12]
    assert peaks["players"].tolist() == [500.0, 320.0]

    all_in_window = app.prepare_peaks(raw, data, verified_only=False)
    assert "Unchecked Draft" in all_in_window["label"].tolist()


def test_desaturate_flag_colors_lowers_saturation(app):
    import colorsys

    for color in app.PALETTE:
        fill_hex, stroke_hex = app.desaturate_flag_colors(color)
        assert fill_hex.startswith("#") and len(fill_hex) == 7
        assert stroke_hex.startswith("#") and len(stroke_hex) == 7
        _, _, orig_s = colorsys.rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
        _, _, fill_s = colorsys.rgb_to_hls(*(int(fill_hex[i:i + 2], 16) / 255 for i in (1, 3, 5)))
        assert fill_s < orig_s


def test_peak_flags_render_and_respect_zoom_window(app):
    vals = [100, 120, 110, 105, 420, 500, 390, 150, 140, 130, 120, 280, 320, 200, 150]
    data = app.add_smoothing(game_rows(vals, appid=10))
    stages = {10: app.game_stages(data)}
    colors, names = {10: "#1a9fff"}, {10: "Test Game"}
    raw = pd.DataFrame([
        {"appid": 10, "day": 5, "label": "Season 1", "reason": "Hero launch", "isHumanVerified": True},
        {"appid": 10, "day": 12, "label": "Season 2", "reason": "Map update", "isHumanVerified": True},
        {"appid": 10, "day": 3, "label": "Draft", "reason": "Not verified", "isHumanVerified": False},
    ])
    peaks = app.prepare_peaks(raw, data)

    full_fig = app.trend_chart(data, [10], stages, colors, names, app.PCT,
                               app.SINCE_RELEASE, days=15, peaks=peaks)
    flag_anns = [a for a in full_fig.layout.annotations if "⚑" in a.text]
    assert [a.text for a in flag_anns] == ["<b>⚑ Season 1</b>", "<b>⚑ Season 2</b>"]
    assert all(a.name == "peak_10" for a in flag_anns)
    assert all(tr.legendgroup == "10" for tr in full_fig.data)
    expected_fill, expected_stroke = app.desaturate_flag_colors("#1a9fff")
    assert flag_anns[0].bgcolor == app.tint(expected_fill, .62)
    assert flag_anns[0].bordercolor == expected_stroke

    zoomed_fig = app.trend_chart(data, [10], stages, colors, names, app.PLAYERS,
                                 app.SINCE_RELEASE, days=10, peaks=peaks)
    zoomed_flags = [a.text for a in zoomed_fig.layout.annotations if "⚑" in a.text]
    assert zoomed_flags == ["<b>⚑ Season 1</b>"]

    grid_fig = app.small_multiples(data, [10], stages, colors, names, app.PLAYERS,
                                   app.SINCE_RELEASE, days=15, peaks=peaks)
    grid_flags = [a.text for a in grid_fig.layout.annotations if "⚑" in a.text]
    assert grid_flags == ["<b>⚑ Season 1</b>", "<b>⚑ Season 2</b>"]


def test_steamdb_marker_import_filters_180_days_and_preserves_reasons():
    import build_peak_annotations as bpa

    sample = (
        "Date\tLabel\t30-day peak\n"
        "6 December 2024    Steam Release    480,990\n"
        "10 January 2025    Season 1    644,269\n"
        "11 April 2025    Season 2    315,196\n"
        "11 July 2025    Season 3    163,232\n"
    )
    parsed = bpa.parse_steamdb_markers(sample, appid=2767030)
    assert parsed["label"].tolist() == ["Season 1", "Season 2", "Season 3"]

    launch = pd.DataFrame({"appid": [2767030], "day": [0], "date": [pd.Timestamp("2024-12-06")]})
    kept = bpa.filter_to_launch_window(parsed, launch, days=180)
    assert kept["label"].tolist() == ["Season 1", "Season 2"]

    existing = pd.DataFrame([{
        "appid": 2767030, "date": "2025-01-10", "day": None, "snap_days": None,
        "peak_30d": "644,269", "label": "Season 1", "reason": "Keep my custom note",
        "source": "https://example.com", "isHumanVerified": True,
    }])
    merged = bpa.merge_annotations(existing, kept)
    assert len(merged) == 2
    s1 = merged.loc[merged["label"].eq("Season 1")].iloc[0]
    s2 = merged.loc[merged["label"].eq("Season 2")].iloc[0]
    assert s1["reason"] == "Keep my custom note"
    assert bool(s1["isHumanVerified"]) is True
    assert bool(s2["isHumanVerified"]) is False
