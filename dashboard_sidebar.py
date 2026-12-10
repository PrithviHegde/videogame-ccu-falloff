"""Display controls and supporting information for the Interactive sidebar."""

from pathlib import Path

import streamlit as st


STEAMDB_URL = "https://steamdb.info/"
METHODOLOGY = (
    "We group SteamDB exports by UTC date and keep the highest recorded count each day. "
    "The window starts on the Steam release date, or the next UTC day if launch-day "
    "coverage is missing or very low. Days without data stay blank."
)


def explorer_heading(selected_count: int) -> None:
    if st.session_state.get("game_picker"):
        st.session_state["game_picker_opened"] = True
    onboarding = "" if st.session_state.get("game_picker_opened") else " data-guide-picker"
    script = Path(__file__).with_name("dashboard_sidebar.js").read_text(encoding="utf-8")
    st.html(f'<h2 class="op-side-heading"{onboarding} data-games="{selected_count}">Game Explorer</h2>'
            f'<script>{script}</script>', unsafe_allow_javascript=True)


def toggle_explorer_filters() -> None:
    st.session_state["game_filters"] = not st.session_state.get("game_filters", False)


def explorer_filter_button(active_count: int) -> None:
    action = "Close" if st.session_state.get("game_filters", False) else "Open"
    status = "no active filters"
    if active_count:
        noun = "filter" if active_count == 1 else "filters"
        status = f"{active_count} active {noun}"
        st.html(
            f'<style>.st-key-explorer_filters_button{{--op-explorer-filter-count:"{active_count}";'
            '--op-explorer-filter-icon:#8bcaff;--op-explorer-filter-border:#4a759c}</style>'
        )
    label = f"{action} Game Filters ({status})"
    st.button(label, key="explorer_filters_button", icon=":material/filter_list:",
              help=label, width=40, on_click=toggle_explorer_filters)


def days_slider(minimum: int, maximum: int) -> int:
    with st.container(key="dashboard_days", gap=None):
        days = st.slider("Days to show", min_value=minimum, max_value=maximum, step=1, key="days")
        st.html(f'<span class="op-range-value">{days} days</span>', width="content")
    return days


def show_about_data(days: int) -> None:
    with st.sidebar.container(key="about_data", gap="xsmall"):
        st.html('<h2 class="op-side-heading">About the Data</h2>')
        st.html(f"""
            <dl class="op-data-facts">
              <div>
                <dt><span class="op-fact-icon" aria-hidden="true">database</span>Data source</dt>
                <dd><a href="{STEAMDB_URL}">SteamDB</a></dd>
              </div>
              <div>
                <dt><span class="op-fact-icon" aria-hidden="true">calendar_today</span>Coverage</dt>
                <dd>First {days} days after launch</dd>
              </div>
              <div>
                <dt><span class="op-fact-icon" aria-hidden="true">info</span><span class="op-ccu-label">Understanding </span>CCU</dt>
                <dd>Concurrent players, not unique players or player retention.</dd>
              </div>
            </dl>
        """)
        with st.expander("Methodology", key="data_methodology", type="compact", on_change="rerun"):
            st.markdown(METHODOLOGY)


def show_filter_warning(verified: int, total: int) -> None:
    if verified >= total:
        return
    st.html(f"""
        <div class="op-draft-warning">
          <span class="op-draft-icon" aria-hidden="true">warning</span>
          <div>
            <strong>Launch price and game type are draft fields.</strong>
            <span class="op-draft-count">{verified} of {total} games verified</span>
          </div>
        </div>
    """)
