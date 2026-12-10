// Measure the chart without changing it. Bind to the current Streamlit sidebar mount.
(() => {
  const heading = document.querySelector(".st-key-game_controls h2[data-games]");
  if (!heading) return;
  window.cleanupDashboardSidebar?.();
  const listeners = new AbortController();
  const sidebar = heading.closest('[data-testid="stSidebarContent"]');
  const desktop = matchMedia("(min-width: 1280px) and (min-height: 850px)");
  let frame, about;
  const observed = new Set();
  const resize = new ResizeObserver(schedule);
  function schedule() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  function update() {
    frame = 0;
    if (!heading.isConnected) return cleanup();
    about = sidebar.querySelector(".st-key-about_data");
    const chart = document.querySelector(".st-key-chart_box");
    const main = chart?.closest('[data-testid="stMain"]');
    const controls = sidebar.querySelector(".st-key-game_controls");
    const settings = sidebar.querySelector(".st-key-display_settings");
    const targets = [sidebar, main, chart, controls, settings, about];
    for (const node of observed) {
      if (!targets.includes(node)) {
        resize.unobserve(node);
        observed.delete(node);
      }
    }
    for (const node of targets) {
      if (node && !observed.has(node)) {
        resize.observe(node);
        observed.add(node);
      }
    }
    if (!about) return;
    let gap = 0;
    if (desktop.matches && chart && main && Number(heading.dataset.games) < 4 &&
        !about.querySelector("details[open]")) {
      const target = chart.getBoundingClientRect().bottom + main.scrollTop;
      const previous = parseFloat(about.style.getPropertyValue("--about-chart-gap")) || 0;
      const natural = about.getBoundingClientRect().bottom + sidebar.scrollTop - previous;
      const content = about.closest('[data-testid="stSidebarUserContent"]');
      const bottomPadding = parseFloat(getComputedStyle(content).paddingBottom);
      if (target <= sidebar.getBoundingClientRect().bottom - bottomPadding) {
        gap = Math.max(0, target - natural);
      }
    }
    about.style.setProperty("--about-chart-gap", gap + "px");
  }

  function cleanup() {
    cancelAnimationFrame(frame);
    changes.disconnect();
    resize.disconnect();
    listeners.abort();
    about?.style.removeProperty("--about-chart-gap");
    if (window.cleanupDashboardSidebar === cleanup) delete window.cleanupDashboardSidebar;
  }
  const changes = new MutationObserver(records => {
    if (!heading.isConnected || records.some(r => !r.target.closest?.(".js-plotly-plot"))) schedule();
  });
  changes.observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["open"]});
  window.addEventListener("resize", schedule, {signal: listeners.signal});
  window.cleanupDashboardSidebar = cleanup;
  schedule();
})();
