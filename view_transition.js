// Native tab panels own page visibility. This only covers the gap until the new render arrives.
(() => {
  if (window.playerFalloffViewTransition) return;
  window.playerFalloffViewTransition = true;
  const tabs = ".st-key-view";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let selected, pending, frame;

  function viewFor(tab, root) {
    return tab === root.querySelector('[role="tab"]') ? "dashboard" : "story";
  }

  function begin(root, view) {
    pending = view;
    root.dataset.opViewPending = view;
    // The shared portal survives tab switches and hosts future overlays.
    for (const overlay of document.querySelectorAll("[data-st-overlay-root]:not(#stFloatingOverlayPortal)")) {
      overlay.setAttribute("data-op-outgoing-overlay", "");
    }
  }

  function update() {
    frame = 0;
    const root = document.querySelector(tabs);
    const active = root?.querySelector('[role="tab"][aria-selected="true"]');
    if (!active) return;
    const view = viewFor(active, root);
    const panel = document.getElementById(active.getAttribute("aria-controls"));
    if (selected && view !== selected && pending !== view) begin(root, view);
    selected = view;
    if (pending !== view) return;
    const failed = root.closest('[data-testid="stMain"]')?.querySelector('[data-testid="stException"]');
    if (!panel && !failed) return;

    root.dataset.opViewPending = view;
    panel?.setAttribute("aria-busy", "true");
    const rendered = panel?.querySelector(`[data-op-view-ready="${view}"]`);
    const chart = panel?.querySelector('[data-testid="stPlotlyChart"], .op-comparison-plot');
    if (!failed && (!rendered || (chart && !chart.querySelector(".main-svg")))) return;

    delete root.dataset.opViewPending;
    panel?.removeAttribute("aria-busy");
    pending = undefined;
    if (panel && !reduced.matches) {
      panel.animate(
        [{opacity: 0, transform: "translateY(7px)"}, {opacity: 1, transform: "translateY(0)"}],
        {duration: 220, easing: "ease-out"},
      );
    }
  }

  document.addEventListener("click", event => {
    const tab = event.target.closest('[role="tab"]');
    const root = tab?.closest(tabs);
    if (root && tab.getAttribute("aria-selected") !== "true" && !tab.disabled) {
      begin(root, viewFor(tab, root));
    }
  }, {capture: true});

  const observer = new MutationObserver(records => {
    if (!frame && (!selected || pending || records.some(record =>
      record.type === "attributes" && record.target.closest(tabs)))) {
      frame = requestAnimationFrame(update);
    }
  });
  observer.observe(document.body, {subtree: true, childList: true, attributes: true,
                                  attributeFilter: ["aria-selected", "aria-controls"]});
  update();
})();
