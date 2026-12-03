(() => {
  // 1. Copy-to-clipboard buttons with live region announcement
  const liveRegion = document.getElementById("copy-live");
  for (const btn of document.querySelectorAll(".copy-btn")) {
    btn.addEventListener("click", async () => {
      const targetId = btn.getAttribute("data-copy-target");
      const target = targetId ? document.getElementById(targetId) : null;
      if (!target) return;
      const text = target.textContent || "";
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = "已复制";
        btn.setAttribute("data-copied", "true");
        if (liveRegion) liveRegion.textContent = "已复制到剪贴板";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(target);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        btn.textContent = "已选中";
      }
      window.setTimeout(() => {
        btn.textContent = "复制";
        btn.removeAttribute("data-copied");
      }, 1800);
    });
  }

  // 2. Accessible OS tabs with roving tabindex + keyboard Left/Right/Home/End
  const tablist = document.querySelector('[role="tablist"]');
  if (!tablist) return;
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));

  const selectTab = (nextTab, { focus = false } = {}) => {
    for (const tab of tabs) {
      const selected = tab === nextTab;
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.tabIndex = selected ? 0 : -1;
      const panelId = tab.getAttribute("data-panel");
      const panel = panelId ? document.getElementById(panelId) : null;
      if (panel) {
        panel.hidden = !selected;
        if (selected) {
          panel.tabIndex = 0;
        } else {
          panel.removeAttribute("tabindex");
        }
      }
    }
    if (focus) {
      nextTab.focus();
      nextTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  };

  for (const tab of tabs) {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      const idx = tabs.indexOf(tab);
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        selectTab(tabs[nextIdx], { focus: true });
      }
    });
  }
})();
