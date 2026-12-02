(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  // Theme toggle synchronized with Project Page
  const themeBtn = $("#docs-theme-toggle");
  function syncThemeLabel() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    if (themeBtn) themeBtn.textContent = dark ? "Light" : "Dark";
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.onclick = () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("xh-theme", next); } catch (e) {}
      syncThemeLabel();
    };
  }

  // Mobile sidebar drawer
  const sidebar = $("#docs-sidebar");
  const backdrop = $("#sidebar-backdrop");
  const menuBtn = $("#mobile-menu-btn");
  function setDrawer(open) {
    if (sidebar) sidebar.classList.toggle("is-open", open);
    if (backdrop) backdrop.classList.toggle("is-open", open);
  }
  if (menuBtn) menuBtn.onclick = () => setDrawer(!sidebar.classList.contains("is-open"));
  if (backdrop) backdrop.onclick = () => setDrawer(false);

  // Copy buttons on code blocks
  $$(".doc-copy-btn").forEach((btn) => {
    btn.onclick = () => {
      const code = btn.closest(".doc-code")?.querySelector("pre")?.textContent || "";
      navigator.clipboard.writeText(code).then(() => {
        const old = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = old; }, 1200);
      }).catch(() => {});
    };
  });

  // Right TOC scroll-spy
  const tocLinks = $$("#toc-links .toc-link");
  const headings = tocLinks.map((a) => ({ a, el: document.getElementById(a.getAttribute("href").slice(1)) })).filter((x) => x.el);
  function syncToc() {
    if (!headings.length) return;
    const probe = window.scrollY + 110;
    let active = headings[0].a;
    for (const h of headings) {
      if (h.el.offsetTop <= probe) active = h.a;
    }
    tocLinks.forEach((a) => a.classList.toggle("is-active", a === active));
  }
  window.addEventListener("scroll", syncToc, { passive: true });
  syncToc();

  // Instant Client-Side Search (Ctrl+K / Cmd+K)
  const modal = $("#search-modal");
  const trigger = $("#search-trigger");
  const input = $("#search-input");
  const resultsEl = $("#search-results");
  let indexData = null;
  let selectedIdx = 0;
  let currentMatches = [];

  async function ensureIndex() {
    if (indexData) return indexData;
    try {
      const r = await fetch("search-index.json");
      indexData = await r.json();
    } catch (e) {
      indexData = [];
    }
    return indexData;
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlight(text, terms) {
    const out = esc(text);
    const clean = Array.from(new Set(terms.filter((t) => t.length >= 2)))
      .sort((a, b) => b.length - a.length)
      .map((t) => esc(t).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!clean.length) return out;
    const re = new RegExp(`(${clean.join("|")})`, "ig");
    return out.replace(re, "<mark>$1</mark>");
  }

  function renderResults(query) {
    if (!indexData) return;
    const q = query.trim().toLowerCase();
    const terms = q.split(/\s+/).filter(Boolean);
    if (!terms.length) {
      currentMatches = indexData.slice(0, 6);
    } else {
      currentMatches = indexData
        .map((item) => {
          const h = (item.heading + " " + item.pageTitle).toLowerCase();
          const b = item.text.toLowerCase();
          let score = 0;
          for (const t of terms) {
            if (h.includes(t)) score += 6;
            else if (b.includes(t)) score += 2;
            else return null;
          }
          return { item, score };
        })
        .filter(Boolean)
        .sort((a, b) => b.score - a.score)
        .slice(0, 12)
        .map((x) => x.item);
    }
    selectedIdx = 0;
    if (!currentMatches.length) {
      resultsEl.innerHTML = `<div class="search-empty">No matching sections for "<strong>${esc(query)}</strong>"</div>`;
      return;
    }
    resultsEl.innerHTML = currentMatches
      .map((m, i) => {
        const href = m.id ? `${m.page}#${m.id}` : m.page;
        const snip = m.text.length > 150 ? m.text.slice(0, 150) + "..." : m.text;
        return `<a class="search-item${i === 0 ? " is-selected" : ""}" href="${href}" data-idx="${i}">
          <div class="search-item-head">
            <span class="search-item-title">${highlight(m.heading || m.pageTitle, terms)}</span>
            <span class="search-item-page">${esc(m.pageTitle)}</span>
          </div>
          <div class="search-item-snip">${highlight(snip, terms)}</div>
        </a>`;
      })
      .join("");
    resultsEl.querySelectorAll(".search-item").forEach((el) => {
      el.onclick = () => closeSearch();
    });
  }

  async function openSearch() {
    modal.hidden = false;
    input.value = "";
    input.focus();
    await ensureIndex();
    renderResults("");
  }
  function closeSearch() {
    modal.hidden = true;
  }

  if (trigger) trigger.onclick = openSearch;
  modal.onclick = (e) => { if (e.target === modal) closeSearch(); };
  input.oninput = () => renderResults(input.value);

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (modal.hidden) openSearch();
      else closeSearch();
      return;
    }
    if (modal.hidden) return;
    if (e.key === "Escape") {
      closeSearch();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      if (currentMatches.length) {
        selectedIdx = (selectedIdx + 1) % currentMatches.length;
        syncSelected();
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (currentMatches.length) {
        selectedIdx = (selectedIdx - 1 + currentMatches.length) % currentMatches.length;
        syncSelected();
      }
    } else if (e.key === "Enter" && currentMatches[selectedIdx]) {
      e.preventDefault();
      const m = currentMatches[selectedIdx];
      closeSearch();
      window.location.href = m.id ? `${m.page}#${m.id}` : m.page;
    }
  });

  function syncSelected() {
    resultsEl.querySelectorAll(".search-item").forEach((el, i) => {
      el.classList.toggle("is-selected", i === selectedIdx);
      if (i === selectedIdx) el.scrollIntoView({ block: "nearest" });
    });
  }
})();
