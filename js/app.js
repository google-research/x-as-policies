// X-Harness Fused Frontier Lab App Controller
(() => {
  const D = window.XH_DATA;
  const L = window.XH_LABS;
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  // ---- Coalesced rAF Scroll & Resize Scheduler (prevents forced-reflow thrashing) ----
  const scrollHandlers = [];
  const resizeHandlers = [];
  let scrollRaf = 0;
  let resizeRaf = 0;
  function scheduleScroll() {
    if (scrollRaf) return;
    scrollRaf = requestAnimationFrame(() => {
      scrollRaf = 0;
      for (let i = 0; i < scrollHandlers.length; i++) scrollHandlers[i]();
    });
  }
  function scheduleResize() {
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      for (let i = 0; i < resizeHandlers.length; i++) resizeHandlers[i]();
    });
  }
  window.addEventListener("scroll", scheduleScroll, { passive: true });
  window.addEventListener("resize", scheduleResize, { passive: true });

  // ---- Scroll-aware Floating Glass Nav, Spring Nav Pill & Scroll-Spy ----
  const topbar = $("#topbar");
  const topbarInner = topbar ? topbar.querySelector(".topbar-inner") : null;
  const scrollBar = $("#scroll-progress");
  const navWrap = $("#nav-links");
  const navThumb = $("#nav-thumb");
  const navLinks = $$(".nav-links a");
  const spySections = navLinks
    .map((a) => ({ a, el: $(a.getAttribute("href")) }))
    .filter((x) => x.el);
  let hoveredNav = null;
  let activeNavEl = null;

  function moveNavThumb(target) {
    if (!navThumb || !navWrap) return;
    if (!target || !target.offsetWidth) {
      navThumb.style.opacity = "0";
      return;
    }
    navThumb.style.opacity = "1";
    navThumb.style.width = `${target.offsetWidth}px`;
    navThumb.style.height = `${target.offsetHeight}px`;
    navThumb.style.transform = `translate3d(${target.offsetLeft}px, ${target.offsetTop}px, 0)`;
  }

  navLinks.forEach((a) => {
    a.addEventListener("mouseenter", () => {
      hoveredNav = a;
      moveNavThumb(a);
    });
  });
  if (navWrap) {
    navWrap.addEventListener("mouseleave", () => {
      hoveredNav = null;
      moveNavThumb(activeNavEl);
    });
    navWrap.addEventListener("transitionend", (e) => {
      if (e.target === navWrap) moveNavThumb(hoveredNav || activeNavEl);
    });
  }
  if (topbarInner) {
    topbarInner.addEventListener("transitionend", (e) => {
      if (e.target === topbarInner && (e.propertyName === "width" || e.propertyName === "padding-left" || e.propertyName === "padding-right" || e.propertyName === "height")) {
        moveNavThumb(hoveredNav || activeNavEl);
      }
    });
  }

  function syncHeader(forceThumb) {
    // Phase 1: layout reads
    const y = window.scrollY;
    const isScrolled = y > 16;
    const wasScrolled = topbar.classList.contains("is-scrolled");
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const ratio = Math.min(1, Math.max(0, y / maxScroll));
    const probe = y + 210;
    let current = null;
    for (let i = 0; i < spySections.length; i++) {
      if (spySections[i].el.offsetTop <= probe) current = spySections[i].a;
    }
    const nextActive = y > 120 ? current : null;
    const navChanged = nextActive !== activeNavEl;
    const scrollStateChanged = wasScrolled !== isScrolled;
    activeNavEl = nextActive;

    // Phase 2: DOM writes
    if (scrollStateChanged) {
      topbar.classList.toggle("is-scrolled", isScrolled);
    }
    if (scrollBar) {
      scrollBar.style.transform = `scaleX(${ratio.toFixed(4)})`;
    }
    if (navChanged || forceThumb) {
      navLinks.forEach((a) => a.classList.toggle("is-active", a === activeNavEl));
    }
    if (scrollStateChanged) {
      requestAnimationFrame(() => moveNavThumb(hoveredNav || activeNavEl));
    } else if (navChanged || forceThumb) {
      moveNavThumb(hoveredNav || activeNavEl);
    }
  }
  scrollHandlers.push(() => syncHeader(false));
  resizeHandlers.push(() => syncHeader(true));
  syncHeader(true);
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => moveNavThumb(hoveredNav || activeNavEl));
  }

  // ---- Smooth Count-Up KPI & Compute Metrics on Load ----
  $$("[data-count]").forEach((el, idx) => {
    const target = Number(el.dataset.count);
    const prefix = el.dataset.prefix || "";
    const suffix = el.dataset.suffix || "";
    const useComma = el.dataset.comma === "1";
    const fmt = (n) => `${prefix}${useComma ? n.toLocaleString("en-US") : n}${suffix}`;
    const dur = 940 + (idx % 4) * 85;
    const t0 = performance.now() + 180;
    function tick(now) {
      const p = Math.min(1, Math.max(0, (now - t0) / dur));
      const eased = 1 - Math.pow(1 - p, 3);
      const val = Math.round(target * eased);
      el.textContent = fmt(val);
      if (p < 1) requestAnimationFrame(tick);
      else el.textContent = fmt(target);
    }
    requestAnimationFrame(tick);
  });

  // ---- Spring-Sliding Apple Pill Thumb Controller for All .seg Trays ----
  function syncSeg(seg, instant) {
    if (!seg) return;
    const active = seg.querySelector(".seg-btn.active");
    if (!active || !active.offsetWidth) return;
    let thumb = seg.querySelector(":scope > .seg-thumb");
    if (!thumb) {
      thumb = document.createElement("span");
      thumb.className = "seg-thumb no-anim";
      thumb.setAttribute("aria-hidden", "true");
      seg.prepend(thumb);
      seg.classList.add("has-thumb");
      instant = true;
    }
    if (instant) thumb.classList.add("no-anim");
    else thumb.classList.remove("no-anim");
    thumb.style.width = `${active.offsetWidth}px`;
    thumb.style.height = `${active.offsetHeight}px`;
    thumb.style.transform = `translate3d(${active.offsetLeft}px, ${active.offsetTop}px, 0)`;
    if (instant) {
      thumb.offsetWidth;
      thumb.classList.remove("no-anim");
    }
  }
  function syncAllSegs(instant) {
    $$(".seg").forEach((s) => syncSeg(s, instant));
  }
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (btn) {
      const seg = btn.closest(".seg");
      requestAnimationFrame(() => syncSeg(seg, false));
    }
  });
  resizeHandlers.push(() => syncAllSegs(true));
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => syncAllSegs(true));
  }

  // ---- Pointer-Tracking Radial Spotlight Sheen ----
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest(".socket-btn, .tk-cell, .vid-box, .cinema-pill");
    if (!card) return;
    const r = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${(e.clientX - r.left).toFixed(1)}px`);
    card.style.setProperty("--my", `${(e.clientY - r.top).toFixed(1)}px`);
  }, { passive: true });

  // ---- Gentle Apple Scroll Reveals (never hides Hero or leaves skipped sections hidden) ----
  let pendingReveals = $$(".reveal");
  function flushVisibleReveals() {
    if (!pendingReveals.length) return;
    const cutoff = window.innerHeight * 0.98;
    const toReveal = [];
    const stillPending = [];
    for (let i = 0; i < pendingReveals.length; i++) {
      const el = pendingReveals[i];
      if (el.classList.contains("is-visible")) continue;
      if (el.getBoundingClientRect().top <= cutoff) toReveal.push(el);
      else stillPending.push(el);
    }
    pendingReveals = stillPending;
    for (let i = 0; i < toReveal.length; i++) {
      toReveal[i].classList.add("is-visible");
    }
  }
  if ("IntersectionObserver" in window) {
    const revealIo = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting || en.boundingClientRect.top <= window.innerHeight) {
          en.target.classList.add("is-visible");
          revealIo.unobserve(en.target);
        }
      });
    }, { threshold: 0.02, rootMargin: "0px 0px -16px 0px" });
    pendingReveals.forEach((el) => revealIo.observe(el));
    scrollHandlers.push(flushVisibleReveals);
    resizeHandlers.push(flushVisibleReveals);
    flushVisibleReveals();
  } else {
    pendingReveals.forEach((el) => el.classList.add("is-visible"));
    pendingReveals = [];
  }

  // ---- Theme Toggle (synced with /docs/ portal) ----
  const themeBtn = $("#theme-toggle");
  function syncThemeBtn() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    themeBtn.textContent = dark ? "Light" : "Dark";
  }
  syncThemeBtn();
  themeBtn.onclick = () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("xh-theme", next); } catch (e) {}
    syncThemeBtn();
  };

  // ---- Lightbox ----
  const lb = $("#lightbox");
  const lbMedia = $("#lightbox-media");
  const lbCap = $("#lightbox-cap");
  function openImage(src, cap) {
    lbMedia.innerHTML = `<img src="${src}" alt="${cap}" />`;
    lbCap.textContent = cap;
    lb.classList.add("open");
  }
  function glassRowHtml(isPair, leftText, rightText, compact) {
    const leftDot = isPair ? `<span class="glass-dot fail"></span>` : `<span class="glass-dot live"></span>`;
    return `
      <div class="vid-glass-row${compact ? " is-compact" : ""}" aria-hidden="true">
        <span class="vid-glass-pill">${leftDot}${escapeHtml(leftText)}</span>
        <span class="vid-glass-pill"><span class="glass-dot pass"></span>${escapeHtml(rightText)}</span>
      </div>`;
  }

  function openVideo(src, cap, isPair, leftLbl, rightLbl) {
    const badgeHtml = leftLbl && rightLbl ? glassRowHtml(isPair, leftLbl, rightLbl, false) : "";
    lbMedia.innerHTML = `<video src="${src}" controls autoplay loop muted playsinline></video>${badgeHtml}`;
    const v = lbMedia.querySelector("video");
    if (v) v.playbackRate = 1.5;
    lbCap.textContent = cap;
    lb.classList.add("open");
  }
  function closeLightbox() {
    lb.classList.remove("open");
    lbMedia.innerHTML = "";
  }
  $("#lightbox-close").onclick = closeLightbox;
  lb.onclick = (e) => { if (e.target === lb) closeLightbox(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });

  // ---- Act 1: Hero Live Video Cinema ----
  const heroVideo = $("#hero-video");
  const heroStage = $("#cinema-stage");
  const heroGlassRow = $("#hero-glass-row");
  const heroPills = $("#hero-video-pills");
  let heroSpeed = 1.5;

  let heroLoadedOnce = false;
  function loadHeroClip(idx) {
    const clip = D.featuredVideos[idx];
    if (heroLoadedOnce) {
      heroVideo.classList.add("is-switching");
      const clearFade = () => heroVideo.classList.remove("is-switching");
      heroVideo.addEventListener("loadeddata", clearFade, { once: true });
      setTimeout(clearFade, 220);
    }
    heroLoadedOnce = true;
    if (heroStage) {
      heroStage.classList.remove("ar-dojo", "ar-casa");
      heroStage.classList.add(clip.cat === "robocasa" ? "ar-casa" : "ar-dojo");
    }
    heroVideo.poster = clip.poster;
    heroVideo.src = clip.src;
    heroVideo.playbackRate = heroSpeed;
    heroVideo.play().catch(() => {});
    $("#hero-video-title").textContent = clip.title;
    $("#hero-video-sub").textContent = `${clip.bench} · ${clip.seed}`;
    if (heroGlassRow) {
      const leftDot = clip.isPair ? `<span class="glass-dot fail"></span>` : `<span class="glass-dot live"></span>`;
      const leftShort = clip.leftShort || clip.leftLbl;
      const rightShort = clip.rightShort || clip.rightLbl;
      heroGlassRow.innerHTML = `
        <span class="vid-glass-pill">${leftDot}<span class="pill-full">${escapeHtml(clip.leftLbl)}</span><span class="pill-short">${escapeHtml(leftShort)}</span></span>
        <span class="vid-glass-pill"><span class="glass-dot pass"></span><span class="pill-full">${escapeHtml(clip.rightLbl)}</span><span class="pill-short">${escapeHtml(rightShort)}</span></span>`;
    }
    heroPills.querySelectorAll(".cinema-pill").forEach((p, i) => p.classList.toggle("active", i === idx));
  }
  heroPills.innerHTML = D.featuredVideos.map((v, i) => `
    <button class="cinema-pill${i === 0 ? " active" : ""}" data-i="${i}" type="button">
      <img class="cinema-thumb" src="${v.poster}" alt="${v.title}" loading="eager" />
      <span class="cinema-thumb-lbl">${v.title}</span>
    </button>`).join("");
  heroPills.querySelectorAll(".cinema-pill").forEach((b) => {
    b.onclick = () => loadHeroClip(Number(b.dataset.i));
  });
  $$("#hero-speed-seg .seg-btn").forEach((b) => {
    b.onclick = () => {
      heroSpeed = Number(b.dataset.speed);
      heroVideo.playbackRate = heroSpeed;
      $$("#hero-speed-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    };
  });
  loadHeroClip(0);

  // ---- Act 2: Living 6-Layer Architecture ----
  const archSvg = $("#arch-svg");
  const layerDrawer = $("#layer-drawer");

  function renderLayerDrawer(id) {
    const item = D.layers[id];
    $$(".node").forEach((n) => n.classList.toggle("is-selected", n.dataset.layer === id));
    const bulletsHtml = (item.bullets || []).map((b) => `<li>${escapeHtml(b)}</li>`).join("");
    layerDrawer.innerHTML = `
      <div class="insp-head">
        <span class="insp-layer ${item.tone}">${item.id}</span>
        <div class="insp-jumps">
          ${item.takeaways.map((tk) => `<button class="text-action tk-jump" data-tk="${tk}" type="button">Inspect ${tk} in lab &rarr;</button>`).join("")}
        </div>
      </div>
      <h3>${item.title}</h3>
      <p class="insp-line">${item.line}</p>
      <ul class="insp-bullets">${bulletsHtml}</ul>
      <div class="insp-slot"><strong>${item.slot}</strong><span>${item.file}</span></div>
      <div class="insp-links">
        <a class="insp-doc-link" href="${item.docUrl}">${item.docLabel} &#8599;</a>
      </div>
      <details class="code-drawer">
        <summary>Show Python contract</summary>
        <div class="code-sheet">
          <div class="code-bar">
            <span class="code-label">${item.file}</span>
            <button class="copy-btn" id="drawer-copy" type="button">Copy</button>
          </div>
          <pre class="code-pre" id="drawer-code">${escapeHtml(item.code)}</pre>
        </div>
      </details>`;
    layerDrawer.querySelectorAll(".tk-jump").forEach((b) => {
      b.onclick = () => jumpToLab(b.dataset.tk);
    });
    const dc = $("#drawer-copy");
    if (dc) dc.onclick = () => copyText(item.code, dc);
  }

  let currentPresetKey = "shifted_vla";

  function applyPreset(key) {
    currentPresetKey = key;
    const p = D.presets[key];
    $("#preset-badge").textContent = p.badge;
    const activeSet = new Set(p.activeNodes);
    const hotSet = new Set(p.hotConduits);
    $$(".node").forEach((n) => n.classList.toggle("is-dim", !activeSet.has(n.dataset.layer)));
    $$(".conduit").forEach((c) => {
      c.classList.toggle("is-hot", hotSet.has(c.id));
      c.classList.toggle("is-dim", !hotSet.has(c.id));
    });
    L.setHotConduits(p.hotConduits);
    const r = p.recipe;
    $("#arch-recipe-strip").innerHTML = `
      <div class="ar-cell"><span class="ar-lbl">Action &middot; T1/T5</span><span class="ar-val blue">${r.action}</span></div>
      <div class="ar-cell"><span class="ar-lbl">Code form &middot; T4</span><span class="ar-val">${r.form}</span></div>
      <div class="ar-cell"><span class="ar-lbl">Evolution &middot; T6</span><span class="ar-val teal">${r.evolve}</span></div>
      <div class="ar-cell"><span class="ar-lbl">Runtime &middot; T3/T7</span><span class="ar-val ${r.runtime.includes("Rescue") ? "amber" : "teal"}">${r.runtime}</span></div>`;
  }

  $$(".node").forEach((n) => {
    n.onclick = () => renderLayerDrawer(n.dataset.layer);
    n.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); renderLayerDrawer(n.dataset.layer); } };
  });
  $$("#arch-presets .seg-btn").forEach((b) => {
    b.onclick = () => {
      $$("#arch-presets .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      applyPreset(b.dataset.preset);
    };
  });
  L.initArchParticles(archSvg);
  applyPreset("shifted_vla");
  renderLayerDrawer("L1");
  $("#arch-customize-btn").onclick = () => {
    const cfg = D.presets[currentPresetKey].cfg;
    setRecipeState(cfg.base, cfg.vlm, cfg.tier);
    $("#recipe-configurator").scrollIntoView({ behavior: "smooth" });
  };
  $("#arch-fig-btn").onclick = () => openImage("assets/figures/fig2_harness.png", "Figure 2: Six-layer X-Harness architecture");
  $("#results-fig-btn").onclick = () => openImage("assets/figures/fig1_overview.png", "Figure 1: X-Harness study overview across 8 benchmarks and 470,000+ rollouts");

  // ---- Act 3: Seven Takeaways Live Lab + Sticky Scrollytelling ----
  const labScrollTrack = $("#lab-scroll-track");
  const labStickyFrame = labScrollTrack ? labScrollTrack.querySelector(".lab-sticky-frame") : null;
  const tkNav = $("#tk-nav");
  const tkScrollHint = $("#tk-scroll-hint");
  const tkProgressFill = $("#tk-progress-fill");
  const labShell = $("#lab-shell");
  const tkOverviewGrid = $("#tk-overview-grid");
  const labViewport = $("#lab-viewport");
  const labControls = $("#lab-controls");
  const labRail = $("#lab-rail");
  const TK_IDS = D.takeaways.map((t) => t.id);
  let currentTk = "T1";
  let labView = "sim";
  let labMode = "focus";
  let labScrollLockUntil = 0;

  function getLabStickyTop() {
    if (!labStickyFrame) return 64;
    const t = parseFloat(getComputedStyle(labStickyFrame).top);
    return Number.isFinite(t) ? t : 64;
  }

  function labScrollSpan() {
    if (!labScrollTrack) return 0;
    const frameH = labStickyFrame ? labStickyFrame.offsetHeight : window.innerHeight;
    return Math.max(0, labScrollTrack.offsetHeight - frameH);
  }

  function isStickyScrollyActive() {
    if (labMode !== "focus" || window.innerWidth <= 980 || window.innerHeight < 680) {
      if (labScrollTrack) labScrollTrack.classList.remove("is-static-fallback");
      return false;
    }
    if (!labScrollTrack || !labStickyFrame) return false;
    const stickyTop = getLabStickyTop();
    const fitsViewport = labStickyFrame.offsetHeight + stickyTop <= window.innerHeight;
    labScrollTrack.classList.toggle("is-static-fallback", !fitsViewport);
    return fitsViewport && labScrollSpan() > 200;
  }

  function updateLabProgressUi(idx, ratio) {
    if (tkProgressFill) {
      const fill = ratio != null ? ratio : (idx + 1) / TK_IDS.length;
      tkProgressFill.style.transform = `scaleX(${Math.max(1 / TK_IDS.length, Math.min(1, fill)).toFixed(4)})`;
    }
    if (tkScrollHint) {
      tkScrollHint.textContent = idx === TK_IDS.length - 1
        ? `7 / 7 · Keep scrolling ↓`
        : `Scroll ↓ ${idx + 1} / ${TK_IDS.length}`;
    }
  }

  function scrollToTakeawaySlot(id, instant) {
    if (!isStickyScrollyActive()) return;
    const idx = TK_IDS.indexOf(id);
    if (idx < 0) return;
    const stickyTop = getLabStickyTop();
    const trackTop = labScrollTrack.getBoundingClientRect().top + window.scrollY;
    const span = labScrollSpan();
    const frac = idx === 0 ? 0.01 : (idx === TK_IDS.length - 1 ? 0.98 : (idx + 0.45) / TK_IDS.length);
    const targetY = Math.max(0, trackTop - stickyTop + frac * span);
    labScrollLockUntil = performance.now() + (instant ? 120 : 1000);
    window.scrollTo({ top: targetY, behavior: instant ? "instant" : "smooth" });
  }

  function syncLabScroll() {
    if (!isStickyScrollyActive() || performance.now() < labScrollLockUntil) return;
    const stickyTop = getLabStickyTop();
    const rect = labScrollTrack.getBoundingClientRect();
    const span = labScrollSpan();
    // Ignore when completely off-screen
    if (rect.top > window.innerHeight || rect.bottom < 0) return;
    const raw = (stickyTop - rect.top) / span;
    const clamped = Math.min(1, Math.max(0, raw));
    const idx = Math.min(TK_IDS.length - 1, Math.max(0, Math.floor(clamped * TK_IDS.length)));
    updateLabProgressUi(idx, clamped);
    if (TK_IDS[idx] !== currentTk) {
      selectTakeaway(TK_IDS[idx], { fromScroll: true });
    }
  }
  const clearLabScrollLock = () => { labScrollLockUntil = 0; };
  window.addEventListener("wheel", clearLabScrollLock, { passive: true });
  window.addEventListener("touchstart", clearLabScrollLock, { passive: true });
  scrollHandlers.push(syncLabScroll);
  resizeHandlers.push(syncLabScroll);

  tkNav.innerHTML = D.takeaways.map((t, i) =>
    `<button class="u-tab${i === 0 ? " active" : ""}" data-id="${t.id}" type="button"><span class="u-tab-id">${t.id}</span>${t.short}</button>`
  ).join("");
  tkNav.querySelectorAll(".u-tab").forEach((b) => {
    b.onclick = () => {
      if (labMode !== "focus") setLabMode("focus", { skipScrollAlign: true });
      selectTakeaway(b.dataset.id, { fromScroll: false });
      scrollToTakeawaySlot(b.dataset.id);
    };
  });

  function renderOverviewGrid() {
    tkOverviewGrid.innerHTML = D.takeaways.map((tk, idx) => `
      <article class="tk-cell${idx === D.takeaways.length - 1 ? " tk-cell-wide" : ""}" data-id="${tk.id}">
        <div class="tk-cell-vis">${L.miniTakeawaySvg(tk.id)}</div>
        <div class="tk-cell-body">
          <div class="tk-cell-top">
            <span class="tk-cell-id">${tk.id} &middot; ${tk.track}</span>
            <span class="tk-cell-metric">${tk.big}</span>
          </div>
          <h3 class="tk-cell-title">${tk.title}</h3>
          <p class="tk-cell-brief">${tk.brief}</p>
          <div class="tk-cell-foot">
            <span class="text-action">Open lab &rarr;</span>
            <button class="text-action tk-card-fig" data-fig="${tk.fig}" data-cap="${tk.figCap}" type="button">Paper figure &#8599;</button>
          </div>
        </div>
      </article>`).join("");
    tkOverviewGrid.querySelectorAll(".tk-cell").forEach((card) => {
      card.onclick = () => {
        setLabMode("focus", { skipScrollAlign: true });
        selectTakeaway(card.dataset.id, { fromScroll: false });
        scrollToTakeawaySlot(card.dataset.id);
      };
    });
    tkOverviewGrid.querySelectorAll(".tk-card-fig").forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        openImage(btn.dataset.fig, btn.dataset.cap);
      };
    });
  }

  function setLabMode(mode, opts) {
    const prevMode = labMode;
    labMode = mode;
    const stickyTop = getLabStickyTop();
    const trackTopBefore = labScrollTrack ? labScrollTrack.getBoundingClientRect().top + window.scrollY : 0;
    const wasPinned = labScrollTrack ? labScrollTrack.getBoundingClientRect().top < stickyTop : false;
    if (labScrollTrack) {
      labScrollTrack.classList.toggle("is-all-mode", mode === "all");
      if (mode === "all") labScrollTrack.classList.remove("is-static-fallback");
    }
    $$("#lab-mode-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.mode === mode));
    requestAnimationFrame(() => syncSeg($("#lab-mode-toggle"), false));
    if (mode === "all") {
      L.stopLab();
      labShell.hidden = true;
      tkNav.classList.add("is-muted");
      tkOverviewGrid.hidden = false;
      if (!tkOverviewGrid.children.length) renderOverviewGrid();
      if (prevMode !== "all" && wasPinned && (!opts || !opts.skipScrollAlign)) {
        window.scrollTo({ top: Math.max(0, trackTopBefore - stickyTop), behavior: "instant" });
      }
    } else {
      tkOverviewGrid.hidden = true;
      tkNav.classList.remove("is-muted");
      labShell.hidden = false;
      renderLabStage();
      updateLabProgressUi(TK_IDS.indexOf(currentTk));
      if (prevMode === "all" && (!opts || !opts.skipScrollAlign)) {
        scrollToTakeawaySlot(currentTk, true);
      }
    }
  }
  $$("#lab-mode-toggle .seg-btn").forEach((b) => {
    b.onclick = () => setLabMode(b.dataset.mode);
  });

  $$("#lab-view-toggle .seg-btn").forEach((b) => {
    b.onclick = () => {
      labView = b.dataset.view;
      $$("#lab-view-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderLabStage();
    };
  });

  function selectTakeaway(id, opts) {
    currentTk = id;
    tkNav.querySelectorAll(".u-tab").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
    if (!opts || !opts.fromScroll) {
      updateLabProgressUi(TK_IDS.indexOf(id));
    }
    renderLabStage();
  }

  function renderLabStage() {
    const tk = D.takeaways.find((x) => x.id === currentTk);
    $("#lab-id").textContent = tk.id;
    $("#lab-title").textContent = tk.title;
    $("#lab-metric").textContent = tk.metric;

    labRail.innerHTML = `
      <div>
        <div class="spec-track">${tk.track}</div>
        <div class="spec-metric">${tk.big}</div>
      </div>
      <p class="spec-thesis">${tk.thesis}</p>
      <div class="spec-file">${tk.file}</div>
      <button class="spec-fig-btn" id="rail-thumb" type="button" aria-label="Zoom ${tk.figCap}">
        <img src="${tk.fig}" alt="${tk.figCap}" loading="lazy" />
        <span class="spec-fig-cap">Inspect paper figure &#8599;</span>
      </button>`;
    $("#rail-thumb").onclick = () => openImage(tk.fig, tk.figCap);

    if (labView === "sim") {
      L.runLab(tk.id, labViewport, labControls);
      requestAnimationFrame(() => labControls.querySelectorAll(".seg").forEach((s) => syncSeg(s, true)));
    } else {
      L.stopLab();
      labViewport.innerHTML = `<div class="lab-fig-wrap" id="lab-fig-click"><img src="${tk.fig}" alt="${tk.figCap}" /></div>`;
      $("#lab-fig-click").onclick = () => openImage(tk.fig, tk.figCap);
      labControls.innerHTML = `<span>${tk.figCap}</span><button class="btn-stage-action" id="lab-zoom" type="button">Full screen</button>`;
      $("#lab-zoom").onclick = () => openImage(tk.fig, tk.figCap);
    }
  }
  renderLabStage();
  requestAnimationFrame(() => isStickyScrollyActive());

  // ---- Act 4: De-coded Extension Capability Cards + Optional Code Preview ----
  const socketStrip = $("#socket-strip");
  const socketPanel = $("#socket-code-panel");
  let openSocketId = null;

  socketStrip.innerHTML = D.sockets.map((s, i) => `
    <article class="socket-btn tone-${s.tone}" data-id="${s.id}" style="--stagger:${i}" role="listitem">
      <div class="socket-top">
        <span class="socket-icon-wrap tone-${s.tone}">
          <svg class="socket-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${s.icon}"/></svg>
        </span>
        <code>${s.path}</code>
      </div>
      <strong>${s.title}</strong>
      <p class="socket-desc">${s.desc}</p>
      <div class="socket-foot">
        <button class="socket-preview-btn" data-id="${s.id}" type="button">Code snippet</button>
        <a class="socket-doc-link" href="${s.docUrl}">Docs &#8599;</a>
      </div>
    </article>`).join("");

  function toggleSocketPreview(id) {
    if (openSocketId === id) {
      openSocketId = null;
      socketPanel.hidden = true;
      socketStrip.querySelectorAll(".socket-btn").forEach((b) => b.classList.remove("active"));
      return;
    }
    openSocketId = id;
    const s = D.sockets.find((x) => x.id === id);
    socketStrip.querySelectorAll(".socket-btn").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
    socketPanel.hidden = false;
    socketPanel.innerHTML = `
      <div class="code-sheet">
        <div class="code-bar">
          <span class="code-label">${s.title} &middot; ${s.path}</span>
          <div class="code-bar-actions">
            <a class="text-action" href="${s.docUrl}">Full recipe &#8599;</a>
            <button class="copy-btn" id="sock-copy" type="button">Copy</button>
            <button class="copy-btn" id="sock-close" type="button">Hide</button>
          </div>
        </div>
        <pre class="code-pre">${escapeHtml(s.code)}</pre>
      </div>`;
    $("#sock-copy").onclick = () => copyText(s.code, $("#sock-copy"));
    $("#sock-close").onclick = () => toggleSocketPreview(id);
  }
  socketStrip.querySelectorAll(".socket-preview-btn").forEach((b) => {
    b.onclick = (e) => {
      e.stopPropagation();
      toggleSocketPreview(b.dataset.id);
    };
  });
  socketStrip.querySelectorAll(".socket-btn").forEach((card) => {
    card.onclick = (e) => {
      if (e.target.closest("a, button")) return;
      toggleSocketPreview(card.dataset.id);
    };
  });

  // ---- Interactive Harness Decision Flowchart & Recipe Configurator ----
  const decisionSvg = $("#decision-svg");
  const rcState = { base: "shift", vlm: "frontier", tier: "semi" };

  function jumpToLab(tkId) {
    setLabMode("focus", { skipScrollAlign: true });
    selectTakeaway(tkId, { fromScroll: false });
    if (isStickyScrollyActive()) {
      scrollToTakeawaySlot(tkId);
    } else {
      $("#lab").scrollIntoView({ behavior: "smooth" });
    }
  }

  function renderRecipe() {
    const b = D.recipeBases[rcState.base];
    const v = D.recipeVlms[rcState.vlm];
    const tr = D.recipeTiers[rcState.tier];

    // Update control active states + glide spring pill thumbs
    $$("#rc-base .seg-btn").forEach((el) => el.classList.toggle("active", el.dataset.val === rcState.base));
    $$("#rc-vlm .seg-btn").forEach((el) => el.classList.toggle("active", el.dataset.val === rcState.vlm));
    $$("#rc-tier .seg-btn").forEach((el) => el.classList.toggle("active", el.dataset.val === rcState.tier));
    requestAnimationFrame(() => {
      syncSeg($("#rc-base"), false);
      syncSeg($("#rc-vlm"), false);
      syncSeg($("#rc-tier"), false);
    });

    // Update evidence summary badge
    $("#recipe-evidence").textContent = rcState.tier === "semi" && rcState.base !== "id"
      ? `${b.evidence} · ${tr.evidenceDelta}`
      : b.evidence;

    // Update dynamic Form node label in SVG
    $("#dn-form-title").textContent = rcState.vlm === "light" ? "Structured template (bt / coro)" : "Free-form Python";
    $("#dn-form-sub").textContent = rcState.vlm === "light" ? "T4 · +7.6 pp on lighter VLM" : "T4 · Frontier VLM coder";

    // Compute active flowchart nodes & edges
    const activeNodes = new Set(["dn-root"]);
    const activeEdges = [];
    const nodeTones = {};

    if (rcState.base === "id") {
      activeNodes.add("dn-id");
      nodeTones["dn-id"] = "tone-teal";
      activeEdges.push("de-q1-id", "de-id-off");
      activeNodes.add("dn-offline");
      nodeTones["dn-offline"] = "tone-teal";
      if (rcState.tier === "semi") {
        activeNodes.add("dn-semi");
        nodeTones["dn-semi"] = "tone-amber";
      }
    } else {
      if (rcState.base === "shift") {
        activeNodes.add("dn-shift");
        activeEdges.push("de-q1-shift", "de-shift-form");
      } else {
        activeNodes.add("dn-novla");
        activeEdges.push("de-q1-novla", "de-novla-form");
      }
      activeNodes.add("dn-form");
      if (rcState.vlm === "light") nodeTones["dn-form"] = "tone-teal";
      activeNodes.add("dn-gate");
      nodeTones["dn-gate"] = "tone-teal";
      activeEdges.push("de-form-gate");

      if (rcState.tier === "semi") {
        activeNodes.add("dn-semi");
        nodeTones["dn-semi"] = "tone-amber";
        activeEdges.push("de-gate-semi");
      } else {
        activeNodes.add("dn-offline");
        nodeTones["dn-offline"] = "tone-teal";
        activeEdges.push("de-gate-off");
      }
    }

    $$("#decision-svg .df-node").forEach((n) => {
      n.classList.toggle("is-active", activeNodes.has(n.id));
      n.classList.remove("tone-teal", "tone-amber");
      if (nodeTones[n.id]) n.classList.add(nodeTones[n.id]);
    });
    const edgeSet = new Set(activeEdges);
    $$("#decision-svg .df-edge").forEach((e) => e.classList.toggle("is-hot", edgeSet.has(e.id)));
    L.setHotDecisionEdges(activeEdges);

    // Render 4-axis recipe breakdown
    const formText = rcState.base === "id"
      ? "Minimal policy-alone wrapper (no extra code logic)"
      : v.formLabel;
    const tierText = rcState.base === "id" && rcState.tier === "semi"
      ? "Offline passthrough + optional Watchdog fallback on drops"
      : tr.label;

    $("#recipe-spec").innerHTML = `
      <div class="rspec-row">
        <span class="rspec-key">Action interface</span>
        <span class="rspec-val">${b.action}</span>
        <button class="rspec-tk" data-tk="${b.actionTk}" type="button">${b.actionTk} &rarr;</button>
      </div>
      <div class="rspec-row">
        <span class="rspec-key">Code form</span>
        <span class="rspec-val">${formText}</span>
        <button class="rspec-tk" data-tk="T4" type="button">T4 &rarr;</button>
      </div>
      <div class="rspec-row">
        <span class="rspec-key">Evolution</span>
        <span class="rspec-val">${b.evolveSummary}</span>
        <button class="rspec-tk" data-tk="T6" type="button">T6 &rarr;</button>
      </div>
      <div class="rspec-row">
        <span class="rspec-key">Runtime tier</span>
        <span class="rspec-val">${tierText}</span>
        <button class="rspec-tk" data-tk="${rcState.tier === "semi" ? "T7" : "T3"}" type="button">${rcState.tier === "semi" ? "T7" : "T3"} &rarr;</button>
      </div>`;
    $$("#recipe-spec .rspec-tk").forEach((btn) => {
      btn.onclick = () => jumpToLab(btn.dataset.tk);
    });

    // Generate exact runnable x_harness Python snippet
    let code = "";
    if (rcState.base === "id") {
      const semiSetup = rcState.tier === "semi"
        ? `vlm = xh.make_vlm("auto", model="${v.modelHint}", effort="medium")\n`
        : "";
      const tierArgs = rcState.tier === "semi"
        ? `tier="semi_online", vlm=vlm`
        : `tier="offline"`;
      code = `import x_harness as xh
from x_harness.harness.evolution import WRAPPER

rec = xh.recommend_tier(has_policy=True,
                        in_distribution=True)
# -> {"tier": "offline", "policy_use": "delegate"}
bench = xh.make_benchmark("libero", policy="ws://gpu:8000")
src = WRAPPER % 8
${semiSetup}rep = xh.evaluate(bench, src, task, bench.seeds("train"),
    ${tierArgs})`;
    } else {
      const benchLine = rcState.base === "novla"
        ? `bench = xh.make_benchmark("maniskill", policy=None)`
        : `bench = xh.make_benchmark("robocasa", policy="ws://gpu:8000")`;
      const rescueBlock = rcState.tier === "semi"
        ? `rescue = xh.Rescue(vlm, mode="full_watchdog", max_turns=24)\nres = xh.run_episode(host, ep, vision, rescue=rescue)`
        : `res = xh.run_episode(host, ep, vision)  # 16.7-25 Hz · 0 calls`;
      code = `import x_harness as xh

${benchLine}
vlm = xh.make_vlm("auto", model="${v.modelHint}", effort="${v.effort}")
out = xh.EvolutionLoop(bench, task, vlm, form="${v.form}",
    rounds=8, gate=xh.SelectionGate(max_regressions=2)).run()
host = xh.ProgramHost(out["source"], form="${v.form}")
${rescueBlock}`;
    }
    $("#recipe-code").textContent = code;
    const vlaFlag = rcState.base === "id" ? "in_dist" : (rcState.base === "novla" ? "none" : "shift");
    const vlmFlag = rcState.vlm === "light" ? "lighter" : "frontier";
    const tierFlag = rcState.tier === "semi" ? "semi_online" : "offline";
    const cliCmd = `xharness wizard --non-interactive --vla ${vlaFlag} --vlm ${vlmFlag} --tier ${tierFlag}`;
    const cliEl = $("#recipe-cli-cmd");
    if (cliEl) cliEl.textContent = cliCmd;
  }

  function setRecipeState(base, vlm, tier) {
    if (base) rcState.base = base;
    if (vlm) rcState.vlm = vlm;
    if (tier) rcState.tier = tier;
    renderRecipe();
  }

  $$("#rc-base .seg-btn").forEach((b) => { b.onclick = () => setRecipeState(b.dataset.val, null, null); });
  $$("#rc-vlm .seg-btn").forEach((b) => { b.onclick = () => setRecipeState(null, b.dataset.val, null); });
  $$("#rc-tier .seg-btn").forEach((b) => { b.onclick = () => setRecipeState(null, null, b.dataset.val); });
  $("#recipe-copy").onclick = () => copyText($("#recipe-code").textContent, $("#recipe-copy"));
  const rcCliCopy = $("#recipe-cli-copy");
  if (rcCliCopy) rcCliCopy.onclick = () => copyText($("#recipe-cli-cmd").textContent, rcCliCopy);

  L.initDecisionParticles(decisionSvg);
  renderRecipe();

  // ---- Act 5: Frameless Studio Video Wall ----
  const videoGrid = $("#video-grid");
  function renderVideos(cat) {
    const list = cat === "all" ? D.videos : D.videos.filter((v) => v.cat === cat);
    videoGrid.innerHTML = list.map((v, i) => {
      const arCls = v.cat === "robocasa" ? "ar-casa" : "ar-dojo";
      return `
      <article class="vid-item" data-idx="${i}" style="--stagger:${Math.min(i, 5)}">
        <div class="vid-box" role="button" tabindex="0" aria-label="Play or pause ${v.title}">
          <div class="vid-stage ${arCls}">
            <video src="${v.src}" poster="${v.poster}" muted loop playsinline preload="none"></video>
            ${glassRowHtml(v.isPair, v.leftShort, v.rightShort, true)}
            <span class="vid-play-pill" aria-hidden="true">
              <svg width="11" height="11" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true"><polygon points="2,1 11,6 2,11"/></svg>
            </span>
          </div>
        </div>
        <div class="vid-caption">
          <div class="vid-meta">
            <span class="vid-title">${v.title}</span>
            <span class="vid-sub">${v.bench} &middot; ${v.seed} &middot; ${v.speed} &middot; ${v.tag}</span>
          </div>
          <button class="vid-expand" type="button" aria-label="Expand ${v.title} fullscreen" title="Expand fullscreen">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
          </button>
        </div>
      </article>`;
    }).join("");
    videoGrid.querySelectorAll(".vid-item").forEach((item) => {
      const v = list[Number(item.dataset.idx)];
      const box = item.querySelector(".vid-box");
      const vid = item.querySelector("video");
      const expandBtn = item.querySelector(".vid-expand");
      let pinned = false;
      vid.playbackRate = 1.5;

      const syncState = () => item.classList.toggle("is-playing", !vid.paused);
      vid.onplay = syncState;
      vid.onpause = syncState;

      box.onmouseenter = () => { if (!pinned) vid.play().catch(() => {}); };
      box.onmouseleave = () => { if (!pinned) vid.pause(); };
      const togglePlay = () => {
        if (vid.paused) {
          pinned = true;
          vid.play().catch(() => {});
        } else {
          pinned = false;
          vid.pause();
        }
      };
      box.onclick = togglePlay;
      box.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); togglePlay(); } };
      expandBtn.onclick = (e) => {
        e.stopPropagation();
        openVideo(v.src, `${v.bench} · ${v.title} · ${v.policy} (${v.seed})`, v.isPair, v.leftLbl, v.rightLbl);
      };
    });
  }
  $$("#video-filter .seg-btn").forEach((b) => {
    b.onclick = () => {
      $$("#video-filter .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderVideos(b.dataset.cat);
    };
  });
  renderVideos("all");

  // ---- Act 6: Empirical Results ----
  function renderResults(mode) {
    $("#results-title").textContent = mode === "top" ? D.table2.topTitle : D.table2.bottomTitle;
    L.renderResultsChart($("#results-chart"), $("#results-legend"), mode, D.table2);
    const fmt = (v, note = "") => (v == null ? "-" : v.toFixed(1) + (note || ""));
    if (mode === "top") {
      $("#raw-table-wrap").innerHTML = `<table class="data-table"><thead><tr>
        <th>Benchmark</th><th>Base VLA</th><th>Official</th><th>Rerun</th><th>Flash</th><th>Sonnet</th><th>Opus</th><th>Gain</th>
      </tr></thead><tbody>${D.table2.top.map((r) => `<tr>
        <td>${r.name}</td><td>${r.vla}</td><td>${fmt(r.official, r.officialNote)}</td><td>${fmt(r.rerun)}</td>
        <td>${fmt(r.flash)}</td><td class="${r.best === "sonnet" ? "best" : ""}">${fmt(r.sonnet)}</td>
        <td class="${r.best === "opus" ? "best" : ""}">${fmt(r.opus)}</td>
        <td>${r.gain == null ? "-" : (r.gain >= 0 ? "+" : "") + r.gain.toFixed(1)}</td>
      </tr>`).join("")}</tbody></table>`;
    } else {
      $("#raw-table-wrap").innerHTML = `<table class="data-table"><thead><tr>
        <th>Setting</th><th>Base VLA</th><th>Official</th><th>Offline</th><th>Semi-online</th><th>Full-online</th><th>Gain</th>
      </tr></thead><tbody>${D.table2.bottom.map((r) => `<tr>
        <td>${r.name}</td><td>${r.vla}</td><td>${fmt(r.official)}</td><td>${fmt(r.offline)}</td>
        <td class="${r.best === "semi" ? "best" : ""}">${fmt(r.semi, r.semiNote)}</td>
        <td class="${r.best === "full" ? "best" : ""}">${fmt(r.full)}</td>
        <td>+${r.gain.toFixed(1)}</td>
      </tr>`).join("")}</tbody></table>`;
    }
    $("#raw-footnotes").innerHTML = D.table2.footnotes.map((f) => `<div>${f}</div>`).join("");
  }
  let resultsMode = "top";
  $$("#results-toggle .seg-btn").forEach((b) => {
    b.onclick = () => {
      resultsMode = b.dataset.table;
      $$("#results-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderResults(resultsMode);
    };
  });
  renderResults("top");

  // Re-trigger dumbbell draw-in once when Results scrolls into view
  const resultsCard = $(".results-card");
  if (resultsCard && "IntersectionObserver" in window) {
    const resIo = new IntersectionObserver((entries) => {
      if (entries[0].isIntersecting) {
        L.renderResultsChart($("#results-chart"), $("#results-legend"), resultsMode, D.table2);
        resIo.disconnect();
      }
    }, { threshold: 0.25 });
    resIo.observe(resultsCard);
  }

  // Initial settle for all spring-sliding segmented pill thumbs
  requestAnimationFrame(() => syncAllSegs(true));

  // ---- Act 7: Copy buttons ----
  $$(".copy-btn[data-copy]").forEach((b) => {
    b.onclick = () => {
      const target = $("#" + b.dataset.copy);
      if (target) copyText(target.textContent, b);
    };
  });

  function copyText(text, btn) {
    navigator.clipboard.writeText(text).then(() => {
      const old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = old; }, 1200);
    }).catch(() => {});
  }

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
})();
