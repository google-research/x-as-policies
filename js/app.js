// X-Harness Visual-First App Controller
(() => {
  const D = window.XH_DATA;
  const L = window.XH_LABS;
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  // ---- Theme Toggle ----
  const themeBtn = $("#theme-toggle");
  themeBtn.onclick = () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    document.documentElement.setAttribute("data-theme", dark ? "light" : "dark");
    themeBtn.textContent = dark ? "Dark" : "Light";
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
  function openVideo(src, cap) {
    lbMedia.innerHTML = `<video src="${src}" controls autoplay loop muted playsinline></video>`;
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
  const heroPills = $("#hero-video-pills");
  const heroSpeedBtn = $("#hero-speed-btn");
  const speeds = [1, 1.5, 2];
  let speedIdx = 1;

  function loadHeroClip(idx) {
    const clip = D.featuredVideos[idx];
    heroVideo.poster = clip.poster;
    heroVideo.src = clip.src;
    heroVideo.playbackRate = speeds[speedIdx];
    heroVideo.play().catch(() => {});
    $("#hero-video-bench").textContent = clip.bench;
    $("#hero-video-tag").textContent = clip.tag;
    $("#hero-video-title").textContent = clip.title;
    heroPills.querySelectorAll(".cinema-pill").forEach((p, i) => p.classList.toggle("active", i === idx));
  }
  heroPills.innerHTML = D.featuredVideos.map((v, i) => `
    <button class="cinema-pill${i === 0 ? " active" : ""}" data-i="${i}" type="button">
      <img class="cinema-thumb" src="${v.poster}" alt="${v.title}" loading="eager" />
      <span class="cinema-thumb-lbl">${v.title}</span>
    </button>`
  ).join("");
  heroPills.querySelectorAll(".cinema-pill").forEach((b) => {
    b.onclick = () => loadHeroClip(Number(b.dataset.i));
  });
  heroSpeedBtn.onclick = () => {
    speedIdx = (speedIdx + 1) % speeds.length;
    heroVideo.playbackRate = speeds[speedIdx];
    heroSpeedBtn.textContent = `${speeds[speedIdx]}×`;
  };
  loadHeroClip(0);

  // ---- Act 2: Living 6-Layer Architecture ----
  const archSvg = $("#arch-svg");
  const layerDrawer = $("#layer-drawer");
  let currentLayer = "L1";

  function renderLayerDrawer(id) {
    currentLayer = id;
    const item = D.layers[id];
    $$(".node").forEach((n) => n.classList.toggle("is-selected", n.dataset.layer === id));
    layerDrawer.innerHTML = `
      <div class="drawer-top">
        <span class="drawer-id ${item.tone}">${item.id}</span>
        <div class="drawer-tks">
          ${item.takeaways.map((tk) => `<button class="tk-jump" data-tk="${tk}" type="button">Jump → ${tk}</button>`).join("")}
        </div>
      </div>
      <h3 class="drawer-title">${item.title}</h3>
      <p class="drawer-line">${item.line}</p>
      <div class="swap-slot"><strong>Swap: ${item.slot}</strong><span>${item.file}</span></div>
      <div class="code-card">
        <div class="code-card-bar">
          <span class="code-label">${item.file}</span>
          <button class="copy-btn" id="drawer-copy" type="button">Copy</button>
        </div>
        <pre class="code-pre" id="drawer-code">${escapeHtml(item.code)}</pre>
      </div>`;
    layerDrawer.querySelectorAll(".tk-jump").forEach((b) => {
      b.onclick = () => {
        setLabMode("focus");
        selectTakeaway(b.dataset.tk);
        $("#lab").scrollIntoView({ behavior: "smooth" });
      };
    });
    const dc = $("#drawer-copy");
    if (dc) dc.onclick = () => copyText(item.code, dc);
  }

  function applyPreset(key) {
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
  $("#arch-fig-btn").onclick = () => openImage("assets/figures/fig2_harness.png", "Figure 2: Six-Layer X-Harness Architecture");
  $("#results-fig-btn").onclick = () => openImage("assets/figures/fig1_overview.png", "Figure 1: X-Harness Study Overview Across 8 Benchmarks & 470K+ Rollouts");

  // ---- Act 3: Seven Takeaways Visual Lab (+ All 7 Scannable Overview) ----
  const tkNav = $("#tk-nav");
  const labShell = $("#lab-shell");
  const tkOverviewGrid = $("#tk-overview-grid");
  const labViewport = $("#lab-viewport");
  const labControls = $("#lab-controls");
  const labRail = $("#lab-rail");
  let currentTk = "T1";
  let labView = "sim";
  let labMode = "focus";

  tkNav.innerHTML = D.takeaways.map((t, i) =>
    `<button class="tk-tab${i === 0 ? " active" : ""}" data-id="${t.id}" type="button"><code>${t.id}</code>${t.short}</button>`
  ).join("");
  tkNav.querySelectorAll(".tk-tab").forEach((b) => {
    b.onclick = () => {
      if (labMode !== "focus") setLabMode("focus");
      selectTakeaway(b.dataset.id);
    };
  });

  function renderOverviewGrid() {
    tkOverviewGrid.innerHTML = D.takeaways.map((tk, idx) => `
      <article class="tk-card${idx === D.takeaways.length - 1 ? " tk-card-wide" : ""}" data-id="${tk.id}">
        <div class="tk-card-vis">${L.miniTakeawaySvg(tk.id)}</div>
        <div class="tk-card-body">
          <div class="tk-card-top">
            <div class="tk-card-id-wrap">
              <span class="lab-id">${tk.id}</span>
              <span class="tk-card-track">${tk.track.split("·")[0].trim()}</span>
            </div>
            <span class="tk-card-big">${tk.big}</span>
          </div>
          <h3 class="tk-card-title">${tk.title}</h3>
          <p class="tk-card-brief">${tk.brief}</p>
          <div class="tk-card-foot">
            <span class="tk-card-open">Open Interactive Lab &rarr;</span>
            <button class="tk-card-fig" data-fig="${tk.fig}" data-cap="${tk.figCap}" type="button">Figure &#8599;</button>
          </div>
        </div>
      </article>`).join("");
    tkOverviewGrid.querySelectorAll(".tk-card").forEach((card) => {
      card.onclick = () => {
        setLabMode("focus");
        selectTakeaway(card.dataset.id);
      };
    });
    tkOverviewGrid.querySelectorAll(".tk-card-fig").forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        openImage(btn.dataset.fig, btn.dataset.cap);
      };
    });
  }

  function setLabMode(mode) {
    labMode = mode;
    $$("#lab-mode-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.mode === mode));
    if (mode === "all") {
      L.stopLab();
      labShell.hidden = true;
      tkNav.classList.add("is-muted");
      tkOverviewGrid.hidden = false;
      if (!tkOverviewGrid.children.length) renderOverviewGrid();
    } else {
      tkOverviewGrid.hidden = true;
      tkNav.classList.remove("is-muted");
      labShell.hidden = false;
      renderLabStage();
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

  function selectTakeaway(id) {
    currentTk = id;
    tkNav.querySelectorAll(".tk-tab").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
    renderLabStage();
  }

  function renderLabStage() {
    const tk = D.takeaways.find((x) => x.id === currentTk);
    $("#lab-id").textContent = tk.id;
    $("#lab-title").textContent = tk.title;
    $("#lab-metric").textContent = tk.metric;

    labRail.innerHTML = `
      <div>
        <div class="rail-track">${tk.track}</div>
        <div class="rail-big">${tk.big}</div>
      </div>
      <p class="rail-thesis">${tk.thesis}</p>
      <div class="rail-file">${tk.file}</div>
      <div class="rail-thumb" id="rail-thumb">
        <img src="${tk.fig}" alt="${tk.figCap}" loading="lazy" />
        <span>Zoom Paper Figure</span>
      </div>`;
    $("#rail-thumb").onclick = () => openImage(tk.fig, tk.figCap);

    if (labView === "sim") {
      L.runLab(tk.id, labViewport, labControls);
    } else {
      L.stopLab();
      labViewport.innerHTML = `<div class="lab-fig-wrap" id="lab-fig-click"><img src="${tk.fig}" alt="${tk.figCap}" /></div>`;
      $("#lab-fig-click").onclick = () => openImage(tk.fig, tk.figCap);
      labControls.innerHTML = `<span>${tk.figCap}</span><button class="ctrl-btn" id="lab-zoom" type="button">Full Screen</button>`;
      $("#lab-zoom").onclick = () => openImage(tk.fig, tk.figCap);
    }
  }
  renderLabStage();

  // ---- Act 4: Plug-In Sockets + 7-Gate Interlock ----
  const socketStrip = $("#socket-strip");
  const socketPanel = $("#socket-code-panel");

  socketStrip.innerHTML = D.sockets.map((s, i) => `
    <button class="socket-btn${i === 0 ? " active" : ""}" data-id="${s.id}" type="button">
      <svg class="socket-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="${s.icon}"/></svg>
      <strong>${s.title}</strong>
      <code>${s.path}</code>
    </button>`).join("");

  function renderSocket(id) {
    const s = D.sockets.find((x) => x.id === id);
    socketStrip.querySelectorAll(".socket-btn").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
    socketPanel.innerHTML = `
      <div class="code-card">
        <div class="code-card-bar">
          <span class="code-label">${s.title} &middot; ${s.path}</span>
          <button class="copy-btn" id="sock-copy" type="button">Copy</button>
        </div>
        <pre class="code-pre">${escapeHtml(s.code)}</pre>
      </div>`;
    $("#sock-copy").onclick = () => copyText(s.code, $("#sock-copy"));
  }
  socketStrip.querySelectorAll(".socket-btn").forEach((b) => { b.onclick = () => renderSocket(b.dataset.id); });
  renderSocket("tool");

  // 7-Gate Hardware Interlock
  const gateRail = $("#interlock-rail");
  const gateStatus = $("#interlock-status");
  const gateState = D.gates.map(() => true);

  function renderGates(checkingIdx = -1) {
    const allOk = gateState.every(Boolean);
    gateStatus.textContent = allOk ? "MOTION ARMED" : "MOTION BLOCKED";
    gateStatus.className = `interlock-status ${allOk ? "ok" : "blocked"}`;
    gateRail.innerHTML = D.gates.map((g, i) => `
      <button class="gate-node${!gateState[i] ? " fault" : ""}${checkingIdx === i ? " checking" : ""}" data-gi="${i}" type="button">
        <span class="gate-led"></span>
        <strong>${g.num} · ${g.name}</strong>
        <span>${g.sub}</span>
      </button>`).join("") +
      `<div class="gate-final${allOk ? "" : " blocked"}">${allOk ? "ARM\nREADY" : "HALTED"}</div>`;
    gateRail.querySelectorAll(".gate-node").forEach((b) => {
      b.onclick = () => {
        const idx = Number(b.dataset.gi);
        gateState[idx] = !gateState[idx];
        renderGates();
      };
    });
  }
  let gateTimer = null;
  function runGateSequence() {
    if (gateTimer) clearInterval(gateTimer);
    let i = 0;
    gateTimer = setInterval(() => {
      renderGates(i);
      if (!gateState[i] || i >= D.gates.length - 1) {
        clearInterval(gateTimer);
        gateTimer = null;
        setTimeout(() => renderGates(-1), 350);
      }
      i++;
    }, 150);
  }
  $("#interlock-run").onclick = runGateSequence;
  renderGates();

  const interlockCard = $(".interlock-card");
  if (interlockCard && "IntersectionObserver" in window) {
    const gateObs = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        gateObs.disconnect();
        runGateSequence();
      }
    }, { threshold: 0.25 });
    gateObs.observe(interlockCard);
  }

  // ---- Act 5: Real Robot Video Wall + Visual Results ----
  const videoGrid = $("#video-grid");
  function renderVideos(cat) {
    const list = cat === "all" ? D.videos : D.videos.filter((v) => v.cat === cat);
    videoGrid.innerHTML = list.map((v) => `
      <div class="vid-card" data-src="${v.src}" data-cap="${v.bench} · ${v.title} · ${v.policy} (${v.tag})">
        <div class="vid-box" role="button" tabindex="0" aria-label="Play or pause ${v.title}">
          <video src="${v.src}" poster="${v.poster}" muted loop playsinline preload="none"></video>
          <span class="vid-play-pill" aria-hidden="true">&#9654;</span>
        </div>
        <div class="vid-overlay">
          <div class="vid-meta">
            <span class="vid-sub">${v.bench} &middot; ${v.policy} &middot; ${v.speed}</span>
            <span class="vid-title">${v.title}</span>
          </div>
          <div class="vid-actions">
            <span class="vid-tag">${v.tag}</span>
            <button class="vid-expand" type="button" aria-label="Expand ${v.title} fullscreen" title="Expand fullscreen"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>
          </div>
        </div>
      </div>`).join("");
    videoGrid.querySelectorAll(".vid-card").forEach((card) => {
      const box = card.querySelector(".vid-box");
      const vid = card.querySelector("video");
      const expandBtn = card.querySelector(".vid-expand");
      let pinned = false;
      vid.playbackRate = 1.5;

      const syncState = () => card.classList.toggle("is-playing", !vid.paused);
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
        openVideo(card.dataset.src, card.dataset.cap);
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

  function renderResults(mode) {
    $("#results-title").textContent = mode === "top" ? D.table2.topTitle : D.table2.bottomTitle;
    L.renderResultsChart($("#results-chart"), $("#results-legend"), mode, D.table2);
    const fmt = (v) => (v == null ? "—" : v.toFixed(1));
    if (mode === "top") {
      $("#raw-table-wrap").innerHTML = `<table class="data-table"><thead><tr>
        <th>Benchmark</th><th>VLA</th><th>Official</th><th>Rerun</th><th>Flash</th><th>Sonnet</th><th>Opus</th><th>Gain</th>
      </tr></thead><tbody>${D.table2.top.map((r) => `<tr>
        <td>${r.name}</td><td>${r.vla}</td><td>${fmt(r.official)}</td><td>${fmt(r.rerun)}</td>
        <td>${fmt(r.flash)}</td><td class="${r.best === "sonnet" ? "best" : ""}">${fmt(r.sonnet)}</td>
        <td class="${r.best === "opus" ? "best" : ""}">${fmt(r.opus)}</td>
        <td>${r.gain == null ? "—" : (r.gain >= 0 ? "+" : "") + r.gain.toFixed(1)}</td>
      </tr>`).join("")}</tbody></table>`;
    } else {
      $("#raw-table-wrap").innerHTML = `<table class="data-table"><thead><tr>
        <th>Setting</th><th>VLA</th><th>Official</th><th>Offline</th><th>Semi-Online</th><th>Full-Online</th><th>Gain</th>
      </tr></thead><tbody>${D.table2.bottom.map((r) => `<tr>
        <td>${r.name}</td><td>${r.vla}</td><td>${fmt(r.official)}</td><td>${fmt(r.offline)}</td>
        <td class="${r.best === "semi" ? "best" : ""}">${fmt(r.semi)}</td>
        <td class="${r.best === "full" ? "best" : ""}">${fmt(r.full)}</td>
        <td>+${r.gain.toFixed(1)}</td>
      </tr>`).join("")}</tbody></table>`;
    }
    $("#raw-footnotes").innerHTML = D.table2.footnotes.map((f) => `<div>${f}</div>`).join("");
  }
  $$("#results-toggle .seg-btn").forEach((b) => {
    b.onclick = () => {
      $$("#results-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderResults(b.dataset.table);
    };
  });
  renderResults("top");

  // ---- Act 6: Quickstart + Copy ----
  function renderQs(key) {
    $("#qs-pre").textContent = D.quickstart[key];
  }
  $$("#qs-tabs .seg-btn").forEach((b) => {
    b.onclick = () => {
      $$("#qs-tabs .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderQs(b.dataset.qs);
    };
  });
  renderQs("cli");

  $$(".copy-btn[data-copy]").forEach((b) => {
    b.onclick = () => copyText($("#" + b.dataset.copy).textContent, b);
  });

  function copyText(text, btn) {
    navigator.clipboard.writeText(text).then(() => {
      const old = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = old; }, 1200);
    }).catch(() => {});
  }

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
})();
