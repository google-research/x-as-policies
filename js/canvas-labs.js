// Theme-Aware 60 FPS Interactive Canvas Labs (T1-T7), Living SVG Particles, and SVG Results Chart
// Harmonizes seamlessly with Light scientific blueprint palette and Dark obsidian palette.
window.XH_LABS = (() => {
  let activeRaf = null;
  let archRaf = null;
  let decRaf = null;
  let hotSet = new Set();
  let hotDecisionSet = new Set();

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function pal() {
    if (isDark()) {
      return {
        panelBg: "#18181C",
        panelHi: "#1F2633",
        panelBorder: "rgba(255,255,255,0.09)",
        ink: "#F5F5F7",
        muted: "#A1A1A6",
        faint: "#6E6E73",
        grid: "rgba(255,255,255,0.08)",
        rail: "rgba(161,161,166,0.22)",
        dotInactive: "#2C2C30",
        centerDot: "#111114",
        arm: "#D1D1D6",
        elbow: "#8E8E93",
        blue: "#2997FF",
        blueBg: "rgba(41,151,255,0.16)",
        blueBorder: "rgba(41,151,255,0.34)",
        blueInk: "#64B5FF",
        teal: "#30D1B8",
        tealBg: "rgba(48,209,184,0.15)",
        tealBorder: "rgba(48,209,184,0.34)",
        tealInk: "#5EEAD4",
        amber: "#FF9F43",
        amberBg: "rgba(255,159,67,0.16)",
        amberBorder: "rgba(255,159,67,0.36)",
        amberInk: "#FDBA74",
        red: "#FF6961",
        redBg: "rgba(255,105,97,0.16)",
        redBorder: "rgba(255,105,97,0.36)",
        redInk: "#FCA5A5",
        green: "#30D158",
        greenBg: "rgba(48,209,88,0.18)",
        greenBorder: "rgba(48,209,88,0.36)",
        greenInk: "#86EFAC",
        blindBg: "rgba(17,17,20,0.90)",
        mug: "#FF453A",
        mugStroke: "#FCA5A5",
        coverFill: (a) => `rgba(255,214,10,${a})`,
        coverStroke: "#FEF08A",
        yawLine: "#FFD60A",
        tagDarkBg: "rgba(24,24,28,0.94)",
        tagDarkInk: "#F5F5F7",
      };
    }
    return {
      panelBg: "#F8F8FA",
      panelHi: "#EFF6FF",
      panelBorder: "rgba(29,29,31,0.08)",
      ink: "#1D1D1F",
      muted: "#6E6E73",
      faint: "#86868B",
      grid: "rgba(29,29,31,0.065)",
      rail: "rgba(29,29,31,0.12)",
      dotInactive: "#D2D2D7",
      centerDot: "#FFFFFF",
      arm: "#424245",
      elbow: "#86868B",
      blue: "#0071E3",
      blueBg: "#EFF6FF",
      blueBorder: "rgba(0,113,227,0.24)",
      blueInk: "#005BB5",
      teal: "#0F766E",
      tealBg: "#ECFDF8",
      tealBorder: "rgba(15,118,110,0.26)",
      tealInk: "#115E59",
      amber: "#C2571A",
      amberBg: "#FFF6EE",
      amberBorder: "rgba(194,87,26,0.26)",
      amberInk: "#9A3F0D",
      red: "#D93025",
      redBg: "#FEF2F2",
      redBorder: "rgba(217,48,37,0.26)",
      redInk: "#B91C1C",
      green: "#16A34A",
      greenBg: "#F0FDF4",
      greenBorder: "rgba(22,163,74,0.26)",
      greenInk: "#15803D",
      blindBg: "rgba(245,245,247,0.94)",
      mug: "#D93025",
      mugStroke: "#FECACA",
      coverFill: (a) => `rgba(234,179,8,${a})`,
      coverStroke: "#CA8A04",
      yawLine: "#D97706",
      tagDarkBg: "#1D1D1F",
      tagDarkInk: "#FFFFFF",
    };
  }

  function stopLab() {
    if (activeRaf) {
      cancelAnimationFrame(activeRaf);
      activeRaf = null;
    }
  }

  function setupCanvas(container) {
    container.innerHTML = "";
    const canvas = document.createElement("canvas");
    container.appendChild(canvas);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(540, rect.width || 720);
    const h = Math.max(320, rect.height || 344);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    return { canvas, ctx, w, h };
  }

  function rrect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
  }

  function tag(ctx, x, y, text, bg, fg, stroke) {
    ctx.font = "500 11px 'JetBrains Mono', monospace";
    const tw = ctx.measureText(text).width;
    rrect(ctx, x, y, tw + 14, 21, 4);
    ctx.fillStyle = bg;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.fillStyle = fg;
    ctx.fillText(text, x + 7, y + 14);
  }

  // ---- Living 6-Layer Architecture SVG Signal Particles (Theme-Aware & Always Alive) ----
  function initArchParticles(svg) {
    if (archRaf) {
      cancelAnimationFrame(archRaf);
      archRaf = null;
    }
    const group = svg.querySelector("#arch-particles");
    if (!group) return;
    group.innerHTML = "";

    const defs = [
      { id: "c-l1-l2", tone: "blue", count: 2, speed: 0.44 },
      { id: "c-l2-l3", tone: "blue", count: 2, speed: 0.44 },
      { id: "c-l3-l4", tone: "blue", count: 2, speed: 0.56 },
      { id: "c-l4-l3", tone: "blue", count: 2, speed: 0.56 },
      { id: "c-l4-l5", tone: "teal", count: 3, speed: 0.17 },
      { id: "c-l5-l2", tone: "teal", count: 2, speed: 0.24 },
      { id: "c-l3-l6", tone: "amber", count: 1, speed: 0.30 },
      { id: "c-l6-l4", tone: "amber", count: 2, speed: 0.26 },
    ];
    const items = [];
    defs.forEach((d) => {
      const path = svg.querySelector("#" + d.id);
      if (!path) return;
      const len = path.getTotalLength();
      for (let i = 0; i < d.count; i++) {
        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("r", "3.8");
        c.setAttribute("fill", `var(--vis-${d.tone})`);
        c.setAttribute("stroke", "var(--vis-card)");
        c.setAttribute("stroke-width", "1.2");
        group.appendChild(c);
        items.push({ el: c, path, len, id: d.id, phase: i / d.count, speed: d.speed });
      }
    });
    let last = performance.now();
    function tick(now) {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      for (const it of items) {
        const active = hotSet.has(it.id);
        it.el.setAttribute("opacity", active ? "0.96" : "0.08");
        if (!active) continue;
        it.phase = (it.phase + dt * it.speed) % 1;
        const pt = it.path.getPointAtLength(it.phase * it.len);
        it.el.setAttribute("cx", pt.x.toFixed(1));
        it.el.setAttribute("cy", pt.y.toFixed(1));
      }
      archRaf = requestAnimationFrame(tick);
    }
    archRaf = requestAnimationFrame(tick);
  }

  function setHotConduits(list) {
    hotSet = new Set(list);
  }

  // ---- Living Decision Flowchart Particles (Theme-Aware & Always Alive) ----
  function initDecisionParticles(svg) {
    if (decRaf) {
      cancelAnimationFrame(decRaf);
      decRaf = null;
    }
    const group = svg.querySelector("#decision-particles");
    if (!group) return;
    group.innerHTML = "";
    const defs = [
      { id: "de-q1-id", tone: "teal", speed: 0.45 },
      { id: "de-q1-shift", tone: "blue", speed: 0.72 },
      { id: "de-q1-novla", tone: "blue", speed: 0.45 },
      { id: "de-shift-form", tone: "blue", speed: 0.72 },
      { id: "de-novla-form", tone: "blue", speed: 0.48 },
      { id: "de-form-gate", tone: "teal", speed: 0.76 },
      { id: "de-id-off", tone: "teal", speed: 0.34 },
      { id: "de-gate-off", tone: "teal", speed: 0.85 },
      { id: "de-gate-semi", tone: "amber", speed: 0.85 },
    ];
    const items = [];
    defs.forEach((d, idx) => {
      const path = svg.querySelector("#" + d.id);
      if (!path) return;
      const len = path.getTotalLength();
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "3.4");
      c.setAttribute("fill", `var(--vis-${d.tone})`);
      c.setAttribute("stroke", "var(--vis-card)");
      c.setAttribute("stroke-width", "1.1");
      group.appendChild(c);
      items.push({ el: c, path, len, id: d.id, phase: (idx * 0.23) % 1, speed: d.speed });
    });
    let last = performance.now();
    function tick(now) {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      for (const it of items) {
        const active = hotDecisionSet.has(it.id);
        it.el.setAttribute("opacity", active ? "0.96" : "0");
        if (!active) continue;
        it.phase = (it.phase + dt * it.speed) % 1;
        const pt = it.path.getPointAtLength(it.phase * it.len);
        it.el.setAttribute("cx", pt.x.toFixed(1));
        it.el.setAttribute("cy", pt.y.toFixed(1));
      }
      decRaf = requestAnimationFrame(tick);
    }
    decRaf = requestAnimationFrame(tick);
  }

  function setHotDecisionEdges(list) {
    hotDecisionSet = new Set(list);
  }

  // ---- T1: Simultaneous Split Compare + Interactive Modes ----
  function runT1(container, controls) {
    stopLab();
    const { canvas, ctx, w, h } = setupCanvas(container);
    let mode = "split";
    let normTarget = { x: 0.72, y: 0.56 };
    let t = 0;

    controls.innerHTML = `
      <div class="seg seg-compact" role="tablist" aria-label="T1 action modes">
        <button class="seg-btn active" data-m="split" type="button">Split compare</button>
        <button class="seg-btn" data-m="marked" type="button">2D mark</button>
        <button class="seg-btn" data-m="prim" type="button">3D primitive</button>
      </div>
      <span>Click tabletop to move mug</span>`;
    controls.querySelectorAll("[data-m]").forEach((b) => {
      b.onclick = () => {
        mode = b.dataset.m;
        t = 0;
        controls.querySelectorAll("[data-m]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });
    canvas.onclick = (e) => {
      const r = canvas.getBoundingClientRect();
      const cx = (e.clientX - r.left) * (w / r.width);
      const cy = (e.clientY - r.top) * (h / r.height);
      if (mode === "split") {
        const halfW = (w - 52) / 2;
        const localX = cx < w / 2 ? (cx - 18) / halfW : (cx - (w / 2 + 8)) / halfW;
        const localY = (cy - 18) / (h - 36);
        normTarget = {
          x: Math.max(0.44, Math.min(0.84, localX)),
          y: Math.max(0.32, Math.min(0.76, localY)),
        };
      } else {
        normTarget = {
          x: Math.max(0.34, Math.min(0.85, (cx - 28) / (w - 56))),
          y: Math.max(0.26, Math.min(0.76, (cy - 22) / (h - 44))),
        };
      }
      t = 0;
    };

    function drawTabletop(px, py, pw, ph, variant, compact, P) {
      rrect(ctx, px, py, pw, ph, 10);
      ctx.fillStyle = P.panelBg;
      ctx.fill();
      ctx.strokeStyle = variant === "pose" ? P.redBorder : P.tealBorder;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      const base = { x: px + pw * 0.14, y: py + ph * 0.60 };
      const target = { x: px + pw * normTarget.x, y: py + ph * normTarget.y };

      if (compact) {
        ctx.fillStyle = variant === "pose" ? P.redInk : P.tealInk;
        ctx.font = "600 12px 'Inter', sans-serif";
        ctx.fillText(variant === "pose" ? "Direct 3D pose · 17.3%" : "2D mark + sub-goal to VLA · 51.9%", px + 14, py + 24);
      }

      ctx.beginPath();
      ctx.arc(base.x, base.y, pw * 0.56, -0.72, 0.72);
      ctx.strokeStyle = P.grid;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 6]);
      ctx.stroke();
      ctx.setLineDash([]);

      const errScale = compact ? 0.68 : 1;
      const missOffset = variant === "pose" ? { x: -46 * errScale, y: -32 * errScale } : { x: 0, y: 0 };
      const aim = { x: target.x + missOffset.x, y: target.y + missOffset.y };
      const ease = Math.min(1, t / 0.65);
      const s = ease * ease * (3 - 2 * ease);
      const lift = t > 0.72 && variant !== "pose" ? (t - 0.72) / 0.28 : 0;

      const startX = base.x + pw * 0.15;
      const startY = base.y - ph * 0.10;
      const ee = {
        x: startX + (aim.x - startX) * s,
        y: startY + (aim.y - startY) * s - lift * (compact ? 30 : 38),
      };
      const mugY = target.y - (variant !== "pose" ? lift * (compact ? 30 : 38) : 0);

      if (variant === "marked") {
        const pulse = (compact ? 14 : 18) + Math.sin(t * Math.PI * 6) * 3.5;
        ctx.strokeStyle = P.teal;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(target.x, target.y, pulse, 0, Math.PI * 2);
        ctx.stroke();
        const ch = compact ? 18 : 24;
        ctx.beginPath();
        ctx.moveTo(target.x - ch, target.y); ctx.lineTo(target.x + ch, target.y);
        ctx.moveTo(target.x, target.y - ch); ctx.lineTo(target.x, target.y + ch);
        ctx.stroke();
        tag(ctx, target.x - 42, target.y + (compact ? 24 : 30), "2D pin (u,v)", P.tealBg, P.tealInk, P.tealBorder);
      } else if (variant === "prim") {
        ctx.save();
        ctx.translate(target.x, target.y);
        ctx.rotate(-0.35);
        ctx.strokeStyle = P.blue;
        ctx.lineWidth = 1.8;
        ctx.strokeRect(-26, -18, 52, 36);
        ctx.strokeStyle = P.yawLine;
        ctx.beginPath(); ctx.moveTo(-34, 0); ctx.lineTo(34, 0); ctx.stroke();
        ctx.restore();
        tag(ctx, target.x - 52, target.y + 30, "3D OBB + yaw", P.blueBg, P.blueInk, P.blueBorder);
      } else {
        ctx.strokeStyle = P.red;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(target.x, target.y); ctx.lineTo(aim.x, aim.y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(aim.x, aim.y, compact ? 9 : 12, 0, Math.PI * 2);
        ctx.strokeStyle = P.red; ctx.stroke();
        tag(ctx, Math.max(px + 10, aim.x - 38), Math.max(py + 34, aim.y - 32), "Error 4.8 cm", P.redBg, P.redInk, P.redBorder);
      }

      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.quadraticCurveTo((base.x + aim.x) * 0.5, Math.min(base.y, aim.y) - (compact ? 42 : 62), aim.x, aim.y);
      ctx.strokeStyle = variant === "pose" ? P.redBorder : P.tealBorder;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = P.mug;
      ctx.beginPath(); ctx.arc(target.x, mugY, compact ? 12 : 15, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = P.mugStroke; ctx.lineWidth = 2; ctx.stroke();

      const elbow = { x: (base.x + ee.x) * 0.5 - (compact ? 8 : 12), y: (base.y + ee.y) * 0.5 - (compact ? 34 : 46) };
      ctx.strokeStyle = P.arm; ctx.lineWidth = compact ? 7 : 9; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(base.x, base.y); ctx.lineTo(elbow.x, elbow.y); ctx.lineTo(ee.x, ee.y); ctx.stroke();
      ctx.fillStyle = P.blue;
      ctx.beginPath(); ctx.arc(base.x, base.y, compact ? 11 : 14, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = P.elbow;
      ctx.beginPath(); ctx.arc(elbow.x, elbow.y, compact ? 5.5 : 7, 0, Math.PI * 2); ctx.fill();

      const closed = t > 0.66;
      const spread = closed ? (variant === "pose" ? 3 : (compact ? 11 : 13)) : (compact ? 15 : 18);
      ctx.strokeStyle = variant === "pose" && closed ? P.red : P.blue;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(ee.x - spread, ee.y - 7); ctx.lineTo(ee.x - spread, ee.y + 9);
      ctx.moveTo(ee.x + spread, ee.y - 7); ctx.lineTo(ee.x + spread, ee.y + 9);
      ctx.stroke();

      if (t > 0.72) {
        if (variant === "pose") {
          tag(ctx, px + pw - (compact ? 114 : 152), py + ph - 33, compact ? "Empty · miss" : "Empty grasp · 17.3%", P.redBg, P.redInk, P.redBorder);
        } else if (variant === "marked") {
          tag(ctx, px + pw - (compact ? 110 : 148), py + ph - 33, compact ? "VLA · grasp" : "VLA grasp · 51.9%", P.tealBg, P.tealInk, P.tealBorder);
        } else {
          tag(ctx, px + pw - 166, py + ph - 33, "3D primitive · exact", P.blueBg, P.blueInk, P.blueBorder);
        }
      }
    }

    function draw() {
      const P = pal();
      t = (t + 0.011) % 1;
      ctx.clearRect(0, 0, w, h);
      if (mode === "split") {
        const gap = 16;
        const pw = (w - 36 - gap) / 2;
        const ph = h - 36;
        drawTabletop(18, 18, pw, ph, "pose", true, P);
        drawTabletop(18 + pw + gap, 18, pw, ph, "marked", true, P);
      } else {
        drawTabletop(24, 20, w - 48, h - 40, mode, false, P);
      }
      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T2: Full Video + RGB-D vs 2 Frames Only ----
  function runT2(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    let full = true;
    let t = 0;
    let playing = true;

    controls.innerHTML = `
      <div class="seg seg-compact" role="tablist" aria-label="T2 observation inputs">
        <button class="seg-btn" data-m="two" type="button">2 frames only (30.3%)</button>
        <button class="seg-btn active" data-m="full" type="button">Full video + RGB-D (51.9%)</button>
      </div>
      <div class="ctrl-group">
        <span>Frame</span>
        <input class="ctrl-slider" id="t2-scrub" type="range" min="0" max="100" value="0" />
      </div>`;
    const scrub = controls.querySelector("#t2-scrub");
    controls.querySelectorAll("[data-m]").forEach((b) => {
      b.onclick = () => {
        full = b.dataset.m === "full";
        t = 0;
        playing = true;
        controls.querySelectorAll("[data-m]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });
    scrub.oninput = () => { playing = false; t = Number(scrub.value) / 100; };

    function draw() {
      const P = pal();
      if (playing) {
        t = (t + 0.0055) % 1;
        scrub.value = Math.round(t * 100);
      }
      ctx.clearRect(0, 0, w, h);

      const sw = w * 0.72;
      rrect(ctx, 20, 20, sw - 28, h - 40, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();

      const leftX = sw * 0.30, rightX = sw * 0.72, midY = h * 0.54;
      const swapP = t < 0.25 ? 0 : t < 0.72 ? (t - 0.25) / 0.47 : 1;
      const ang = swapP * Math.PI;
      const rad = (rightX - leftX) / 2;
      const cx = (leftX + rightX) / 2;

      const covA = { x: cx - Math.cos(ang) * rad, y: midY - Math.sin(ang) * 58 };
      const covB = { x: cx + Math.cos(ang) * rad, y: midY + Math.sin(ang) * 58 };
      const blind = !full && t >= 0.2 && t <= 0.76;

      if (full && swapP > 0) {
        ctx.beginPath();
        for (let i = 0; i <= 40; i++) {
          const p = (i / 40) * swapP;
          const px = cx - Math.cos(p * Math.PI) * rad;
          const py = midY - Math.sin(p * Math.PI) * 58;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = P.teal;
        ctx.lineWidth = 2.8;
        ctx.stroke();
      }

      if (t < 0.24 || full) {
        ctx.fillStyle = t < 0.24 ? P.mug : "rgba(220,38,38,0.32)";
        ctx.beginPath(); ctx.arc(covA.x, covA.y, 14, 0, Math.PI * 2); ctx.fill();
      }

      const coverAlpha = t < 0.16 ? 0.28 : 0.92;
      [covA, covB].forEach((c) => {
        ctx.fillStyle = P.coverFill(coverAlpha);
        ctx.beginPath(); ctx.arc(c.x, c.y, 26, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = P.coverStroke; ctx.lineWidth = 2; ctx.stroke();
      });

      if (blind) {
        rrect(ctx, 20, 20, sw - 28, h - 40, 10);
        ctx.fillStyle = P.blindBg; ctx.fill();
        ctx.fillStyle = P.redInk;
        ctx.font = "600 14px 'Inter', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Swap frames dropped (2-frame input)", sw * 0.5, h * 0.5);
        ctx.textAlign = "left";
      }

      if (t > 0.78) {
        const pick = full ? covA : { x: leftX, y: midY };
        ctx.strokeStyle = full ? P.green : P.red;
        ctx.lineWidth = 2.8;
        ctx.beginPath(); ctx.arc(pick.x, pick.y, 35, 0, Math.PI * 2); ctx.stroke();
        tag(ctx, pick.x - 42, pick.y - 54, full ? "Tracked hit" : "Stale guess",
          full ? P.greenBg : P.redBg, full ? P.greenInk : P.redInk, full ? P.greenBorder : P.redBorder);
      }

      for (let i = 0; i < 12; i++) {
        const fx = 50 + (i / 11) * (sw - 108);
        const kept = full || i === 0 || i === 11;
        ctx.fillStyle = kept ? P.blue : P.rail;
        ctx.beginPath(); ctx.arc(fx, h - 42, kept ? 4.8 : 3.2, 0, Math.PI * 2); ctx.fill();
      }

      const rx = sw + 8, rw = w - sw - 28;
      rrect(ctx, rx, 20, rw, h - 40, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = P.muted;
      ctx.font = "600 12px 'Inter', sans-serif";
      ctx.fillText(full ? "Sensor RGB-D" : "Estimated depth", rx + 16, 46);

      ctx.beginPath();
      for (let i = 0; i < 60; i++) {
        const px = rx + 16 + (i / 59) * (rw - 32);
        const bump = Math.exp(-Math.pow((i - 30) / 8, 2)) * 75;
        const noise = full ? 0 : Math.sin(i * 1.9 + t * 20) * 18;
        const py = h * 0.64 - bump + noise;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = full ? P.teal : P.amber;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      tag(ctx, rx + 16, h - 66, full ? "Depth +16.4%*" : "Noisy Z error",
        full ? P.tealBg : P.amberBg, full ? P.tealInk : P.amberInk, full ? P.tealBorder : P.amberBorder);

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T3: Live 25 Hz Closed-Loop vs In-Loop VLM Race ----
  function runT3(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    let elapsed = 0;
    let last = performance.now();

    controls.innerHTML = `
      <div class="ctrl-group">
        <button class="btn-stage-action" id="t3-replay" type="button">Replay race</button>
      </div>
      <span>Closed-loop CPU code completes five waypoints while in-loop VLM stalls</span>`;
    controls.querySelector("#t3-replay").onclick = () => { elapsed = 0; };

    const stops = [0.14, 0.32, 0.50, 0.68, 0.86];
    function draw(now) {
      const P = pal();
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      elapsed = (elapsed + dt) % 10.5;
      ctx.clearRect(0, 0, w, h);

      const pFast = Math.min(1, elapsed / 2.6);
      const fastX = w * (stops[0] + (stops[4] - stops[0]) * pFast);

      const segDur = 2.1;
      const segIdx = Math.min(3, Math.floor(elapsed / segDur));
      const segT = elapsed - segIdx * segDur;
      const stalling = segIdx < 4 && elapsed < 4 * segDur && segT < 1.55;
      const moveP = stalling ? 0 : Math.min(1, (segT - 1.55) / 0.55);
      const slowFrac = elapsed >= 4 * segDur ? stops[4] : stops[segIdx] + (stops[segIdx + 1] - stops[segIdx]) * moveP;
      const slowX = w * slowFrac;
      const vlmCalls = Math.min(5, Math.floor(elapsed / segDur) + 1);

      [
        { y: h * 0.30, label: "Closed-loop policy code", hz: "16.7–25 Hz · 0 VLM calls", x: fastX, color: P.teal, bg: P.tealBg, ink: P.tealInk, bdr: P.tealBorder, done: pFast >= 1, stall: false },
        { y: h * 0.72, label: "In-loop VLM reasoning", hz: `0.5–10 Hz · ${vlmCalls} VLM calls`, x: slowX, color: P.amber, bg: P.amberBg, ink: P.amberInk, bdr: P.amberBorder, done: elapsed >= 4 * segDur, stall: stalling },
      ].forEach((lane) => {
        rrect(ctx, 24, lane.y - 52, w - 48, 104, 10);
        ctx.fillStyle = P.panelBg; ctx.fill();
        ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();

        ctx.fillStyle = P.ink; ctx.font = "600 13px 'Inter', sans-serif";
        ctx.fillText(lane.label, 42, lane.y - 24);
        tag(ctx, w - 216, lane.y - 40, lane.hz, lane.bg, lane.ink, lane.bdr);

        ctx.strokeStyle = P.rail; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.moveTo(w * stops[0], lane.y + 16); ctx.lineTo(w * stops[4], lane.y + 16); ctx.stroke();
        ctx.strokeStyle = lane.color;
        ctx.beginPath(); ctx.moveTo(w * stops[0], lane.y + 16); ctx.lineTo(lane.x, lane.y + 16); ctx.stroke();

        stops.forEach((s) => {
          const sx = w * s;
          ctx.fillStyle = lane.x >= sx - 2 ? lane.color : P.dotInactive;
          ctx.beginPath(); ctx.arc(sx, lane.y + 16, 6, 0, Math.PI * 2); ctx.fill();
        });

        ctx.fillStyle = lane.color;
        ctx.beginPath(); ctx.arc(lane.x, lane.y + 16, 12, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = P.centerDot;
        ctx.beginPath(); ctx.arc(lane.x, lane.y + 16, 4.5, 0, Math.PI * 2); ctx.fill();

        if (lane.stall) {
          const spin = (elapsed * 5) % (Math.PI * 2);
          ctx.strokeStyle = P.amber; ctx.lineWidth = 2.6;
          ctx.beginPath(); ctx.arc(lane.x, lane.y + 16, 20, spin, spin + Math.PI * 1.3); ctx.stroke();
          tag(ctx, lane.x + 26, lane.y + 5, "Waiting on VLM...", P.redBg, P.redInk, P.redBorder);
        } else if (lane.done) {
          tag(ctx, w * stops[4] - 74, lane.y - 14, "Finished", P.greenBg, P.greenInk, P.greenBorder);
        }
      });

      activeRaf = requestAnimationFrame(draw);
    }
    activeRaf = requestAnimationFrame(draw);
  }

  // ---- T4: 6 Code Forms x VLM Strength ----
  function runT4(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    const models = [
      { name: "Gemini Flash", delta: 7.6, rec: "Structured templates (+7.6 pp)" },
      { name: "Claude Sonnet", delta: -5.9, rec: "Free-form Python (-5.9 pp template tax)" },
      { name: "Claude Opus", delta: -3.0, rec: "Free-form Python (-3.0 pp template tax)" },
    ];
    let idx = 0;
    let curDelta = 7.6;

    controls.innerHTML = `
      <div class="seg seg-compact" role="tablist" aria-label="T4 VLM scale">
        <button class="seg-btn active" data-i="0" type="button">Flash</button>
        <button class="seg-btn" data-i="1" type="button">Sonnet</button>
        <button class="seg-btn" data-i="2" type="button">Opus</button>
      </div>
      <span id="t4-rec">${models[0].rec}</span>`;
    controls.querySelectorAll("[data-i]").forEach((b) => {
      b.onclick = () => {
        idx = Number(b.dataset.i);
        controls.querySelectorAll("[data-i]").forEach((x) => x.classList.toggle("active", x === b));
        controls.querySelector("#t4-rec").textContent = models[idx].rec;
      };
    });

    const forms = ["Free-form", "Coro", "Rules", "BT", "PDDL", "ReKep"];
    function draw() {
      const P = pal();
      const targetD = models[idx].delta;
      curDelta += (targetD - curDelta) * 0.14;
      ctx.clearRect(0, 0, w, h);

      const cw = (w - 48 - 50) / 6;
      forms.forEach((f, i) => {
        const x = 24 + i * (cw + 10), y = 20;
        const isFree = i === 0;
        const glow = (idx === 0 && !isFree) || (idx > 0 && isFree);
        rrect(ctx, x, y, cw, 118, 8);
        ctx.fillStyle = glow ? (isFree ? P.blueBg : P.tealBg) : P.panelBg;
        ctx.fill();
        ctx.strokeStyle = glow ? (isFree ? P.blue : P.teal) : P.panelBorder;
        ctx.lineWidth = glow ? 1.8 : 1;
        ctx.stroke();

        ctx.strokeStyle = glow ? (isFree ? P.blue : P.teal) : P.faint;
        ctx.fillStyle = glow ? (isFree ? P.blue : P.teal) : P.faint;
        ctx.lineWidth = 1.8;
        const mx = x + cw / 2, my = y + 52;
        if (i === 0) {
          ctx.beginPath(); ctx.arc(mx, my, 17, 0.3, Math.PI * 1.85); ctx.stroke();
          ctx.beginPath(); ctx.arc(mx + 13, my - 11, 3.8, 0, Math.PI * 2); ctx.fill();
        } else if (i === 1) {
          [-15, 0, 15].forEach((dy) => { ctx.beginPath(); ctx.moveTo(mx - 15, my + dy); ctx.lineTo(mx + 15, my + dy); ctx.stroke(); });
        } else if (i === 2) {
          [26, 19, 11].forEach((bw, k) => { ctx.fillRect(mx - 13, my - 15 + k * 11, bw, 5); });
        } else if (i === 3) {
          ctx.beginPath(); ctx.moveTo(mx, my - 15); ctx.lineTo(mx - 15, my + 12); ctx.moveTo(mx, my - 15); ctx.lineTo(mx + 15, my + 12); ctx.stroke();
          [[0, -15], [-15, 12], [15, 12]].forEach(([dx, dy]) => { ctx.beginPath(); ctx.arc(mx + dx, my + dy, 4.2, 0, Math.PI * 2); ctx.fill(); });
        } else if (i === 4) {
          ctx.strokeRect(mx - 21, my - 9, 15, 18); ctx.strokeRect(mx + 6, my - 9, 15, 18);
          ctx.beginPath(); ctx.moveTo(mx - 6, my); ctx.lineTo(mx + 6, my); ctx.stroke();
        } else {
          [-17, 0, 17].forEach((dx) => { ctx.beginPath(); ctx.arc(mx + dx, my, 4.6, 0, Math.PI * 2); ctx.fill(); });
          ctx.beginPath(); ctx.moveTo(mx - 17, my); ctx.lineTo(mx + 17, my); ctx.stroke();
        }

        ctx.fillStyle = glow ? P.ink : P.muted;
        ctx.font = "600 12px 'Inter', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(f, mx, y + 102);
        ctx.textAlign = "left";
      });

      const by = 166, bh = h - by - 20;
      rrect(ctx, 24, by, w - 48, bh, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();

      const zeroX = w * 0.5;
      ctx.strokeStyle = P.rail; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(zeroX, by + 24); ctx.lineTo(zeroX, by + bh - 26); ctx.stroke();

      const scale = (w * 0.34) / 10;
      const bw = curDelta * scale;
      const barY = by + bh * 0.42;
      rrect(ctx, bw >= 0 ? zeroX : zeroX + bw, barY, Math.abs(bw), 32, 6);
      ctx.fillStyle = curDelta >= 0 ? P.teal : P.amber;
      ctx.fill();

      ctx.fillStyle = P.ink;
      ctx.font = "600 15px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(`${curDelta >= 0 ? "+" : ""}${curDelta.toFixed(1)} pp`, zeroX + bw + (bw >= 0 ? 50 : -50), barY + 21);
      ctx.font = "500 11.5px 'Inter', sans-serif";
      ctx.fillStyle = P.muted;
      ctx.fillText("Free-form wins   ←   0 pp   →   Templates win", zeroX, by + bh - 12);
      ctx.textAlign = "left";

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T5: Capability-Aware Task Router ----
  function runT5(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    let filter = "all";
    let t = 0;

    controls.innerHTML = `
      <div class="seg seg-compact" role="tablist" aria-label="T5 routing traffic">
        <button class="seg-btn active" data-f="all" type="button">All</button>
        <button class="seg-btn" data-f="id" type="button">In-dist (97.2%)</button>
        <button class="seg-btn" data-f="shift" type="button">Shift (97.5%)</button>
        <button class="seg-btn" data-f="contact" type="button">3D only (89.3%)</button>
      </div>
      <span>Policy code routes each task to the optimal actuator</span>`;
    controls.querySelectorAll("[data-f]").forEach((b) => {
      b.onclick = () => {
        filter = b.dataset.f;
        controls.querySelectorAll("[data-f]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });

    const rx = w * 0.36, ry = h * 0.50, ex = w * 0.70;

    function draw() {
      const P = pal();
      const lanes = [
        { key: "id", y: h * 0.22, label: "Base VLA direct", val: "97.2%", color: P.teal, bg: P.tealBg },
        { key: "shift", y: h * 0.50, label: "Code + sub-goals to VLA", val: "23.6 → 97.5%", color: P.amber, bg: P.amberBg },
        { key: "contact", y: h * 0.78, label: "3D tools + primitives", val: "89.3%", color: P.blue, bg: P.blueBg },
      ];
      t = (t + 0.008) % 1;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = P.rail; ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(46, ry); ctx.lineTo(rx - 44, ry); ctx.stroke();

      lanes.forEach((ln, li) => {
        const active = filter === "all" || filter === ln.key;
        ctx.strokeStyle = active ? ln.color : P.grid;
        ctx.lineWidth = active ? 2.5 : 1.4;
        ctx.beginPath();
        ctx.moveTo(rx + 44, ry);
        ctx.bezierCurveTo(rx + 108, ry, ex - 88, ln.y, ex, ln.y);
        ctx.stroke();

        rrect(ctx, ex, ln.y - 26, w - ex - 24, 52, 8);
        ctx.fillStyle = active ? ln.bg : P.panelBg; ctx.fill();
        ctx.strokeStyle = active ? ln.color : P.panelBorder; ctx.lineWidth = active ? 1.5 : 1; ctx.stroke();
        ctx.fillStyle = active ? P.ink : P.faint;
        ctx.font = "600 12.5px 'Inter', sans-serif";
        ctx.fillText(ln.label, ex + 14, ln.y - 4);
        ctx.fillStyle = active ? ln.color : P.faint;
        ctx.font = "600 11.5px 'JetBrains Mono', monospace";
        ctx.fillText(ln.val, ex + 14, ln.y + 15);

        if (active) {
          for (let k = 0; k < 2; k++) {
            const p = (t + k * 0.5 + li * 0.27) % 1;
            let px, py;
            if (p < 0.35) {
              const u = p / 0.35;
              px = 46 + (rx - 44 - 46) * u;
              py = ry;
            } else {
              const u = (p - 0.35) / 0.65;
              const x0 = rx + 44, y0 = ry, x1 = rx + 108, y1 = ry, x2 = ex - 88, y2 = ln.y, x3 = ex, y3 = ln.y;
              const m = 1 - u;
              px = m * m * m * x0 + 3 * m * m * u * x1 + 3 * m * u * u * x2 + u * u * u * x3;
              py = m * m * m * y0 + 3 * m * m * u * y1 + 3 * m * u * u * y2 + u * u * u * y3;
            }
            ctx.fillStyle = ln.color;
            ctx.beginPath(); ctx.arc(px, py, 5.2, 0, Math.PI * 2); ctx.fill();
          }
        }
      });

      ctx.save();
      ctx.translate(rx, ry);
      ctx.rotate(Math.PI / 4);
      rrect(ctx, -32, -32, 64, 64, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.blue; ctx.lineWidth = 2; ctx.stroke();
      ctx.restore();
      ctx.fillStyle = P.ink; ctx.font = "600 11.5px 'Inter', sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Policy", rx, ry - 3);
      ctx.fillText("router", rx, ry + 12);
      ctx.textAlign = "left";

      tag(ctx, 28, ry - 40, "Task stream", P.blueBg, P.blueInk, P.blueBorder);
      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T6: 4-Part Gated Evolution Simulator (Auto-Stepping & Looping) ----
  function runT6(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    const gatedRounds = [
      { score: 50.3, seeds: [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], tag: "R0 · Draft" },
      { score: 62.0, seeds: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0], tag: "R1 · Promoted (+1)" },
      { score: 62.0, seeds: [1, 1, 0, 0, 0, 1, 1, 1, 1, 0], tag: "R2 · Rejected (3 reg) to near-miss", rejected: true },
      { score: 78.4, seeds: [1, 1, 1, 1, 1, 1, 1, 1, 0, 0], tag: "R3 · Merged near-miss (+2)" },
      { score: 88.9, seeds: [1, 1, 1, 1, 1, 1, 1, 1, 1, 0], tag: "R4 · Promoted (88.9%)" },
      { score: 88.9, seeds: [1, 1, 1, 1, 1, 1, 1, 1, 1, 0], tag: "R5 · Progress tie-break" },
      { score: 90.2, seeds: [1, 1, 1, 1, 1, 1, 1, 1, 1, 0], tag: "R6 · Refined" },
      { score: 91.7, seeds: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], tag: "R8 · Frozen (91.7%*)" },
    ];
    const ungatedRounds = [
      { score: 50.3, seeds: [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], tag: "R0 · Draft" },
      { score: 62.0, seeds: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0], tag: "R1 · Accepted" },
      { score: 48.0, seeds: [0, 0, 1, 1, 1, 1, 1, 0, 0, 0], tag: "R2 · Unchecked regression" },
      { score: 59.0, seeds: [1, 1, 0, 0, 1, 1, 1, 1, 0, 0], tag: "R3 · Drift" },
      { score: 38.0, seeds: [0, 0, 0, 1, 1, 1, 1, 0, 0, 0], tag: "R4 · Cliff collapse" },
      { score: 54.0, seeds: [1, 1, 1, 0, 0, 1, 1, 0, 0, 0], tag: "R5 · Oscillating" },
      { score: 45.0, seeds: [0, 1, 1, 0, 1, 0, 1, 0, 1, 0], tag: "R6 · Regressed" },
      { score: 52.0, seeds: [1, 0, 1, 0, 1, 1, 0, 1, 0, 0], tag: "R8 · Unstable peak lost" },
    ];

    let gated = true, step = 0, timer = 0;
    controls.innerHTML = `
      <div class="ctrl-group">
        <div class="seg seg-compact" role="tablist" aria-label="T6 evolution gating">
          <button class="seg-btn active" data-g="1" type="button">Gated (&le;2 reg)</button>
          <button class="seg-btn" data-g="0" type="button">Ungated ablation</button>
        </div>
        <button class="btn-stage-action" id="t6-play" type="button">Replay</button>
      </div>
      <span id="t6-status">R0 · Draft</span>`;
    controls.querySelectorAll("[data-g]").forEach((b) => {
      b.onclick = () => {
        gated = b.dataset.g === "1";
        step = 0;
        timer = 0;
        controls.querySelectorAll("[data-g]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });
    controls.querySelector("#t6-play").onclick = () => { step = 0; timer = 0; };

    function draw() {
      const P = pal();
      const seq = gated ? gatedRounds : ungatedRounds;
      timer += 1;
      const holdFrames = step === seq.length - 1 ? 110 : 54;
      if (timer > holdFrames) {
        timer = 0;
        step = (step + 1) % seq.length;
      }
      const cur = seq[step];
      controls.querySelector("#t6-status").textContent = cur.tag;
      ctx.clearRect(0, 0, w, h);

      const lw = w * 0.44;
      rrect(ctx, 20, 20, lw - 24, h - 40, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = P.muted; ctx.font = "600 12px 'Inter', sans-serif";
      ctx.fillText("Training seeds (10 episodes)", 36, 46);

      const tileW = (lw - 76) / 5;
      cur.seeds.forEach((ok, i) => {
        const col = i % 5, row = Math.floor(i / 5);
        const tx = 36 + col * (tileW + 6), ty = 66 + row * 68;
        rrect(ctx, tx, ty, tileW, 56, 6);
        ctx.fillStyle = ok ? P.tealBg : P.redBg;
        ctx.fill();
        ctx.strokeStyle = ok ? P.tealBorder : P.redBorder;
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = ok ? P.tealInk : P.redInk;
        ctx.font = "600 12px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(`S${i}`, tx + tileW / 2, ty + 25);
        ctx.font = "500 10.5px 'Inter', sans-serif";
        ctx.fillText(ok ? "Pass" : "Fail", tx + tileW / 2, ty + 43);
        ctx.textAlign = "left";
      });

      tag(ctx, 36, h - 66,
        cur.rejected ? "Gate blocked (>2 reg) · near-miss" : (gated ? "Gate active · <=2 reg allowed" : "No gate · blind overwrite"),
        cur.rejected ? P.amberBg : (gated ? P.tealBg : P.redBg),
        cur.rejected ? P.amberInk : (gated ? P.tealInk : P.redInk),
        cur.rejected ? P.amberBorder : (gated ? P.tealBorder : P.redBorder));

      const rx = lw + 6, rw = w - lw - 26;
      rrect(ctx, rx, 20, rw, h - 40, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = P.muted; ctx.font = "600 12px 'Inter', sans-serif";
      ctx.fillText("Champion score across rounds", rx + 18, 46);

      const gx = rx + 42, gy = 68, gw = rw - 64, gh = h - 122;
      [100, 75, 50, 25].forEach((val) => {
        const y = gy + gh * (1 - val / 100);
        ctx.strokeStyle = P.grid; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(gx, y); ctx.lineTo(gx + gw, y); ctx.stroke();
        ctx.fillStyle = P.faint; ctx.font = "500 10.5px 'JetBrains Mono', monospace";
        ctx.fillText(`${val}%`, gx - 34, y + 3);
      });

      [
        { arr: gated ? ungatedRounds : gatedRounds, col: P.rail, max: 7, dash: [4, 4] },
        { arr: seq, col: gated ? P.teal : P.amber, max: step, dash: [] },
      ].forEach((line) => {
        ctx.strokeStyle = line.col; ctx.lineWidth = line.dash.length ? 1.5 : 2.8;
        ctx.setLineDash(line.dash);
        ctx.beginPath();
        for (let i = 0; i <= line.max; i++) {
          const px = gx + (i / (seq.length - 1)) * gw;
          const py = gy + gh * (1 - line.arr[i].score / 100);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      });

      const cx = gx + (step / (seq.length - 1)) * gw;
      const cy = gy + gh * (1 - cur.score / 100);
      ctx.fillStyle = gated ? P.teal : P.amber;
      ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
      tag(ctx, Math.min(cx - 24, rx + rw - 84), Math.max(gy, cy - 32), `${cur.score.toFixed(1)}%`, P.tagDarkBg, P.tagDarkInk, P.panelBorder);

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T7: Watchdog Jaw Oscilloscope + Semi-Online Rescue ----
  function runT7(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    let tier = "semi";
    let t = 0;

    controls.innerHTML = `
      <div class="seg seg-compact" role="tablist" aria-label="T7 recovery modes">
        <button class="seg-btn" data-t="offline" type="button">Offline (65.6%)</button>
        <button class="seg-btn active" data-t="semi" type="button">Semi-online (77.3%)</button>
        <button class="seg-btn" data-t="full" type="button">Full-online</button>
      </div>
      <span>Watchdog detects jaw drop, runs three rescue turns, then hands back</span>`;
    controls.querySelectorAll("[data-t]").forEach((b) => {
      b.onclick = () => {
        tier = b.dataset.t;
        t = 0;
        controls.querySelectorAll("[data-t]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });

    function jawAt(p) {
      if (p < 0.16) return 75;
      if (p < 0.38) return 38;
      if (tier === "offline") return 3;
      if (tier === "semi") {
        if (p < 0.50) return 3;
        if (p < 0.62) return 72;
        return 38;
      }
      return p < 0.85 ? 45 + Math.sin(p * 30) * 18 : 38;
    }

    function draw() {
      const P = pal();
      t = (t + (tier === "full" ? 0.0022 : 0.0052)) % 1;
      ctx.clearRect(0, 0, w, h);

      rrect(ctx, 20, 18, w - 40, 124, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();

      const sx = 54, ex = w - 54, ty = 86;
      ctx.strokeStyle = P.rail; ctx.lineWidth = 6; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(ex, ty); ctx.stroke();

      const curX = sx + (ex - sx) * t;
      if (tier === "semi") {
        const dropX = sx + (ex - sx) * 0.40, hbX = sx + (ex - sx) * 0.65;
        ctx.strokeStyle = P.blue; ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(Math.min(curX, dropX), ty); ctx.stroke();
        if (curX > dropX) {
          ctx.strokeStyle = P.amber; ctx.beginPath(); ctx.moveTo(dropX, ty); ctx.lineTo(Math.min(curX, hbX), ty); ctx.stroke();
        }
        if (curX > hbX) {
          ctx.strokeStyle = P.teal; ctx.beginPath(); ctx.moveTo(hbX, ty); ctx.lineTo(curX, ty); ctx.stroke();
        }
        [0.45, 0.53, 0.60].forEach((sp, idx) => {
          if (t >= sp) {
            const px = sx + (ex - sx) * sp;
            ctx.fillStyle = P.amber;
            ctx.beginPath(); ctx.arc(px, ty - 26, 5.5, 0, Math.PI * 2); ctx.fill();
            ctx.fillStyle = P.amberInk; ctx.font = "600 10px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
            ctx.fillText(`VLM #${idx + 1}`, px, ty - 38); ctx.textAlign = "left";
          }
        });
        if (t > 0.66) tag(ctx, hbX - 10, ty + 14, "Handback to 25 Hz", P.tealBg, P.tealInk, P.tealBorder);
      } else if (tier === "offline") {
        ctx.strokeStyle = t > 0.40 ? P.red : P.blue;
        ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(curX, ty); ctx.stroke();
        if (t > 0.42) tag(ctx, sx + (ex - sx) * 0.42, ty - 42, "Object slipped · no recovery", P.redBg, P.redInk, P.redBorder);
      } else {
        ctx.strokeStyle = P.amber;
        ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(curX, ty); ctx.stroke();
        for (let i = 0; i < 10; i++) {
          const px = sx + (ex - sx) * (i / 10);
          if (px <= curX) { ctx.fillStyle = P.amber; ctx.beginPath(); ctx.arc(px, ty - 22, 4, 0, Math.PI * 2); ctx.fill(); }
        }
        tag(ctx, sx, ty - 48, "VLM called every step (high latency)", P.amberBg, P.amberInk, P.amberBorder);
      }

      ctx.fillStyle = P.ink;
      ctx.beginPath(); ctx.arc(curX, ty, 7.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = P.centerDot;
      ctx.beginPath(); ctx.arc(curX, ty, 3, 0, Math.PI * 2); ctx.fill();

      const oy = 158, oh = h - oy - 18;
      rrect(ctx, 20, oy, w - 40, oh, 10);
      ctx.fillStyle = P.panelBg; ctx.fill();
      ctx.strokeStyle = P.panelBorder; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = P.muted; ctx.font = "600 12px 'Inter', sans-serif";
      ctx.fillText("Watchdog gripper jaw sensor (mm)", 38, oy + 24);

      const emptyY = oy + oh - 26;
      ctx.strokeStyle = P.redBorder; ctx.setLineDash([5, 5]); ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(38, emptyY); ctx.lineTo(w - 38, emptyY); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = P.redInk; ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      ctx.fillText("empty_jaw (8 mm)", w - 150, emptyY - 6);

      ctx.strokeStyle = tier === "offline" && t > 0.38 ? P.red : P.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      const samples = 120;
      for (let i = 0; i <= Math.floor(t * samples); i++) {
        const p = i / samples;
        const wx = 38 + p * (w - 76);
        const wy = oy + oh - 16 - (jawAt(p) / 85) * (oh - 54);
        if (i === 0) ctx.moveTo(wx, wy); else ctx.lineTo(wx, wy);
      }
      ctx.stroke();

      if (tier === "semi" && t >= 0.40 && t <= 0.65) {
        tag(ctx, w * 0.41, oy + 36, "Trigger: drop", P.redBg, P.redInk, P.redBorder);
      }

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  const RUNNERS = { T1: runT1, T2: runT2, T3: runT3, T4: runT4, T5: runT5, T6: runT6, T7: runT7 };

  // ---- Crisp SVG Dumbbell / Range Chart (Table 2) ----
  function renderResultsChart(el, legendEl, mode, data) {
    const rows = mode === "top" ? data.top : data.bottom;
    const rowH = 38, padT = 16, padL = 188, padR = 88, w = 880;
    const h = padT + rows.length * rowH + 28;
    const chartW = w - padL - padR;

    if (mode === "top") {
      legendEl.innerHTML = `
        <span><i class="dot" style="background:#94A3B8"></i>VLA alone (rerun)</span>
        <span><i class="dot blue"></i>X-Harness (Opus)</span>
        <span><i class="dot teal"></i>Gain (pp)</span>`;
    } else {
      legendEl.innerHTML = `
        <span><i class="dot" style="background:#94A3B8"></i>Official VLA</span>
        <span><i class="dot blue"></i>Offline</span>
        <span><i class="dot amber"></i>Best online or rescue</span>`;
    }

    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Benchmark success rate visual chart">`;
    [0, 25, 50, 75, 100].forEach((v) => {
      const x = padL + (v / 100) * chartW;
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${h - 24}" stroke="var(--line)" stroke-dasharray="3 4"/>`;
      svg += `<text x="${x}" y="${h - 6}" text-anchor="middle" font-family="var(--font-mono)" font-size="11" fill="var(--ink-muted)">${v}%</text>`;
    });

    rows.forEach((r, i) => {
      const y = padT + i * rowH + 19;
      const d = `${i * 42}ms`;
      const dEnd = `${i * 42 + 240}ms`;
      svg += `<line x1="${padL}" y1="${y}" x2="${padL + chartW}" y2="${y}" stroke="var(--line)" opacity="0.5"/>`;
      svg += `<text x="${padL - 14}" y="${y + 4}" text-anchor="end" font-family="var(--font-sans)" font-size="12.5" font-weight="500" fill="var(--ink)">${r.name}</text>`;
      if (mode === "top") {
        const base = r.rerun;
        const bestVal = r.best === "sonnet" ? r.sonnet : r.opus;
        if (base != null) {
          const x1 = padL + (base / 100) * chartW;
          const x2 = padL + (bestVal / 100) * chartW;
          const segLen = Math.max(4, Math.abs(x2 - x1));
          svg += `<line class="res-line" style="--len:${segLen.toFixed(1)};--rd:${d}" x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="var(--accent)" stroke-width="4.5" stroke-linecap="round" opacity="0.88"/>`;
          svg += `<circle class="res-dot" style="--rd:${d}" cx="${x1}" cy="${y}" r="5" fill="#94A3B8"/>`;
          svg += `<circle class="res-dot" style="--rd:${dEnd}" cx="${x2}" cy="${y}" r="6" fill="var(--accent)"/>`;
        } else {
          const x2 = padL + (bestVal / 100) * chartW;
          svg += `<rect class="res-bar" style="--rd:${d}" x="${padL}" y="${y - 4.5}" width="${x2 - padL}" height="9" rx="4.5" fill="var(--accent)" opacity="0.88"/>`;
        }
        const deltaTxt = r.gain != null ? `${r.gain >= 0 ? "+" : ""}${r.gain.toFixed(1)}` : `${bestVal.toFixed(1)}%`;
        const col = r.gain != null && r.gain < 0 ? "var(--ink-muted)" : "var(--teal)";
        svg += `<text x="${w - padR + 14}" y="${y + 4}" font-family="var(--font-mono)" font-size="12" font-weight="600" fill="${col}">${deltaTxt}</text>`;
      } else {
        const xOff = padL + (r.official / 100) * chartW;
        const xOfl = padL + (r.offline / 100) * chartW;
        const bestVal = r.best === "semi" ? r.semi : r.full;
        const xBest = padL + (bestVal / 100) * chartW;
        const segLen = Math.max(4, Math.abs(xBest - xOff));
        svg += `<line class="res-line" style="--len:${segLen.toFixed(1)};--rd:${d}" x1="${xOff}" y1="${y}" x2="${xBest}" y2="${y}" stroke="var(--amber)" stroke-width="4.5" stroke-linecap="round" opacity="0.88"/>`;
        svg += `<circle class="res-dot" style="--rd:${d}" cx="${xOff}" cy="${y}" r="5" fill="#94A3B8"/>`;
        svg += `<circle class="res-dot" style="--rd:${dEnd}" cx="${xOfl}" cy="${y}" r="5" fill="var(--accent)"/>`;
        svg += `<circle class="res-dot" style="--rd:${dEnd}" cx="${xBest}" cy="${y}" r="6" fill="var(--amber)"/>`;
        svg += `<text x="${w - padR + 14}" y="${y + 4}" font-family="var(--font-mono)" font-size="12" font-weight="600" fill="var(--teal)">+${r.gain.toFixed(1)}</text>`;
      }
    });
    svg += "</svg>";
    el.innerHTML = svg;
  }

  // ---- Theme-Aware Miniature Scientific SVGs for All-Seven Index Grid ----
  function miniTakeawaySvg(id) {
    const map = {
      T1: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="118" height="76" rx="6" fill="var(--vis-bg)" stroke="rgba(220,38,38,0.32)"/>
        <text x="14" y="21" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="var(--err)">3D pose · 17.3%</text>
        <path d="M 20 64 Q 54 32 76 42" fill="none" stroke="var(--err)" stroke-width="1.8" stroke-dasharray="3 3"/>
        <circle cx="96" cy="54" r="6.5" fill="#DC2626"/><circle cx="76" cy="42" r="4.8" fill="none" stroke="var(--err)" stroke-width="1.5"/>
        <rect x="136" y="6" width="118" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-teal-line)"/>
        <text x="144" y="21" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="var(--vis-teal)">2D pin · 51.9%</text>
        <path d="M 150 64 Q 186 28 220 52" fill="none" stroke="var(--vis-teal)" stroke-width="2"/>
        <circle cx="220" cy="52" r="12" fill="none" stroke="var(--vis-teal)" stroke-width="1.4"/>
        <circle cx="220" cy="52" r="6.5" fill="#DC2626"/>
      </svg>`,
      T2: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="248" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-border)"/>
        <path d="M 28 54 Q 90 16 144 54" fill="none" stroke="var(--vis-teal)" stroke-width="2.4"/>
        <circle cx="28" cy="54" r="6.5" fill="#DC2626" opacity="0.45"/><circle cx="144" cy="54" r="8.5" fill="#EAB308" stroke="var(--vis-teal)" stroke-width="1.8"/>
        <g fill="var(--vis-blue)"><circle cx="28" cy="70" r="2.4"/><circle cx="44" cy="70" r="2.4"/><circle cx="60" cy="70" r="2.4"/><circle cx="76" cy="70" r="2.4"/><circle cx="92" cy="70" r="2.4"/><circle cx="108" cy="70" r="2.4"/><circle cx="124" cy="70" r="2.4"/><circle cx="140" cy="70" r="2.4"/></g>
        <path d="M 170 60 Q 196 18 214 36 T 240 58" fill="none" stroke="var(--vis-teal)" stroke-width="2"/>
        <text x="172" y="23" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="var(--vis-teal)">RGB-D +16.4*</text>
      </svg>`,
      T3: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="248" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-border)"/>
        <text x="18" y="24" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="var(--vis-teal)">Policy code · 16.7–25 Hz</text>
        <line x1="18" y1="35" x2="238" y2="35" stroke="var(--vis-teal)" stroke-width="3.6" stroke-linecap="round"/>
        <circle cx="238" cy="35" r="4.5" fill="var(--vis-teal)"/>
        <text x="18" y="56" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="var(--vis-amber)">In-loop VLM · 0.5–10 Hz</text>
        <line x1="18" y1="67" x2="238" y2="67" stroke="var(--vis-border-strong)" stroke-width="3.6" stroke-linecap="round"/>
        <line x1="18" y1="67" x2="88" y2="67" stroke="var(--vis-amber)" stroke-width="3.6" stroke-dasharray="14 10" stroke-linecap="round"/>
        <circle cx="92" cy="67" r="4.5" fill="var(--vis-amber)"/>
      </svg>`,
      T4: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="248" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-border)"/>
        <line x1="130" y1="16" x2="130" y2="72" stroke="var(--vis-border-strong)" stroke-width="1.2"/>
        <rect x="130" y="20" width="76" height="12" rx="3" fill="var(--vis-teal)"/>
        <text x="212" y="29" font-family="JetBrains Mono,monospace" font-size="9" font-weight="600" fill="var(--vis-teal)">+7.6</text>
        <rect x="72" y="38" width="58" height="12" rx="3" fill="var(--vis-amber)"/>
        <text x="40" y="47" font-family="JetBrains Mono,monospace" font-size="9" font-weight="600" fill="var(--vis-amber)">-5.9</text>
        <rect x="100" y="56" width="30" height="12" rx="3" fill="var(--vis-amber)" opacity="0.72"/>
        <text x="68" y="65" font-family="JetBrains Mono,monospace" font-size="9" font-weight="600" fill="var(--vis-amber)">-3.0</text>
      </svg>`,
      T5: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="248" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-border)"/>
        <line x1="20" y1="44" x2="72" y2="44" stroke="var(--vis-ink-muted)" stroke-width="2.2"/>
        <polygon points="88,28 104,44 88,60 72,44" fill="var(--vis-card)" stroke="var(--vis-blue)" stroke-width="1.8"/>
        <path d="M 104 44 C 132 44 138 24 166 24" fill="none" stroke="var(--vis-teal)" stroke-width="2"/>
        <path d="M 104 44 L 166 44" fill="none" stroke="var(--vis-amber)" stroke-width="2.2"/>
        <path d="M 104 44 C 132 44 138 64 166 64" fill="none" stroke="var(--vis-blue)" stroke-width="2"/>
        <text x="172" y="27" font-family="JetBrains Mono,monospace" font-size="9" font-weight="600" fill="var(--vis-teal)">VLA 97.2%</text>
        <text x="172" y="47" font-family="JetBrains Mono,monospace" font-size="9" font-weight="600" fill="var(--vis-amber)">Shift 97.5%</text>
        <text x="172" y="67" font-family="JetBrains Mono,monospace" font-size="9" font-weight="600" fill="var(--vis-blue)">3D 89.3%</text>
      </svg>`,
      T6: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="248" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-border)"/>
        <polyline points="22,62 58,52 94,64 130,54 166,69 202,58 236,61" fill="none" stroke="var(--vis-amber)" opacity="0.58" stroke-width="1.6" stroke-dasharray="4 3"/>
        <polyline points="22,62 58,50 94,50 130,36 166,26 202,24 236,21" fill="none" stroke="var(--vis-teal)" stroke-width="2.6"/>
        <circle cx="236" cy="21" r="4.2" fill="var(--vis-teal)"/>
        <text x="156" y="19" font-family="Inter,sans-serif" font-size="9" font-weight="600" fill="var(--vis-teal)">Gated 91.7*</text>
      </svg>`,
      T7: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="6" y="6" width="248" height="76" rx="6" fill="var(--vis-bg)" stroke="var(--vis-border)"/>
        <line x1="18" y1="64" x2="240" y2="64" stroke="var(--err)" opacity="0.45" stroke-dasharray="4 4"/>
        <polyline points="20,28 56,28 74,44 102,44 114,66 138,66 154,28 174,44 238,44" fill="none" stroke="var(--vis-blue)" stroke-width="2"/>
        <rect x="110" y="16" width="52" height="16" rx="4" fill="var(--vis-amber-tint)" stroke="var(--vis-amber-line)"/>
        <text x="136" y="27" text-anchor="middle" font-family="Inter,sans-serif" font-size="8.5" font-weight="600" fill="var(--vis-amber)">Rescue</text>
        <text x="182" y="34" font-family="Inter,sans-serif" font-size="8.5" font-weight="600" fill="var(--vis-teal)">25 Hz back</text>
      </svg>`,
    };
    return map[id] || "";
  }

  return {
    initArchParticles,
    setHotConduits,
    initDecisionParticles,
    setHotDecisionEdges,
    runLab(id, viewport, controls) {
      if (RUNNERS[id]) RUNNERS[id](viewport, controls);
    },
    stopLab,
    renderResultsChart,
    miniTakeawaySvg,
  };
})();
