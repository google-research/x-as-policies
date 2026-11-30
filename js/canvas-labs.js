// 60 FPS Visual-First Interactive Canvas Labs (T1-T7), Living Architecture Particles, and SVG Results Chart
window.XH_LABS = (() => {
  let activeRaf = null;
  let archRaf = null;
  let hotSet = new Set();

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
    const h = Math.max(320, rect.height || 340);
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

  function pill(ctx, x, y, text, bg, fg) {
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    const tw = ctx.measureText(text).width;
    rrect(ctx, x, y, tw + 18, 22, 11);
    ctx.fillStyle = bg;
    ctx.fill();
    ctx.fillStyle = fg;
    ctx.fillText(text, x + 9, y + 14.5);
  }

  // ---- Living 6-Layer Architecture SVG Signal Particles ----
  function initArchParticles(svg) {
    if (archRaf) cancelAnimationFrame(archRaf);
    const group = svg.querySelector("#arch-particles");
    if (!group) return;
    group.innerHTML = "";
    const defs = [
      { id: "c-l1-l2", color: "#60A5FA", count: 2, speed: 0.42 },
      { id: "c-l2-l3", color: "#60A5FA", count: 2, speed: 0.42 },
      { id: "c-l3-l4", color: "#60A5FA", count: 2, speed: 0.55 },
      { id: "c-l4-l3", color: "#93C5FD", count: 2, speed: 0.55 },
      { id: "c-l4-l5", color: "#2DD4BF", count: 3, speed: 0.16 },
      { id: "c-l5-l2", color: "#2DD4BF", count: 2, speed: 0.22 },
      { id: "c-l3-l6", color: "#FB923C", count: 1, speed: 0.28 },
      { id: "c-l6-l4", color: "#FB923C", count: 2, speed: 0.25 },
    ];
    const items = [];
    defs.forEach((d) => {
      const path = svg.querySelector("#" + d.id);
      if (!path) return;
      const len = path.getTotalLength();
      for (let i = 0; i < d.count; i++) {
        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("r", "3.8");
        c.setAttribute("fill", d.color);
        c.setAttribute("filter", "url(#glow-soft)");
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
        it.el.setAttribute("opacity", active ? "0.95" : "0.08");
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

  // ---- T1: Simultaneous Split Compare + Interactive Modes ----
  function runT1(container, controls) {
    stopLab();
    const { canvas, ctx, w, h } = setupCanvas(container);
    let mode = "split"; // split | marked | prim
    let normTarget = { x: 0.72, y: 0.56 };
    let t = 0;

    controls.innerHTML = `
      <div class="ctrl-group">
        <button class="ctrl-btn teal active" data-m="split" type="button">Split Compare (17.3% vs 51.9%)</button>
        <button class="ctrl-btn" data-m="marked" type="button">2D Mark Interactive</button>
        <button class="ctrl-btn" data-m="prim" type="button">3D Perception → Primitive</button>
      </div>
      <span>Click tabletop to move mug</span>`;
    controls.querySelectorAll("[data-m]").forEach((b) => {
      b.onclick = () => {
        mode = b.dataset.m; t = 0;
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

    function drawTabletop(px, py, pw, ph, variant, compact) {
      rrect(ctx, px, py, pw, ph, 14);
      ctx.fillStyle = "#111C33";
      ctx.fill();
      ctx.strokeStyle = variant === "pose" ? "rgba(248,113,113,0.28)" : "rgba(45,212,191,0.28)";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      const base = { x: px + pw * 0.14, y: py + ph * 0.60 };
      const target = { x: px + pw * normTarget.x, y: py + ph * normTarget.y };

      // Header chip inside panel
      if (compact) {
        ctx.fillStyle = variant === "pose" ? "#FCA5A5" : "#5EEAD4";
        ctx.font = "700 11px 'JetBrains Mono', monospace";
        ctx.fillText(variant === "pose" ? "DIRECT 3D POSE · 17.3%" : "2D MARK + SUB-GOAL → VLA · 51.9%", px + 14, py + 24);
      }

      // Subtle reach arc
      ctx.beginPath();
      ctx.arc(base.x, base.y, pw * 0.56, -0.72, 0.72);
      ctx.strokeStyle = "rgba(96,165,250,0.12)";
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

      // Variant cues
      if (variant === "marked") {
        const pulse = (compact ? 14 : 18) + Math.sin(t * Math.PI * 6) * 3.5;
        ctx.strokeStyle = "#2DD4BF";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(target.x, target.y, pulse, 0, Math.PI * 2);
        ctx.stroke();
        const ch = compact ? 18 : 24;
        ctx.beginPath();
        ctx.moveTo(target.x - ch, target.y); ctx.lineTo(target.x + ch, target.y);
        ctx.moveTo(target.x, target.y - ch); ctx.lineTo(target.x, target.y + ch);
        ctx.stroke();
        pill(ctx, target.x - 46, target.y + (compact ? 24 : 30), "2D PIN (u,v)", "rgba(20,184,166,0.22)", "#5EEAD4");
      } else if (variant === "prim") {
        ctx.save();
        ctx.translate(target.x, target.y);
        ctx.rotate(-0.35);
        ctx.strokeStyle = "#38BDF8";
        ctx.lineWidth = 1.8;
        ctx.strokeRect(-26, -18, 52, 36);
        ctx.strokeStyle = "#FACC15";
        ctx.beginPath(); ctx.moveTo(-34, 0); ctx.lineTo(34, 0); ctx.stroke();
        ctx.restore();
        pill(ctx, target.x - 56, target.y + 30, "3D OBB + YAW", "rgba(56,189,248,0.22)", "#7DD3FC");
      } else {
        ctx.strokeStyle = "#F87171";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.moveTo(target.x, target.y); ctx.lineTo(aim.x, aim.y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(aim.x, aim.y, compact ? 9 : 12, 0, Math.PI * 2);
        ctx.strokeStyle = "#F87171"; ctx.stroke();
        pill(ctx, Math.max(px + 10, aim.x - 38), Math.max(py + 34, aim.y - 32), "ERR 4.8 cm", "rgba(239,68,68,0.22)", "#FCA5A5");
      }

      // Planned arc
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.quadraticCurveTo((base.x + aim.x) * 0.5, Math.min(base.y, aim.y) - (compact ? 42 : 62), aim.x, aim.y);
      ctx.strokeStyle = variant === "pose" ? "rgba(248,113,113,0.45)" : "rgba(45,212,191,0.55)";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Mug
      ctx.fillStyle = "#EF4444";
      ctx.beginPath(); ctx.arc(target.x, mugY, compact ? 12 : 15, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#FCA5A5"; ctx.lineWidth = 2; ctx.stroke();

      // 2-link arm
      const elbow = { x: (base.x + ee.x) * 0.5 - (compact ? 8 : 12), y: (base.y + ee.y) * 0.5 - (compact ? 34 : 46) };
      ctx.strokeStyle = "#CBD5E1"; ctx.lineWidth = compact ? 7 : 9; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(base.x, base.y); ctx.lineTo(elbow.x, elbow.y); ctx.lineTo(ee.x, ee.y); ctx.stroke();
      ctx.fillStyle = "#3B82F6";
      ctx.beginPath(); ctx.arc(base.x, base.y, compact ? 11 : 14, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#94A3B8";
      ctx.beginPath(); ctx.arc(elbow.x, elbow.y, compact ? 5.5 : 7, 0, Math.PI * 2); ctx.fill();

      // Gripper jaws
      const closed = t > 0.66;
      const spread = closed ? (variant === "pose" ? 3 : (compact ? 11 : 13)) : (compact ? 15 : 18);
      ctx.strokeStyle = variant === "pose" && closed ? "#F87171" : "#38BDF8";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(ee.x - spread, ee.y - 7); ctx.lineTo(ee.x - spread, ee.y + 9);
      ctx.moveTo(ee.x + spread, ee.y - 7); ctx.lineTo(ee.x + spread, ee.y + 9);
      ctx.stroke();

      // Outcome badge
      if (t > 0.72) {
        if (variant === "pose") {
          pill(ctx, px + pw - (compact ? 126 : 160), py + ph - 34, compact ? "EMPTY · MISS" : "EMPTY GRASP · 17.3%", "rgba(239,68,68,0.28)", "#FCA5A5");
        } else if (variant === "marked") {
          pill(ctx, px + pw - (compact ? 124 : 156), py + ph - 34, compact ? "VLA · GRASP" : "VLA GRASP · 51.9%", "rgba(20,184,166,0.28)", "#5EEAD4");
        } else {
          pill(ctx, px + pw - 172, py + ph - 34, "3D PRIMITIVE · EXACT", "rgba(56,189,248,0.28)", "#7DD3FC");
        }
      }
    }

    function draw() {
      t = (t + 0.011) % 1;
      ctx.clearRect(0, 0, w, h);

      if (mode === "split") {
        const gap = 16;
        const pw = (w - 36 - gap) / 2;
        const ph = h - 36;
        drawTabletop(18, 18, pw, ph, "pose", true);
        drawTabletop(18 + pw + gap, 18, pw, ph, "marked", true);
      } else {
        drawTabletop(28, 22, w - 56, h - 44, mode, false);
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
      <div class="ctrl-group">
        <button class="ctrl-btn" data-m="two" type="button">2 Frames Only (30.3%)</button>
        <button class="ctrl-btn teal active" data-m="full" type="button">Full Video + RGB-D (51.9%)</button>
      </div>
      <div class="ctrl-group">
        <span>Frame</span>
        <input class="ctrl-slider" id="t2-scrub" type="range" min="0" max="100" value="0" />
      </div>`;
    const scrub = controls.querySelector("#t2-scrub");
    controls.querySelectorAll("[data-m]").forEach((b) => {
      b.onclick = () => {
        full = b.dataset.m === "full"; t = 0; playing = true;
        controls.querySelectorAll("[data-m]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });
    scrub.oninput = () => { playing = false; t = Number(scrub.value) / 100; };

    function draw() {
      if (playing) {
        t = (t + 0.0055) % 1;
        scrub.value = Math.round(t * 100);
      }
      ctx.clearRect(0, 0, w, h);

      // Left stage: tabletop swap (72% width); right panel: depth sensor column
      const sw = w * 0.72;
      rrect(ctx, 20, 20, sw - 28, h - 40, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();

      const leftX = sw * 0.30, rightX = sw * 0.72, midY = h * 0.54;
      const swapP = t < 0.25 ? 0 : t < 0.72 ? (t - 0.25) / 0.47 : 1;
      const ang = swapP * Math.PI;
      const rad = (rightX - leftX) / 2;
      const cx = (leftX + rightX) / 2;

      const covA = { x: cx - Math.cos(ang) * rad, y: midY - Math.sin(ang) * 58 };
      const covB = { x: cx + Math.cos(ang) * rad, y: midY + Math.sin(ang) * 58 };

      // Blind zone overlay in 2-frames mode during middle frames
      const blind = !full && t >= 0.2 && t <= 0.76;

      // Track trail when full video is active
      if (full && swapP > 0) {
        ctx.beginPath();
        for (let i = 0; i <= 40; i++) {
          const p = (i / 40) * swapP;
          const px = cx - Math.cos(p * Math.PI) * rad;
          const py = midY - Math.sin(p * Math.PI) * 58;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = "#2DD4BF";
        ctx.lineWidth = 3;
        ctx.stroke();
      }

      // Red cube (visible before t=0.22, hidden under covA after)
      if (t < 0.24 || full) {
        ctx.fillStyle = t < 0.24 ? "#EF4444" : "rgba(239,68,68,0.35)";
        ctx.beginPath(); ctx.arc(covA.x, covA.y, 14, 0, Math.PI * 2); ctx.fill();
      }

      // Two identical yellow covers
      const coverAlpha = t < 0.16 ? 0.25 : 0.94;
      [covA, covB].forEach((c) => {
        ctx.fillStyle = `rgba(250,204,21,${coverAlpha})`;
        ctx.beginPath(); ctx.arc(c.x, c.y, 26, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#FEF08A"; ctx.lineWidth = 2; ctx.stroke();
      });

      if (blind) {
        rrect(ctx, 20, 20, sw - 28, h - 40, 14);
        ctx.fillStyle = "rgba(11,17,32,0.84)"; ctx.fill();
        ctx.fillStyle = "#F87171";
        ctx.font = "700 15px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText("SWAP FRAMES DROPPED (2-FRAME INPUT)", sw * 0.5, h * 0.5);
        ctx.textAlign = "left";
      }

      // Final pick indicator
      if (t > 0.78) {
        const pick = full ? covA : { x: leftX, y: midY };
        ctx.strokeStyle = full ? "#4ADE80" : "#F87171";
        ctx.lineWidth = 3;
        ctx.beginPath(); ctx.arc(pick.x, pick.y, 35, 0, Math.PI * 2); ctx.stroke();
        pill(ctx, pick.x - 42, pick.y - 54, full ? "TRACKED HIT" : "STALE GUESS", full ? "rgba(22,163,74,0.3)" : "rgba(239,68,68,0.3)", full ? "#86EFAC" : "#FCA5A5");
      }

      // Timeline dots at bottom of left panel
      for (let i = 0; i < 12; i++) {
        const fx = 50 + (i / 11) * (sw - 108);
        const kept = full || i === 0 || i === 11;
        ctx.fillStyle = kept ? "#38BDF8" : "rgba(148,163,184,0.22)";
        ctx.beginPath(); ctx.arc(fx, h - 42, kept ? 5 : 3.5, 0, Math.PI * 2); ctx.fill();
      }

      // Right panel: RGB-D Depth Profile comparison
      const rx = sw + 8, rw = w - sw - 28;
      rrect(ctx, rx, 20, rw, h - 40, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();
      ctx.fillStyle = "#94A3B8";
      ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillText(full ? "SENSOR RGB-D" : "ESTIMATED DEPTH", rx + 16, 46);

      // Depth profile curve
      ctx.beginPath();
      for (let i = 0; i < 60; i++) {
        const px = rx + 16 + (i / 59) * (rw - 32);
        const bump = Math.exp(-Math.pow((i - 30) / 8, 2)) * 75;
        const noise = full ? 0 : Math.sin(i * 1.9 + t * 20) * 18;
        const py = h * 0.64 - bump + noise;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = full ? "#2DD4BF" : "#F97316";
      ctx.lineWidth = 2.6;
      ctx.stroke();

      pill(ctx, rx + 16, h - 68, full ? "DEPTH +16.4%*" : "NOISY Z-ERR", full ? "rgba(20,184,166,0.25)" : "rgba(249,115,22,0.25)", full ? "#5EEAD4" : "#FDBA74");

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
        <button class="ctrl-btn teal" id="t3-replay" type="button">Replay Live Race</button>
      </div>
      <span>Watch closed-loop CPU code finish 5 waypoints while in-loop VLM stalls</span>`;
    controls.querySelector("#t3-replay").onclick = () => { elapsed = 0; };

    const stops = [0.14, 0.32, 0.50, 0.68, 0.86];
    function draw(now) {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      elapsed = (elapsed + dt) % 10.5;
      ctx.clearRect(0, 0, w, h);

      // Lane 1: Closed-Loop Policy Code (finishes in 2.6s smoothly)
      const pFast = Math.min(1, elapsed / 2.6);
      const fastX = w * (stops[0] + (stops[4] - stops[0]) * pFast);

      // Lane 2: In-Loop VLM (moves 0.4s then stalls 1.7s at each waypoint!)
      const segDur = 2.1;
      const segIdx = Math.min(3, Math.floor(elapsed / segDur));
      const segT = elapsed - segIdx * segDur;
      const stalling = segIdx < 4 && elapsed < 4 * segDur && segT < 1.55;
      const moveP = stalling ? 0 : Math.min(1, (segT - 1.55) / 0.55);
      const slowFrac = elapsed >= 4 * segDur ? stops[4] : stops[segIdx] + (stops[segIdx + 1] - stops[segIdx]) * moveP;
      const slowX = w * slowFrac;
      const vlmCalls = Math.min(5, Math.floor(elapsed / segDur) + 1);

      [
        { y: h * 0.30, label: "CLOSED-LOOP POLICY CODE", hz: "25.0 Hz · 0 VLM CALLS", x: fastX, color: "#2DD4BF", done: pFast >= 1, stall: false },
        { y: h * 0.72, label: "IN-LOOP VLM REASONING", hz: `1.2 Hz · ${vlmCalls} VLM CALLS`, x: slowX, color: "#F97316", done: elapsed >= 4 * segDur, stall: stalling },
      ].forEach((lane) => {
        rrect(ctx, 24, lane.y - 52, w - 48, 104, 14);
        ctx.fillStyle = "#111C33"; ctx.fill();
        ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.stroke();

        ctx.fillStyle = "#E2E8F0"; ctx.font = "700 12px 'Plus Jakarta Sans', sans-serif";
        ctx.fillText(lane.label, 42, lane.y - 26);
        pill(ctx, w - 210, lane.y - 40, lane.hz, lane.color === "#2DD4BF" ? "rgba(20,184,166,0.2)" : "rgba(249,115,22,0.2)", lane.color);

        // Track rail & 5 waypoints
        ctx.strokeStyle = "rgba(148,163,184,0.22)"; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.moveTo(w * stops[0], lane.y + 16); ctx.lineTo(w * stops[4], lane.y + 16); ctx.stroke();
        ctx.strokeStyle = lane.color;
        ctx.beginPath(); ctx.moveTo(w * stops[0], lane.y + 16); ctx.lineTo(lane.x, lane.y + 16); ctx.stroke();

        stops.forEach((s) => {
          const sx = w * s;
          ctx.fillStyle = lane.x >= sx - 2 ? lane.color : "#1E293B";
          ctx.beginPath(); ctx.arc(sx, lane.y + 16, 6, 0, Math.PI * 2); ctx.fill();
        });

        // Robot head
        ctx.fillStyle = lane.color;
        ctx.beginPath(); ctx.arc(lane.x, lane.y + 16, 13, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#0B1120";
        ctx.beginPath(); ctx.arc(lane.x, lane.y + 16, 5, 0, Math.PI * 2); ctx.fill();

        if (lane.stall) {
          // Animated waiting spinner ring
          const spin = (elapsed * 5) % (Math.PI * 2);
          ctx.strokeStyle = "#FDBA74"; ctx.lineWidth = 3;
          ctx.beginPath(); ctx.arc(lane.x, lane.y + 16, 22, spin, spin + Math.PI * 1.3); ctx.stroke();
          pill(ctx, lane.x + 28, lane.y + 4, "WAITING ON VLM...", "rgba(239,68,68,0.28)", "#FCA5A5");
        } else if (lane.done) {
          pill(ctx, w * stops[4] - 78, lane.y - 12, "FINISHED", "rgba(22,163,74,0.3)", "#86EFAC");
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
      { name: "Gemini Flash", delta: 7.6, rec: "Structured Templates (+7.6 pp)" },
      { name: "Claude Sonnet", delta: -5.9, rec: "Free-Form Python (-5.9 pp template tax)" },
      { name: "Claude Opus", delta: -3.0, rec: "Free-Form Python (-3.0 pp template tax)" },
    ];
    let idx = 0;
    let curDelta = 7.6;

    controls.innerHTML = `
      <div class="ctrl-group">
        <button class="ctrl-btn teal active" data-i="0" type="button">Flash (Lighter VLM)</button>
        <button class="ctrl-btn" data-i="1" type="button">Sonnet (Strong VLM)</button>
        <button class="ctrl-btn" data-i="2" type="button">Opus (Frontier VLM)</button>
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
      const targetD = models[idx].delta;
      curDelta += (targetD - curDelta) * 0.14;
      ctx.clearRect(0, 0, w, h);

      // Top row: 6 crisp miniature topology icons
      const cw = (w - 48 - 50) / 6;
      forms.forEach((f, i) => {
        const x = 24 + i * (cw + 10), y = 22;
        const isFree = i === 0;
        const glow = (idx === 0 && !isFree) || (idx > 0 && isFree);
        rrect(ctx, x, y, cw, 118, 12);
        ctx.fillStyle = glow ? "#162544" : "#10182B";
        ctx.fill();
        ctx.strokeStyle = glow ? (isFree ? "#3B82F6" : "#2DD4BF") : "rgba(148,163,184,0.18)";
        ctx.lineWidth = glow ? 2 : 1;
        ctx.stroke();

        // Draw bespoke mini topology glyph
        ctx.strokeStyle = glow ? "#E2E8F0" : "#64748B";
        ctx.fillStyle = glow ? "#60A5FA" : "#475569";
        ctx.lineWidth = 2;
        const mx = x + cw / 2, my = y + 52;
        if (i === 0) { // Free-form loop
          ctx.beginPath(); ctx.arc(mx, my, 18, 0.3, Math.PI * 1.85); ctx.stroke();
          ctx.beginPath(); ctx.arc(mx + 14, my - 11, 4, 0, Math.PI * 2); ctx.fill();
        } else if (i === 1) { // Coro yield chain
          [-16, 0, 16].forEach((dy) => { ctx.beginPath(); ctx.moveTo(mx - 16, my + dy); ctx.lineTo(mx + 16, my + dy); ctx.stroke(); });
        } else if (i === 2) { // Rules priority bars
          [28, 20, 12].forEach((bw, k) => { ctx.fillRect(mx - 14, my - 16 + k * 12, bw, 6); });
        } else if (i === 3) { // Behavior Tree
          ctx.beginPath(); ctx.moveTo(mx, my - 16); ctx.lineTo(mx - 16, my + 12); ctx.moveTo(mx, my - 16); ctx.lineTo(mx + 16, my + 12); ctx.stroke();
          [[0, -16], [-16, 12], [16, 12]].forEach(([dx, dy]) => { ctx.beginPath(); ctx.arc(mx + dx, my + dy, 4.5, 0, Math.PI * 2); ctx.fill(); });
        } else if (i === 4) { // PDDL pre->add graph
          ctx.strokeRect(mx - 22, my - 10, 16, 20); ctx.strokeRect(mx + 6, my - 10, 16, 20);
          ctx.beginPath(); ctx.moveTo(mx - 6, my); ctx.lineTo(mx + 6, my); ctx.stroke();
        } else { // ReKep keypoint stages
          [-18, 0, 18].forEach((dx) => { ctx.beginPath(); ctx.arc(mx + dx, my, 5, 0, Math.PI * 2); ctx.fill(); });
          ctx.beginPath(); ctx.moveTo(mx - 18, my); ctx.lineTo(mx + 18, my); ctx.stroke();
        }

        ctx.fillStyle = glow ? "#F8FAFC" : "#94A3B8";
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(f, mx, y + 102);
        ctx.textAlign = "left";
      });

      // Bottom diverging bar: Template Gain vs Free-Form
      const by = 172, bh = h - by - 22;
      rrect(ctx, 24, by, w - 48, bh, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();

      const zeroX = w * 0.5;
      ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(zeroX, by + 28); ctx.lineTo(zeroX, by + bh - 24); ctx.stroke();

      const scale = (w * 0.34) / 10;
      const bw = curDelta * scale;
      const barY = by + bh * 0.45;
      rrect(ctx, bw >= 0 ? zeroX : zeroX + bw, barY, Math.abs(bw), 34, 8);
      ctx.fillStyle = curDelta >= 0 ? "#14B8A6" : "#F97316";
      ctx.fill();

      ctx.fillStyle = "#F8FAFC";
      ctx.font = "700 16px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(`${curDelta >= 0 ? "+" : ""}${curDelta.toFixed(1)} pp`, zeroX + bw + (bw >= 0 ? 48 : -48), barY + 23);
      ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#94A3B8";
      ctx.fillText("FREE-FORM WINS  <---   0 pp   --->  TEMPLATES WIN", zeroX, by + bh - 12);
      ctx.textAlign = "left";

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T5: Capability-Aware Task Router ----
  function runT5(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    let filter = "all"; // all | id | shift | contact
    let t = 0;

    controls.innerHTML = `
      <div class="ctrl-group">
        <button class="ctrl-btn active" data-f="all" type="button">All Traffic</button>
        <button class="ctrl-btn teal" data-f="id" type="button">In-Distribution (97.2%)</button>
        <button class="ctrl-btn amber" data-f="shift" type="button">Shifted / Memory (97.5%)</button>
        <button class="ctrl-btn" data-f="contact" type="button">No-VLA Contact (89.3%)</button>
      </div>
      <span>Policy code routes each task to the optimal actuator</span>`;
    controls.querySelectorAll("[data-f]").forEach((b) => {
      b.onclick = () => {
        filter = b.dataset.f;
        controls.querySelectorAll("[data-f]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });

    const lanes = [
      { key: "id", y: h * 0.22, label: "Base VLA Direct", val: "97.2%", color: "#2DD4BF" },
      { key: "shift", y: h * 0.50, label: "Code + Sub-goals -> VLA", val: "23.6 -> 97.5%", color: "#F97316" },
      { key: "contact", y: h * 0.78, label: "3D Tools + Primitives", val: "89.3%", color: "#60A5FA" },
    ];
    const rx = w * 0.36, ry = h * 0.50, ex = w * 0.72;

    function draw() {
      t = (t + 0.008) % 1;
      ctx.clearRect(0, 0, w, h);

      // Input conduit
      ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(48, ry); ctx.lineTo(rx - 44, ry); ctx.stroke();

      // Output curved lanes
      lanes.forEach((ln, li) => {
        const active = filter === "all" || filter === ln.key;
        ctx.strokeStyle = active ? ln.color : "rgba(148,163,184,0.12)";
        ctx.lineWidth = active ? 3 : 1.5;
        ctx.beginPath();
        ctx.moveTo(rx + 44, ry);
        ctx.bezierCurveTo(rx + 110, ry, ex - 90, ln.y, ex, ln.y);
        ctx.stroke();

        // Endpoint card
        rrect(ctx, ex, ln.y - 26, w - ex - 26, 52, 12);
        ctx.fillStyle = active ? "#162544" : "#0F172A"; ctx.fill();
        ctx.strokeStyle = active ? ln.color : "rgba(148,163,184,0.16)"; ctx.lineWidth = active ? 2 : 1; ctx.stroke();
        ctx.fillStyle = active ? "#F8FAFC" : "#64748B";
        ctx.font = "700 12px 'Plus Jakarta Sans', sans-serif";
        ctx.fillText(ln.label, ex + 14, ln.y - 4);
        ctx.fillStyle = active ? ln.color : "#475569";
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        ctx.fillText(ln.val, ex + 14, ln.y + 15);

        // Moving task particles along lane
        if (active) {
          for (let k = 0; k < 2; k++) {
            const p = (t + k * 0.5 + li * 0.27) % 1;
            let px, py;
            if (p < 0.35) {
              const u = p / 0.35;
              px = 48 + (rx - 44 - 48) * u;
              py = ry;
            } else {
              const u = (p - 0.35) / 0.65;
              const x0 = rx + 44, y0 = ry, x1 = rx + 110, y1 = ry, x2 = ex - 90, y2 = ln.y, x3 = ex, y3 = ln.y;
              const m = 1 - u;
              px = m*m*m*x0 + 3*m*m*u*x1 + 3*m*u*u*x2 + u*u*u*x3;
              py = m*m*m*y0 + 3*m*m*u*y1 + 3*m*u*u*y2 + u*u*u*y3;
            }
            ctx.fillStyle = ln.color;
            ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
          }
        }
      });

      // Central Router Diamond
      ctx.save();
      ctx.translate(rx, ry);
      ctx.rotate(Math.PI / 4);
      rrect(ctx, -34, -34, 68, 68, 12);
      ctx.fillStyle = "#1E293B"; ctx.fill();
      ctx.strokeStyle = "#60A5FA"; ctx.lineWidth = 2.5; ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#F8FAFC"; ctx.font = "700 11px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
      ctx.fillText("POLICY", rx, ry - 3);
      ctx.fillText("ROUTER", rx, ry + 12);
      ctx.textAlign = "left";

      pill(ctx, 30, ry - 40, "TASK STREAM", "rgba(59,130,246,0.22)", "#93C5FD");
      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T6: 4-Part Gated Evolution Simulator (10-Seed Matrix + Curve) ----
  function runT6(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    const gatedRounds = [
      { score: 50.3, seeds: [1,1,1,1,1,0,0,0,0,0], tag: "R0 · Draft" },
      { score: 62.0, seeds: [1,1,1,1,1,1,0,0,0,0], tag: "R1 · Promoted (+1)" },
      { score: 62.0, seeds: [1,1,0,0,0,1,1,1,1,0], tag: "R2 · Rejected (3 reg) → Near-Miss", rejected: true },
      { score: 78.4, seeds: [1,1,1,1,1,1,1,1,0,0], tag: "R3 · Merged Near-Miss (+2)" },
      { score: 88.9, seeds: [1,1,1,1,1,1,1,1,1,0], tag: "R4 · Promoted (88.9%)" },
      { score: 88.9, seeds: [1,1,1,1,1,1,1,1,1,0], tag: "R5 · Progress Tie-Break" },
      { score: 90.2, seeds: [1,1,1,1,1,1,1,1,1,0], tag: "R6 · Refined" },
      { score: 91.7, seeds: [1,1,1,1,1,1,1,1,1,1], tag: "R8 · Frozen (91.7%*)" },
    ];
    const ungatedRounds = [
      { score: 50.3, seeds: [1,1,1,1,1,0,0,0,0,0], tag: "R0 · Draft" },
      { score: 62.0, seeds: [1,1,1,1,1,1,0,0,0,0], tag: "R1 · Accepted" },
      { score: 48.0, seeds: [0,0,1,1,1,1,1,0,0,0], tag: "R2 · Unchecked Regression!" },
      { score: 59.0, seeds: [1,1,0,0,1,1,1,1,0,0], tag: "R3 · Drift" },
      { score: 38.0, seeds: [0,0,0,1,1,1,1,0,0,0], tag: "R4 · Cliff Collapse!" },
      { score: 54.0, seeds: [1,1,1,0,0,1,1,0,0,0], tag: "R5 · Oscillating" },
      { score: 45.0, seeds: [0,1,1,0,1,0,1,0,1,0], tag: "R6 · Regressed" },
      { score: 52.0, seeds: [1,0,1,0,1,1,0,1,0,0], tag: "R8 · Unstable Peak Lost" },
    ];

    let gated = true, step = 7, timer = 0, playing = true;
    controls.innerHTML = `
      <div class="ctrl-group">
        <button class="ctrl-btn teal active" data-g="1" type="button">Gated (<=2 reg)</button>
        <button class="ctrl-btn amber" data-g="0" type="button">Ungated Ablation</button>
        <button class="ctrl-btn" id="t6-play" type="button">Replay Rounds</button>
      </div>
      <span id="t6-status">R8 · Frozen (91.7%*)</span>`;
    controls.querySelectorAll("[data-g]").forEach((b) => {
      b.onclick = () => {
        gated = b.dataset.g === "1"; step = 0; timer = 0; playing = true;
        controls.querySelectorAll("[data-g]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });
    controls.querySelector("#t6-play").onclick = () => { step = 0; timer = 0; playing = true; };

    function draw() {
      const seq = gated ? gatedRounds : ungatedRounds;
      if (playing) {
        timer += 1;
        if (timer > 52) {
          timer = 0;
          if (step < seq.length - 1) step++; else playing = false;
        }
      }
      const cur = seq[step];
      controls.querySelector("#t6-status").textContent = cur.tag;
      ctx.clearRect(0, 0, w, h);

      // Left: 10-Seed Matrix
      const lw = w * 0.44;
      rrect(ctx, 20, 20, lw - 24, h - 40, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();
      ctx.fillStyle = "#94A3B8"; ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillText("TRAINING SEEDS (10 EPISODES)", 38, 46);

      const tileW = (lw - 76) / 5;
      cur.seeds.forEach((ok, i) => {
        const col = i % 5, row = Math.floor(i / 5);
        const tx = 38 + col * (tileW + 6), ty = 66 + row * 68;
        rrect(ctx, tx, ty, tileW, 56, 10);
        ctx.fillStyle = ok ? "rgba(20,184,166,0.22)" : "rgba(239,68,68,0.18)";
        ctx.fill();
        ctx.strokeStyle = ok ? "#2DD4BF" : "#F87171";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.fillStyle = ok ? "#5EEAD4" : "#FCA5A5";
        ctx.font = "700 12px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(`S${i}`, tx + tileW / 2, ty + 25);
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.fillText(ok ? "PASS" : "FAIL", tx + tileW / 2, ty + 43);
        ctx.textAlign = "left";
      });

      pill(ctx, 38, h - 66, cur.rejected ? "GATE BLOCKED (>2 REG) · SAVED NEAR-MISS" : (gated ? "GATE LOCKED · <=2 REG ALLOWED" : "NO GATE · BLIND OVERWRITE"),
        cur.rejected ? "rgba(249,115,22,0.26)" : (gated ? "rgba(20,184,166,0.22)" : "rgba(239,68,68,0.22)"),
        cur.rejected ? "#FDBA74" : (gated ? "#5EEAD4" : "#FCA5A5"));

      // Right: Live Learning Curve
      const rx = lw + 6, rw = w - lw - 26;
      rrect(ctx, rx, 20, rw, h - 40, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();
      ctx.fillStyle = "#94A3B8"; ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillText("CHAMPION SCORE ACROSS ROUNDS", rx + 18, 46);

      const gx = rx + 42, gy = 68, gw = rw - 64, gh = h - 122;
      [100, 75, 50, 25].forEach((val) => {
        const y = gy + gh * (1 - val / 100);
        ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(gx, y); ctx.lineTo(gx + gw, y); ctx.stroke();
        ctx.fillStyle = "#64748B"; ctx.font = "500 10px 'JetBrains Mono', monospace";
        ctx.fillText(`${val}%`, gx - 32, y + 3);
      });

      // Draw ghost reference curve + active curve
      [
        { arr: gated ? ungatedRounds : gatedRounds, col: "rgba(148,163,184,0.25)", max: 7, dash: [4, 4] },
        { arr: seq, col: gated ? "#2DD4BF" : "#F97316", max: step, dash: [] },
      ].forEach((line) => {
        ctx.strokeStyle = line.col; ctx.lineWidth = line.dash.length ? 1.5 : 3;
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
      ctx.fillStyle = gated ? "#2DD4BF" : "#F97316";
      ctx.beginPath(); ctx.arc(cx, cy, 6.5, 0, Math.PI * 2); ctx.fill();
      pill(ctx, Math.min(cx - 24, rx + rw - 88), Math.max(gy, cy - 34), `${cur.score.toFixed(1)}%`, "rgba(11,17,32,0.85)", "#F8FAFC");

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  // ---- T7: Watchdog Jaw Oscilloscope + Semi-Online Rescue ----
  function runT7(container, controls) {
    stopLab();
    const { ctx, w, h } = setupCanvas(container);
    let tier = "semi"; // offline | semi | full
    let t = 0;

    controls.innerHTML = `
      <div class="ctrl-group">
        <button class="ctrl-btn" data-t="offline" type="button">Offline Only (65.6%)</button>
        <button class="ctrl-btn amber active" data-t="semi" type="button">Semi-Online Rescue (77.3%)</button>
        <button class="ctrl-btn" data-t="full" type="button">Full-Online (Every Step)</button>
      </div>
      <span>Watch Watchdog detect jaw drop → 3 rescue turns → handback</span>`;
    controls.querySelectorAll("[data-t]").forEach((b) => {
      b.onclick = () => {
        tier = b.dataset.t; t = 0;
        controls.querySelectorAll("[data-t]").forEach((x) => x.classList.toggle("active", x === b));
      };
    });

    function jawAt(p) {
      if (p < 0.16) return 75;
      if (p < 0.38) return 38; // holding block
      if (tier === "offline") return 3; // slipped and stayed empty!
      if (tier === "semi") {
        if (p < 0.50) return 3; // slipped -> triggers drop!
        if (p < 0.62) return 72; // rescue opens + repositions
        return 38; // re-grasped -> handback!
      }
      return p < 0.85 ? 45 + Math.sin(p * 30) * 18 : 38;
    }

    function draw() {
      t = (t + (tier === "full" ? 0.0022 : 0.0052)) % 1;
      ctx.clearRect(0, 0, w, h);

      // Top: Episode visual timeline strip
      rrect(ctx, 20, 18, w - 40, 124, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();

      const sx = 54, ex = w - 54, ty = 86;
      ctx.strokeStyle = "rgba(148,163,184,0.22)"; ctx.lineWidth = 6; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(ex, ty); ctx.stroke();

      // Colored progress bar showing active control mode
      const curX = sx + (ex - sx) * t;
      if (tier === "semi") {
        const dropX = sx + (ex - sx) * 0.40, hbX = sx + (ex - sx) * 0.65;
        ctx.strokeStyle = "#3B82F6"; ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(Math.min(curX, dropX), ty); ctx.stroke();
        if (curX > dropX) {
          ctx.strokeStyle = "#F97316"; ctx.beginPath(); ctx.moveTo(dropX, ty); ctx.lineTo(Math.min(curX, hbX), ty); ctx.stroke();
        }
        if (curX > hbX) {
          ctx.strokeStyle = "#2DD4BF"; ctx.beginPath(); ctx.moveTo(hbX, ty); ctx.lineTo(curX, ty); ctx.stroke();
        }
        // Rescue turn sparks
        [0.45, 0.53, 0.60].forEach((sp, idx) => {
          if (t >= sp) {
            const px = sx + (ex - sx) * sp;
            ctx.fillStyle = "#FB923C";
            ctx.beginPath(); ctx.arc(px, ty - 26, 6, 0, Math.PI * 2); ctx.fill();
            ctx.fillStyle = "#FDBA74"; ctx.font = "600 9px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
            ctx.fillText(`VLM#${idx + 1}`, px, ty - 38); ctx.textAlign = "left";
          }
        });
        if (t > 0.66) pill(ctx, hbX - 10, ty + 14, "HANDBACK -> 25 Hz", "rgba(20,184,166,0.25)", "#5EEAD4");
      } else if (tier === "offline") {
        ctx.strokeStyle = t > 0.40 ? "#EF4444" : "#3B82F6";
        ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(curX, ty); ctx.stroke();
        if (t > 0.42) pill(ctx, sx + (ex - sx) * 0.42, ty - 42, "OBJECT SLIPPED · NO RECOVERY", "rgba(239,68,68,0.25)", "#FCA5A5");
      } else {
        ctx.strokeStyle = "#F97316";
        ctx.beginPath(); ctx.moveTo(sx, ty); ctx.lineTo(curX, ty); ctx.stroke();
        for (let i = 0; i < 10; i++) {
          const px = sx + (ex - sx) * (i / 10);
          if (px <= curX) { ctx.fillStyle = "#FB923C"; ctx.beginPath(); ctx.arc(px, ty - 22, 4, 0, Math.PI * 2); ctx.fill(); }
        }
        pill(ctx, sx, ty - 48, "VLM CALLED EVERY STEP (HIGH LATENCY)", "rgba(249,115,22,0.22)", "#FDBA74");
      }

      ctx.fillStyle = "#F8FAFC";
      ctx.beginPath(); ctx.arc(curX, ty, 8, 0, Math.PI * 2); ctx.fill();

      // Bottom: Live Gripper Jaw Oscilloscope
      const oy = 158, oh = h - oy - 18;
      rrect(ctx, 20, oy, w - 40, oh, 14);
      ctx.fillStyle = "#111C33"; ctx.fill();
      ctx.fillStyle = "#94A3B8"; ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillText("WATCHDOG GRIPPER JAW SENSOR (mm)", 38, oy + 24);

      const emptyY = oy + oh - 26;
      ctx.strokeStyle = "rgba(239,68,68,0.5)"; ctx.setLineDash([5, 5]); ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(38, emptyY); ctx.lineTo(w - 38, emptyY); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#FCA5A5"; ctx.font = "600 10px 'JetBrains Mono', monospace";
      ctx.fillText("empty_jaw (8mm)", w - 144, emptyY - 5);

      // Oscilloscope wave up to t
      ctx.strokeStyle = tier === "offline" && t > 0.38 ? "#F87171" : "#38BDF8";
      ctx.lineWidth = 2.6;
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
        pill(ctx, w * 0.41, oy + 36, "TRIGGER: drop", "rgba(239,68,68,0.32)", "#FCA5A5");
      }

      activeRaf = requestAnimationFrame(draw);
    }
    draw();
  }

  const RUNNERS = { T1: runT1, T2: runT2, T3: runT3, T4: runT4, T5: runT5, T6: runT6, T7: runT7 };

  // ---- Animated SVG Grouped Dumbbell/Bar Results Chart ----
  function renderResultsChart(el, legendEl, mode, data) {
    const rows = mode === "top" ? data.top : data.bottom;
    const rowH = 38, padT = 16, padL = 178, padR = 86, w = 860;
    const h = padT + rows.length * rowH + 28;
    const chartW = w - padL - padR;

    if (mode === "top") {
      legendEl.innerHTML = `
        <span><i class="dot" style="background:#94A3B8"></i>VLA Alone (Rerun)</span>
        <span><i class="dot blue"></i>X-Harness (Opus)</span>
        <span><i class="dot teal"></i>Gain (pp)</span>`;
    } else {
      legendEl.innerHTML = `
        <span><i class="dot" style="background:#94A3B8"></i>Official VLA</span>
        <span><i class="dot blue"></i>Offline</span>
        <span><i class="dot amber"></i>Best Online / Rescue</span>`;
    }

    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Benchmark success rate visual chart">`;
    [0, 25, 50, 75, 100].forEach((v) => {
      const x = padL + (v / 100) * chartW;
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${h - 24}" stroke="var(--line)" stroke-dasharray="3 4"/>`;
      svg += `<text x="${x}" y="${h - 8}" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--ink-faint)">${v}%</text>`;
    });

    rows.forEach((r, i) => {
      const y = padT + i * rowH + 19;
      svg += `<text x="${padL - 12}" y="${y + 4}" text-anchor="end" font-size="12" font-weight="600" fill="var(--ink)">${r.name}</text>`;
      if (mode === "top") {
        const base = r.rerun;
        const bestVal = r.best === "sonnet" ? r.sonnet : r.opus;
        if (base != null) {
          const x1 = padL + (base / 100) * chartW;
          const x2 = padL + (bestVal / 100) * chartW;
          svg += `<line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="var(--blue)" stroke-width="5" stroke-linecap="round" opacity="0.85"/>`;
          svg += `<circle cx="${x1}" cy="${y}" r="5.5" fill="#94A3B8"/>`;
          svg += `<circle cx="${x2}" cy="${y}" r="6.5" fill="var(--blue)"/>`;
        } else {
          const x2 = padL + (bestVal / 100) * chartW;
          svg += `<rect x="${padL}" y="${y - 5}" width="${x2 - padL}" height="10" rx="5" fill="var(--blue)" opacity="0.85"/>`;
        }
        const deltaTxt = r.gain != null ? `${r.gain >= 0 ? "+" : ""}${r.gain.toFixed(1)}` : `${bestVal.toFixed(1)}%`;
        const col = r.gain != null && r.gain < 0 ? "var(--ink-faint)" : "var(--teal)";
        svg += `<text x="${w - padR + 14}" y="${y + 4}" font-family="var(--font-mono)" font-size="11.5" font-weight="700" fill="${col}">${deltaTxt}</text>`;
      } else {
        const xOff = padL + (r.official / 100) * chartW;
        const xOfl = padL + (r.offline / 100) * chartW;
        const bestVal = r.best === "semi" ? r.semi : r.full;
        const xBest = padL + (bestVal / 100) * chartW;
        svg += `<line x1="${xOff}" y1="${y}" x2="${xBest}" y2="${y}" stroke="var(--amber)" stroke-width="5" stroke-linecap="round" opacity="0.88"/>`;
        svg += `<circle cx="${xOff}" cy="${y}" r="5.5" fill="#94A3B8"/>`;
        svg += `<circle cx="${xOfl}" cy="${y}" r="5.5" fill="var(--blue)"/>`;
        svg += `<circle cx="${xBest}" cy="${y}" r="6.5" fill="var(--amber)"/>`;
        svg += `<text x="${w - padR + 14}" y="${y + 4}" font-family="var(--font-mono)" font-size="11.5" font-weight="700" fill="var(--teal)">+${r.gain.toFixed(1)}</text>`;
      }
    });
    svg += "</svg>";
    el.innerHTML = svg;
  }

  // ---- Crisp Miniature Vector SVGs for All-7 Scannable Overview Mode ----
  function miniTakeawaySvg(id) {
    const map = {
      T1: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="114" height="72" rx="10" fill="#111C33" stroke="rgba(248,113,113,0.35)"/>
        <text x="16" y="23" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#FCA5A5">3D POSE · 17.3%</text>
        <path d="M 22 64 Q 54 32 76 42" fill="none" stroke="#F87171" stroke-width="2" stroke-dasharray="3 3"/>
        <circle cx="96" cy="54" r="7" fill="#EF4444"/><circle cx="76" cy="42" r="5" fill="none" stroke="#F87171" stroke-width="1.6"/>
        <rect x="138" y="8" width="114" height="72" rx="10" fill="#111C33" stroke="rgba(45,212,191,0.4)"/>
        <text x="146" y="23" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5EEAD4">2D PIN · 51.9%</text>
        <path d="M 152 64 Q 186 28 220 52" fill="none" stroke="#2DD4BF" stroke-width="2.2"/>
        <circle cx="220" cy="52" r="13" fill="none" stroke="#2DD4BF" stroke-width="1.5"/>
        <circle cx="220" cy="52" r="7" fill="#EF4444"/>
      </svg>`,
      T2: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="244" height="72" rx="10" fill="#111C33" stroke="rgba(148,163,184,0.18)"/>
        <path d="M 28 54 Q 90 16 144 54" fill="none" stroke="#2DD4BF" stroke-width="2.6"/>
        <circle cx="28" cy="54" r="7" fill="#EF4444" opacity="0.5"/><circle cx="144" cy="54" r="9" fill="#FACC15" stroke="#4ADE80" stroke-width="2"/>
        <g fill="#38BDF8"><circle cx="28" cy="70" r="2.6"/><circle cx="44" cy="70" r="2.6"/><circle cx="60" cy="70" r="2.6"/><circle cx="76" cy="70" r="2.6"/><circle cx="92" cy="70" r="2.6"/><circle cx="108" cy="70" r="2.6"/><circle cx="124" cy="70" r="2.6"/><circle cx="140" cy="70" r="2.6"/></g>
        <path d="M 170 60 Q 196 18 214 36 T 240 58" fill="none" stroke="#2DD4BF" stroke-width="2.2"/>
        <text x="172" y="24" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5EEAD4">RGB-D +16.4*</text>
      </svg>`,
      T3: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="244" height="72" rx="10" fill="#111C33" stroke="rgba(148,163,184,0.18)"/>
        <text x="20" y="25" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5EEAD4">CODE · 25 Hz</text>
        <line x1="20" y1="35" x2="238" y2="35" stroke="#2DD4BF" stroke-width="4" stroke-linecap="round"/>
        <circle cx="238" cy="35" r="5" fill="#4ADE80"/>
        <text x="20" y="57" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#FDBA74">IN-LOOP VLM · 1.2 Hz</text>
        <line x1="20" y1="67" x2="238" y2="67" stroke="rgba(148,163,184,0.22)" stroke-width="4" stroke-linecap="round"/>
        <line x1="20" y1="67" x2="88" y2="67" stroke="#F97316" stroke-width="4" stroke-dasharray="14 10" stroke-linecap="round"/>
        <circle cx="92" cy="67" r="5" fill="#F97316"/>
      </svg>`,
      T4: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="244" height="72" rx="10" fill="#111C33" stroke="rgba(148,163,184,0.18)"/>
        <line x1="130" y1="16" x2="130" y2="72" stroke="rgba(148,163,184,0.35)" stroke-width="1.4"/>
        <rect x="130" y="20" width="76" height="12" rx="4" fill="#14B8A6"/>
        <text x="212" y="29" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5EEAD4">+7.6</text>
        <rect x="72" y="38" width="58" height="12" rx="4" fill="#F97316"/>
        <text x="40" y="47" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#FDBA74">-5.9</text>
        <rect x="100" y="56" width="30" height="12" rx="4" fill="#FB923C"/>
        <text x="68" y="65" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#FDBA74">-3.0</text>
      </svg>`,
      T5: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="244" height="72" rx="10" fill="#111C33" stroke="rgba(148,163,184,0.18)"/>
        <line x1="22" y1="44" x2="72" y2="44" stroke="#94A3B8" stroke-width="2.4"/>
        <polygon points="88,28 104,44 88,60 72,44" fill="#1E293B" stroke="#60A5FA" stroke-width="2"/>
        <path d="M 104 44 C 132 44 138 24 166 24" fill="none" stroke="#2DD4BF" stroke-width="2"/>
        <path d="M 104 44 L 166 44" fill="none" stroke="#F97316" stroke-width="2.4"/>
        <path d="M 104 44 C 132 44 138 64 166 64" fill="none" stroke="#60A5FA" stroke-width="2"/>
        <text x="172" y="27" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5EEAD4">VLA 97.2%</text>
        <text x="172" y="47" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#FDBA74">SHIFT 97.5%</text>
        <text x="172" y="67" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#93C5FD">3D 89.3%</text>
      </svg>`,
      T6: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="244" height="72" rx="10" fill="#111C33" stroke="rgba(148,163,184,0.18)"/>
        <polyline points="24,62 60,52 96,64 132,54 168,69 204,58 236,61" fill="none" stroke="rgba(249,115,22,0.55)" stroke-width="1.8" stroke-dasharray="4 3"/>
        <polyline points="24,62 60,50 96,50 132,36 168,26 204,24 236,21" fill="none" stroke="#2DD4BF" stroke-width="2.8"/>
        <circle cx="236" cy="21" r="4.5" fill="#5EEAD4"/>
        <text x="160" y="19" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5EEAD4">GATED 91.7*</text>
      </svg>`,
      T7: `<svg viewBox="0 0 260 88" aria-hidden="true">
        <rect x="8" y="8" width="244" height="72" rx="10" fill="#111C33" stroke="rgba(148,163,184,0.18)"/>
        <line x1="20" y1="64" x2="240" y2="64" stroke="rgba(239,68,68,0.45)" stroke-dasharray="4 4"/>
        <polyline points="22,28 56,28 74,44 102,44 114,66 138,66 154,28 174,44 238,44" fill="none" stroke="#38BDF8" stroke-width="2.2"/>
        <rect x="110" y="16" width="54" height="15" rx="7" fill="rgba(249,115,22,0.28)" stroke="rgba(251,146,60,0.5)"/>
        <text x="137" y="26.5" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8" fill="#FDBA74">RESCUE</text>
        <text x="184" y="34" font-family="JetBrains Mono,monospace" font-size="8" fill="#5EEAD4">25 Hz BACK</text>
      </svg>`,
    };
    return map[id] || "";
  }

  return {
    initArchParticles,
    setHotConduits,
    runLab(id, viewport, controls) {
      if (RUNNERS[id]) RUNNERS[id](viewport, controls);
    },
    stopLab,
    renderResultsChart,
    miniTakeawaySvg,
  };
})();
