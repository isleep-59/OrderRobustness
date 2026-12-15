(function () {
  const TOTAL_SLIDES = 10;
  let currentSlide = 0;

  // Responsive 16:9 scaling without scrollbars (+ edge-to-edge true fullscreen mode)
  let fsIdleTimer = null;
  let hoveringDock = false;
  let pseudoFullscreen = false;

  function isFullscreenMode() {
    if (pseudoFullscreen) return true;
    if (document.fullscreenElement || document.webkitFullscreenElement) return true;
    if (window.screen && window.screen.width > 0 && window.screen.height > 0) {
      return (
        Math.abs(window.innerWidth - window.screen.width) <= 6 &&
        Math.abs(window.innerHeight - window.screen.height) <= 6
      );
    }
    return false;
  }

  function scheduleFsDockHide(delayMs = 1600) {
    if (fsIdleTimer) {
      clearTimeout(fsIdleTimer);
      fsIdleTimer = null;
    }
    if (!isFullscreenMode() || hoveringDock) {
      document.body.classList.remove("fs-idle");
      return;
    }
    fsIdleTimer = setTimeout(() => {
      if (isFullscreenMode() && !hoveringDock) {
        document.body.classList.add("fs-idle");
      }
    }, delayMs);
  }

  function wakeFsDock() {
    if (!isFullscreenMode()) return;
    document.body.classList.remove("fs-idle");
    scheduleFsDockHide(1800);
  }

  function updateFullscreenUI() {
    const fs = isFullscreenMode();
    document.body.classList.toggle("is-fullscreen", fs);
    const btn = document.getElementById("fullscreenBtn");
    if (btn) {
      btn.textContent = fs ? "✕ 退出" : "⛶ 全屏";
      btn.title = fs ? "退出全屏 (Esc / F)" : "全屏放映 (快捷键 F)";
    }
    if (fs) {
      scheduleFsDockHide(1200);
    } else {
      if (fsIdleTimer) {
        clearTimeout(fsIdleTimer);
        fsIdleTimer = null;
      }
      document.body.classList.remove("fs-idle");
    }
  }

  function toggleFullscreen() {
    const docEl = document.documentElement;
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      pseudoFullscreen = false;
      if (document.exitFullscreen) document.exitFullscreen();
      else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
      return;
    }
    if (pseudoFullscreen) {
      pseudoFullscreen = false;
      fitStage();
      return;
    }
    const enableFallback = () => {
      if (!document.fullscreenElement && !document.webkitFullscreenElement) {
        pseudoFullscreen = true;
        fitStage();
      }
    };
    try {
      const req = docEl.requestFullscreen
        ? docEl.requestFullscreen()
        : docEl.webkitRequestFullscreen
        ? docEl.webkitRequestFullscreen()
        : null;
      if (req && typeof req.then === "function") {
        req.catch(enableFallback);
        setTimeout(() => {
          if (!document.fullscreenElement && !document.webkitFullscreenElement) enableFallback();
        }, 180);
      } else {
        setTimeout(enableFallback, 120);
      }
    } catch (_) {
      enableFallback();
    }
  }

  function fitStage() {
    const holder = document.getElementById("stageHolder");
    if (!holder) return;
    const fs = isFullscreenMode();
    updateFullscreenUI();
    const availW = fs ? window.innerWidth : window.innerWidth - 28;
    const availH = fs ? window.innerHeight : window.innerHeight - 66;
    const scale = Math.max(0.25, Math.min(availW / 1280, availH / 720));
    holder.style.transform = `scale(${scale})`;
  }

  window.addEventListener("resize", fitStage);
  document.addEventListener("fullscreenchange", fitStage);
  document.addEventListener("webkitfullscreenchange", fitStage);

  // ---------------- SLIDE 2: Unified Visual Stage (ViT Mechanism -> 3 Swap Cases + Definition) ----------------
  let p1BgStep = 0;
  let pulseTimer = null;

  function initVitGrid() {
    const grid = document.getElementById("vitGrid4x4");
    if (!grid) return;
    grid.innerHTML = "";
    const tileSize = 224 / 4;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const idx = r * 4 + c + 1;
        const tile = document.createElement("div");
        tile.className = "patch-tile";
        tile.style.backgroundPosition = `-${c * tileSize}px -${r * tileSize}px`;
        const badge = document.createElement("span");
        badge.className = "tile-idx";
        badge.textContent = `P${idx}`;
        tile.appendChild(badge);
        grid.appendChild(tile);
      }
    }

    const strip = document.getElementById("vitTokenRow");
    if (strip) {
      strip.innerHTML = "";
      const cls = document.createElement("div");
      cls.className = "token-chip cls-chip";
      cls.innerHTML = `<span style="font-size:11.5px;font-weight:800;color:#b45309;">[CLS]</span><span class="token-pos" style="background:#fde68a;color:#92400e;">Pos 0</span>`;
      strip.appendChild(cls);

      const sampleCoords = [
        { label: "P₁", pos: "+Pos 1", r: 0, c: 0 },
        { label: "P₂", pos: "+Pos 2", r: 0, c: 1 },
        { label: "P₃", pos: "+Pos 3", r: 0, c: 2 },
        { label: "P₄", pos: "+Pos 4", r: 0, c: 3 },
      ];
      sampleCoords.forEach((item) => {
        const chip = document.createElement("div");
        chip.className = "token-chip";
        const bgX = item.c * 56 + 10;
        const bgY = item.r * 56 + 10;
        chip.innerHTML = `
          <div class="token-thumb" style="background-position:-${bgX}px -${bgY}px"></div>
          <span class="token-pos">${item.pos}</span>
        `;
        strip.appendChild(chip);
      });

      const dots = document.createElement("span");
      dots.className = "token-dots";
      dots.textContent = "···";
      strip.appendChild(dots);

      const lastChip = document.createElement("div");
      lastChip.className = "token-chip";
      lastChip.innerHTML = `
        <div class="token-thumb" style="background-position:-174px -174px"></div>
        <span class="token-pos">+Pos 196</span>
      `;
      strip.appendChild(lastChip);
    }

    const mesh = document.getElementById("vitAttnAllMesh");
    if (mesh) {
      // Single-row under-token all-pairs U-arcs
      const xs = [31, 101, 171, 241, 311, 417];
      const paths = [];
      for (let i = 0; i < xs.length; i++) {
        for (let j = i + 1; j < xs.length; j++) {
          const x1 = xs[i];
          const x2 = xs[j];
          const span = x2 - x1;
          const depth = Math.min(78, 21 + span * 0.16);
          const inset = Math.min(24, span * 0.12);
          paths.push(
            `<path d="M ${x1} 13 C ${x1 + inset} ${depth.toFixed(1)}, ${x2 - inset} ${depth.toFixed(1)}, ${x2} 13" fill="none" stroke="#cbd5e1" stroke-width="1.1" stroke-opacity="0.58" />`
          );
        }
      }
      mesh.innerHTML = paths.join("");
    }
  }

  const SWAP_CASES = [
    {
      badge: "随机打乱 A · 移动 16 块",
      badgeClass: "cyan",
      cycles: [[46, 100], [136, 166], [79, 118], [120, 176], [17, 43], [22, 26], [116, 156], [76, 144]],
      color: "#0284c7",
      danger: false,
      status: "✓ 与原图保持一致",
      top3: [
        { name: "Border collie", prob: 71.3 },
        { name: "Cardigan", prob: 6.5 },
        { name: "collie", prob: 5.9 },
      ],
    },
    {
      badge: "随机打乱 B · 移动 16 块",
      badgeClass: "cyan",
      cycles: [[107, 151], [15, 46], [51, 104], [117, 129], [127, 169], [48, 102], [91, 159], [134, 164]],
      color: "#0284c7",
      danger: false,
      status: "✓ 与原图保持一致",
      top3: [
        { name: "Border collie", prob: 76.6 },
        { name: "collie", prob: 6.4 },
        { name: "Cardigan", prob: 3.7 },
      ],
    },
    {
      badge: "最坏边界 · 仅对调 2 块！",
      badgeClass: "red",
      cycles: [[32, 132]],
      color: "#dc2626",
      danger: true,
      status: "✗ 分类彻底翻转！",
      top3: [
        { name: "Appenzeller", prob: 31.9 },
        { name: "Border collie (真值)", prob: 20.0 },
        { name: "Bernese mountain dog", prob: 14.6 },
      ],
    },
  ];

  const baseImg = new Image();
  baseImg.src = "assets/collie_clean_224.png";
  let swapCaseIdx = 0;
  let swapStartTs = performance.now();
  let lastSettledState = null;

  function applyP1BgStep(step, { instant = false } = {}) {
    p1BgStep = Math.max(0, Math.min(3, step));
    document.querySelectorAll("#p1BgTabs .step-tab").forEach((btn, i) => {
      btn.classList.toggle("active", i === p1BgStep);
    });

    const nextBtn = document.getElementById("p1BgNextBtn");
    if (nextBtn) {
      nextBtn.textContent = p1BgStep < 3 ? "下一步 ▶" : "进入下一页 →";
    }

    const stageVit = document.getElementById("p1StageVit");
    const stageSwap = document.getElementById("p1StageSwap");
    if (pulseTimer) {
      clearInterval(pulseTimer);
      pulseTimer = null;
    }

    if (p1BgStep === 0) {
      if (stageVit) stageVit.style.display = "grid";
      if (stageSwap) stageSwap.style.display = "none";
      const grid = document.getElementById("vitGrid4x4");
      if (grid && !instant) {
        grid.classList.add("tokenize");
        const tiles = grid.querySelectorAll(".patch-tile");
        tiles.forEach((el) => el.classList.remove("pulse"));
        if (tiles.length) {
          let pIdx = 0;
          tiles[0].classList.add("pulse");
          pulseTimer = setInterval(() => {
            tiles.forEach((el) => el.classList.remove("pulse"));
            pIdx += 1;
            if (pIdx < tiles.length) {
              tiles[pIdx].classList.add("pulse");
            } else {
              clearInterval(pulseTimer);
              pulseTimer = null;
            }
          }, 55);
        }
      }
    } else {
      if (stageVit) stageVit.style.display = "none";
      if (stageSwap) stageSwap.style.display = "flex";
      const dataBox = document.getElementById("p1DataCompareBox");
      const verdictBox = document.getElementById("p1VerdictBox");
      const defStrip = document.getElementById("p1DefStrip");
      if (dataBox) dataBox.classList.toggle("lit", p1BgStep === 3);
      if (verdictBox) verdictBox.classList.toggle("lit", p1BgStep === 3);
      if (defStrip) defStrip.classList.toggle("lit", p1BgStep === 3);
      triggerSwapCase(p1BgStep - 1, instant);
    }
  }

  function buildMovements(cycles) {
    const moves = [];
    const movedSet = new Set();
    cycles.forEach((cyc) => {
      for (let i = 0; i < cyc.length; i++) {
        const dst = cyc[i];
        const src = cyc[(i + 1) % cyc.length];
        moves.push({ src, dst });
        movedSet.add(src);
      }
    });
    return { moves, movedSet };
  }

  function triggerSwapCase(idx, instant = false) {
    swapCaseIdx = Math.max(0, Math.min(SWAP_CASES.length - 1, idx));
    // If instant=true (e.g. stepping backward), skip flight and show settled result immediately
    swapStartTs = instant ? performance.now() - 2000 : performance.now();
    lastSettledState = null;
    const nextModeBtn = document.getElementById("swapNextModeBtn");
    if (nextModeBtn) {
      nextModeBtn.textContent = swapCaseIdx < SWAP_CASES.length - 1 ? "下一组交换 ▶" : "进入下一页 →";
    }
  }

  function updateSwapUI(idx, settled) {
    const info = SWAP_CASES[idx];
    document.querySelectorAll("#swapModeTabs .step-tab").forEach((btn, i) => {
      btn.classList.toggle("active", i === idx);
    });
    const badge = document.getElementById("swapModeBadge");
    const title = document.getElementById("swapDetailTitle");
    const desc = document.getElementById("swapDetailDesc");
    if (badge) {
      badge.className = `swap-mode-badge ${info.badgeClass}`;
      badge.textContent = info.badge;
    }
    if (title) title.textContent = info.title;
    if (desc) desc.textContent = info.desc;

    const card = document.getElementById("simResultCard");
    const banner = document.getElementById("simStatusBanner");
    const list = document.getElementById("simProbList");
    if (!card || !banner || !list) return;

    if (!settled) {
      card.classList.remove("danger");
      banner.textContent = "⟳ 正在移动 Patch 并送入 ViT 推理...";
      return;
    }

    card.classList.toggle("danger", info.danger);
    banner.textContent = info.status;
    list.innerHTML = info.top3
      .map((item, i) => {
        const barColor = i === 0 ? (info.danger ? "#dc2626" : "#059669") : "#94a3b8";
        const weight = i === 0 ? "800" : "600";
        return `
        <div style="display:flex;flex-direction:column;gap:4px;">
          <div style="display:flex;justify-content:space-between;font-size:12.5px;font-weight:${weight};">
            <span>${item.name}</span>
            <span style="font-family:'JetBrains Mono',monospace;">${item.prob.toFixed(1)}%</span>
          </div>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width:${item.prob}%;background:${barColor};transition:none;"></div>
          </div>
        </div>`;
      })
      .join("");
  }

  function easeInOutCubic(x) {
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  function renderSwapCanvas(now) {
    const canvas = document.getElementById("swapCanvas");
    if (canvas && baseImg.complete && baseImg.naturalWidth > 0 && currentSlide === 1 && p1BgStep >= 1) {
      const ctx = canvas.getContext("2d");
      const S = 2;
      const P = 16;
      const elapsed = now - swapStartTs;

      // Manual one-shot timeline: 0..320ms source highlight, 320..1280ms smooth flight, >=1280ms hold steady!
      let t = 0;
      if (elapsed < 320) {
        t = 0;
      } else if (elapsed < 1280) {
        t = easeInOutCubic((elapsed - 320) / 960);
      } else {
        t = 1;
      }

      const settled = t >= 0.99;
      const stateKey = `${swapCaseIdx}-${settled}`;
      if (stateKey !== lastSettledState) {
        updateSwapUI(swapCaseIdx, settled);
        lastSettledState = stateKey;
      }

      const info = SWAP_CASES[swapCaseIdx];
      const { moves, movedSet } = buildMovements(info.cycles);

      ctx.clearRect(0, 0, 448, 448);

      for (let idx = 0; idx < 196; idx++) {
        const r = Math.floor(idx / 14);
        const c = idx % 14;
        if (!movedSet.has(idx)) {
          ctx.drawImage(baseImg, c * P, r * P, P, P, c * P * S, r * P * S, P * S, P * S);
        } else {
          ctx.fillStyle = "#e2e8f0";
          ctx.fillRect(c * P * S, r * P * S, P * S, P * S);
        }
      }

      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      for (let g = 1; g < 14; g++) {
        ctx.beginPath();
        ctx.moveTo(g * P * S, 0);
        ctx.lineTo(g * P * S, 448);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, g * P * S);
        ctx.lineTo(448, g * P * S);
        ctx.stroke();
      }

      moves.forEach(({ src, dst }) => {
        const sr = Math.floor(src / 14), sc = src % 14;
        const dr = Math.floor(dst / 14), dc = dst % 14;
        const x1 = (sc + 0.5) * P * S, y1 = (sr + 0.5) * P * S;
        const x2 = (dc + 0.5) * P * S, y2 = (dr + 0.5) * P * S;
        ctx.save();
        ctx.strokeStyle = info.danger ? "rgba(220, 38, 38, 0.75)" : "rgba(2, 132, 199, 0.55)";
        ctx.lineWidth = info.danger ? 3 : 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();
      });

      moves.forEach(({ src, dst }) => {
        const sr = Math.floor(src / 14), sc = src % 14;
        const dr = Math.floor(dst / 14), dc = dst % 14;
        const curC = sc + (dc - sc) * t;
        const curR = sr + (dr - sr) * t;
        const arcOffset = Math.sin(t * Math.PI) * -14;
        const px = curC * P * S;
        const py = curR * P * S + arcOffset;

        ctx.save();
        if (t > 0.02 && t < 0.98) {
          ctx.shadowColor = "rgba(15, 23, 42, 0.35)";
          ctx.shadowBlur = 12;
        }
        ctx.drawImage(baseImg, sc * P, sr * P, P, P, px, py, P * S, P * S);
        ctx.strokeStyle = info.color;
        ctx.lineWidth = info.danger ? 3.5 : 2.6;
        ctx.strokeRect(px + 1, py + 1, P * S - 2, P * S - 2);
        ctx.restore();
      });
    }
    requestAnimationFrame(renderSwapCanvas);
  }

  // ---------------- SLIDE 8: SA Bounded Neighborhood 3-Operator Step-by-Step ----------------
  const HOME_SLOTS = {
    A: [0, 0],
    B: [0, 1],
    C: [1, 0],
    D: [1, 1],
  };

  const SA_OP_CONFIGS = [
    {
      before: { A: [0, 1], B: [0, 0], C: [1, 0], D: [1, 1] },
      after: { A: [0, 1], B: [0, 0], C: [1, 1], D: [1, 0] },
      reverted: null,
      kBeforeText: "k = 2",
      kAfterText: "k : 2 → 4",
      kClass: "updated-up",
    },
    {
      before: { A: [0, 1], B: [0, 0], C: [1, 0], D: [1, 1] },
      after: { A: [1, 0], B: [0, 1], C: [0, 0], D: [1, 1] },
      reverted: "B",
      kBeforeText: "k = 2",
      kAfterText: "k : 2 → 2",
      kClass: "updated-same",
    },
    {
      before: { A: [1, 0], B: [0, 0], C: [0, 1], D: [1, 1] },
      after: { A: [1, 0], B: [0, 1], C: [0, 0], D: [1, 1] },
      reverted: "B",
      kBeforeText: "k = 3",
      kAfterText: "k : 3 → 2",
      kClass: "updated-down",
    },
  ];

  let saOpStep = -1;
  let saKTimer = null;
  let saBumpTimer = null;

  function initSaSlide8() {
    // 14x14 mini context grid with zoomed 2x2 window at rows 5..6, cols 6..7
    const mini14 = document.getElementById("saMini14Grid");
    if (mini14) {
      mini14.innerHTML = "";
      const zoomMap = {
        "5,6": { cls: "zoom-a", lbl: "A" },
        "5,7": { cls: "zoom-b", lbl: "B" },
        "6,6": { cls: "zoom-c", lbl: "C" },
        "6,7": { cls: "zoom-d", lbl: "D" },
      };
      for (let r = 0; r < 14; r++) {
        for (let c = 0; c < 14; c++) {
          const cell = document.createElement("div");
          const key = `${r},${c}`;
          if (zoomMap[key]) {
            cell.className = `sa-m14-cell ${zoomMap[key].cls}`;
            cell.textContent = zoomMap[key].lbl;
          } else {
            cell.className = "sa-m14-cell";
          }
          mini14.appendChild(cell);
        }
      }
      const zoomBox = document.createElement("div");
      zoomBox.className = "sa-mini14-zoom-box";
      // rows 5..6, cols 6..7 out of 14
      zoomBox.style.left = "calc((6 / 14) * 100% - 2px)";
      zoomBox.style.top = "calc((5 / 14) * 100% - 2px)";
      zoomBox.style.width = "calc((2 / 14) * 100% + 4px)";
      zoomBox.style.height = "calc((2 / 14) * 100% + 4px)";
      mini14.appendChild(zoomBox);
    }

    // Build Before & After 2x2 boards for all 3 operators
    SA_OP_CONFIGS.forEach((cfg, idx) => {
      buildBoard2x2(document.getElementById(`saBefore${idx}`), cfg.before, null);
      buildBoard2x2(document.getElementById(`saAfter${idx}`), cfg.after, cfg.reverted);
    });
  }

  function buildBoard2x2(container, layout, revertedLetter) {
    if (!container) return;
    container.innerHTML = "";
    const slotNames = [
      ["槽A", "槽B"],
      ["槽C", "槽D"],
    ];
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const bg = document.createElement("div");
        bg.className = "sa-slot-bg";
        bg.style.top = `${5 + r * 51}px`;
        bg.style.left = `${5 + c * 51}px`;
        bg.textContent = slotNames[r][c];
        container.appendChild(bg);
      }
    }
    ["A", "B", "C", "D"].forEach((letter) => {
      const tile = document.createElement("div");
      tile.className = `sa-tile tile-${letter}`;
      tile.dataset.letter = letter;
      tile.innerHTML = `<span class="t-letter">${letter}</span><span class="t-state"></span>`;
      container.appendChild(tile);
    });
    positionBoardTiles(container, layout, revertedLetter, true);
  }

  function positionBoardTiles(container, layout, revertedLetter, instant) {
    if (!container) return;
    container.querySelectorAll(".sa-tile").forEach((tile) => {
      const letter = tile.dataset.letter;
      const [r, c] = layout[letter];
      const [hr, hc] = HOME_SLOTS[letter];
      const isHome = r === hr && c === hc;
      const isReverted = isHome && revertedLetter === letter;

      if (instant) tile.classList.add("no-anim");
      else tile.classList.remove("no-anim");

      tile.style.transform = `translate(${c * 51}px, ${r * 51}px)`;
      tile.classList.toggle("at-home", isHome);
      tile.classList.toggle("just-reverted", isReverted);
      const st = tile.querySelector(".t-state");
      if (st) {
        st.textContent = isReverted ? "归位✓" : isHome ? "原位" : "错位";
      }
    });
  }

  function applySaOpStep(step, { instant = false } = {}) {
    saOpStep = Math.max(-1, Math.min(SA_OP_CONFIGS.length - 1, step));
    if (saKTimer) {
      clearTimeout(saKTimer);
      saKTimer = null;
    }
    if (saBumpTimer) {
      clearTimeout(saBumpTimer);
      saBumpTimer = null;
    }

    document.querySelectorAll("#saOpTabs .step-tab").forEach((btn, i) => {
      btn.classList.toggle("active", i === saOpStep);
    });
    document.querySelectorAll(".sa-op-card").forEach((card, i) => {
      card.classList.toggle("active", i === saOpStep);
    });

    const nextBtn = document.getElementById("saOpNextBtn");
    if (nextBtn) {
      if (saOpStep < 0) {
        nextBtn.textContent = "播放动作 ▶";
      } else if (saOpStep < SA_OP_CONFIGS.length - 1) {
        nextBtn.textContent = "下一个动作 ▶";
      } else {
        nextBtn.textContent = "进入下一页 →";
      }
    }

    // Cards already played (idx < saOpStep) stay in After state; unplayed cards (idx > saOpStep) wait at Before state
    SA_OP_CONFIGS.forEach((cfg, idx) => {
      const afterBoard = document.getElementById(`saAfter${idx}`);
      const pill = document.getElementById(`saKPill${idx}`);
      if (idx < saOpStep || (idx === saOpStep && instant)) {
        positionBoardTiles(afterBoard, cfg.after, cfg.reverted, true);
        afterBoard?.classList.add("played");
        if (pill) {
          pill.className = `sa-k-pill ${cfg.kClass}`;
          pill.textContent = cfg.kAfterText;
        }
      } else if (idx > saOpStep) {
        positionBoardTiles(afterBoard, cfg.before, null, true);
        afterBoard?.classList.remove("played");
        if (pill) {
          pill.className = "sa-k-pill pending";
          pill.textContent = cfg.kBeforeText;
        }
      }
    });

    if (saOpStep < 0 || instant) return;

    // Two-stage animation on active card: 1) move colored tiles -> 2) update k pill!
    const cfg = SA_OP_CONFIGS[saOpStep];
    const activeBoard = document.getElementById(`saAfter${saOpStep}`);
    const activePill = document.getElementById(`saKPill${saOpStep}`);
    if (!activeBoard || !activePill) return;

    activeBoard.classList.add("played");
    positionBoardTiles(activeBoard, cfg.before, null, true);
    activePill.className = "sa-k-pill pending";
    activePill.textContent = cfg.kBeforeText;

    // Force layout flush so CSS transition starts synchronously at t=0 from Before -> After
    activeBoard.querySelectorAll(".sa-tile").forEach((t) => void t.offsetHeight);
    positionBoardTiles(activeBoard, cfg.after, cfg.reverted, false);

    saKTimer = setTimeout(() => {
      positionBoardTiles(activeBoard, cfg.after, cfg.reverted, true);
      activePill.className = `sa-k-pill ${cfg.kClass} bump`;
      activePill.textContent = cfg.kAfterText;
      saBumpTimer = setTimeout(() => {
        activePill.classList.remove("bump");
      }, 260);
    }, 560);
  }

  // ---------------- SLIDE 8 (Part 3 - Page 1): Sparse Disjoint Pair Crossover Steps ----------------
  let p3CrossStep = 0;

  function applyP3CrossStep(step, { instant = false } = {}) {
    p3CrossStep = Math.max(0, Math.min(3, step));
    const card = document.getElementById("p3CrossCard");
    if (card) {
      if (instant) {
        card.classList.add("no-anim");
        card.dataset.step = String(p3CrossStep);
        void card.offsetHeight;
        card.classList.remove("no-anim");
      } else {
        card.classList.remove("no-anim");
        card.dataset.step = String(p3CrossStep);
      }
    }

    document.querySelectorAll("#p3CrossTabs button").forEach((btn, i) => {
      const isCurrent = i + 1 === p3CrossStep;
      btn.classList.toggle("active", isCurrent);
      btn.setAttribute("aria-pressed", String(isCurrent));
    });

    const nextBtn = document.getElementById("p3CrossNextBtn");
    if (nextBtn) {
      nextBtn.textContent = p3CrossStep < 3 ? "下一步 ▶" : "下一页 →";
    }
  }

  // ---------------- Slide & Build-Step Navigation ----------------
  function goToSlide(index, { fromBackward = false } = {}) {
    currentSlide = Math.max(0, Math.min(TOTAL_SLIDES - 1, index));
    const slides = document.querySelectorAll(".slide");
    slides.forEach((s, i) => s.classList.toggle("active", i === currentSlide));

    const dots = document.querySelectorAll(".nav-dot");
    dots.forEach((d, i) => d.classList.toggle("active", i === currentSlide));

    const prevBtn = document.getElementById("prevSlideBtn");
    const nextBtn = document.getElementById("nextSlideBtn");
    if (prevBtn) prevBtn.disabled = currentSlide === 0;
    if (nextBtn) nextBtn.disabled = currentSlide === TOTAL_SLIDES - 1;

    if (history.replaceState) {
      history.replaceState(null, "", `#${currentSlide + 1}`);
    }

    if (currentSlide === 1) {
      applyP1BgStep(fromBackward ? 3 : 0, { instant: fromBackward });
    } else if (currentSlide === 4) {
      applySaOpStep(fromBackward ? SA_OP_CONFIGS.length - 1 : -1, { instant: true });
    } else if (currentSlide === 7) {
      applyP3CrossStep(fromBackward ? 3 : 0, { instant: fromBackward });
    }
  }

  // PowerPoint-style step-forward / step-backward on keyboard arrows & Space
  function stepForward() {
    if (currentSlide === 1 && p1BgStep < 3) {
      applyP1BgStep(p1BgStep + 1);
    } else if (currentSlide === 4 && saOpStep < SA_OP_CONFIGS.length - 1) {
      applySaOpStep(saOpStep + 1);
    } else if (currentSlide === 7 && p3CrossStep < 3) {
      applyP3CrossStep(p3CrossStep + 1);
    } else if (currentSlide < TOTAL_SLIDES - 1) {
      goToSlide(currentSlide + 1);
    }
  }

  function stepBackward() {
    if (currentSlide === 1 && p1BgStep > 0) {
      applyP1BgStep(p1BgStep - 1, { instant: true });
    } else if (currentSlide === 4 && saOpStep > -1) {
      applySaOpStep(saOpStep - 1, { instant: true });
    } else if (currentSlide === 7 && p3CrossStep > 0) {
      applyP3CrossStep(p3CrossStep - 1, { instant: true });
    } else if (currentSlide > 0) {
      goToSlide(currentSlide - 1, { fromBackward: true });
    }
  }

  function tryRenderMath() {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    } else {
      setTimeout(tryRenderMath, 150);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    fitStage();
    initVitGrid();
    applyP1BgStep(0, { instant: true });
    initSaSlide8();
    applySaOpStep(-1, { instant: true });
    applyP3CrossStep(0, { instant: true });

    const dotsWrap = document.getElementById("navDots");
    if (dotsWrap) {
      for (let i = 0; i < TOTAL_SLIDES; i++) {
        const dot = document.createElement("button");
        dot.className = "nav-dot" + (i === 0 ? " active" : "");
        dot.textContent = String(i + 1);
        dot.title = `跳转到第 ${i + 1} 页`;
        dot.addEventListener("click", () => goToSlide(i));
        dotsWrap.appendChild(dot);
      }
    }

    // Bottom dock buttons jump directly between whole pages + fullscreen toggle
    document.getElementById("prevSlideBtn")?.addEventListener("click", () => goToSlide(currentSlide - 1));
    document.getElementById("nextSlideBtn")?.addEventListener("click", () => goToSlide(currentSlide + 1));
    document.getElementById("fullscreenBtn")?.addEventListener("click", () => toggleFullscreen());

    const navDock = document.getElementById("navDock");
    if (navDock) {
      navDock.addEventListener("mouseenter", () => {
        hoveringDock = true;
        document.body.classList.remove("fs-idle");
      });
      navDock.addEventListener("mouseleave", () => {
        hoveringDock = false;
        scheduleFsDockHide(1200);
      });
    }
    document.addEventListener("mousemove", wakeFsDock, { passive: true });
    document.addEventListener("touchstart", wakeFsDock, { passive: true });

    // Slide 2 unified visual stage manual controls
    document.querySelectorAll("#p1BgTabs .step-tab").forEach((btn, idx) => {
      btn.addEventListener("click", () => applyP1BgStep(idx));
    });
    document.getElementById("p1BgReplayBtn")?.addEventListener("click", () => applyP1BgStep(p1BgStep));
    document.getElementById("p1BgNextBtn")?.addEventListener("click", () => {
      if (p1BgStep < 3) applyP1BgStep(p1BgStep + 1);
      else goToSlide(2);
    });

    // Slide 5 (SA operators) manual controls
    document.querySelectorAll("#saOpTabs .step-tab").forEach((btn, idx) => {
      btn.addEventListener("click", () => applySaOpStep(idx));
    });
    document.querySelectorAll(".sa-op-card").forEach((card, idx) => {
      card.addEventListener("click", () => applySaOpStep(idx));
    });
    document.getElementById("saOpReplayBtn")?.addEventListener("click", () => applySaOpStep(saOpStep < 0 ? 0 : saOpStep));
    document.getElementById("saOpNextBtn")?.addEventListener("click", () => {
      if (saOpStep < SA_OP_CONFIGS.length - 1) applySaOpStep(saOpStep + 1);
      else goToSlide(5);
    });

    // Slide 8 (Part 3 disjoint pair packing) manual controls
    document.getElementById("p3CrossResetBtn")?.addEventListener("click", () => applyP3CrossStep(0));
    document.querySelectorAll("#p3CrossTabs button").forEach((btn, idx) => {
      btn.addEventListener("click", () => applyP3CrossStep(idx + 1));
    });
    document.getElementById("p3CrossNextBtn")?.addEventListener("click", () => {
      if (p3CrossStep < 3) applyP3CrossStep(p3CrossStep + 1);
      else goToSlide(8);
    });
    document.getElementById("p3FlowStage")?.addEventListener("click", () => {
      if (p3CrossStep < 3) applyP3CrossStep(p3CrossStep + 1);
    });

    // Keyboard steps through page animations first, just like PowerPoint!
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && pseudoFullscreen) {
        pseudoFullscreen = false;
        fitStage();
      } else if ((e.key === "f" || e.key === "F") && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        toggleFullscreen();
      } else if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {
        e.preventDefault();
        stepForward();
      } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
        e.preventDefault();
        stepBackward();
      }
    });

    const initHash = parseInt(window.location.hash.replace("#", ""), 10);
    const startIdx = Number.isFinite(initHash) && initHash >= 1 && initHash <= TOTAL_SLIDES ? initHash - 1 : 0;
    goToSlide(startIdx);
    window.addEventListener("hashchange", () => {
      const h = parseInt(window.location.hash.replace("#", ""), 10);
      if (Number.isFinite(h) && h >= 1 && h <= TOTAL_SLIDES && h - 1 !== currentSlide) {
        goToSlide(h - 1);
      }
    });
    window.deckCtrl = { goToSlide, stepForward, stepBackward, applyP1BgStep, applySaOpStep, applyP3CrossStep };
    requestAnimationFrame(renderSwapCanvas);
    tryRenderMath();
  });
})();
