(function () {
  const TOTAL_SLIDES = 7;
  let currentSlide = 0;

  // Slide scaling to fit any viewport cleanly without scrollbars
  function fitStage() {
    const holder = document.getElementById("stageHolder");
    if (!holder) return;
    const availW = window.innerWidth - 28;
    const availH = window.innerHeight - 66;
    const scale = Math.max(0.25, Math.min(availW / 1280, availH / 720));
    holder.style.transform = `scale(${scale})`;
  }

  window.addEventListener("resize", fitStage);

  // ---------------- SLIDE 2: ViT Patch -> Token Animation ----------------
  let vitStep = 0;
  let vitPlaying = true;
  let vitTimer = null;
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
    if (!strip) return;
    strip.innerHTML = "";
    const cls = document.createElement("div");
    cls.className = "token-chip cls-chip";
    cls.innerHTML = `<span style="font-size:11px;font-weight:800;color:#b45309;">[CLS]</span><span class="token-pos" style="background:#fde68a;color:#92400e;">Pos 0</span>`;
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
      <span class="token-pos">+Pos N</span>
    `;
    strip.appendChild(lastChip);
  }

  function applyVitStep(step) {
    vitStep = step;
    const tabs = document.querySelectorAll("#vitStepTabs .step-tab");
    tabs.forEach((t, i) => t.classList.toggle("active", i === step));

    const grid = document.getElementById("vitGrid4x4");
    const stripWrap = document.getElementById("vitTokenWrap");
    const encoder = document.getElementById("vitEncoderBox");
    const outBox = document.getElementById("vitOutputBox");

    if (pulseTimer) {
      clearInterval(pulseTimer);
      pulseTimer = null;
    }
    if (grid) {
      grid.classList.toggle("split", step >= 1);
      grid.classList.toggle("tokenize", step === 2);
      const tiles = grid.querySelectorAll(".patch-tile");
      tiles.forEach((el) => el.classList.remove("pulse"));
      if (step === 2 && tiles.length) {
        let pIdx = 0;
        tiles[0].classList.add("pulse");
        pulseTimer = setInterval(() => {
          tiles.forEach((el) => el.classList.remove("pulse"));
          pIdx = (pIdx + 1) % tiles.length;
          tiles[pIdx].classList.add("pulse");
        }, 160);
      }
    }

    if (stripWrap) stripWrap.classList.toggle("lit", step >= 2);
    if (encoder) encoder.classList.toggle("lit", step >= 3);
    if (outBox) {
      outBox.classList.toggle("lit", step >= 3);
      const fills = outBox.querySelectorAll(".prob-bar-fill");
      const targets = step >= 3 ? ["75.1%", "6.3%", "4.7%"] : ["0%", "0%", "0%"];
      fills.forEach((bar, i) => {
        bar.style.width = targets[i];
      });
    }
  }

  function startVitLoop() {
    stopVitLoop();
    if (!vitPlaying) return;
    vitTimer = setInterval(() => {
      if (currentSlide !== 1) return;
      applyVitStep((vitStep + 1) % 4);
    }, 2300);
  }

  function stopVitLoop() {
    if (vitTimer) {
      clearInterval(vitTimer);
      vitTimer = null;
    }
  }

  // ---------------- SLIDE 3: 3-Way Patch Swap Simulator ----------------
  const SWAP_CASES = [
    {
      badge: "随机打乱测试 ① · 移动 8 个块",
      badgeClass: "cyan",
      title: "随机交换方式 A（8 Patches）",
      desc: "随机抽取 8 个 Patch 组成轮换打乱位置，其余块保持不动，送入 DeiT-T/16 分类。",
      cycles: [[44, 111, 130], [118, 150, 178], [162, 172]],
      color: "#0284c7",
      danger: false,
      status: "✓ 分类结果与原图保持一致",
      top3: [
        { name: "Border collie", prob: 71.3, highlight: true },
        { name: "Cardigan", prob: 6.5, highlight: false },
        { name: "collie", prob: 5.9, highlight: false },
      ],
    },
    {
      badge: "随机打乱测试 ② · 移动 8 个块",
      badgeClass: "cyan",
      title: "随机交换方式 B（8 Patches）",
      desc: "更换另一组随机 8 个 Patch 打乱空间顺序，模型依然稳健输出原类别 Border collie。",
      cycles: [[97, 155, 110], [105, 191, 136, 153, 121]],
      color: "#0284c7",
      danger: false,
      status: "✓ 分类结果与原图保持一致",
      top3: [
        { name: "Border collie", prob: 76.6, highlight: true },
        { name: "collie", prob: 6.4, highlight: false },
        { name: "Cardigan", prob: 3.7, highlight: false },
      ],
    },
    {
      badge: "脆弱边界交换 ③ · 仅对调 2 个块！",
      badgeClass: "red",
      title: "特定最坏交换（仅换 1 对 Patch）",
      desc: "全图 196 块中仅精准对调 (2,4) 与 (9,6) 两块（99% 画面未动），预测瞬间彻底翻错！",
      cycles: [[32, 132]],
      color: "#dc2626",
      danger: true,
      status: "✗ 分类结果彻底逆转（误分）！",
      top3: [
        { name: "Appenzeller", prob: 31.9, highlight: true },
        { name: "Border collie (原真值)", prob: 20.0, highlight: false },
        { name: "Bernese mountain dog", prob: 14.6, highlight: false },
      ],
    },
  ];

  const baseImg = new Image();
  baseImg.src = "assets/collie_clean_224.png";
  let swapCaseIdx = 0;
  let swapPlaying = true;
  let swapStartTs = performance.now();
  const CASE_DURATION_MS = 3800;

  function buildMovements(cycles) {
    // Gather convention: destination cycle[i] receives original patch cycle[(i+1)%len],
    // meaning original patch src = cycle[(i+1)%len] flies to dst = cycle[i]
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
      banner.textContent = "⟳ 正在重排 Patch 并送入 ViT 推理...";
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

  let lastSettledState = null;

  function renderSwapLoop(now) {
    const canvas = document.getElementById("swapCanvas");
    if (canvas && baseImg.complete && baseImg.naturalWidth > 0 && currentSlide === 2) {
      const ctx = canvas.getContext("2d");
      const S = 2; // 448x448 internal resolution for 224x224 image
      const P = 16; // 16x16 source patch
      let elapsed = now - swapStartTs;

      if (swapPlaying && elapsed >= CASE_DURATION_MS) {
        swapCaseIdx = (swapCaseIdx + 1) % SWAP_CASES.length;
        swapStartTs = now;
        elapsed = 0;
        lastSettledState = null;
      }

      // Animation timeline: 0..450ms pre-highlight, 450..1450ms flight, 1450..3800ms settled
      let t = 0;
      if (!swapPlaying) {
        t = 1;
      } else if (elapsed < 450) {
        t = 0;
      } else if (elapsed < 1450) {
        t = easeInOutCubic((elapsed - 450) / 1000);
      } else {
        t = 1;
      }

      const settled = t >= 0.98;
      const stateKey = `${swapCaseIdx}-${settled}`;
      if (stateKey !== lastSettledState) {
        updateSwapUI(swapCaseIdx, settled);
        lastSettledState = stateKey;
      }

      const info = SWAP_CASES[swapCaseIdx];
      const { moves, movedSet } = buildMovements(info.cycles);

      ctx.clearRect(0, 0, 448, 448);

      // Draw unmoved patches + subtle 14x14 grid lines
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

      // Subtle 14x14 grid overlay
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

      // Draw trajectory lines
      moves.forEach(({ src, dst }) => {
        const sr = Math.floor(src / 14), sc = src % 14;
        const dr = Math.floor(dst / 14), dc = dst % 14;
        const x1 = (sc + 0.5) * P * S, y1 = (sr + 0.5) * P * S;
        const x2 = (dc + 0.5) * P * S, y2 = (dr + 0.5) * P * S;
        ctx.save();
        ctx.strokeStyle = info.danger ? "rgba(220, 38, 38, 0.72)" : "rgba(2, 132, 199, 0.52)";
        ctx.lineWidth = info.danger ? 3 : 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();
      });

      // Draw flying / settled displaced patches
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
    requestAnimationFrame(renderSwapLoop);
  }

  // ---------------- Slide Navigation ----------------
  function goToSlide(index) {
    currentSlide = Math.max(0, Math.min(TOTAL_SLIDES - 1, index));
    const slides = document.querySelectorAll(".slide");
    slides.forEach((s, i) => s.classList.toggle("active", i === currentSlide));

    const dots = document.querySelectorAll(".nav-dot");
    dots.forEach((d, i) => d.classList.toggle("active", i === currentSlide));

    const prevBtn = document.getElementById("prevSlideBtn");
    const nextBtn = document.getElementById("nextSlideBtn");
    if (prevBtn) prevBtn.disabled = currentSlide === 0;
    if (nextBtn) nextBtn.disabled = currentSlide === TOTAL_SLIDES - 1;

    if (currentSlide === 1) {
      applyVitStep(0);
      startVitLoop();
    } else if (currentSlide === 2) {
      swapStartTs = performance.now();
      lastSettledState = null;
      updateSwapUI(swapCaseIdx, !swapPlaying);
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
    applyVitStep(0);

    // Nav dots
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

    document.getElementById("prevSlideBtn")?.addEventListener("click", () => goToSlide(currentSlide - 1));
    document.getElementById("nextSlideBtn")?.addEventListener("click", () => goToSlide(currentSlide + 1));

    // Slide 2 controls
    document.querySelectorAll("#vitStepTabs .step-tab").forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        applyVitStep(idx);
        startVitLoop();
      });
    });
    const vitPlayBtn = document.getElementById("vitPlayBtn");
    vitPlayBtn?.addEventListener("click", () => {
      vitPlaying = !vitPlaying;
      vitPlayBtn.textContent = vitPlaying ? "⏸ 暂停循环" : "▶ 自动循环";
      if (vitPlaying) startVitLoop();
      else stopVitLoop();
    });

    // Slide 3 controls
    document.querySelectorAll("#swapModeTabs .step-tab").forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        swapCaseIdx = idx;
        swapStartTs = performance.now();
        lastSettledState = null;
        updateSwapUI(swapCaseIdx, !swapPlaying);
      });
    });
    const swapPlayBtn = document.getElementById("swapPlayBtn");
    swapPlayBtn?.addEventListener("click", () => {
      swapPlaying = !swapPlaying;
      swapPlayBtn.textContent = swapPlaying ? "⏸ 暂停循环" : "▶ 循环播放";
      swapStartTs = performance.now();
      lastSettledState = null;
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {
        e.preventDefault();
        goToSlide(currentSlide + 1);
      } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
        e.preventDefault();
        goToSlide(currentSlide - 1);
      }
    });

    goToSlide(0);
    startVitLoop();
    requestAnimationFrame(renderSwapLoop);
    tryRenderMath();
  });
})();
