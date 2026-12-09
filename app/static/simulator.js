(() => {
  const state = {
    config: null,
    params: {},
    base: {},
    activeParam: "cavity_l1",
    exag: 30,
    xray: true,
    zoomMode: "full",
    visibleS: { s21: true, s11: true, s22: true },
    showTz: true,
    selectedModelId: null,
    compareModelId: "",
    lastPrediction: null,
    comparePrediction: null,
    debounceTimer: null,
    camYaw: -0.52,
    camPitch: 0.46,
    camZoom: 1.0,
    three: null,
    modelsVersion: null,
    modelsVersionMap: {},
    syncInFlight: false,
  };

  const els = {
    paramsContainer: document.getElementById("paramsContainer"),
    btnPredict: document.getElementById("btnPredict"),
    btnResetBase: document.getElementById("btnResetBase"),
    btnRandom: document.getElementById("btnRandom"),
    chkAuto: document.getElementById("chkAutoPredict"),
    chkXray: document.getElementById("chkXray"),
    btnResetCam: document.getElementById("btnResetCam"),
    cadBox: document.getElementById("cad3dContainer"),
    svgTop: document.getElementById("svgTopView"),
    svgSide: document.getElementById("svgSideView"),
    kpiTime: document.getElementById("kpiTime"),
    kpiS21F0: document.getElementById("kpiS21F0"),
    kpiPassivity: document.getElementById("kpiPassivity"),
    kpiTZ: document.getElementById("kpiTZ"),
    kpiActiveParam: document.getElementById("kpiActiveParam"),
    errorBanner: document.getElementById("errorBanner"),
    modelSelect: document.getElementById("modelSelect"),
    compareModelSelect: document.getElementById("compareModelSelect"),
    btnReloadModels: document.getElementById("btnReloadModels"),
    badgeVerdict: document.getElementById("badgeVerdict"),
    badgeModelName: document.getElementById("badgeModelName"),
  };

  function showError(msg) {
    if (!msg) {
      els.errorBanner.style.display = "none";
      els.errorBanner.textContent = "";
    } else {
      els.errorBanner.style.display = "block";
      els.errorBanner.textContent = msg;
    }
  }

  function deltaUm(name) {
    return (state.params[name] - state.base[name]) * 1000.0;
  }

  function deltaColorHex(name) {
    const d = state.params[name] - state.base[name];
    if (Math.abs(d) < 1e-4) return 0x64748b;
    return d > 0 ? 0xf43f5e : 0x38bdf8;
  }

  function deltaCssColor(name) {
    const d = state.params[name] - state.base[name];
    if (Math.abs(d) < 1e-4) return "#94a3b8";
    return d > 0 ? "#fb7185" : "#38bdf8";
  }

  function setActiveParam(name) {
    state.activeParam = name;
    els.kpiActiveParam.textContent = `${name}: ${state.params[name].toFixed(4)} мм (${deltaUm(name) >= 0 ? "+" : ""}${deltaUm(name).toFixed(1)} мкм)`;
    document.querySelectorAll(".param-row").forEach((row) => {
      row.classList.toggle("active", row.dataset.param === name);
    });
    render2DProjections();
    update3DGeometry();
  }

  function renderParameterControls() {
    const groupsOrder = ["cavities", "main_irises", "cross_irises"];
    const grouped = { cavities: [], main_irises: [], cross_irises: [] };
    for (const meta of state.config.parameters) {
      grouped[meta.group].push(meta);
    }

    els.paramsContainer.innerHTML = "";
    for (const gKey of groupsOrder) {
      const items = grouped[gKey];
      if (!items.length) continue;

      const box = document.createElement("div");
      box.className = "param-group";
      const title = document.createElement("div");
      title.className = "param-group-title";
      title.innerHTML = `<span>${items[0].group_label_ru}</span><span class="muted" style="font-weight:400;">±0.050 мм</span>`;
      box.appendChild(title);

      for (const meta of items) {
        const row = document.createElement("div");
        row.className = "param-row";
        row.dataset.param = meta.name;

        const dUm = deltaUm(meta.name);
        const dClass = Math.abs(dUm) < 0.05 ? "delta-zero" : dUm > 0 ? "delta-pos" : "delta-neg";
        const dSign = dUm >= 0 ? "+" : "";

        row.innerHTML = `
          <div class="param-meta" title="${meta.label_ru}">
            <div class="param-name">${meta.name}<span class="param-delta ${dClass}" id="delta_${meta.name}">${dSign}${dUm.toFixed(1)} мкм</span></div>
            <div class="param-desc">${meta.label_ru}</div>
          </div>
          <input type="range" id="range_${meta.name}" min="${meta.min_mm}" max="${meta.max_mm}" step="${meta.step_mm}" value="${state.params[meta.name]}" />
          <input type="number" id="num_${meta.name}" min="${meta.min_mm}" max="${meta.max_mm}" step="${meta.step_mm}" value="${state.params[meta.name].toFixed(4)}" />
        `;

        const rangeEl = row.querySelector(`#range_${meta.name}`);
        const numEl = row.querySelector(`#num_${meta.name}`);

        const onValueChange = (rawVal, triggerAuto) => {
          let v = parseFloat(rawVal);
          if (!Number.isFinite(v)) return;
          v = Math.max(meta.min_mm, Math.min(meta.max_mm, v));
          state.params[meta.name] = v;
          rangeEl.value = v;
          numEl.value = v.toFixed(4);
          updateDeltaLabel(meta.name);
          setActiveParam(meta.name);
          if (triggerAuto && els.chkAuto.checked) {
            schedulePredict();
          }
        };

        row.addEventListener("mouseenter", () => setActiveParam(meta.name));
        rangeEl.addEventListener("input", (e) => onValueChange(e.target.value, true));
        numEl.addEventListener("change", (e) => onValueChange(e.target.value, true));
        box.appendChild(row);
      }
      els.paramsContainer.appendChild(box);
    }
  }

  function updateDeltaLabel(name) {
    const el = document.getElementById(`delta_${name}`);
    if (!el) return;
    const dUm = deltaUm(name);
    el.className = `param-delta ${Math.abs(dUm) < 0.05 ? "delta-zero" : dUm > 0 ? "delta-pos" : "delta-neg"}`;
    el.textContent = `${dUm >= 0 ? "+" : ""}${dUm.toFixed(1)} мкм`;
  }

  function syncAllSlidersFromState() {
    for (const meta of state.config.parameters) {
      const r = document.getElementById(`range_${meta.name}`);
      const n = document.getElementById(`num_${meta.name}`);
      if (r && n) {
        r.value = state.params[meta.name];
        n.value = state.params[meta.name].toFixed(4);
        updateDeltaLabel(meta.name);
      }
    }
    setActiveParam(state.activeParam);
  }

  function schedulePredict() {
    if (state.debounceTimer) clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => runPredict(), 180);
  }

  async function runPredict() {
    showError(null);
    els.btnPredict.disabled = true;
    try {
      const calls = [
        fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_id: state.selectedModelId, params: state.params, check_bounds: true }),
        }),
      ];
      if (state.compareModelId && state.compareModelId !== state.selectedModelId) {
        calls.push(
          fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_id: state.compareModelId, params: state.params, check_bounds: true }),
          })
        );
      }
      const resps = await Promise.all(calls);
      if (!resps[0].ok) {
        const err = await resps[0].json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resps[0].status}`);
      }
      const data = await resps[0].json();
      state.lastPrediction = data;
      state.comparePrediction = null;
      if (resps[1] && resps[1].ok) {
        state.comparePrediction = await resps[1].json();
      }
      updateKPIs(data);
      renderPlots(data, state.comparePrediction);
    } catch (e) {
      showError(`Ошибка инференса: ${e.message}`);
    } finally {
      els.btnPredict.disabled = false;
    }
  }

  function updateKPIs(data) {
    els.kpiTime.textContent = `${data.inference_ms.toFixed(2)} мс`;
    els.kpiS21F0.textContent = `${data.s21_f0_db.toFixed(2)} дБ`;
    const passColor = data.is_passive ? "#4ade80" : "#fbbf24";
    els.kpiPassivity.innerHTML = `<span style="color:${passColor}">${data.max_sigma_max.toFixed(5)} (${data.is_passive ? "OK" : ">1.005"})</span>`;
    const nL = data.transmission_zeros.left.length;
    const nR = data.transmission_zeros.right.length;
    els.kpiTZ.textContent = `${nL} / ${nR}`;
  }

  function syncSToggleButtons() {
    document.querySelectorAll(".s-toggle[data-sparam]").forEach((btn) => {
      const key = btn.dataset.sparam;
      const on = key === "tz" ? state.showTz : !!state.visibleS[key];
      btn.classList.toggle("active", on);
    });
  }

  function renderPlots(data, cmpData = null) {
    const f = data.f_ghz;
    const xRange = state.zoomMode === "passband" ? [12.67, 12.79] : [f[0], f[f.length - 1]];

    const tzX = [];
    const tzY = [];
    const tzText = [];
    if (state.showTz && state.visibleS.s21) {
      for (const side of ["left", "right"]) {
        for (const item of data.transmission_zeros[side]) {
          tzX.push(item.freq_ghz);
          tzY.push(item.depth_db);
          tzText.push(`TZ: ${item.freq_ghz.toFixed(4)} ГГц (${item.depth_db.toFixed(1)} дБ)`);
        }
      }
    }

    if (window.Plotly) {
      const layoutBase = {
        autosize: true,
        paper_bgcolor: "#090f1d",
        plot_bgcolor: "#090f1d",
        font: { color: "#e2e8f0", size: 11.5 },
        margin: { l: 54, r: 18, t: 46, b: 40 },
        legend: { orientation: "h", y: 1.13, x: 0 },
        xaxis: { title: "Частота (ГГц)", range: xRange, gridcolor: "#1e293b", zerolinecolor: "#334155" },
      };

      const magTraces = [];
      if (state.visibleS.s21) magTraces.push({ x: f, y: data.s21_db, name: "|S₂₁| (дБ)", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 2 } });
      if (state.visibleS.s11) magTraces.push({ x: f, y: data.s11_db, name: "|S₁₁| (дБ)", type: "scatter", mode: "lines", line: { color: "#f43f5e", width: 1.5 } });
      if (state.visibleS.s22) magTraces.push({ x: f, y: data.s22_db, name: "|S₂₂| (дБ)", type: "scatter", mode: "lines", line: { color: "#a855f7", width: 1.3, dash: "dot" } });
      if (cmpData) {
        const tag = cmpData.model_id;
        if (state.visibleS.s21) magTraces.push({ x: f, y: cmpData.s21_db, name: `|S₂₁| (${tag})`, type: "scatter", mode: "lines", line: { color: "#f59e0b", width: 1.6, dash: "dash" } });
        if (state.visibleS.s11) magTraces.push({ x: f, y: cmpData.s11_db, name: `|S₁₁| (${tag})`, type: "scatter", mode: "lines", line: { color: "#fb7185", width: 1.3, dash: "dash" } });
        if (state.visibleS.s22) magTraces.push({ x: f, y: cmpData.s22_db, name: `|S₂₂| (${tag})`, type: "scatter", mode: "lines", line: { color: "#d8b4fe", width: 1.2, dash: "dash" } });
      }
      if (tzX.length) {
        magTraces.push({
          x: tzX,
          y: tzY,
          text: tzText,
          name: "Нули передачи",
          type: "scatter",
          mode: "markers",
          marker: { color: "#f59e0b", size: 8, symbol: "diamond" },
        });
      }

      window.Plotly.react(
        "plotMag",
        magTraces,
        {
          ...layoutBase,
          title: { text: "АЧХ |S| (дБ)", font: { size: 13 } },
          yaxis: { title: "Модуль (дБ)", range: [-90, 3], gridcolor: "#1e293b" },
          shapes: [
            {
              type: "line",
              x0: data.f0_ghz,
              x1: data.f0_ghz,
              y0: -90,
              y1: 3,
              line: { color: "#94a3b8", width: 1, dash: "dot" },
            },
          ],
        },
        { responsive: true, displayModeBar: false }
      );

      const phaseTraces = [];
      if (state.visibleS.s21) phaseTraces.push({ x: f, y: data.s21_phase_deg, name: "∠S₂₁ (°)", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#38bdf8", width: 1.8 } });
      if (state.visibleS.s11) phaseTraces.push({ x: f, y: data.s11_phase_deg, name: "∠S₁₁ (°)", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#f43f5e", width: 1.4 } });
      if (state.visibleS.s22) phaseTraces.push({ x: f, y: data.s22_phase_deg, name: "∠S₂₂ (°)", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#a855f7", width: 1.2, dash: "dot" } });
      if (cmpData) {
        const tag = cmpData.model_id;
        if (state.visibleS.s21) phaseTraces.push({ x: f, y: cmpData.s21_phase_deg, name: `∠S₂₁ (${tag})`, type: "scatter", mode: "lines", connectgaps: false, line: { color: "#f59e0b", width: 1.5, dash: "dash" } });
        if (state.visibleS.s11) phaseTraces.push({ x: f, y: cmpData.s11_phase_deg, name: `∠S₁₁ (${tag})`, type: "scatter", mode: "lines", connectgaps: false, line: { color: "#fb7185", width: 1.2, dash: "dash" } });
      }

      window.Plotly.react(
        "plotPhase",
        phaseTraces,
        {
          ...layoutBase,
          title: { text: "ФЧХ ∠S (°) без скачков ±180°", font: { size: 13 } },
          yaxis: { title: "Фаза (°)", range: [-185, 185], gridcolor: "#1e293b" },
        },
        { responsive: true, displayModeBar: false }
      );
    } else {
      const magSeries = [];
      if (state.visibleS.s21) magSeries.push({ y: data.s21_db, color: "#38bdf8" });
      if (state.visibleS.s11) magSeries.push({ y: data.s11_db, color: "#f43f5e" });
      if (state.visibleS.s22) magSeries.push({ y: data.s22_db, color: "#a855f7" });
      drawFallbackPlot("plotMag", f, magSeries, -90, 3, xRange);

      const phSeries = [];
      if (state.visibleS.s21) phSeries.push({ y: data.s21_phase_deg, color: "#38bdf8" });
      if (state.visibleS.s11) phSeries.push({ y: data.s11_phase_deg, color: "#f43f5e" });
      if (state.visibleS.s22) phSeries.push({ y: data.s22_phase_deg, color: "#a855f7" });
      drawFallbackPlot("plotPhase", f, phSeries, -185, 185, xRange);
    }
  }

  function drawFallbackPlot(containerId, f, series, yMin, yMax, xRange) {
    const el = document.getElementById(containerId);
    let canvas = el.querySelector("canvas");
    if (!canvas) {
      el.innerHTML = "";
      canvas = document.createElement("canvas");
      canvas.style.width = "100%";
      canvas.style.height = "100%";
      el.appendChild(canvas);
    }
    const w = el.clientWidth || 600;
    const h = el.clientHeight || 300;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#090f1d";
    ctx.fillRect(0, 0, w, h);
    const padL = 42, padR = 14, padT = 18, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB;
    ctx.strokeStyle = "#334155";
    ctx.strokeRect(padL, padT, pw, ph);

    for (const s of series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < f.length; i++) {
        if (f[i] < xRange[0] || f[i] > xRange[1] || s.y[i] === null || s.y[i] === undefined) {
          penDown = false;
          continue;
        }
        const x = padL + ((f[i] - xRange[0]) / (xRange[1] - xRange[0])) * pw;
        const y = padT + (1 - (s.y[i] - yMin) / (yMax - yMin)) * ph;
        if (!penDown) { ctx.moveTo(x, y); penDown = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  // =========================================================================
  // 2D SVG PROJECTIONS (Top View X-Y + Side Longitudinal Cross-Section X-Z)
  // =========================================================================
  function visualLength(name) {
    return state.base[name] + (state.params[name] - state.base[name]) * state.exag;
  }

  function render2DProjections() {
    if (!state.config) return;
    const cavNames = ["cavity_l1", "cavity_l2", "cavity_l3", "cavity_l4", "cavity_l5", "cavity_l6"];
    const lengths = cavNames.map((n) => visualLength(n));
    const totalL = lengths.reduce((a, b) => a + b, 0);
    const scaleX = 680 / totalL;
    const x0 = 90;

    // --- Top View (X-Y) ---
    let topSvg = "";
    const row1Y = 34, rowH = 66, wallGap = 14, row2Y = row1Y + rowH + wallGap;

    // Ports
    topSvg += `<rect x="20" y="${row1Y + 14}" width="70" height="${rowH - 28}" rx="3" fill="#1e293b" stroke="#38bdf8" stroke-width="1.4"/>`;
    topSvg += `<text x="55" y="${row1Y + rowH / 2 + 4}" text-anchor="middle" fill="#38bdf8" font-size="11" font-weight="600">Порт 1</text>`;
    topSvg += `<rect x="20" y="${row2Y + 14}" width="70" height="${rowH - 28}" rx="3" fill="#1e293b" stroke="#a855f7" stroke-width="1.4"/>`;
    topSvg += `<text x="55" y="${row2Y + rowH / 2 + 4}" text-anchor="middle" fill="#a855f7" font-size="11" font-weight="600">Порт 2</text>`;

    let curX = x0;
    const centersX = [];
    for (let i = 0; i < 6; i++) {
      const name = cavNames[i];
      const wPx = lengths[i] * scaleX;
      centersX.push(curX + wPx / 2);
      const isAct = state.activeParam === name;
      const stroke = isAct ? "#f59e0b" : deltaCssColor(name);
      const fill = isAct ? "rgba(245,158,11,0.18)" : "rgba(56,189,248,0.08)";

      // Top row: cavities 1..6
      topSvg += `<rect x="${curX.toFixed(1)}" y="${row1Y}" width="${wPx.toFixed(1)}" height="${rowH}" fill="${fill}" stroke="${stroke}" stroke-width="${isAct ? 2.4 : 1.3}"/>`;
      topSvg += `<text x="${(curX + wPx / 2).toFixed(1)}" y="${row1Y + 22}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">Полость ${i + 1}</text>`;
      topSvg += `<text x="${(curX + wPx / 2).toFixed(1)}" y="${row1Y + 38}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="monospace">${state.params[name].toFixed(3)} мм</text>`;
      topSvg += `<text x="${(curX + wPx / 2).toFixed(1)}" y="${row1Y + 52}" text-anchor="middle" fill="${deltaCssColor(name)}" font-size="10" font-family="monospace">${deltaUm(name) >= 0 ? "+" : ""}${deltaUm(name).toFixed(1)} мкм</text>`;

      // Bottom row: cavities 12..7 (symmetric lengths)
      topSvg += `<rect x="${curX.toFixed(1)}" y="${row2Y}" width="${wPx.toFixed(1)}" height="${rowH}" fill="${fill}" stroke="${stroke}" stroke-width="${isAct ? 2.4 : 1.3}"/>`;
      topSvg += `<text x="${(curX + wPx / 2).toFixed(1)}" y="${row2Y + 22}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">Полость ${12 - i}</text>`;
      topSvg += `<text x="${(curX + wPx / 2).toFixed(1)}" y="${row2Y + 38}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="monospace">${state.params[name].toFixed(3)} мм</text>`;

      curX += wPx;
    }

    // End bend iris_h67 (between 6 and 7)
    const is67 = state.activeParam === "iris_h67";
    topSvg += `<rect x="${(curX - 3).toFixed(1)}" y="${row1Y + rowH - 4}" width="6" height="${wallGap + 8}" fill="${is67 ? "#f59e0b" : deltaCssColor("iris_h67")}"/>`;
    topSvg += `<text x="${(curX + 8).toFixed(1)}" y="${row1Y + rowH + 10}" fill="#cbd5e1" font-size="10" font-family="monospace">h67=${state.params.iris_h67.toFixed(3)}</text>`;

    // Cross irises in central wall: (2-11 @ idx 1), (3-10 @ idx 2), (4-9 @ idx 3), (5-8 @ idx 4)
    const crossDefs = [
      { idx: 1, name: "iris_h211", label: "2–11" },
      { idx: 2, name: "iris_h310", label: "3–10" },
      { idx: 3, name: "iris_h49", label: "4–9" },
      { idx: 4, name: "iris_h58", label: "5–8" },
    ];
    for (const c of crossDefs) {
      const cx = centersX[c.idx];
      const act = state.activeParam === c.name;
      const col = act ? "#f59e0b" : deltaCssColor(c.name);
      topSvg += `<rect x="${(cx - 12).toFixed(1)}" y="${row1Y + rowH}" width="24" height="${wallGap}" fill="${col}" rx="2"/>`;
      topSvg += `<text x="${cx.toFixed(1)}" y="${row1Y + rowH + 11}" text-anchor="middle" fill="#090f1d" font-size="9" font-weight="700">${c.label}</text>`;
    }

    // Main iris partition markers along top row
    const mainIrises = ["iris_h01", "iris_h12", "iris_h23", "iris_h34", "iris_h45", "iris_h56"];
    let ix = x0;
    for (let i = 0; i < 6; i++) {
      const name = mainIrises[i];
      const act = state.activeParam === name;
      topSvg += `<line x1="${ix.toFixed(1)}" y1="${row1Y - 6}" x2="${ix.toFixed(1)}" y2="${row1Y + rowH + 4}" stroke="${act ? "#f59e0b" : deltaCssColor(name)}" stroke-width="${act ? 3.5 : 2}"/>`;
      topSvg += `<text x="${ix.toFixed(1)}" y="18" text-anchor="middle" fill="${act ? "#f59e0b" : "#94a3b8"}" font-size="9.5" font-family="monospace">${name.replace("iris_", "")}</text>`;
      ix += lengths[i] * scaleX;
    }
    els.svgTop.innerHTML = topSvg;

    // --- Side View (X-Z longitudinal cross-section showing iris heights up to 16 mm) ---
    const zTop = 26, zH = 112; // corresponds to waveguide height 16 mm
    let sideSvg = `<rect x="20" y="${zTop + 18}" width="70" height="${zH - 36}" fill="#1e293b" stroke="#38bdf8" stroke-width="1.2"/>`;
    sideSvg += `<rect x="${x0}" y="${zTop}" width="680" height="${zH}" fill="rgba(56,189,248,0.06)" stroke="#475569" stroke-width="1.3"/>`;

    let sx = x0;
    const irisNames = ["iris_h01", "iris_h12", "iris_h23", "iris_h34", "iris_h45", "iris_h56", "iris_h67"];
    for (let i = 0; i < 7; i++) {
      const name = irisNames[i];
      const hVis = Math.max(1.5, Math.min(15.5, visualLength(name)));
      const openPx = (hVis / 16.0) * zH;
      const wallPx = (zH - openPx) / 2.0;
      const act = state.activeParam === name;
      const col = act ? "#f59e0b" : deltaCssColor(name);

      // Top and bottom iris fins
      sideSvg += `<rect x="${(sx - 3).toFixed(1)}" y="${zTop}" width="6" height="${wallPx.toFixed(1)}" fill="${col}"/>`;
      sideSvg += `<rect x="${(sx - 3).toFixed(1)}" y="${(zTop + zH - wallPx).toFixed(1)}" width="6" height="${wallPx.toFixed(1)}" fill="${col}"/>`;
      // Opening highlight
      sideSvg += `<line x1="${sx.toFixed(1)}" y1="${(zTop + wallPx).toFixed(1)}" x2="${sx.toFixed(1)}" y2="${(zTop + zH - wallPx).toFixed(1)}" stroke="#38bdf8" stroke-width="1" stroke-dasharray="2,2"/>`;

      const labelY = i % 2 === 0 ? zTop - 7 : zTop + zH + 14;
      sideSvg += `<text x="${sx.toFixed(1)}" y="${labelY}" text-anchor="middle" fill="${act ? "#f59e0b" : "#cbd5e1"}" font-size="9.5" font-family="monospace">${name.replace("iris_", "")}: ${state.params[name].toFixed(3)} (${deltaUm(name) >= 0 ? "+" : ""}${deltaUm(name).toFixed(0)})</text>`;
      if (i < 6) sx += lengths[i] * scaleX;
    }

    // Cross-iris heights shown at bottom-right summary strip inside side view
    const crossList = ["iris_h211", "iris_h310", "iris_h49", "iris_h58"];
    crossList.forEach((cn, idx) => {
      const bx = 95 + idx * 175;
      const act = state.activeParam === cn;
      sideSvg += `<text x="${bx}" y="182" fill="${act ? "#f59e0b" : deltaCssColor(cn)}" font-size="10.5" font-family="monospace">${cn}: ${state.params[cn].toFixed(3)} мм (${deltaUm(cn) >= 0 ? "+" : ""}${deltaUm(cn).toFixed(1)} мкм)</text>`;
    });
    els.svgSide.innerHTML = sideSvg;
  }

  // =========================================================================
  // 3D MODEL (Three.js WebGL with Canvas-3D fallback)
  // =========================================================================
  function init3D() {
    if (window.THREE) {
      initThreeJS();
    } else {
      initCanvas3DFallback();
    }
    bind3DMouseControls();
  }

  function initThreeJS() {
    const THREE = window.THREE;
    const w = els.cadBox.clientWidth || 680;
    const h = els.cadBox.clientHeight || 330;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 500);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    els.cadBox.insertBefore(renderer.domElement, els.cadBox.firstChild);

    scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const dir = new THREE.DirectionalLight(0xffffff, 0.9);
    dir.position.set(45, 70, 50);
    scene.add(dir);

    const root = new THREE.Group();
    scene.add(root);

    const cavityMeshes = [];
    const irisMeshes = {};
    const shellMeshes = [];

    for (let row = 0; row < 2; row++) {
      for (let i = 0; i < 6; i++) {
        const cavGeo = new THREE.BoxGeometry(1, 1, 1);
        const cavMat = new THREE.MeshPhongMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.42 });
        const mesh = new THREE.Mesh(cavGeo, cavMat);
        const wire = new THREE.LineSegments(
          new THREE.EdgesGeometry(cavGeo),
          new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.45 })
        );
        mesh.add(wire);
        root.add(mesh);
        cavityMeshes.push({ row, idx: i, mesh, mat: cavMat });

        const shellMat = new THREE.MeshPhongMaterial({ color: 0x475569, transparent: true, opacity: 0.16, depthWrite: false });
        const shell = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), shellMat);
        root.add(shell);
        shellMeshes.push({ row, idx: i, mesh: shell, mat: shellMat });
      }
    }

    for (const name of ["iris_h01", "iris_h12", "iris_h23", "iris_h34", "iris_h45", "iris_h56", "iris_h67", "iris_h211", "iris_h310", "iris_h49", "iris_h58"]) {
      const mat = new THREE.MeshPhongMaterial({ color: 0x64748b, transparent: true, opacity: 0.85 });
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat);
      root.add(mesh);
      irisMeshes[name] = { mesh, mat };
    }

    // Ports
    const portMat = new THREE.MeshPhongMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 });
    const p1 = new THREE.Mesh(new THREE.BoxGeometry(10, 8, 12), portMat);
    const p2 = new THREE.Mesh(new THREE.BoxGeometry(10, 8, 12), portMat);
    root.add(p1, p2);

    state.three = { THREE, scene, camera, renderer, root, cavityMeshes, irisMeshes, shellMeshes, p1, p2 };
    update3DGeometry();
    render3DFrame();

    new ResizeObserver(() => {
      const nw = els.cadBox.clientWidth || 680;
      const nh = els.cadBox.clientHeight || 330;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
      render3DFrame();
    }).observe(els.cadBox);
  }

  function update3DGeometry() {
    if (!state.config) return;
    if (!state.three) {
      drawCanvas3DFallback();
      return;
    }
    const { cavityMeshes, irisMeshes, shellMeshes, p1, p2 } = state.three;
    const cavNames = ["cavity_l1", "cavity_l2", "cavity_l3", "cavity_l4", "cavity_l5", "cavity_l6"];
    const lengths = cavNames.map((n) => Math.max(4, visualLength(n)));
    const totalL = lengths.reduce((a, b) => a + b, 0);
    const xStart = -totalL / 2;
    const cavW = 16.0;
    const cavH = 8.0;
    const wallGap = 2.6;

    const centersX = [];
    const boundsX = [xStart];
    let curX = xStart;
    for (let i = 0; i < 6; i++) {
      centersX.push(curX + lengths[i] / 2);
      curX += lengths[i];
      boundsX.push(curX);
    }

    for (const item of cavityMeshes) {
      const name = cavNames[item.idx];
      const len = lengths[item.idx];
      const zCenter = item.row === 0 ? -(cavW / 2 + wallGap / 2) : +(cavW / 2 + wallGap / 2);
      item.mesh.scale.set(len - 0.5, cavH, cavW);
      item.mesh.position.set(centersX[item.idx], 0, zCenter);
      const act = state.activeParam === name;
      item.mat.color.setHex(act ? 0xf59e0b : deltaColorHex(name));
      item.mat.opacity = act ? 0.72 : 0.35;
    }

    for (const s of shellMeshes) {
      const len = lengths[s.idx];
      const zCenter = s.row === 0 ? -(cavW / 2 + wallGap / 2) : +(cavW / 2 + wallGap / 2);
      s.mesh.scale.set(len, cavH + 1.6, cavW + 1.6);
      s.mesh.position.set(centersX[s.idx], 0, zCenter);
      s.mat.opacity = state.xray ? 0.14 : 0.78;
    }

    p1.position.set(xStart - 5.5, 0, -(cavW / 2 + wallGap / 2));
    p2.position.set(xStart - 5.5, 0, +(cavW / 2 + wallGap / 2));

    const mainIrises = ["iris_h01", "iris_h12", "iris_h23", "iris_h34", "iris_h45", "iris_h56"];
    mainIrises.forEach((name, idx) => {
      const hVis = Math.max(1.0, Math.min(15.5, visualLength(name)));
      const item = irisMeshes[name];
      item.mesh.scale.set(1.0, cavH * 0.9, hVis);
      item.mesh.position.set(boundsX[idx], 0, -(cavW / 2 + wallGap / 2));
      const act = state.activeParam === name;
      item.mat.color.setHex(act ? 0xf59e0b : deltaColorHex(name));
    });

    const h67 = Math.max(1.0, Math.min(15.5, visualLength("iris_h67")));
    irisMeshes.iris_h67.mesh.scale.set(h67, cavH * 0.9, wallGap + 1.2);
    irisMeshes.iris_h67.mesh.position.set(boundsX[6] - h67 / 2 - 1, 0, 0);
    irisMeshes.iris_h67.mat.color.setHex(state.activeParam === "iris_h67" ? 0xf59e0b : deltaColorHex("iris_h67"));

    const crossMap = [
      ["iris_h211", 1],
      ["iris_h310", 2],
      ["iris_h49", 3],
      ["iris_h58", 4],
    ];
    for (const [name, idx] of crossMap) {
      const hVis = Math.max(1.0, Math.min(15.5, visualLength(name)));
      const item = irisMeshes[name];
      item.mesh.scale.set(hVis, cavH * 0.9, wallGap + 0.6);
      item.mesh.position.set(centersX[idx], 0, 0);
      item.mat.color.setHex(state.activeParam === name ? 0xf59e0b : deltaColorHex(name));
    }

    render3DFrame();
  }

  function render3DFrame() {
    if (!state.three) {
      drawCanvas3DFallback();
      return;
    }
    const { camera, renderer, scene } = state.three;
    const r = 135 / state.camZoom;
    camera.position.set(
      r * Math.cos(state.camPitch) * Math.sin(state.camYaw),
      r * Math.sin(state.camPitch),
      r * Math.cos(state.camPitch) * Math.cos(state.camYaw)
    );
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
  }

  function initCanvas3DFallback() {
    const canvas = document.createElement("canvas");
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    els.cadBox.insertBefore(canvas, els.cadBox.firstChild);
    state.fallbackCanvas = canvas;
    drawCanvas3DFallback();
  }

  function drawCanvas3DFallback() {
    const canvas = state.fallbackCanvas;
    if (!canvas || !state.config) return;
    const w = els.cadBox.clientWidth || 680;
    const h = els.cadBox.clientHeight || 330;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const cavNames = ["cavity_l1", "cavity_l2", "cavity_l3", "cavity_l4", "cavity_l5", "cavity_l6"];
    const lengths = cavNames.map((n) => Math.max(4, visualLength(n)));
    const totalL = lengths.reduce((a, b) => a + b, 0);

    const cosY = Math.cos(state.camYaw), sinY = Math.sin(state.camYaw);
    const cosP = Math.cos(state.camPitch), sinP = Math.sin(state.camPitch);
    const scale = 3.3 * state.camZoom;

    const proj = (x, y, z) => {
      const rx = x * cosY - z * sinY;
      const rz = x * sinY + z * cosY;
      const ry = y * cosP - rz * sinP;
      return [w / 2 + rx * scale, h / 2 - ry * scale];
    };

    const drawBox = (cx, cy, cz, sx, sy, sz, stroke, fill) => {
      const hx = sx / 2, hy = sy / 2, hz = sz / 2;
      const pts = [
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
      ].map(([dx, dy, dz]) => proj(cx + dx, cy + dy, cz + dz));
      const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (const idx of [1, 2, 3]) ctx.lineTo(pts[idx][0], pts[idx][1]);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (const [a, b] of edges) {
        ctx.moveTo(pts[a][0], pts[a][1]);
        ctx.lineTo(pts[b][0], pts[b][1]);
      }
      ctx.stroke();
    };

    let curX = -totalL / 2;
    for (let i = 0; i < 6; i++) {
      const name = cavNames[i];
      const len = lengths[i];
      const col = state.activeParam === name ? "#f59e0b" : deltaCssColor(name);
      drawBox(curX + len / 2, 0, -9.5, len - 0.6, 8, 16, col, "rgba(56,189,248,0.12)");
      drawBox(curX + len / 2, 0, 9.5, len - 0.6, 8, 16, col, "rgba(56,189,248,0.12)");
      curX += len;
    }
  }

  function bind3DMouseControls() {
    let dragging = false, lx = 0, ly = 0;
    els.cadBox.addEventListener("mousedown", (e) => {
      dragging = true;
      lx = e.clientX;
      ly = e.clientY;
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.camYaw += (e.clientX - lx) * 0.008;
      state.camPitch = Math.max(-1.2, Math.min(1.2, state.camPitch + (e.clientY - ly) * 0.008));
      lx = e.clientX;
      ly = e.clientY;
      render3DFrame();
    });
    els.cadBox.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.camZoom = Math.max(0.55, Math.min(2.0, state.camZoom - e.deltaY * 0.0008));
      render3DFrame();
    }, { passive: false });
  }

  // =========================================================================
  // INIT & EVENT BINDINGS
  // =========================================================================
  function populateModelSelectors(models, defaultId) {
    const validIds = new Set(models.map((m) => m.model_id));
    if (!state.selectedModelId || !validIds.has(state.selectedModelId)) {
      state.selectedModelId = defaultId || (models[0] && models[0].model_id) || null;
    }
    const fmt = (m) => {
      const r2 = m.val_r2 !== null && m.val_r2 !== undefined ? `R²=${m.val_r2.toFixed(4)}` : "pending";
      return `${m.display_name} (${m.author} · ${r2})${m.is_best ? " ★" : ""}`;
    };
    els.modelSelect.innerHTML = models.map((m) => `<option value="${m.model_id}">${fmt(m)}</option>`).join("");
    els.modelSelect.value = state.selectedModelId || "";

    els.compareModelSelect.innerHTML =
      `<option value="">— без сравнения —</option>` +
      models.map((m) => `<option value="${m.model_id}">${fmt(m)}</option>`).join("");
    if (state.compareModelId && validIds.has(state.compareModelId)) {
      els.compareModelSelect.value = state.compareModelId;
    } else {
      state.compareModelId = "";
      els.compareModelSelect.value = "";
    }
    const sel = models.find((m) => m.model_id === state.selectedModelId);
    if (sel) {
      els.badgeModelName.textContent = sel.display_name;
      const st = sel.verdict ? sel.verdict.status : "PENDING";
      els.badgeVerdict.textContent = st;
      els.badgeVerdict.className = `badge ${st === "GO" ? "badge-go" : st === "DEBUG" ? "badge-debug" : "badge-nogo"}`;
    }
  }

  function setModelsVersionState(version, models) {
    state.modelsVersion = version || null;
    const map = {};
    for (const m of models || []) {
      map[m.model_id] = m.version || null;
    }
    state.modelsVersionMap = map;
  }

  async function checkModelsUpdated() {
    if (document.hidden || state.syncInFlight || !state.config) return;
    state.syncInFlight = true;
    try {
      const resp = await fetch("/api/models");
      if (!resp.ok) return;
      const data = await resp.json();
      if (!data.version || data.version === state.modelsVersion) return;

      const models = data.models || [];
      const prevSel = state.selectedModelId;
      const prevCmp = state.compareModelId;
      const selEntry = models.find((m) => m.model_id === prevSel);
      const cmpEntry = prevCmp ? models.find((m) => m.model_id === prevCmp) : null;

      const selChanged = !selEntry || (selEntry.version || null) !== (state.modelsVersionMap[prevSel] || null);
      const cmpChanged = Boolean(prevCmp) && (!cmpEntry || (cmpEntry.version || null) !== (state.modelsVersionMap[prevCmp] || null));

      state.config.models = models;
      state.config.default_model_id = data.best_model_id;
      setModelsVersionState(data.version, models);
      populateModelSelectors(models, data.best_model_id);

      if (selChanged || cmpChanged) {
        await runPredict();
      }
    } catch (_) {
      // Ignore transient network errors during background sync
    } finally {
      state.syncInFlight = false;
    }
  }

  async function init() {
    const resp = await fetch("/api/config");
    state.config = await resp.json();

    const urlParams = new URLSearchParams(window.location.search);
    const reqModel = urlParams.get("model_id");
    if (reqModel) state.selectedModelId = reqModel;
    setModelsVersionState(state.config.models_version, state.config.models || []);
    populateModelSelectors(state.config.models || [], state.config.default_model_id);
    for (const meta of state.config.parameters) {
      state.base[meta.name] = meta.base_mm;
      const qv = parseFloat(urlParams.get(meta.name));
      if (Number.isFinite(qv)) {
        state.params[meta.name] = Math.max(meta.min_mm, Math.min(meta.max_mm, qv));
      } else {
        state.params[meta.name] = meta.base_mm;
      }
    }

    renderParameterControls();
    setActiveParam("cavity_l1");
    init3D();

    document.querySelectorAll(".exag-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.exag = parseFloat(btn.dataset.exag);
        document.querySelectorAll(".exag-btn").forEach((b) => b.classList.toggle("active", b === btn));
        render2DProjections();
        update3DGeometry();
      });
    });

    document.querySelectorAll(".zoom-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.zoomMode = btn.dataset.zoom;
        document.querySelectorAll(".zoom-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.lastPrediction) renderPlots(state.lastPrediction, state.comparePrediction);
      });
    });

    document.querySelectorAll(".s-toggle[data-sparam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.sparam;
        if (key === "tz") {
          state.showTz = !state.showTz;
        } else {
          const next = !state.visibleS[key];
          const activeCount = Object.values(state.visibleS).filter(Boolean).length;
          if (!next && activeCount <= 1) return;
          state.visibleS[key] = next;
        }
        syncSToggleButtons();
        if (state.lastPrediction) renderPlots(state.lastPrediction, state.comparePrediction);
      });
    });

    const btnAllS = document.getElementById("btnAllS");
    if (btnAllS) {
      btnAllS.addEventListener("click", () => {
        state.visibleS = { s21: true, s11: true, s22: true };
        state.showTz = true;
        syncSToggleButtons();
        if (state.lastPrediction) renderPlots(state.lastPrediction, state.comparePrediction);
      });
    }

    els.modelSelect.addEventListener("change", () => {
      state.selectedModelId = els.modelSelect.value;
      populateModelSelectors(state.config.models || [], state.config.default_model_id);
      runPredict();
    });

    els.compareModelSelect.addEventListener("change", () => {
      state.compareModelId = els.compareModelSelect.value;
      runPredict();
    });

    els.btnReloadModels.addEventListener("click", async () => {
      const origText = els.btnReloadModels.textContent;
      els.btnReloadModels.textContent = "↻ ...";
      try {
        const r = await fetch("/api/models/reload", { method: "POST" });
        if (r.ok) {
          const data = await r.json();
          state.config.models = data.models;
          state.config.default_model_id = data.best_model_id;
          setModelsVersionState(data.version, data.models);
          populateModelSelectors(data.models, data.best_model_id);
          await runPredict();
        }
      } finally {
        els.btnReloadModels.textContent = origText;
      }
    });

    setInterval(checkModelsUpdated, 5000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) checkModelsUpdated();
    });
    window.addEventListener("focus", checkModelsUpdated);

    els.chkXray.addEventListener("change", (e) => {
      state.xray = e.target.checked;
      update3DGeometry();
    });

    els.btnResetCam.addEventListener("click", () => {
      state.camYaw = -0.52;
      state.camPitch = 0.46;
      state.camZoom = 1.0;
      render3DFrame();
    });

    els.btnPredict.addEventListener("click", () => runPredict());

    els.btnResetBase.addEventListener("click", () => {
      for (const meta of state.config.parameters) {
        state.params[meta.name] = meta.base_mm;
      }
      syncAllSlidersFromState();
      runPredict();
    });

    els.btnRandom.addEventListener("click", () => {
      for (const meta of state.config.parameters) {
        const span = meta.max_mm - meta.min_mm;
        const val = meta.min_mm + Math.random() * span;
        state.params[meta.name] = Math.round(val / meta.step_mm) * meta.step_mm;
      }
      syncAllSlidersFromState();
      runPredict();
    });

    await runPredict();
  }

  init().catch((e) => showError(`Ошибка инициализации: ${e.message}`));
})();
