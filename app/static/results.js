(() => {
  const state = {
    summary: null,
    config: null,
    selectedModelId: null,
    split: "val",
    category: "best",
    histMode: "sse",
    detailZoom: "passband",
    visibleS: { s21: true, s11: true, s22: true },
    showTz: true,
    histograms: null,
    selectedSampleId: null,
    selectedDetail: null,
    searchTimer: null,
  };

  const els = {
    verdictBadge: document.getElementById("verdictBadge"),
    verdictReason: document.getElementById("verdictReason"),
    resultsError: document.getElementById("resultsError"),
    kpiBestModel: document.getElementById("kpiBestModel"),
    kpiValR2: document.getElementById("kpiValR2"),
    kpiValMae: document.getElementById("kpiValMae"),
    kpiTimingGpu: document.getElementById("kpiTimingGpu"),
    kpiPhysics: document.getElementById("kpiPhysics"),
    selectedModelHw: document.getElementById("selectedModelHw"),
    modelCardText: document.getElementById("modelCardText"),
    btnReloadModels: document.getElementById("btnReloadModels"),
    svdSection: document.getElementById("svdSection"),
    svdSelectedBadge: document.getElementById("svdSelectedBadge"),
    svdTableBody: document.getElementById("svdTableBody"),
    modelsTableBody: document.getElementById("modelsTableBody"),
    samplesTableBody: document.getElementById("samplesTableBody"),
    sampleSearch: document.getElementById("sampleSearch"),
    detailTitle: document.getElementById("detailTitle"),
    detailFilename: document.getElementById("detailFilename"),
    btnOpenInSim: document.getElementById("btnOpenInSim"),
    detSse: document.getElementById("detSse"),
    detMae: document.getElementById("detMae"),
    detDbDiff: document.getElementById("detDbDiff"),
    detTz: document.getElementById("detTz"),
    detailParamsBody: document.getElementById("detailParamsBody"),
  };

  function showError(msg) {
    if (!msg) {
      els.resultsError.style.display = "none";
      els.resultsError.textContent = "";
    } else {
      els.resultsError.style.display = "block";
      els.resultsError.textContent = msg;
    }
  }

  function pickFirstBench(m) {
    const benches = m.inference_benchmarks || {};
    const keys = Object.keys(benches);
    return keys.length ? benches[keys[0]] : null;
  }

  async function loadSummary(modelId = null) {
    const q = modelId ? `?model_id=${encodeURIComponent(modelId)}` : "";
    const [sumResp, cfgResp] = await Promise.all([
      fetch(`/api/training-summary${q}`),
      fetch("/api/config"),
    ]);
    state.summary = await sumResp.json();
    state.config = await cfgResp.json();
    state.selectedModelId = state.summary.selected_model_id;

    const sel = state.summary.selected_model;
    const phys = state.summary.physics_checks || {};
    const verdict = state.summary.verdict || { status: "PENDING", reason: "" };
    const bench = pickFirstBench(sel);

    els.verdictBadge.textContent = verdict.status;
    els.verdictBadge.className = `badge ${verdict.status === "GO" ? "badge-go" : verdict.status === "DEBUG" ? "badge-debug" : "badge-nogo"}`;
    els.verdictReason.textContent = verdict.reason || sel.description || "";

    els.kpiBestModel.textContent = `${sel.display_name} (${sel.author})`;
    els.kpiValR2.textContent = sel.val_r2 !== null ? sel.val_r2.toFixed(6) : "—";
    els.kpiValMae.textContent = sel.val_magnitude_mae !== null ? sel.val_magnitude_mae.toFixed(5) : "—";
    const tStr = sel.train_time_sec !== null && sel.train_time_sec !== undefined ? `${sel.train_time_sec.toFixed(1)} с` : "—";
    const b1Str = bench ? `${bench.batch1_ms.toFixed(3)} мс (${bench.device})` : "—";
    els.kpiTimingGpu.textContent = `${tStr} · ${b1Str}`;
    els.kpiPhysics.textContent = phys.nan_inf_count !== undefined ? `${phys.nan_inf_count} · ${phys.max_sigma_max_pred.toFixed(4)}` : "—";

    const hw = sel.hardware || {};
    els.selectedModelHw.textContent = `Активная модель: ${sel.model_id} | Обучена на: ${hw.gpu_name || "CPU"} / ${hw.cpu_model || "—"} (${hw.hostname || "—"})`;
    if (els.modelCardText) {
      els.modelCardText.textContent = state.summary.model_card_md || "MODEL_CARD.md не найден для этой модели.";
    }

    // SVD table
    const svd = state.summary.svd_audit;
    if (svd && svd.ranks) {
      els.svdSection.style.display = "block";
      els.svdSelectedBadge.textContent = `Выбран r_c = ${svd.selected_r_c}`;
      els.svdTableBody.innerHTML = svd.ranks
        .map((r) => {
          const isSel = r.r_c === svd.selected_r_c;
          return `<tr class="${isSel ? "selected-row" : ""}">
            <td class="mono">${r.r_c}${isSel ? " ★" : ""}</td>
            <td class="mono">${r.r2.toFixed(8)}</td>
            <td class="mono">${r.magnitude_mae.toExponential(2)}</td>
            <td class="mono">${r.mae_s21_passband.toExponential(2)}</td>
            <td class="mono">${r.mae_s21_stopband.toExponential(2)}</td>
            <td class="mono">${r.explained_energy.toFixed(8)}</td>
          </tr>`;
        })
        .join("");
    } else {
      els.svdSection.style.display = "none";
    }

    // Team leaderboard table
    const models = state.summary.models || [];
    els.modelsTableBody.innerHTML = models
      .map((m) => {
        const isSelected = m.model_id === state.selectedModelId;
        const b = pickFirstBench(m);
        const mHw = m.hardware || {};
        const gpuLabel = mHw.gpu_name && mHw.gpu_name !== "CPU only" ? mHw.gpu_name : (mHw.cpu_model || "CPU");
        const st = m.verdict ? m.verdict.status : "PENDING";
        const stCls = st === "GO" ? "badge-go" : st === "DEBUG" ? "badge-debug" : "badge-nogo";
        return `<tr class="clickable ${isSelected ? "selected-row" : ""}" data-mid="${m.model_id}">
          <td class="mono"><b>${m.model_id}</b>${m.is_best ? " ★" : ""}<div class="muted" style="font-size:11px;">${m.display_name}</div></td>
          <td>${m.author}</td>
          <td><span class="badge">${m.model_type}</span><div class="muted mono" style="font-size:11px;">${m.architecture}</div></td>
          <td class="mono"><b>${m.val_r2 !== null ? m.val_r2.toFixed(6) : "—"}</b></td>
          <td class="mono"><b>${m.val_magnitude_mae !== null ? m.val_magnitude_mae.toFixed(5) : "—"}</b></td>
          <td class="mono">${m.sse_median !== null && m.sse_median !== undefined ? `${m.sse_median.toFixed(2)} / ${m.sse_p95.toFixed(2)}` : "—"}</td>
          <td class="mono">${m.max_sigma_max !== null && m.max_sigma_max !== undefined ? m.max_sigma_max.toFixed(4) : "—"}</td>
          <td class="mono">${m.passband_edge_median_mhz !== null && m.passband_edge_median_mhz !== undefined ? `${m.passband_edge_median_mhz.toFixed(2)} / ${m.tz_median_mismatch_mhz.toFixed(2)} МГц` : "—"}</td>
          <td class="mono" style="font-size:11px;">${gpuLabel}</td>
          <td class="mono">${m.train_time_sec !== null && m.train_time_sec !== undefined ? m.train_time_sec.toFixed(1) : "—"}</td>
          <td class="mono">${b ? `${b.batch1_ms.toFixed(3)} (${b.device})` : "—"}</td>
          <td><span class="badge ${stCls}">${st}</span></td>
        </tr>`;
      })
      .join("");

    els.modelsTableBody.querySelectorAll("tr[data-mid]").forEach((tr) => {
      tr.addEventListener("click", () => selectModel(tr.dataset.mid));
    });

    renderTrainingCurves();
  }

  async function selectModel(modelId) {
    state.selectedSampleId = null;
    await loadSummary(modelId);
    await loadSamples();
  }

  function renderTrainingCurves() {
    if (!window.Plotly || !state.summary) return;
    const hist = state.summary.histories || {};
    const palette = ["#38bdf8", "#a855f7", "#22c55e", "#f59e0b", "#f43f5e", "#94a3b8"];
    const traces = [];
    Object.keys(hist).forEach((key, idx) => {
      const rows = hist[key];
      if (!rows || !rows.length || rows[0].val_r2 === undefined) return;
      const isSel = key === state.selectedModelId;
      traces.push({
        x: rows.map((r) => r.epoch),
        y: rows.map((r) => r.val_r2),
        name: key,
        type: "scatter",
        mode: "lines",
        line: { color: palette[idx % palette.length], width: isSel ? 3 : 1.5 },
        opacity: isSel ? 1.0 : 0.65,
      });
    });
    window.Plotly.react(
      "plotTrainingCurves",
      traces,
      {
        paper_bgcolor: "#090f1d",
        plot_bgcolor: "#090f1d",
        font: { color: "#e2e8f0", size: 11 },
        margin: { l: 55, r: 16, t: 36, b: 36 },
        legend: { orientation: "h", y: 1.16, x: 0 },
        xaxis: { title: "Эпоха", gridcolor: "#1e293b" },
        yaxis: { title: "val R²", range: [0.95, 1.0], gridcolor: "#1e293b" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  function renderHistogram() {
    if (!window.Plotly || !state.histograms) return;
    const h = state.histograms[state.histMode];
    const centers = [];
    for (let i = 0; i < h.counts.length; i++) {
      centers.push(0.5 * (h.edges[i] + h.edges[i + 1]));
    }
    window.Plotly.react(
      "plotErrorHist",
      [
        {
          x: centers,
          y: h.counts,
          type: "bar",
          marker: { color: state.histMode === "sse" ? "#3b82f6" : "#14b8a6" },
        },
      ],
      {
        paper_bgcolor: "#090f1d",
        plot_bgcolor: "#090f1d",
        font: { color: "#e2e8f0", size: 11 },
        margin: { l: 48, r: 16, t: 20, b: 38 },
        xaxis: { title: state.histMode === "sse" ? "SSE" : "MAE |S|", gridcolor: "#1e293b" },
        yaxis: { title: "Число вариантов", gridcolor: "#1e293b" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  async function loadSamples() {
    showError(null);
    const q = encodeURIComponent(els.sampleSearch.value.trim());
    const limit = state.category === "all" && !q ? 100 : 50;
    const mQ = state.selectedModelId ? `&model_id=${encodeURIComponent(state.selectedModelId)}` : "";
    const resp = await fetch(`/api/eval/samples?split=${state.split}&category=${state.category}&limit=${limit}&q=${q}${mQ}`);
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      showError(err.detail || `HTTP ${resp.status}`);
      return;
    }
    const data = await resp.json();
    state.histograms = data.histograms;
    renderHistogram();

    els.samplesTableBody.innerHTML = data.items
      .map((item) => {
        const sel = item.sample_id === state.selectedSampleId;
        const tzTxt = item.tz_mismatch_mhz === null ? "—" : item.tz_mismatch_mhz.toFixed(2);
        return `<tr class="clickable ${sel ? "selected-row" : ""}" data-sid="${item.sample_id}">
          <td class="mono">${item.sample_id}</td>
          <td class="mono" title="${item.full_path}">${item.filename}</td>
          <td class="mono">${item.sse.toFixed(3)}</td>
          <td class="mono">${item.mae_mag.toFixed(5)}</td>
          <td class="mono">${item.target_freq_db_diff.toFixed(3)}</td>
          <td class="mono">${tzTxt} (Δn=${item.tz_count_diff})</td>
        </tr>`;
      })
      .join("");

    els.samplesTableBody.querySelectorAll("tr[data-sid]").forEach((tr) => {
      tr.addEventListener("click", () => selectSample(parseInt(tr.dataset.sid, 10)));
    });

    if (data.items.length > 0 && (state.selectedSampleId === null || !data.items.some((x) => x.sample_id === state.selectedSampleId))) {
      await selectSample(data.items[0].sample_id);
    }
  }

  async function selectSample(sampleId) {
    state.selectedSampleId = sampleId;
    els.samplesTableBody.querySelectorAll("tr[data-sid]").forEach((tr) => {
      tr.classList.toggle("selected-row", parseInt(tr.dataset.sid, 10) === sampleId);
    });
    const mQ = state.selectedModelId ? `&model_id=${encodeURIComponent(state.selectedModelId)}` : "";
    const resp = await fetch(`/api/eval/sample/${sampleId}?split=${state.split}${mQ}`);
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      showError(err.detail || `HTTP ${resp.status}`);
      return;
    }
    const d = await resp.json();
    state.selectedDetail = d;

    els.detailTitle.textContent = `Пример val_id=${d.sample_id} (индекс датасета #${d.dataset_idx})`;
    els.detailFilename.textContent = d.filename;
    els.detSse.textContent = d.metrics.sse.toFixed(5);
    els.detMae.textContent = d.metrics.mae_mag.toFixed(5);
    els.detDbDiff.textContent = `${d.metrics.target_freq_db_diff.toFixed(3)} / ${d.metrics.passband_max_db_diff.toFixed(3)} дБ`;
    els.detTz.textContent = `${d.metrics.tz_mismatch_mhz === null ? "—" : d.metrics.tz_mismatch_mhz.toFixed(2) + " МГц"} / ${d.metrics.tz_count_diff}`;

    const qs = new URLSearchParams();
    if (state.selectedModelId) qs.set("model_id", state.selectedModelId);
    for (const [k, v] of Object.entries(d.params)) {
      qs.set(k, String(v));
    }
    els.btnOpenInSim.href = `/?${qs.toString()}`;

    const baseMap = {};
    if (state.config) {
      for (const p of state.config.parameters) baseMap[p.name] = p.base_mm;
    }
    els.detailParamsBody.innerHTML = Object.entries(d.params)
      .map(([name, val]) => {
        const dUm = baseMap[name] !== undefined ? (val - baseMap[name]) * 1000.0 : 0.0;
        const cls = dUm > 0 ? "delta-pos" : dUm < 0 ? "delta-neg" : "delta-zero";
        return `<tr>
          <td class="mono">${name}</td>
          <td class="mono">${val.toFixed(6)}</td>
          <td class="mono ${cls}">${dUm >= 0 ? "+" : ""}${dUm.toFixed(1)} мкм</td>
        </tr>`;
      })
      .join("");

    renderSamplePlots(d);
  }

  function syncSToggleButtons() {
    document.querySelectorAll(".s-toggle[data-sparam]").forEach((btn) => {
      const key = btn.dataset.sparam;
      const on = key === "tz" ? state.showTz : !!state.visibleS[key];
      btn.classList.toggle("active", on);
    });
  }

  function renderSamplePlots(d) {
    if (!window.Plotly) return;
    const f = d.f_ghz;
    const xRange = state.detailZoom === "passband" ? [12.67, 12.79] : [f[0], f[f.length - 1]];

    const baseLayout = {
      autosize: true,
      paper_bgcolor: "#090f1d",
      plot_bgcolor: "#090f1d",
      font: { color: "#e2e8f0", size: 11.5 },
      margin: { l: 56, r: 20, t: 48, b: 42 },
      legend: { orientation: "h", y: 1.12, x: 0 },
      xaxis: { title: "Частота (ГГц)", range: xRange, gridcolor: "#1e293b" },
    };

    const shapes = [
      { type: "line", x0: d.f0_ghz, x1: d.f0_ghz, y0: -90, y1: 3, line: { color: "#94a3b8", width: 1, dash: "dot" } },
    ];
    if (state.showTz && state.visibleS.s21) {
      for (const side of ["left", "right"]) {
        for (const item of d.true.transmission_zeros[side]) {
          shapes.push({ type: "line", x0: item.freq_ghz, x1: item.freq_ghz, y0: -90, y1: 3, line: { color: "#38bdf8", width: 1, dash: "dashdot" } });
        }
        for (const item of d.pred.transmission_zeros[side]) {
          shapes.push({ type: "line", x0: item.freq_ghz, x1: item.freq_ghz, y0: -90, y1: 3, line: { color: "#f59e0b", width: 1.2, dash: "dot" } });
        }
      }
    }

    const magTraces = [];
    if (state.visibleS.s21) {
      magTraces.push(
        { x: f, y: d.true.s21_db, name: "|S₂₁| true", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 2.2 } },
        { x: f, y: d.pred.s21_db, name: "|S₂₁| pred", type: "scatter", mode: "lines", line: { color: "#f59e0b", width: 1.8, dash: "dash" } }
      );
    }
    if (state.visibleS.s11) {
      magTraces.push(
        { x: f, y: d.true.s11_db, name: "|S₁₁| true", type: "scatter", mode: "lines", line: { color: "#f43f5e", width: 1.6 } },
        { x: f, y: d.pred.s11_db, name: "|S₁₁| pred", type: "scatter", mode: "lines", line: { color: "#fb7185", width: 1.4, dash: "dash" } }
      );
    }
    if (state.visibleS.s22) {
      magTraces.push(
        { x: f, y: d.true.s22_db, name: "|S₂₂| true", type: "scatter", mode: "lines", line: { color: "#a855f7", width: 1.4 } },
        { x: f, y: d.pred.s22_db, name: "|S₂₂| pred", type: "scatter", mode: "lines", line: { color: "#d8b4fe", width: 1.3, dash: "dash" } }
      );
    }

    window.Plotly.react(
      "plotCmpMag",
      magTraces,
      {
        ...baseLayout,
        title: { text: "АЧХ |S| (дБ) — Целевой vs Предсказанный", font: { size: 13 } },
        yaxis: { title: "Модуль (дБ)", range: [-90, 3], gridcolor: "#1e293b" },
        shapes,
      },
      { responsive: true, displayModeBar: false }
    );

    const phaseTraces = [];
    if (state.visibleS.s21) {
      phaseTraces.push(
        { x: f, y: d.true.s21_phase_deg, name: "∠S₂₁ true", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#38bdf8", width: 1.8 } },
        { x: f, y: d.pred.s21_phase_deg, name: "∠S₂₁ pred", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#f59e0b", width: 1.5, dash: "dash" } }
      );
    }
    if (state.visibleS.s11) {
      phaseTraces.push(
        { x: f, y: d.true.s11_phase_deg, name: "∠S₁₁ true", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#f43f5e", width: 1.4 } },
        { x: f, y: d.pred.s11_phase_deg, name: "∠S₁₁ pred", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#fb7185", width: 1.3, dash: "dash" } }
      );
    }
    if (state.visibleS.s22) {
      phaseTraces.push(
        { x: f, y: d.true.s22_phase_deg, name: "∠S₂₂ true", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#a855f7", width: 1.3 } },
        { x: f, y: d.pred.s22_phase_deg, name: "∠S₂₂ pred", type: "scatter", mode: "lines", connectgaps: false, line: { color: "#d8b4fe", width: 1.2, dash: "dash" } }
      );
    }

    window.Plotly.react(
      "plotCmpPhase",
      phaseTraces,
      {
        ...baseLayout,
        title: { text: "ФЧХ ∠S (°) — Целевой vs Предсказанный", font: { size: 13 } },
        yaxis: { title: "Фаза (°)", range: [-185, 185], gridcolor: "#1e293b" },
      },
      { responsive: true, displayModeBar: false }
    );

    const errTraces = [];
    if (state.visibleS.s21) errTraces.push({ x: f, y: d.complex_error.s21, name: "|ΔS₂₁|", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 1.6 } });
    if (state.visibleS.s11) errTraces.push({ x: f, y: d.complex_error.s11, name: "|ΔS₁₁|", type: "scatter", mode: "lines", line: { color: "#f43f5e", width: 1.4 } });
    if (state.visibleS.s22) errTraces.push({ x: f, y: d.complex_error.s22, name: "|ΔS₂₂|", type: "scatter", mode: "lines", line: { color: "#a855f7", width: 1.4 } });
    errTraces.push({ x: f, y: d.complex_error.rms, name: "RMS |ΔS|", type: "scatter", mode: "lines", line: { color: "#f59e0b", width: 1.8 } });

    window.Plotly.react(
      "plotCmpErr",
      errTraces,
      {
        ...baseLayout,
        title: { text: "Линейная комплексная ошибка |S_pred(f) − S_true(f)|", font: { size: 13 } },
        yaxis: { title: "|ΔS|", gridcolor: "#1e293b" },
      },
      { responsive: true, displayModeBar: false }
    );
  }

  async function init() {
    await loadSummary();
    await loadSamples();

    document.querySelectorAll(".cat-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.category = btn.dataset.cat;
        document.querySelectorAll(".cat-btn").forEach((b) => b.classList.toggle("active", b === btn));
        loadSamples();
      });
    });

    document.querySelectorAll(".hist-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.histMode = btn.dataset.hist;
        document.querySelectorAll(".hist-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderHistogram();
      });
    });

    document.querySelectorAll(".dzoom-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.detailZoom = btn.dataset.dzoom;
        document.querySelectorAll(".dzoom-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.selectedDetail) renderSamplePlots(state.selectedDetail);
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
        if (state.selectedDetail) renderSamplePlots(state.selectedDetail);
      });
    });

    const btnAllS = document.getElementById("btnAllS");
    if (btnAllS) {
      btnAllS.addEventListener("click", () => {
        state.visibleS = { s21: true, s11: true, s22: true };
        state.showTz = true;
        syncSToggleButtons();
        if (state.selectedDetail) renderSamplePlots(state.selectedDetail);
      });
    }

    if (els.btnReloadModels) {
      els.btnReloadModels.addEventListener("click", async () => {
        const r = await fetch("/api/models/reload", { method: "POST" });
        if (r.ok) {
          await loadSummary(state.selectedModelId);
          await loadSamples();
        }
      });
    }

    els.sampleSearch.addEventListener("input", () => {
      if (state.searchTimer) clearTimeout(state.searchTimer);
      state.searchTimer = setTimeout(() => loadSamples(), 200);
    });
  }

  init().catch((e) => showError(`Ошибка загрузки страницы результатов: ${e.message}`));
})();
