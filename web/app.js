(() => {
  "use strict";

  const state = {
    stages: [],
    samples: {},
    uploadedFileData: null,
    uploadedFileName: "",
    currentRunId: null,
    activeSource: null,
    lenis: null,
    lastCompletedPayload: null,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function escapeHtml(s) {
    return String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  /* ---------------- 1. SMOOTH SCROLL & ACT HUD ---------------- */
  function scrollToTarget(selector) {
    const el = $(selector);
    if (!el) return;
    if (state.lenis) {
      state.lenis.scrollTo(el, { offset: -64, duration: 0.95 });
    } else {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function initScrollEffects() {
    if (typeof window.Lenis === "function") {
      state.lenis = new window.Lenis({
        duration: 1.05,
        easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
        smoothWheel: true,
      });
      const raf = (time) => {
        state.lenis.raf(time);
        requestAnimationFrame(raf);
      };
      requestAnimationFrame(raf);
    }

    const pins = $$(".act-pin");
    const acts = $$("[data-act]");
    const hud = $("#act-hud");
    const hudCode = $("#hud-act-code");
    const hudName = $("#hud-act-name");

    function updateScrollAnimations() {
      const vh = window.innerHeight || 800;

      pins.forEach((pin) => {
        const rect = pin.getBoundingClientRect();
        const raw = 1 - Math.max(0, rect.top) / (vh * 0.72);
        const clamped = Math.max(0.15, Math.min(1, raw));
        pin.style.setProperty("--p", clamped.toFixed(3));
      });

      let currentAct = acts[0];
      const probeY = vh * 0.36;
      for (const act of acts) {
        if (act.getBoundingClientRect().top <= probeY) currentAct = act;
      }

      if (currentAct && hud) {
        hud.style.setProperty("--hud-bg", currentAct.dataset.ac || "#ef5533");
        hud.style.setProperty("--hud-ink", currentAct.dataset.ai || "#ffffff");
        hudCode.textContent = `ACT ${currentAct.dataset.act || "01"}`;
        hudName.textContent = currentAct.dataset.actName || "Upload";
        hud.dataset.currentIndex = String(acts.indexOf(currentAct));
      }
    }

    window.addEventListener("scroll", updateScrollAnimations, { passive: true });
    window.addEventListener("resize", updateScrollAnimations, { passive: true });
    updateScrollAnimations();

    hud?.addEventListener("click", () => {
      const idx = Number(hud.dataset.currentIndex || 0);
      const next = acts[(idx + 1) % acts.length];
      if (next) scrollToTarget(`#${next.id}`);
    });

    $$("[data-scroll]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        scrollToTarget(el.getAttribute("data-scroll"));
      });
    });

    $("#btn-theme")?.addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      if (state.lastCompletedPayload) {
        renderTelemetryCharts(state.lastCompletedPayload);
      }
    });
  }

  /* ---------------- 2. REAL-TIME STAGE CARDS ---------------- */
  function renderInitialStageCards(stages) {
    const grid = $("#realtime-stage-grid");
    if (!grid) return;
    grid.innerHTML = stages
      .map(
        (s) => `
      <article class="stage-card" id="stage-card-${s.step}" style="--stage-accent:${s.accent};">
        <div class="stage-card-head">
          <span class="stage-code">${escapeHtml(s.code)}</span>
          <span class="stage-state" id="stage-state-${s.step}">QUEUED</span>
        </div>
        <div class="stage-media" id="stage-media-${s.step}">
          <div class="stage-placeholder">Awaiting stage ${String(s.step).padStart(2, "0")}</div>
        </div>
        <div class="stage-title">${escapeHtml(s.title)}</div>
        <div class="stage-summary" id="stage-summary-${s.step}">${escapeHtml(s.subtitle)}</div>
        <div class="stage-chips" id="stage-chips-${s.step}"></div>
      </article>`
      )
      .join("");
  }

  /* ---------------- 3. UPLOAD & SSE STREAM ---------------- */
  function readTuningParams() {
    return {
      conf_thresh: parseFloat($("#param-conf").value),
      iou_thresh: parseFloat($("#param-iou").value),
      max_dim: parseInt($("#param-dim").value, 10),
      anomaly_thresh: parseFloat($("#param-anom").value),
      studio_assist: $("#param-studio").checked,
      enable_denoise: $("#param-denoise").checked,
      enable_clahe: $("#param-clahe").checked,
      use_grabcut: $("#param-grabcut").checked,
      enforce_tomato_gate: $("#param-gate") ? $("#param-gate").checked : true,
    };
  }

  function initUploadControls() {
    const fileInput = $("#file-input");
    const dropZone = $("#drop-zone");
    const runBtn = $("#btn-run-upload");
    const preview = $("#staged-preview");
    const caption = $("#staged-caption");
    const nameLabel = $("#file-name-label");

    [
      ["#param-conf", "#val-conf"],
      ["#param-iou", "#val-iou"],
      ["#param-dim", "#val-dim"],
      ["#param-anom", "#val-anom"],
    ].forEach(([inSel, outSel]) => {
      const inp = $(inSel);
      const out = $(outSel);
      inp?.addEventListener("input", () => {
        if (out) out.textContent = inp.value;
      });
    });

    function stageFile(file) {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        state.uploadedFileData = reader.result;
        state.uploadedFileName = file.name;
        preview.src = reader.result;
        preview.classList.remove("hidden");
        $("#staged-empty")?.classList.add("hidden");
        caption.textContent = file.name;
        nameLabel.textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
        runBtn.disabled = false;
      };
      reader.readAsDataURL(file);
    }

    fileInput?.addEventListener("change", () => stageFile(fileInput.files?.[0]));
    dropZone?.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone?.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone?.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      stageFile(e.dataTransfer?.files?.[0]);
    });

    runBtn?.addEventListener("click", () => {
      if (!state.uploadedFileData) return;
      startPipelineRun({
        image_base64: state.uploadedFileData,
        filename: state.uploadedFileName || "leaf.png",
      });
    });
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  async function startPipelineRun(sourcePayload) {
    if (state.activeSource) {
      state.activeSource.close();
      state.activeSource = null;
    }

    renderInitialStageCards(state.stages);
    $("#kpi-strip")?.classList.add("hidden");
    $("#domain-reject-box")?.classList.add("hidden");

    const spotlight = $("#live-spotlight");
    const spotViewport = $("#spotlight-viewport");
    const spotImg = $("#spotlight-img");
    const spotBadge = $("#spotlight-badge");
    const spotCode = $("#spotlight-code");
    const spotTitle = $("#spotlight-title");
    const spotDesc = $("#spotlight-desc");
    const spotOps = $("#spotlight-ops");
    const spotMetrics = $("#spotlight-metrics");

    let currentWorkingImage = sourcePayload.image_base64 || state.uploadedFileData || "";
    if (spotlight && spotImg) {
      spotlight.classList.remove("hidden");
      if (currentWorkingImage) spotImg.src = currentWorkingImage;
      spotViewport?.classList.add("is-scanning");
    }

    const pulse = $("#live-pulse");
    const headline = $("#live-headline");
    const pctEl = $("#live-progress-pct");
    const timerEl = $("#live-timer");
    const bar = $("#live-progress-bar");
    const ticker = $("#live-log-ticker");

    pulse.className = "kpulse running";
    headline.textContent = "Initializing real-time pipeline...";
    pctEl.textContent = "0%";
    bar.style.width = "0%";
    ticker.textContent = "Dispatching specimen to Python pipeline...";

    scrollToTarget("#live-theater");

    const tStart = performance.now();
    clearInterval(window._liveTimerInt);
    window._liveTimerInt = setInterval(() => {
      timerEl.textContent = `${((performance.now() - tStart) / 1000).toFixed(2)}s`;
    }, 50);

    // Paced visual queue so fast stages still visibly scan -> reveal -> advance card-by-card
    let queueChain = Promise.resolve();
    const enqueue = (fn) => {
      queueChain = queueChain.then(fn).catch((err) => {
        console.error(err);
      });
    };

    try {
      const resp = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...sourcePayload, params: readTuningParams() }),
      });
      const job = await resp.json();
      if (!resp.ok || !job.job_id) {
        throw new Error(job.error || "Failed to initialize job");
      }

      const es = new EventSource(`/api/stream/${job.job_id}`);
      state.activeSource = es;

      es.addEventListener("step_start", (ev) => {
        const d = JSON.parse(ev.data);
        enqueue(async () => {
          const card = $(`#stage-card-${d.step}`);
          card?.classList.add("active");
          card?.scrollIntoView({ behavior: "smooth", block: "nearest" });

          const stEl = $(`#stage-state-${d.step}`);
          const mediaEl = $(`#stage-media-${d.step}`);
          if (stEl) {
            stEl.textContent = "SCANNING...";
            stEl.className = "stage-state running";
          }
          if (mediaEl) {
            mediaEl.innerHTML = `<div class="stage-shimmer"></div><div class="stage-placeholder">Scanning Step 0${d.step}/0${d.total_steps}...</div>`;
          }

          if (spotImg && currentWorkingImage) spotImg.src = currentWorkingImage;
          spotViewport?.classList.add("is-scanning");
          if (spotBadge) spotBadge.textContent = `STEP 0${d.step} / 0${d.total_steps}`;
          if (spotCode) spotCode.textContent = d.code;
          if (spotTitle) spotTitle.textContent = d.title;
          if (spotDesc) spotDesc.textContent = d.message;
          if (spotMetrics) spotMetrics.innerHTML = "";
          if (spotOps) {
            const ops = d.operations || [d.subtitle];
            spotOps.innerHTML = ops
              .map((op) => `<li class="op-active"><span>${escapeHtml(op)}</span><span>SCANNING</span></li>`)
              .join("");
          }

          headline.textContent = `Step 0${d.step}/0${d.total_steps}: ${d.title}`;
          ticker.textContent = `[SCANNING] ${d.code} - ${d.message}`;
          await sleep(420);
        });
      });

      es.addEventListener("step_complete", (ev) => {
        const d = JSON.parse(ev.data);
        enqueue(async () => {
          const card = $(`#stage-card-${d.step}`);
          card?.classList.remove("active");
          card?.classList.add("complete");

          const stEl = $(`#stage-state-${d.step}`);
          if (stEl) {
            stEl.textContent = `DONE · ${d.elapsed_s.toFixed(2)}s`;
            stEl.className = "stage-state done";
          }
          const mediaEl = $(`#stage-media-${d.step}`);
          if (mediaEl && d.image_uri) {
            mediaEl.innerHTML = `<img src="${d.image_uri}" alt="${escapeHtml(d.title)}" />`;
            currentWorkingImage = d.image_uri;
            if (spotImg) spotImg.src = d.image_uri;
          }
          spotViewport?.classList.remove("is-scanning");
          if (spotDesc) spotDesc.textContent = d.summary;
          if (spotOps) {
            $$("li", spotOps).forEach((li) => {
              li.className = "op-done";
              if (li.lastElementChild) li.lastElementChild.textContent = "DONE";
            });
          }

          const chipsHtml = d.metrics
            ? Object.entries(d.metrics)
                .slice(0, 3)
                .map(([k, v]) => `<span class="chip">${escapeHtml(k)}: ${escapeHtml(v)}</span>`)
                .join("")
            : "";
          if (spotMetrics) spotMetrics.innerHTML = chipsHtml;

          const sumEl = $(`#stage-summary-${d.step}`);
          if (sumEl) sumEl.textContent = d.summary;
          const chipsEl = $(`#stage-chips-${d.step}`);
          if (chipsEl) chipsEl.innerHTML = chipsHtml;

          pctEl.textContent = `${d.progress}%`;
          bar.style.width = `${d.progress}%`;
          ticker.textContent = `[DONE] ${d.code} (${d.elapsed_s.toFixed(2)}s) - ${d.summary}`;
          await sleep(220);
        });
      });

      es.addEventListener("domain_rejected", (ev) => {
        const rej = JSON.parse(ev.data);
        es.close();
        state.activeSource = null;
        enqueue(async () => {
          clearInterval(window._liveTimerInt);
          spotViewport?.classList.remove("is-scanning");
          pulse.className = "kpulse";
          pctEl.textContent = "100%";
          bar.style.width = "100%";
          timerEl.textContent = `${rej.total_time_s.toFixed(2)}s`;
          headline.textContent = "Rejected: Non-tomato leaf or out-of-domain specimen";
          ticker.textContent = `[REJECTED] ${rej.reason}`;

          for (let step = 3; step <= 8; step++) {
            const stEl = $(`#stage-state-${step}`);
            if (stEl) stEl.textContent = "SKIPPED";
          }

          const rejBox = $("#domain-reject-box");
          if (rejBox) {
            rejBox.classList.remove("hidden");
            $("#domain-reject-reason").textContent = rej.reason;
          }
        });
      });

      es.addEventListener("pipeline_complete", (ev) => {
        const payload = JSON.parse(ev.data);
        es.close();
        state.activeSource = null;
        enqueue(async () => {
          clearInterval(window._liveTimerInt);
          state.currentRunId = payload.run_id;
          state.lastCompletedPayload = payload;

          spotViewport?.classList.remove("is-scanning");
          pulse.className = "kpulse done";
          pctEl.textContent = "100%";
          bar.style.width = "100%";
          timerEl.textContent = `${payload.total_time_s.toFixed(2)}s`;
          headline.textContent = `Complete - ${payload.kpis.diagnosis_title || payload.kpis.primary_class}`;
          ticker.textContent = `[COMPLETE] All 8 stages finished in ${payload.total_time_s.toFixed(2)}s`;

          populateCompletedRun(payload);
        });
      });

      es.addEventListener("pipeline_error", (ev) => {
        const err = JSON.parse(ev.data);
        es.close();
        enqueue(async () => {
          clearInterval(window._liveTimerInt);
          spotViewport?.classList.remove("is-scanning");
          pulse.className = "kpulse";
          headline.textContent = `Pipeline Error: ${err.error}`;
        });
      });

      es.onerror = () => {
        es.close();
      };
    } catch (err) {
      clearInterval(window._liveTimerInt);
      spotViewport?.classList.remove("is-scanning");
      pulse.className = "kpulse";
      headline.textContent = `Error: ${err.message}`;
    }
  }

  /* ---------------- 4. POPULATE RESULTS ---------------- */
  function populateCompletedRun(data) {
    const k = data.kpis;
    const strip = $("#kpi-strip");
    if (strip) {
      strip.classList.remove("hidden");
      strip.innerHTML = `
        <div class="kpi-box">
          <div class="mono-kicker">TOMATO DIAGNOSIS</div>
          <div class="kpi-val">${escapeHtml(k.diagnosis_title || k.primary_class)}</div>
          <div class="mono" style="font-size:0.78rem;color:var(--green)">${escapeHtml(k.diagnosis_status || "")} · ${(k.confidence * 100).toFixed(1)}% (${k.regions} region${k.regions === 1 ? "" : "s"})</div>
        </div>
        <div class="kpi-box">
          <div class="mono-kicker">PROVISIONAL DAMAGE</div>
          <div class="kpi-val">${escapeHtml(k.severity)}</div>
          <div class="mono" style="font-size:0.78rem;color:var(--orange)">Visual anomaly: ${k.visual_anomaly_pct.toFixed(1)}%</div>
        </div>
        <div class="kpi-box">
          <div class="mono-kicker">MORPHOLOGY (PX UNITS)</div>
          <div class="kpi-val">${k.area_px.toLocaleString()} px²</div>
          <div class="mono" style="font-size:0.78rem;color:var(--blue)">${k.length_px.toFixed(0)} × ${k.width_px.toFixed(0)} px · Sym ${k.symmetry_score.toFixed(2)}</div>
        </div>
        <div class="kpi-box">
          <div class="mono-kicker">MASKED COLOUR HEALTH</div>
          <div class="kpi-val">${k.green_pct.toFixed(1)}% Green</div>
          <div class="mono" style="font-size:0.78rem;color:var(--muted)">Yellow ${k.yellow_pct.toFixed(1)}% · Dark/Brown ${(k.brown_pct + k.dark_pct).toFixed(1)}%</div>
        </div>`;
    }

    if ($("#staged-preview") && data.original_uri) {
      $("#staged-preview").src = data.original_uri;
      $("#staged-preview").classList.remove("hidden");
      $("#staged-empty")?.classList.add("hidden");
      $("#staged-caption").textContent = data.source_name;
    }

    if ($("#twin-damage")) {
      $("#twin-damage").checked = !String(k.primary_class || "").toLowerCase().includes("healthy");
    }
    renderTwinPlot(data.twin_plotly);
    if ($("#twin-depth-img") && data.depth_preview_uri) {
      $("#twin-depth-img").src = data.depth_preview_uri;
      $("#twin-depth-img").classList.remove("hidden");
    }
    if ($("#twin-note")) $("#twin-note").textContent = k.distinction_note;

    const detTable = $("#twin-detections-table");
    if (detTable) {
      detTable.innerHTML = data.detections.length
        ? `<table><thead><tr><th>Class</th><th>Conf</th></tr></thead><tbody>${data.detections
            .map((d) => `<tr><td>${escapeHtml(d.class_name)}</td><td>${(d.confidence * 100).toFixed(1)}%</td></tr>`)
            .join("")}</tbody></table>`
        : `<div class="mono" style="font-size:0.78rem;color:var(--muted);margin-top:0.5rem;">No bounding boxes above threshold.</div>`;
    }

    const morphBox = $("#morph-table-box");
    if (morphBox) {
      morphBox.innerHTML = `
        <table><tbody>
          <tr><td>Area / Perimeter</td><td>${k.area_px.toLocaleString()} px² / ${k.perimeter_px.toLocaleString()} px</td></tr>
          <tr><td>Length × Width (AR)</td><td>${k.length_px} × ${k.width_px} px (${k.aspect_ratio})</td></tr>
          <tr><td>Compactness / Solidity</td><td>${k.compactness} / ${k.solidity}</td></tr>
          <tr><td>Bilateral Symmetry</td><td>${k.symmetry_score}</td></tr>
          <tr><td>Vein Density Index</td><td>${k.vein_density_index}</td></tr>
          <tr><td>LBP Entropy / Brightness</td><td>${k.lbp_entropy} / ${k.brightness}</td></tr>
          <tr><td>GLCM Contrast / Homog.</td><td>${k.glcm_contrast} / ${k.glcm_homogeneity}</td></tr>
          <tr><td>GLCM Energy / Corr.</td><td>${k.glcm_energy} / ${k.glcm_correlation}</td></tr>
        </tbody></table>`;
    }

    renderTelemetryCharts(data);

    if ($("#report-preview")) $("#report-preview").textContent = data.report_markdown;
    ["#dl-md", "#dl-json", "#dl-html", "#dl-png"].forEach((sel) => {
      const btn = $(sel);
      if (btn) btn.disabled = false;
    });
  }

  function renderTwinPlot(figJson) {
    const el = $("#twin-plotly");
    if (!el || !window.Plotly || !figJson) return;
    try {
      window.Plotly.purge(el);
    } catch (_) {}
    el.innerHTML = "";
    window.Plotly.newPlot(el, figJson.data, figJson.layout, {
      responsive: true,
      displayModeBar: true,
      displaylogo: false,
    });
  }

  function renderTelemetryCharts(data) {
    if (!window.Plotly) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const ink = isDark ? "#f2f1ec" : "#111111";
    const k = data.kpis;

    const colorEl = $("#chart-color");
    if (colorEl) {
      window.Plotly.react(
        colorEl,
        [{ type: "bar", x: ["Green", "Yellow", "Brown", "Dark", "Other"], y: [k.green_pct, k.yellow_pct, k.brown_pct, k.dark_pct, k.other_pct], marker: { color: ["#1bc47d", "#ffd84d", "#a16207", "#475569", "#94a3b8"], line: { color: "#111", width: 1.5 } } }],
        { title: { text: "Leaf-Masked Colour Composition (%)", font: { color: ink, size: 15 } }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: ink }, margin: { l: 42, r: 18, t: 44, b: 38 }, height: 320 },
        { displayModeBar: false, responsive: true }
      );
    }

    const quadEl = $("#chart-quadrant");
    if (quadEl) {
      window.Plotly.react(
        quadEl,
        [{ type: "pie", labels: Object.keys(data.quadrant_distribution || {}), values: Object.values(data.quadrant_distribution || {}), hole: 0.48, marker: { colors: ["#1bc47d", "#2f5bff", "#ffd84d", "#ef5533"], line: { color: "#111", width: 1.5 } } }],
        { title: { text: "Anomaly Quadrant Distribution", font: { color: ink, size: 15 } }, paper_bgcolor: "rgba(0,0,0,0)", font: { color: ink }, margin: { l: 18, r: 18, t: 44, b: 22 }, height: 320 },
        { displayModeBar: false, responsive: true }
      );
    }

    const rgbEl = $("#chart-rgb");
    if (rgbEl) {
      const bins = Array.from({ length: 32 }, (_, i) => i);
      const rgb = data.rgb_histograms || {};
      window.Plotly.react(
        rgbEl,
        [
          { x: bins, y: rgb.R || [], mode: "lines", name: "R", line: { color: "#ef5533", width: 2.5 } },
          { x: bins, y: rgb.G || [], mode: "lines", name: "G", line: { color: "#1bc47d", width: 2.5 } },
          { x: bins, y: rgb.B || [], mode: "lines", name: "B", line: { color: "#2f5bff", width: 2.5 } },
        ],
        { title: { text: "Masked RGB Distribution", font: { color: ink, size: 15 } }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: ink }, margin: { l: 42, r: 18, t: 44, b: 36 }, height: 320 },
        { displayModeBar: false, responsive: true }
      );
    }
  }

  function renderEvalSection(evalMetrics) {
    const box = $("#eval-metrics-box");
    if (!box) return;
    if (!evalMetrics || !evalMetrics.overall) {
      box.innerHTML = `<div class="mono-kicker on-dark">No saved evaluation_metrics.json found.</div>`;
      return;
    }
    const ov = evalMetrics.overall;
    box.innerHTML = `
      <div class="eval-stat"><span>PRECISION</span><strong>${(ov.precision || 0).toFixed(3)}</strong></div>
      <div class="eval-stat"><span>RECALL</span><strong>${(ov.recall || 0).toFixed(3)}</strong></div>
      <div class="eval-stat"><span>F1-SCORE</span><strong>${(ov.f1 || 0).toFixed(3)}</strong></div>
      <div class="eval-stat"><span>mAP@50</span><strong>${(ov.mAP50 || 0).toFixed(3)}</strong></div>`;

    const evalEl = $("#chart-eval");
    if (window.Plotly && evalEl && evalMetrics.per_class) {
      const names = Object.keys(evalMetrics.per_class);
      const vals = names.map((n) => evalMetrics.per_class[n].mAP50 || 0);
      window.Plotly.react(
        evalEl,
        [{ type: "bar", x: names, y: vals, marker: { color: "#ffd84d" } }],
        { title: { text: "Per-Class Test mAP@50", font: { color: "#f6f1e7", size: 14 } }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: "#f6f1e7" }, margin: { l: 40, r: 16, t: 40, b: 85 }, height: 280 },
        { displayModeBar: false, responsive: true }
      );
    }
  }

  function initTwinAndExportControls() {
    const updateTwin = async () => {
      if (!state.currentRunId) return;
      const body = {
        run_id: state.currentRunId,
        surface_layer: $("#twin-surface").value,
        camera_preset: $("#twin-camera").value,
        z_scale: parseFloat($("#twin-zscale").value),
        lesion_relief: $("#twin-lesion").value,
        show_pins: $("#twin-pins").checked,
        show_turntable: $("#twin-turntable").checked,
        highlight_damage: $("#twin-damage") ? $("#twin-damage").checked : true,
      };
      $("#val-zscale").textContent = String(body.z_scale);
      const res = await fetch("/api/twin", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) return;
      const d = await res.json();
      renderTwinPlot(d.plotly);
      if ($("#twin-depth-img")) $("#twin-depth-img").src = d.depth_preview_uri;
    };

    ["#twin-surface", "#twin-camera", "#twin-lesion", "#twin-damage", "#twin-pins", "#twin-turntable"].forEach((sel) => {
      $(sel)?.addEventListener("change", updateTwin);
    });
    $("#twin-zscale")?.addEventListener("change", updateTwin);
    $("#twin-zscale")?.addEventListener("input", () => {
      $("#val-zscale").textContent = $("#twin-zscale").value;
    });

    const dl = (fmt) => {
      if (!state.currentRunId) return;
      window.location.href = `/api/report/${state.currentRunId}/${fmt}`;
    };
    $("#dl-md")?.addEventListener("click", () => dl("md"));
    $("#dl-json")?.addEventListener("click", () => dl("json"));
    $("#dl-html")?.addEventListener("click", () => dl("html"));
    $("#dl-png")?.addEventListener("click", () => dl("leaf_png"));
  }

  /* ---------------- BOOTSTRAP ---------------- */
  async function boot() {
    initScrollEffects();
    initUploadControls();
    initTwinAndExportControls();

    try {
      const res = await fetch("/api/bootstrap");
      const bootData = await res.json();
      state.stages = bootData.stages || [];
      state.samples = bootData.samples || {};

      renderInitialStageCards(state.stages);
      renderEvalSection(bootData.evaluation_metrics || null);
    } catch (err) {
      $("#live-headline").textContent = `Bootstrap error: ${err.message}`;
    }
  }

  window.addEventListener("DOMContentLoaded", boot);
})();
