// ── CONFIG ──────────────────────────────────────────────────────────────
const API_BASE = window.location.origin; // backend serves frontend, so same origin

let metadata = null;
let dashboardData = null;

// ── NAVIGATION ──────────────────────────────────────────────────────────
document.querySelectorAll(".nav-link").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`page-${btn.dataset.page}`).classList.add("active");
    if (btn.dataset.page === "dashboard" && !dashboardData) {
      loadDashboard();
    }
  });
});

function goToPage(pageName) {
  document.querySelectorAll(".nav-link").forEach(b => b.classList.toggle("active", b.dataset.page === pageName));
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === `page-${pageName}`));
}

// ── LOAD METADATA ON STARTUP ───────────────────────────────────────────
async function init() {
  try {
    const res = await fetch(`${API_BASE}/api/metadata`);
    metadata = await res.json();
    populateForm();
    populateModelInfo();
  } catch (err) {
    document.getElementById("model-badge").textContent = "API offline";
    document.getElementById("home-error").innerHTML =
      `<div class="error-msg">Could not reach backend API at ${API_BASE}. Make sure the Flask server (app.py) is running.</div>`;
  }
}

function populateForm() {
  const stateSel = document.getElementById("inp-state");
  const sectorSel = document.getElementById("inp-sector");
  const investSel = document.getElementById("inp-investment");

  metadata.categorical_options.State.forEach(s => {
    const opt = document.createElement("option");
    opt.value = s; opt.textContent = s;
    stateSel.appendChild(opt);
  });
  metadata.categorical_options.Sector.forEach(s => {
    const opt = document.createElement("option");
    opt.value = s; opt.textContent = s;
    sectorSel.appendChild(opt);
  });
  metadata.categorical_options.Investment_Type.forEach(s => {
    const opt = document.createElement("option");
    opt.value = s; opt.textContent = s;
    investSel.appendChild(opt);
  });

  // sensible default selections
  stateSel.value = "Karnataka";
}

function populateModelInfo() {
  document.getElementById("model-badge").textContent =
    `${metadata.best_model} · ${metadata.best_accuracy}% accuracy`;
  document.getElementById("info-model").textContent = metadata.best_model;
  const gbF1 = metadata.model_comparison?.[metadata.best_model]?.f1 ?? "—";
  document.getElementById("info-acc").textContent = `${metadata.best_accuracy}% / ${gbF1}%`;
  document.getElementById("info-cv").textContent =
    `${metadata.cv_mean_accuracy}% (±${metadata.cv_std}%)`;
  const sil = metadata.kmeans?.silhouette_score ?? "0.12";
  document.getElementById("info-kmeans").textContent = `Silhouette ${sil}`;
  document.getElementById("info-reg").textContent =
    `R² ${metadata.regression_r2} · MAE ${metadata.regression_mae}`;
  document.getElementById("info-rows").textContent = metadata.dataset_stats.total_rows.toLocaleString();
  document.getElementById("info-states").textContent =
    `${metadata.dataset_stats.states} states / ${metadata.dataset_stats.sectors} sectors`;
}

// ── PREDICTION ──────────────────────────────────────────────────────────
document.getElementById("btn-predict").addEventListener("click", async () => {
  const btn = document.getElementById("btn-predict");
  const errorDiv = document.getElementById("home-error");
  errorDiv.innerHTML = "";

  const payload = {
    state: document.getElementById("inp-state").value,
    sector: document.getElementById("inp-sector").value,
    investment_type: document.getElementById("inp-investment").value,
    funding_usd: document.getElementById("inp-funding").value,
  };

  if (!payload.funding_usd || Number(payload.funding_usd) <= 0) {
    errorDiv.innerHTML = `<div class="error-msg">Please enter a valid funding amount.</div>`;
    return;
  }

  btn.disabled = true;
  btn.textContent = "Predicting...";

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.error || "Prediction failed");

    renderPrediction(result);
    goToPage("predict");
  } catch (err) {
    errorDiv.innerHTML = `<div class="error-msg">${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict Growth ▶";
  }
});

function renderPrediction(r) {
  const zoneColors = { High: "#00C853", Medium: "#FFB300", Low: "#FF1744" };
  const fmt = (n) => "$" + Number(n).toLocaleString();

  const html = `
    <div class="zone-banner ${r.policy_zone}">
      <div>
        <div class="zone-title">${r.policy_zone.toUpperCase()} GROWTH ZONE</div>
        <div class="zone-sub">${r.input_echo.state} · ${r.input_echo.sector} · ${r.input_echo.investment_type} · ${fmt(r.input_echo.funding_usd)}</div>
      </div>
      <div class="confidence-badge">${r.confidence}% confidence</div>
    </div>

    <div class="pred-grid">
      <div class="pred-stat">
        <div class="label">PREDICTED GROWTH RATE</div>
        <div class="value" style="color:${zoneColors[r.policy_zone]}">${r.predicted_growth_rate}%</div>
      </div>
      <div class="pred-stat">
        <div class="label">FUNDING TREND</div>
        <div class="value" style="font-size:1.1rem;">${r.funding_trend}</div>
      </div>
      <div class="pred-stat">
        <div class="label">RISK LEVEL</div>
        <div class="value" style="font-size:1.1rem;">${r.risk_level}</div>
      </div>
      <div class="pred-stat">
        <div class="label">SDG 17 PRIORITY</div>
        <div class="value" style="font-size:1rem;">${r.sdg17_priority}</div>
      </div>
    </div>

    <div class="card" style="margin-bottom:1.5rem; display:grid; grid-template-columns:repeat(auto-fit, minmax(220px,1fr)); gap:1rem;">
      <div>
        <div style="font-size:0.75rem; color:#8295ad; font-weight:700; margin-bottom:0.3rem;">K-MEANS CLUSTER (k=3)</div>
        <div style="font-size:1rem; font-weight:800; color:var(--navy);">Cluster ${r.kmeans_cluster}: ${r.kmeans_cluster_label}</div>
      </div>
      <div>
        <div style="font-size:0.75rem; color:#8295ad; font-weight:700; margin-bottom:0.3rem;">STATE AVG GROWTH</div>
        <div style="font-size:1rem; font-weight:800; color:var(--navy);">${r.state_context?.avg_growth_rate ?? "—"}%</div>
      </div>
      <div>
        <div style="font-size:0.75rem; color:#8295ad; font-weight:700; margin-bottom:0.3rem;">AVG STATE STARTUP COUNT</div>
        <div style="font-size:1rem; font-weight:800; color:var(--navy);">${r.state_context?.avg_startup_count ?? "—"}</div>
      </div>
      <div>
        <div style="font-size:0.75rem; color:#8295ad; font-weight:700; margin-bottom:0.3rem;">POLICY SUPPORT COVERAGE</div>
        <div style="font-size:1rem; font-weight:800; color:var(--navy);">${r.state_context?.policy_support_pct ?? "—"}%</div>
      </div>
    </div>

    <div class="card" style="margin-bottom:1.5rem;">
      <h3 style="margin-bottom:1rem; font-size:1rem; color:var(--navy);">Class Probabilities</h3>
      <div class="prob-bars">
        ${["High", "Medium", "Low"].map(zone => `
          <div class="prob-bar-row">
            <div class="prob-bar-label">${zone}</div>
            <div class="prob-bar-track">
              <div class="prob-bar-fill" style="width:${r.probabilities[zone]}%; background:${zoneColors[zone]};"></div>
            </div>
            <div class="prob-bar-pct">${r.probabilities[zone]}%</div>
          </div>
        `).join("")}
      </div>
    </div>

    <div class="action-card">
      <h3>RECOMMENDED GOVERNMENT ACTION</h3>
      <p>${r.recommended_action}</p>
    </div>
  `;
  document.getElementById("predict-content").innerHTML = html;
}

// ── DASHBOARD ──────────────────────────────────────────────────────────
async function loadDashboard() {
  const container = document.getElementById("dashboard-content");
  try {
    if (!metadata) {
      const metaRes = await fetch(`${API_BASE}/api/metadata`);
      metadata = await metaRes.json();
    }
    const res = await fetch(`${API_BASE}/api/dashboard-data`);
    dashboardData = await res.json();
    renderDashboard(dashboardData);
  } catch (err) {
    container.innerHTML = `<div class="error-msg">Failed to load dashboard data: ${err.message}</div>`;
  }
}

function renderDashboard(d) {
  const container = document.getElementById("dashboard-content");

  const totalFunding = d.top_states_by_funding.reduce((s, x) => s + x.funding_usd, 0);
  const totalStartups = Object.values(d.year_wise_count).reduce((s, x) => s + x, 0);
  const activeCount = d.outcome_distribution.Active || 0;
  const silScore = d.kmeans?.silhouette_score ?? 0.12;

  const modelRows = Object.entries(metadata.model_comparison || {}).map(([name, m]) => {
    const isBest = name === metadata.best_model;
    const note = isBest
      ? `<span class="badge-best">Best Classifier (5-Fold CV: ${metadata.cv_mean_accuracy}%)</span>`
      : name === "Decision Tree"
      ? `<span class="badge-note">Overfits State→Zone lookup</span>`
      : "Evaluated";
    return `
      <tr>
        <td><strong>${name}</strong></td>
        <td>Classifier</td>
        <td>${m.accuracy}%</td>
        <td>${m.precision}%</td>
        <td>${m.f1}%</td>
        <td>${note}</td>
      </tr>
    `;
  }).join("");

  const policyRows = (d.policy_support_impact || []).map(p => {
    const diff = (p.with_support.avg_growth - p.without_support.avg_growth).toFixed(2);
    const sign = Number(diff) >= 0 ? "+" : "";
    return `
      <tr>
        <td><strong>${p.program}</strong></td>
        <td>${p.with_support.count.toLocaleString()} (${p.with_support.avg_growth}% growth)</td>
        <td>${p.without_support.count.toLocaleString()} (${p.without_support.avg_growth}% growth)</td>
        <td><strong>${sign}${diff}%</strong></td>
      </tr>
    `;
  }).join("");

  const clusterCards = (d.kmeans?.cluster_profiles || []).map(c => `
    <div class="cluster-card">
      <span class="cluster-tag">CLUSTER ${c.cluster_id} · ${c.count.toLocaleString()} STARTUPS</span>
      <h4>${c.label}</h4>
      <p>
        Avg Funding: <strong>$${(c.avg_funding_usd / 1e6).toFixed(2)}M</strong><br>
        Avg Startup Density: <strong>${c.avg_startup_count}</strong><br>
        Policy Support: <strong>${c.policy_support_pct}%</strong> · GDP Growth: <strong>${c.avg_gdp_growth}%</strong>
      </p>
    </div>
  `).join("");

  const priorityClass = (p) => p.includes("High Priority") ? "high-p" : p.includes("Scale-Up") ? "med-p" : "low-p";

  container.innerHTML = `
    <div class="kpi-row">
      <div class="kpi-card"><div class="kpi-val">${totalStartups.toLocaleString()}</div><div class="kpi-lbl">Total Startups</div></div>
      <div class="kpi-card"><div class="kpi-val">$${(totalFunding/1e9).toFixed(2)}B+</div><div class="kpi-lbl">Top-8 State Funding</div></div>
      <div class="kpi-card"><div class="kpi-val">${activeCount.toLocaleString()}</div><div class="kpi-lbl">Active Startups</div></div>
      <div class="kpi-card"><div class="kpi-val">${Object.keys(d.all_state_zones).length}</div><div class="kpi-lbl">States Classified</div></div>
      <div class="kpi-card"><div class="kpi-val">${silScore}</div><div class="kpi-lbl">K-Means Silhouette (k=3)</div></div>
    </div>

    <div class="dash-grid">
      <div class="chart-card">
        <h3>State-wise Funding (Top 8)</h3>
        <div id="chart-states"></div>
      </div>
      <div class="chart-card">
        <h3>Sector-wise Investment Mix</h3>
        <div id="chart-sectors"></div>
      </div>
    </div>

    <div class="dash-grid">
      <div class="chart-card">
        <h3>Year-wise Startup Growth Trend</h3>
        <div id="chart-years"></div>
      </div>
      <div class="chart-card">
        <h3>Outcome Distribution</h3>
        <div id="chart-outcomes"></div>
      </div>
    </div>

    <div class="dash-2col">
      <div class="chart-card">
        <h3>Underfunded Sectors Analysis (Total Funding by Sector)</h3>
        <p style="font-size:0.8rem; color:#5b7290; margin-bottom:0.8rem;">Red bars highlight sectors below median total funding requiring targeted institutional support.</p>
        <div id="chart-sector-funding"></div>
      </div>
      <div class="chart-card">
        <h3>Policy Support &amp; Startup India Impact</h3>
        <p style="font-size:0.8rem; color:#5b7290; margin-bottom:0.8rem;">Comparison of average growth rate for startups with vs. without institutional support.</p>
        <div style="overflow-x:auto;">
          <table class="state-table">
            <thead><tr><th>Program</th><th>With Support</th><th>Without Support</th><th>Delta</th></tr></thead>
            <tbody>${policyRows}</tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="dash-2col">
      <div class="chart-card">
        <h3>K-Means Elbow Method (WCSS, k=1..10)</h3>
        <p style="font-size:0.8rem; color:#5b7290; margin-bottom:0.8rem;">Unsupervised clustering at <strong>k=3</strong> (Silhouette Score: <strong>${silScore}</strong>).</p>
        <div id="chart-elbow"></div>
      </div>
      <div class="chart-card">
        <h3>Model Evaluation &amp; Comparison</h3>
        <div style="overflow-x:auto;">
          <table class="state-table">
            <thead><tr><th>Algorithm</th><th>Type</th><th>Acc / R²</th><th>Prec</th><th>F1 / MAE</th><th>Status</th></tr></thead>
            <tbody>
              ${modelRows}
              <tr>
                <td><strong>K-Means (k=3)</strong></td>
                <td>Unsupervised</td>
                <td>Sil: ${silScore}</td>
                <td>—</td>
                <td>k=3 clusters</td>
                <td><span class="badge-best">Zone Clustering</span></td>
              </tr>
              <tr>
                <td><strong>Random Forest Regressor</strong></td>
                <td>Regression</td>
                <td>R²: ${metadata.regression_r2}</td>
                <td>—</td>
                <td>MAE: ${metadata.regression_mae}</td>
                <td><span class="badge-note">Growth Baseline</span></td>
              </tr>
              <tr>
                <td><strong>Linear Regression</strong></td>
                <td>Regression</td>
                <td>Discarded</td>
                <td>—</td>
                <td>—</td>
                <td><span class="badge-note">Non-linear feature space</span></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card" style="margin-bottom:1.5rem;">
      <h3 style="color:var(--navy);">K-Means Cluster Profiles (k=3)</h3>
      <div class="cluster-grid">${clusterCards}</div>
    </div>

    <div class="card">
      <h3 style="margin-bottom:1rem; color:var(--navy);">All 28 States — Policy Zone, K-Means Cluster &amp; SDG 17 Priority</h3>
      <div style="overflow-x:auto;">
        <table class="state-table">
          <thead><tr><th>State</th><th>Avg Growth</th><th>Total Funding</th><th>Avg Startups</th><th>Policy Support</th><th>K-Means Cluster</th><th>Policy Zone</th><th>SDG 17 Priority</th></tr></thead>
          <tbody>
            ${(d.state_table || []).map(row => `
              <tr>
                <td><strong>${row.state}</strong></td>
                <td>${row.avg_growth}%</td>
                <td>$${(row.total_funding_usd / 1e6).toFixed(1)}M</td>
                <td>${row.avg_startup_count}</td>
                <td>${row.policy_support_pct}%</td>
                <td>${row.kmeans_cluster}</td>
                <td><span class="zone-pill ${row.policy_zone}">${row.policy_zone}</span></td>
                <td><span class="priority-pill ${priorityClass(row.sdg17_priority)}">${row.sdg17_priority}</span></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  renderCharts(d);
}

// ── SVG CHART HELPERS (no external dependency, renders anywhere) ──────
function zoneColor(zone) {
  return zone === "High" ? "#00C853" : zone === "Medium" ? "#FFB300" : "#FF1744";
}

function renderBarChart(containerId, labels, values, colors, valueFormatter) {
  const max = Math.max(...values) * 1.15;
  const barH = 28, gap = 14, leftPad = 110, chartW = 480, rightPad = 60;
  const height = labels.length * (barH + gap);
  let svg = `<svg width="100%" viewBox="0 0 ${leftPad + chartW + rightPad} ${height}" xmlns="http://www.w3.org/2000/svg">`;
  labels.forEach((label, i) => {
    const y = i * (barH + gap);
    const w = (values[i] / max) * chartW;
    svg += `<text x="${leftPad - 10}" y="${y + barH/2 + 4}" text-anchor="end" font-size="12" fill="#3a4a5e" font-family="sans-serif">${label}</text>`;
    svg += `<rect x="${leftPad}" y="${y}" width="${chartW}" height="${barH}" fill="#EEF3FA" rx="6"></rect>`;
    svg += `<rect x="${leftPad}" y="${y}" width="${w}" height="${barH}" fill="${colors[i]}" rx="6"></rect>`;
    svg += `<text x="${leftPad + w + 10}" y="${y + barH/2 + 4}" font-size="12" font-weight="700" fill="#0D2137" font-family="sans-serif">${valueFormatter(values[i])}</text>`;
  });
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}

function renderDonutChart(containerId, labels, values, colors) {
  const total = values.reduce((a, b) => a + b, 0);
  const cx = 110, cy = 100, r = 80, innerR = 46;
  const rows = Math.ceil(labels.length / 2);
  const legendH = rows * 20 + 10;
  const svgH = 215 + legendH;
  let cumulative = 0;
  let svg = `<svg width="100%" viewBox="0 0 220 ${svgH}" xmlns="http://www.w3.org/2000/svg">`;

  values.forEach((val, i) => {
    const startAngle = (cumulative / total) * 2 * Math.PI - Math.PI / 2;
    cumulative += val;
    const endAngle = (cumulative / total) * 2 * Math.PI - Math.PI / 2;
    const x1 = cx + r * Math.cos(startAngle), y1 = cy + r * Math.sin(startAngle);
    const x2 = cx + r * Math.cos(endAngle), y2 = cy + r * Math.sin(endAngle);
    const ix1 = cx + innerR * Math.cos(startAngle), iy1 = cy + innerR * Math.sin(startAngle);
    const ix2 = cx + innerR * Math.cos(endAngle), iy2 = cy + innerR * Math.sin(endAngle);
    const largeArc = (endAngle - startAngle) > Math.PI ? 1 : 0;
    svg += `<path d="M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2} L ${ix2} ${iy2} A ${innerR} ${innerR} 0 ${largeArc} 0 ${ix1} ${iy1} Z" fill="${colors[i % colors.length]}"></path>`;
  });

  svg += `<text x="${cx}" y="${cy+3}" text-anchor="middle" font-size="14" font-weight="700" fill="#0D2137" font-family="sans-serif">${total}</text>`;
  svg += `<text x="${cx}" y="${cy+18}" text-anchor="middle" font-size="9" fill="#8295ad" font-family="sans-serif">total</text>`;

  // Legend below, 2 columns, wraps to as many rows as needed
  labels.forEach((label, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const lx = 10 + col * 105;
    const yy = 215 + row * 20;
    svg += `<rect x="${lx}" y="${yy}" width="9" height="9" fill="${colors[i % colors.length]}" rx="2"></rect>`;
    svg += `<text x="${lx+13}" y="${yy+8}" font-size="9.5" fill="#3a4a5e" font-family="sans-serif">${label}</text>`;
  });

  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}

function renderLineChart(containerId, labels, values) {
  if (!values.length) return;
  const w = 500, h = 220, padL = 40, padB = 30, padT = 15, padR = 15;
  const max = Math.max(...values) * 1.1, min = Math.min(...values) * 0.9;
  const range = (max - min) || 1;
  const plotW = w - padL - padR, plotH = h - padT - padB;

  const points = values.map((v, i) => {
    const x = values.length > 1 ? padL + (i / (values.length - 1)) * plotW : padL + plotW / 2;
    const y = padT + plotH - ((v - min) / range) * plotH;
    return [x, y];
  });

  let svg = `<svg width="100%" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;

  // gridlines
  for (let i = 0; i <= 3; i++) {
    const y = padT + (plotH / 3) * i;
    svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#EEF3FA" stroke-width="1"></line>`;
  }

  // area fill
  const areaPath = `M ${points[0][0]} ${padT + plotH} ` + points.map(p => `L ${p[0]} ${p[1]}`).join(" ") + ` L ${points[points.length-1][0]} ${padT + plotH} Z`;
  svg += `<path d="${areaPath}" fill="rgba(0,172,193,0.12)"></path>`;

  // line
  const linePath = "M " + points.map(p => `${p[0]} ${p[1]}`).join(" L ");
  svg += `<path d="${linePath}" fill="none" stroke="#00ACC1" stroke-width="2.5"></path>`;

  // points + labels
  points.forEach(([x, y], i) => {
    svg += `<circle cx="${x}" cy="${y}" r="4" fill="#00ACC1"></circle>`;
    svg += `<text x="${x}" y="${h - 8}" text-anchor="middle" font-size="10" fill="#8295ad" font-family="sans-serif">${labels[i]}</text>`;
  });

  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}

function renderCharts(d) {
  // State funding bar chart
  const stateColors = d.top_states_by_funding.map(s => zoneColor(s.policy_zone));
  renderBarChart(
    "chart-states",
    d.top_states_by_funding.map(s => s.state),
    d.top_states_by_funding.map(s => s.funding_usd / 1e9),
    stateColors,
    (v) => `$${v.toFixed(2)}B`
  );

  // Sector donut chart
  const sectorColors = ["#1565C0","#00ACC1","#FFB300","#7C4DFF","#FF6D00","#26C6DA","#00C853","#1E88E5","#90A4AE"];
  renderDonutChart("chart-sectors", Object.keys(d.sector_distribution), Object.values(d.sector_distribution), sectorColors);

  // Year-wise line chart
  renderLineChart("chart-years", Object.keys(d.year_wise_count), Object.values(d.year_wise_count));

  // Outcome donut chart
  renderDonutChart("chart-outcomes", Object.keys(d.outcome_distribution), Object.values(d.outcome_distribution), ["#00C853", "#FFB300", "#FF1744"]);

  // Underfunded sectors bar chart
  if (d.sector_funding?.length) {
    renderBarChart(
      "chart-sector-funding",
      d.sector_funding.map(s => s.sector),
      d.sector_funding.map(s => s.total_funding_usd / 1e9),
      d.sector_funding.map(s => s.is_underfunded ? "#FF1744" : "#1565C0"),
      (v) => `$${v.toFixed(2)}B`
    );
  }

  // K-Means Elbow WCSS line chart
  if (d.kmeans?.elbow_wcss?.length) {
    renderLineChart(
      "chart-elbow",
      d.kmeans.elbow_wcss.map(pt => `k=${pt.k}`),
      d.kmeans.elbow_wcss.map(pt => pt.wcss)
    );
  }
}

init();
