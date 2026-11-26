const PRESETS = {
  low: {
    Pregnancies: 1,
    Glucose: 89,
    BloodPressure: 66,
    SkinThickness: 23,
    Insulin: 94,
    BMI: 23.8,
    DiabetesPedigreeFunction: 0.167,
    Age: 24,
  },
  moderate: {
    Pregnancies: 3,
    Glucose: 124,
    BloodPressure: 76,
    SkinThickness: 28,
    Insulin: 130,
    BMI: 29.8,
    DiabetesPedigreeFunction: 0.48,
    Age: 38,
  },
  high: {
    Pregnancies: 6,
    Glucose: 168,
    BloodPressure: 86,
    SkinThickness: 35,
    Insulin: 210,
    BMI: 36.2,
    DiabetesPedigreeFunction: 0.78,
    Age: 52,
  },
};

const FEATURE_KEYS = [
  "Pregnancies",
  "Glucose",
  "BloodPressure",
  "SkinThickness",
  "Insulin",
  "BMI",
  "DiabetesPedigreeFunction",
  "Age",
];

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 56;

function setPreset(key) {
  const preset = PRESETS[key];
  if (!preset) return;
  for (const field of FEATURE_KEYS) {
    const input = document.getElementById(field);
    if (input) input.value = preset[field];
  }
  runPrediction();
}

function readFormPayload() {
  const payload = {};
  for (const field of FEATURE_KEYS) {
    const raw = document.getElementById(field)?.value;
    const val = Number(raw);
    if (raw === "" || Number.isNaN(val)) {
      throw new Error(`Please enter a valid number for ${field}.`);
    }
    payload[field] = val;
  }
  return payload;
}

function updateGauge(probability, riskTier) {
  const arc = document.getElementById("gauge-arc");
  const pctEl = document.getElementById("prob-percent");
  const tierBadge = document.getElementById("risk-tier-badge");

  const clamped = Math.max(0, Math.min(1, probability));
  const offset = GAUGE_CIRCUMFERENCE * (1 - clamped);
  arc.style.strokeDashoffset = String(offset);

  const tierColors = {
    Low: "var(--low)",
    Moderate: "var(--mod)",
    High: "var(--high)",
  };
  arc.style.stroke = tierColors[riskTier] || "var(--primary)";
  pctEl.textContent = `${(clamped * 100).toFixed(1)}%`;

  tierBadge.textContent = `${riskTier} Risk`;
  tierBadge.className = `tier-badge tier-${riskTier.toLowerCase()}`;
}

function renderFactors(factors) {
  const list = document.getElementById("factors-list");
  list.replaceChildren();

  for (const item of factors) {
    const card = document.createElement("div");
    card.className = "factor-item";

    const top = document.createElement("div");
    top.className = "factor-top";

    const name = document.createElement("span");
    name.className = "factor-name";
    name.textContent = item.feature;

    const status = document.createElement("span");
    status.className = `factor-status status-${item.status}`;
    status.textContent = item.status;

    top.append(name, status);

    const val = document.createElement("div");
    val.className = "factor-val";
    val.textContent = `${item.value} ${item.unit}`;

    const note = document.createElement("div");
    note.className = "factor-note";
    note.textContent = item.note;

    card.append(top, val, note);
    list.appendChild(card);
  }
}

async function runPrediction() {
  const errorBox = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-btn");
  errorBox.hidden = true;

  let payload;
  try {
    payload = readFormPayload();
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.hidden = false;
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Evaluating...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join("; ")
        : data.detail || "Prediction request failed.";
      throw new Error(detail);
    }

    updateGauge(data.probability, data.risk_tier);
    document.getElementById("prediction-label").textContent = data.prediction_label;
    document.getElementById("prediction-meta").textContent =
      `Active model: ${data.model_name} | Decision threshold: ${(data.decision_threshold * 100).toFixed(0)}%`;
    renderFactors(data.clinical_factors || []);
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.hidden = false;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Assess Diabetes Risk";
  }
}

function renderModelInfo(info) {
  document.getElementById("header-model-name").textContent = info.selected_model_name;
  document.getElementById("model-selection-note").textContent =
    `Selected model: ${info.selected_model_name} (${info.selection_criterion}) on ${info.dataset.dataset_name} (${info.dataset.total_samples} samples).`;

  const tm = info.test_metrics;
  const kpis = [
    ["Test ROC-AUC", tm.roc_auc.toFixed(4)],
    ["Test Accuracy", `${(tm.accuracy * 100).toFixed(1)}%`],
    ["Precision", `${(tm.precision * 100).toFixed(1)}%`],
    ["Recall", `${(tm.recall * 100).toFixed(1)}%`],
    ["F1 Score", tm.f1.toFixed(3)],
    ["Brier Score", tm.brier_score.toFixed(4)],
  ];

  const kpiContainer = document.getElementById("test-kpis");
  kpiContainer.replaceChildren();
  for (const [label, value] of kpis) {
    const box = document.createElement("div");
    box.className = "kpi-box";
    const t = document.createElement("div");
    t.className = "kpi-title";
    t.textContent = label;
    const v = document.createElement("div");
    v.className = "kpi-value";
    v.textContent = value;
    box.append(t, v);
    kpiContainer.appendChild(box);
  }

  const impContainer = document.getElementById("importance-list");
  impContainer.replaceChildren();
  const maxImp = Math.max(
    ...info.feature_importances.map((x) => Math.max(x.importance, 0.001))
  );
  for (const row of info.feature_importances) {
    const item = document.createElement("div");
    item.className = "imp-row";

    const label = document.createElement("span");
    label.textContent = row.feature;

    const track = document.createElement("div");
    track.className = "imp-track";
    const fill = document.createElement("div");
    fill.className = "imp-fill";
    const pct = Math.max(0, Math.min(100, (row.importance / maxImp) * 100));
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);

    const score = document.createElement("span");
    score.textContent = row.importance.toFixed(3);

    item.append(label, track, score);
    impContainer.appendChild(item);
  }

  const cm = tm.confusion_matrix;
  const cmGrid = document.getElementById("confusion-matrix");
  cmGrid.replaceChildren();
  const cmCells = [
    [cm.tn, "True Negative"],
    [cm.fp, "False Positive"],
    [cm.fn, "False Negative"],
    [cm.tp, "True Positive"],
  ];
  for (const [count, title] of cmCells) {
    const cell = document.createElement("div");
    cell.className = "cm-cell";
    const strong = document.createElement("strong");
    strong.textContent = String(count);
    const span = document.createElement("span");
    span.textContent = title;
    cell.append(strong, span);
    cmGrid.appendChild(cell);
  }

  const tbody = document.getElementById("cv-table-body");
  tbody.replaceChildren();
  for (const row of info.cv_comparison) {
    const tr = document.createElement("tr");
    if (row.id === info.selected_model_id) {
      tr.className = "selected-row";
    }

    const nameTd = document.createElement("td");
    nameTd.textContent = row.name;
    if (row.id === info.selected_model_id) {
      const badge = document.createElement("span");
      badge.className = "badge-winner";
      badge.textContent = "ACTIVE";
      nameTd.appendChild(badge);
    }

    const aucTd = document.createElement("td");
    aucTd.textContent = `${row.cv_roc_auc.toFixed(4)} (±${row.cv_roc_auc_std.toFixed(3)})`;
    const accTd = document.createElement("td");
    accTd.textContent = `${(row.cv_accuracy * 100).toFixed(1)}%`;
    const f1Td = document.createElement("td");
    f1Td.textContent = row.cv_f1.toFixed(3);
    const brierTd = document.createElement("td");
    brierTd.textContent = row.cv_brier_score.toFixed(4);

    tr.append(nameTd, aucTd, accTd, f1Td, brierTd);
    tbody.appendChild(tr);
  }
}

async function init() {
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => setPreset(btn.dataset.preset));
  });

  document.getElementById("prediction-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  try {
    const res = await fetch("/api/model-info");
    if (res.ok) {
      const info = await res.json();
      renderModelInfo(info);
    }
  } catch (err) {
    console.error("Failed to fetch model info:", err);
  }

  runPrediction();
}

document.addEventListener("DOMContentLoaded", init);
