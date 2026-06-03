const DATA_FILES = {
  task1: "../task1/outputs/task1_weekly_engagement_scores.csv",
  task2Predictions: "../task2/outputs/task2_predictions.csv",
  task2Features: "../task2/outputs/task2_week6_modeling_dataset.csv",
  task3Recommendations: "../task3/outputs/task3_recommendations.csv",
  task3History: "../task3/outputs/task3_student_course_history.csv",
};

const state = {
  task1: [],
  task2Predictions: [],
  task2Features: [],
  task3Recommendations: [],
  task3History: [],
  indexes: {},
  loaded: false,
};

const $ = (selector) => document.querySelector(selector);

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1];

    if (quoted) {
      if (char === '"' && next === '"') {
        field += '"';
        i += 1;
      } else if (char === '"') {
        quoted = false;
      } else {
        field += char;
      }
      continue;
    }

    if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (char !== "\r") {
      field += char;
    }
  }

  if (field.length || row.length) {
    row.push(field);
    rows.push(row);
  }

  const headers = rows.shift() || [];
  return rows
    .filter((values) => values.length && values.some((value) => value !== ""))
    .map((values) => Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""])));
}

async function loadCsv(path) {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`Could not load ${path}`);
  }
  return parseCsv(await response.text());
}

function indexByStudent(rows) {
  const index = new Map();
  rows.forEach((row) => {
    const id = row.id_student;
    if (!index.has(id)) index.set(id, []);
    index.get(id).push(row);
  });
  return index;
}

function formatLabel(key) {
  return key.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function asNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatValue(value, key = "") {
  if (value === undefined || value === null || value === "") return "Not available";
  const number = asNumber(value);
  if (number === null) return value;
  if (key.includes("risk") || key.includes("rate") || key.includes("score") || key.includes("threshold")) {
    if (Math.abs(number) <= 1) return `${(number * 100).toFixed(1)}%`;
    return number.toFixed(1);
  }
  if (Number.isInteger(number)) return String(number);
  return number.toFixed(2);
}

function renderMetrics(container, metrics) {
  container.innerHTML = metrics
    .map(
      ({ label, value }) => `
        <article class="metric">
          <span>${label}</span>
          <strong>${value}</strong>
        </article>
      `,
    )
    .join("");
}

function renderFields(container, row, keys) {
  if (!row) {
    container.innerHTML = `<div class="empty">No records found.</div>`;
    return;
  }
  container.innerHTML = keys
    .filter((key) => key in row)
    .map(
      (key) => `
        <div class="field">
          <span>${formatLabel(key)}</span>
          <strong>${formatValue(row[key], key)}</strong>
        </div>
      `,
    )
    .join("");
}

function renderTable(container, rows, keys, limit = 100) {
  if (!rows.length) {
    container.innerHTML = `<div class="empty">No records found.</div>`;
    return;
  }
  const columns = keys || Object.keys(rows[0]);
  const visibleRows = rows.slice(0, limit);
  container.innerHTML = `
    <table>
      <thead>
        <tr>${columns.map((column) => `<th>${formatLabel(column)}</th>`).join("")}</tr>
      </thead>
      <tbody>
        ${visibleRows
          .map(
            (row) => `
              <tr>${columns.map((column) => `<td>${formatValue(row[column], column)}</td>`).join("")}</tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderChart(rows) {
  const container = $("#engagementChart");
  if (!rows.length) {
    container.innerHTML = `<div class="empty">No engagement trajectory available.</div>`;
    return;
  }

  const sorted = [...rows].sort((a, b) => Number(a.week) - Number(b.week));
  const points = sorted
    .map((row) => ({ week: Number(row.week), score: Number(row.engagement_score) }))
    .filter((point) => Number.isFinite(point.week) && Number.isFinite(point.score));

  if (!points.length) {
    container.innerHTML = `<div class="empty">No plottable engagement scores available.</div>`;
    return;
  }

  const width = 960;
  const height = 320;
  const pad = { left: 54, right: 24, top: 26, bottom: 44 };
  const maxWeek = Math.max(...points.map((point) => point.week), 1);
  const x = (week) => pad.left + (week / maxWeek) * (width - pad.left - pad.right);
  const y = (score) => pad.top + ((100 - score) / 100) * (height - pad.top - pad.bottom);
  const path = points.map((point, index) => `${index ? "L" : "M"} ${x(point.week)} ${y(point.score)}`).join(" ");
  const area = `${path} L ${x(points.at(-1).week)} ${height - pad.bottom} L ${x(points[0].week)} ${height - pad.bottom} Z`;
  const yTicks = [0, 25, 50, 75, 100];
  const xTicks = Array.from(new Set([0, 5, 10, 15, 20, 25, maxWeek].filter((tick) => tick <= maxWeek)));

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Weekly engagement score">
      <rect width="${width}" height="${height}" fill="#fbfdfe"></rect>
      ${yTicks
        .map(
          (tick) => `
            <line x1="${pad.left}" y1="${y(tick)}" x2="${width - pad.right}" y2="${y(tick)}" stroke="#e1e8ed"></line>
            <text x="${pad.left - 12}" y="${y(tick) + 4}" text-anchor="end" fill="#65727d" font-size="12">${tick}</text>
          `,
        )
        .join("")}
      ${xTicks
        .map(
          (tick) => `
            <text x="${x(tick)}" y="${height - 16}" text-anchor="middle" fill="#65727d" font-size="12">${tick}</text>
          `,
        )
        .join("")}
      <path d="${area}" fill="#d9eee8"></path>
      <path d="${path}" fill="none" stroke="#177982" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"></path>
      ${points
        .map((point) => `<circle cx="${x(point.week)}" cy="${y(point.score)}" r="4" fill="#172026"></circle>`)
        .join("")}
      <text x="${width / 2}" y="${height - 3}" text-anchor="middle" fill="#65727d" font-size="12">Week</text>
      <text x="18" y="${height / 2}" text-anchor="middle" fill="#65727d" font-size="12" transform="rotate(-90 18 ${height / 2})">Engagement Score</text>
    </svg>
  `;
}

function riskClass(risk, alert) {
  if (alert === "1" || risk >= 0.7) return "red";
  if (risk >= 0.36) return "amber";
  return "green";
}

function renderRecommendations(rows) {
  const container = $("#recommendations");
  if (!rows.length) {
    container.innerHTML = `<div class="empty">No generated recommendations for this student in task3_recommendations.csv.</div>`;
    return;
  }
  container.innerHTML = rows
    .sort((a, b) => Number(b.recommendation_score) - Number(a.recommendation_score))
    .map(
      (row, index) => `
        <article class="recommendation">
          <header>
            <strong>${index + 1}. ${row.code_module}</strong>
            <span class="badge green">${formatValue(row.recommendation_score, "score")}</span>
          </header>
          <p>${row.recommendation_reason || "Recommended by the selected model."}</p>
          <p>Method: ${row.selected_method || "Not available"} | Adjusted success rate: ${formatValue(row.adjusted_success_rate, "rate")}</p>
        </article>
      `,
    )
    .join("");
}

function loadStudent(id) {
  if (!state.loaded) return;
  const studentId = String(id).trim();
  if (!studentId) return;

  $("#studentId").value = studentId;
  const task1Rows = state.indexes.task1.get(studentId) || [];
  const predictionRows = state.indexes.task2Predictions.get(studentId) || [];
  const featureRows = state.indexes.task2Features.get(studentId) || [];
  const recRows = state.indexes.task3Recommendations.get(studentId) || [];
  const historyRows = state.indexes.task3History.get(studentId) || [];

  if (!task1Rows.length && !featureRows.length && !recRows.length && !historyRows.length) {
    $("#status").className = "status error";
    $("#status").textContent = `No records found for student ${studentId}.`;
    return;
  }

  $("#status").className = "status";
  $("#status").textContent = `Loaded student ${studentId}.`;

  const latestTask1 = [...task1Rows].sort((a, b) => Number(b.week) - Number(a.week))[0];
  const latestCourse = latestTask1 || featureRows[0] || historyRows[0] || {};
  $("#studentSummary").classList.remove("hidden");
  renderMetrics($("#studentSummary"), [
    { label: "Student ID", value: studentId },
    { label: "Current / Latest Module", value: latestCourse.code_module || "Not available" },
    { label: "Presentation", value: latestCourse.code_presentation || "Not available" },
    { label: "Final Result", value: latestCourse.final_result || "Not available" },
  ]);

  $("#task1Badge").textContent = task1Rows.length ? `${task1Rows.length} weekly records` : "No Task 1 rows";
  $("#task1Badge").className = `badge ${task1Rows.length ? "green" : "amber"}`;
  renderChart(task1Rows);
  renderFields($("#task1Latest"), latestTask1, [
    "final_result",
    "week",
    "engagement_score",
    "frequency_score",
    "recency_score",
    "consistency_score",
    "diversity_score",
    "assessment_pattern_score",
    "trend_score",
    "total_clicks",
    "active_days",
    "active_sites",
    "mean_score_to_date",
  ]);
  renderTable($("#task1Table"), [...task1Rows].sort((a, b) => Number(a.week) - Number(b.week)), [
    "code_module",
    "code_presentation",
    "week",
    "engagement_score",
    "total_clicks",
    "active_days",
    "active_sites",
    "activity_diversity",
    "days_since_last_activity",
    "weekly_click_trend_slope",
    "submissions_to_date",
    "mean_score_to_date",
  ]);

  const prediction = predictionRows[0];
  const features = featureRows[0];
  const risk = prediction ? Number(prediction.predicted_risk) : null;
  $("#riskBadge").textContent = prediction
    ? `${prediction.predicted_alert === "1" ? "Alert" : "No alert"} at ${formatValue(prediction.predicted_risk, "risk")}`
    : "Prediction row unavailable";
  $("#riskBadge").className = `badge ${prediction ? riskClass(risk, prediction.predicted_alert) : "amber"}`;
  renderMetrics($("#riskOverview"), [
    { label: "Predicted Risk", value: prediction ? formatValue(prediction.predicted_risk, "risk") : "Not in prediction split" },
    { label: "Alert Threshold", value: prediction ? formatValue(prediction.threshold, "threshold") : "36.0%" },
    { label: "Week 6 Clicks", value: features ? formatValue(features.clicks_to_week6) : "Not available" },
  ]);
  renderFields($("#task2Prediction"), prediction, [
    "code_module",
    "code_presentation",
    "final_result",
    "disengaged",
    "predicted_risk",
    "threshold",
    "predicted_alert",
  ]);
  renderTable($("#task2Features"), featureRows, null);

  $("#recommendationBadge").textContent = recRows.length ? `${recRows.length} recommendations` : "No recommendations";
  $("#recommendationBadge").className = `badge ${recRows.length ? "green" : "amber"}`;
  renderRecommendations(recRows);
  renderTable($("#courseHistory"), historyRows, [
    "code_module",
    "code_presentation",
    "final_result",
    "successful_completion",
    "studied_credits",
    "total_clicks",
    "active_days",
    "activity_diversity",
    "submission_rate",
    "mean_score",
  ]);
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((tab) => tab.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.remove("active"));
      button.classList.add("active");
      $(`#${button.dataset.tab}`).classList.add("active");
    });
  });
}

function setupSearch() {
  $("#loadStudent").addEventListener("click", () => loadStudent($("#studentId").value));
  $("#studentId").addEventListener("keydown", (event) => {
    if (event.key === "Enter") loadStudent($("#studentId").value);
  });
}

function renderSamples() {
  const ids = [
    ...new Set([
      ...state.task3Recommendations.slice(0, 3).map((row) => row.id_student),
      ...state.task2Predictions.slice(0, 3).map((row) => row.id_student),
      ...state.task1.slice(0, 3).map((row) => row.id_student),
    ]),
  ].slice(0, 6);

  $("#sampleIds").innerHTML = ids.map((id) => `<button type="button" data-id="${id}">${id}</button>`).join("");
  $("#sampleIds").querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => loadStudent(button.dataset.id));
  });
  if (ids.length) loadStudent(ids[0]);
}

async function init() {
  setupTabs();
  setupSearch();
  try {
    const [task1, task2Predictions, task2Features, task3Recommendations, task3History] = await Promise.all([
      loadCsv(DATA_FILES.task1),
      loadCsv(DATA_FILES.task2Predictions),
      loadCsv(DATA_FILES.task2Features),
      loadCsv(DATA_FILES.task3Recommendations),
      loadCsv(DATA_FILES.task3History),
    ]);

    Object.assign(state, {
      task1,
      task2Predictions,
      task2Features,
      task3Recommendations,
      task3History,
      indexes: {
        task1: indexByStudent(task1),
        task2Predictions: indexByStudent(task2Predictions),
        task2Features: indexByStudent(task2Features),
        task3Recommendations: indexByStudent(task3Recommendations),
        task3History: indexByStudent(task3History),
      },
      loaded: true,
    });

    $("#status").textContent = `Loaded ${task1.length.toLocaleString()} engagement rows, ${task2Features.length.toLocaleString()} Week 6 risk rows, and ${task3Recommendations.length.toLocaleString()} recommendation rows.`;
    renderSamples();
  } catch (error) {
    $("#status").className = "status error";
    $("#status").textContent = error.message;
  }
}

init();
