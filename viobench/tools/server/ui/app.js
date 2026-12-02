"use strict";
// The web UI on top of the submission API (app.py): plain DOM, no dependencies, nothing loaded from elsewhere.
// Everything the server sends is inserted as text (textContent), never parsed as HTML.

const TOKEN_KEY = "viobench-token";
const REQUEST_TIMEOUT_MS = 30000;
const UPLOAD_STALL_MS = 120000;  // an upload that makes no progress for this long is given up
const POLL_MS = 15000;  // submissions and pause status, including while idle
const MAX_RETRY_MS = 120000;
const DASH = "—";
const STATUS_TEXT = {0: "the server cannot be reached", 413: "the file is too large for the server", 502: "the server is unavailable",
                     503: "the server is unavailable", 504: "the server did not answer in time"};

const $ = (id) => document.getElementById(id);
let token = null;
let config = null;
let pollTimer = null;
let waiting = false;  // a refresh came due while the tab was hidden
let retryMs = POLL_MS;
let generation = 0;  // only the newest list request renders
let session = 0;  // discard details requested before signing out
let uploading = false;
let deletingSubmission = false;
let adminSaving = false;
let evaluationPresets = null;
let settingsInputs = null;
const teamForms = new Map();
let outdatedJobs = 0;
let detailGeneration = 0;
let detailPending = false;
let shown = null;  // {id} of the submission in the details section; results change as jobs finish

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// --- the token: for this tab (sessionStorage) or remembered (localStorage); either may be unavailable ------------

function loadToken() {
  for (const kind of ["sessionStorage", "localStorage"]) {
    try {
      const value = window[kind].getItem(TOKEN_KEY);
      if (value) return value;
    } catch (error) { /* storage disabled */ }
  }
  return null;
}

function forgetToken() {
  for (const kind of ["sessionStorage", "localStorage"]) {
    try {
      window[kind].removeItem(TOKEN_KEY);
    } catch (error) { /* storage disabled */ }
  }
}

function storeToken(value, remember) {
  forgetToken();
  try {
    window[remember ? "localStorage" : "sessionStorage"].setItem(TOKEN_KEY, value);
  } catch (error) { /* storage disabled: signed in until the page is reloaded */ }
}

// --- requests --------------------------------------------------------------------------------------------------

function answer(status, statusText, text) {
  // The JSON body of a successful response, else an ApiError with the server's detail, or with the status when the
  // body is not the API's (a proxy's HTML error page, say).
  let body = null;
  try {
    body = JSON.parse(text);
  } catch (error) { /* not JSON */ }
  if (status >= 200 && status < 300) {
    if (body === null || typeof body !== "object") throw new ApiError(status, "the server sent an unreadable answer");
    return body;
  }
  if (body && typeof body.detail === "string") throw new ApiError(status, body.detail);
  throw new ApiError(status, STATUS_TEXT[status] || `the server answered ${status} ${statusText || ""}`.trim());
}

async function api(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(path, {...options, headers: {Authorization: `Bearer ${token}`, ...options.headers},
                                        cache: "no-store", signal: controller.signal});
    return answer(response.status, response.statusText, await response.text());
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError(0, error.name === "AbortError" ? "the server did not answer in time" : STATUS_TEXT[0]);
  } finally {
    clearTimeout(timer);
  }
}

function upload(file, label, onProgress) {
  // XMLHttpRequest rather than fetch: only it reports upload progress.
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    let lastProgress = Date.now();
    const watchdog = setInterval(() => {
      if (Date.now() - lastProgress > UPLOAD_STALL_MS) request.abort();
    }, 5000);
    const interrupted = () => {
      clearInterval(watchdog);
      reject(new ApiError(0, "the upload was interrupted: check the list below before submitting again"));
    };
    request.upload.onprogress = (event) => {
      lastProgress = Date.now();
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    request.onload = () => {
      clearInterval(watchdog);
      try {
        resolve(answer(request.status, request.statusText, request.responseText));
      } catch (error) {
        reject(error);
      }
    };
    request.onerror = interrupted;
    request.onabort = interrupted;
    request.open("POST", "submissions");
    request.setRequestHeader("Authorization", `Bearer ${token}`);
    const form = new FormData();
    form.append("file", file, file.name);
    form.append("label", label);
    request.send(form);
  });
}

// --- formatting and DOM ----------------------------------------------------------------------------------------

function isNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function decimal(value) {
  if (!isNumber(value)) return DASH;
  return Math.abs(value) >= 1000 ? Math.round(value).toLocaleString() : String(Number(value.toPrecision(3)));
}

function fuel(value) {
  if (!isNumber(value)) return DASH;
  for (const [scale, unit] of [[1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"]]) {
    if (Math.abs(value) >= scale) return `${(value / scale).toFixed(1)} ${unit}`;
  }
  return String(Math.round(value));
}

function time(iso) {
  const date = new Date(iso);
  return iso && !Number.isNaN(date.getTime()) ? date.toLocaleString() : DASH;
}

function size(bytes) {
  if (!isNumber(bytes)) return DASH;
  return bytes < 2 ** 20 ? `${Math.max(1, Math.round(bytes / 1024))} KiB` : `${(bytes / 2 ** 20).toFixed(1)} MiB`;
}

function get(object, ...keys) {
  for (const key of keys) object = object !== null && typeof object === "object" ? object[key] : undefined;
  return object;
}

function episodeHash(hash) {
  // an episode is the sha1 of its archive: its first 12 digits here, all of them on hover
  if (typeof hash !== "string") return DASH;
  const element = node("code", hash.slice(0, 12));
  element.title = hash;
  return element;
}

function progressText(progress) {
  if (!progress) return DASH;
  const counts = [["completed", "completed"], ["failed", "failed"], ["queued", "queued"], ["running", "running"],
                  ["missing", "not scheduled"], ["outdated", "outdated"]];
  return `${progress.finished}/${progress.total} finished` + counts.filter(([key]) => progress[key]).map(([key, label]) => `; ${progress[key]} ${label}`).join("");
}

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined && text !== null) element.textContent = String(text);
  if (className) element.className = className;
  return element;
}

function tableRow(cells, tag = "td") {
  const row = document.createElement("tr");
  for (const cell of cells) {
    const element = document.createElement(tag);
    if (cell instanceof Node) element.append(cell);
    else element.textContent = cell === null || cell === undefined ? "" : String(cell);
    row.append(element);
  }
  return row;
}

function table(headers, rows) {
  const element = document.createElement("table");
  element.createTHead().append(tableRow(headers, "th"));
  const body = element.createTBody();
  for (const cells of rows) body.append(tableRow(cells));
  const wrapper = node("div", null, "scroll");
  wrapper.append(element);
  return wrapper;
}

function notice(message, kind = "error") {
  const element = $("notice");
  element.textContent = message || "";
  element.className = kind;
  element.hidden = !message;
}

// --- signing in and out ----------------------------------------------------------------------------------------

function showSignIn(message, kind = "error") {
  clearTimeout(pollTimer);
  generation++;  // drop answers still on their way
  session++;
  waiting = false;
  retryMs = POLL_MS;
  token = null;
  config = null;
  adminSaving = false;
  deletingSubmission = false;
  evaluationPresets = null;
  settingsInputs = null;
  teamForms.clear();
  outdatedJobs = 0;
  detailGeneration++;
  detailPending = false;
  $("pause-message").value = "";
  $("evaluation-backfill").checked = false;
  $("schedule-hashes").value = "";
  $("submission-baseline").checked = false;
  delete $("submission-baseline").dataset.submission;
  delete $("submission-baseline").dataset.saved;
  shown = null;
  renderList([]);
  for (const id of ["details-title", "details-facts", "details-results", "details-jobs", "details-progress", "details-json", "updated", "rules",
                    "team-name", "evaluation-preset", "evaluation-status", "evaluation-backlog", "evaluation-outdated", "evaluation-summary", "comparison-charts",
                    "settings-fields", "team-allowances"]) $(id).replaceChildren();
  for (const id of ["team", "account", "details", "connection", "pause-controls", "pause-banner", "evaluation-controls", "schedule-form",
                    "settings-controls", "baseline-form"]) $(id).hidden = true;
  $("sign-in").hidden = false;
  notice(message, kind);
  $("token").focus();
}

async function signIn(value, remember) {
  // remember: true/false from the form, null for a token loaded from storage (left where it is)
  token = value.trim();
  const button = $("token-form").querySelector("button");
  button.disabled = true;
  try {
    config = await api("config");
  } catch (error) {
    const tried = token;
    if (error.status === 401) {
      forgetToken();
      showSignIn("Unknown token: check it with your instructors.");
    } else {
      showSignIn(`Cannot sign in: ${error.message}. Try again in a moment.`);
      $("token").value = tried;
    }
    return;
  } finally {
    button.disabled = false;
  }
  if (remember !== null) storeToken(token, remember);
  $("token").value = "";
  $("sign-in").hidden = true;
  $("team").hidden = false;
  $("account").hidden = false;
  $("pause-message").value = config.pause_message || "";
  renderConfiguration(config);
  notice("");
  refresh();
}

function renderConfiguration(next) {
  if (config && config.team_type !== next.team_type) {
    session++;  // discard details requested with the previous permissions
    adminSaving = false;
    shown = null;
    evaluationPresets = null;
    settingsInputs = null;
    teamForms.clear();
    outdatedJobs = 0;
    $("settings-fields").replaceChildren();
    $("team-allowances").replaceChildren();
    detailGeneration++;
    detailPending = false;
    renderList([]);
    $("details").hidden = true;
    $("comparison-charts").replaceChildren();
  } else if (config && (JSON.stringify(config.evaluation_hashes) !== JSON.stringify(next.evaluation_hashes) ||
                        JSON.stringify(config.evaluation) !== JSON.stringify(next.evaluation))) {
    detailGeneration++;
    detailPending = false;
    $("details").hidden = true;
    $("comparison-charts").replaceChildren();
  }
  config = next;
  const admin = config.team_type === "admin";
  $("team-name").textContent = `Signed in as ${config.team_name}`;
  $("upload-section").hidden = admin;
  $("pause-controls").hidden = !admin;
  $("evaluation-controls").hidden = !admin;
  $("settings-controls").hidden = !admin;
  $("schedule-form").hidden = !admin;
  $("download-submission").hidden = !admin;
  $("delete-submission").hidden = !admin;
  $("baseline-form").hidden = !admin;
  $("team-column").hidden = !admin;
  $("account-column").hidden = !admin;
  $("other-key").hidden = !admin;
  $("submissions-title").textContent = admin ? "All submissions" : "Submissions";
  $("evaluation-summary").textContent = `Results and progress use the current set of ${config.evaluation_hashes.length} episode(s).`;
  renderPause();
  renderRules(config);
  if (admin) renderSettings();
}

function renderPause() {
  const message = config.pause_message;
  $("pause-banner").textContent = message ? `Submissions are paused: ${message}` : "";
  $("pause-banner").hidden = !message;
  $("pause-status").textContent = message ? "New submissions are paused." : "Accepting new submissions.";
  $("pause-button").textContent = message ? "Update message" : "Pause submissions";
  renderAdminButtons();
  if (message) $("upload-button").disabled = true;
}

async function setPause(message) {
  if (adminSaving || config.team_type !== "admin") return;
  if (message !== null && !message.trim()) return notice("Enter a message for the teams before pausing submissions.");
  const mine = session;
  adminSaving = true;
  clearTimeout(pollTimer);
  generation++;  // discard config/list responses from before this update
  renderPause();
  try {
    const state = await api("submission-pause", {method: "PUT", headers: {"Content-Type": "application/json"},
                                                 body: JSON.stringify({message: message === null ? null : message.trim()})});
    if (mine !== session) return;
    config.pause_message = state.pause_message;
    notice(state.pause_message ? "Submission pause saved." : "Submissions resumed.", "info");
  } catch (error) {
    if (mine !== session) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    notice(`Cannot update submission access: ${error.message}`);
  } finally {
    if (mine === session) {
      adminSaving = false;
      renderPause();
      refresh();
    }
  }
}

// --- selecting and scheduling evaluations ----------------------------------------------------------------------

function renderAdminButtons() {
  $("pause-button").disabled = adminSaving;
  $("resume-button").disabled = adminSaving || !config.pause_message;
  $("evaluation-save").disabled = adminSaving || !evaluationPresets || !$("evaluation-preset").value;
  $("evaluation-fill").disabled = adminSaving || !evaluationPresets;
  $("evaluation-rerun").disabled = adminSaving || !outdatedJobs;
  $("evaluation-rerun-failed").disabled = adminSaving;
  $("settings-save").disabled = adminSaving;
  $("baseline-save").disabled = adminSaving;
  for (const form of teamForms.values()) form.button.disabled = adminSaving;
  $("schedule-button").disabled = adminSaving;
  for (const button of $("details-jobs").querySelectorAll(".rerun-job")) button.disabled = adminSaving;
}

function renderEvaluations(state) {
  const current = state.presets.find((preset) => JSON.stringify(preset.hashes) === JSON.stringify(state.hashes));
  if (evaluationPresets === null) {
    // This is a local edit form: keep both the options and their hashes until the next sign-in.
    evaluationPresets = state.presets;
    const select = $("evaluation-preset");
    select.replaceChildren();
    if (!current) {
      const custom = node("option", "Custom current set");
      custom.value = "";
      custom.disabled = true;
      select.append(custom);
    }
    for (const preset of evaluationPresets) {
      const option = node("option", `${preset.name} (${preset.hashes.length} episodes)`);
      option.value = preset.name;
      select.append(option);
    }
    select.value = current?.name || "";
  }
  $("evaluation-status").textContent = `Current set: ${current?.name || "custom"}, ${state.hashes.length} episode(s).`;
  $("evaluation-backlog").textContent = `Worker backlog: ${state.queued_jobs} job(s) queued, ${state.running_jobs} running, across all submissions and episodes.`;
  outdatedJobs = state.outdated_jobs;
  $("evaluation-outdated").textContent = `${state.outdated_jobs} finished evaluation(s) are outdated; ${state.outdated_running} running with older settings. ` +
    "Rerun replaces outdated finished jobs for all teams, including baselines. Running jobs are skipped; queued jobs use the settings in effect when they start.";
  renderAdminButtons();
}

async function updateEvaluations(path, method, body, savedSet = false) {
  if (adminSaving || config.team_type !== "admin") return;
  const mine = session;
  adminSaving = true;
  clearTimeout(pollTimer);
  generation++;
  detailGeneration++;  // discard details computed before new evaluations were scheduled
  detailPending = false;
  renderAdminButtons();
  try {
    const result = await api(path, {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    if (mine !== session) return;
    notice(`${savedSet ? "Evaluation set saved. " : ""}${result.scheduled} evaluation(s) scheduled.` +
           (result.skipped_running === undefined ? "" : ` ${result.skipped_running} running job(s) skipped.`), "info");
  } catch (error) {
    if (mine !== session) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    notice(`Cannot update evaluations: ${error.message}`);
  } finally {
    if (mine === session) {
      adminSaving = false;
      renderAdminButtons();
      refresh();
    }
  }
}

function saveEvaluations(event) {
  event.preventDefault();
  const preset = evaluationPresets?.find((entry) => entry.name === $("evaluation-preset").value);
  if (preset) return updateEvaluations("evaluations", "PUT", {hashes: preset.hashes, backfill: $("evaluation-backfill").checked}, true);
}

function scheduleSubmission(event) {
  event.preventDefault();
  if (!shown) return;
  const body = {submission_id: shown.id};
  const hashes = $("schedule-hashes").value.trim();
  if (hashes) body.hashes = hashes.split(/[\s,]+/).filter(Boolean);
  return updateEvaluations("evaluations/schedule", "POST", body);
}

// --- competition settings and team allowances -----------------------------------------------------------------

const SETTINGS_FIELDS = [
  ["daily_quota", "uploads", 0], ["quota_time_zone", "uploads"], ["max_upload_mib", "uploads", 1],
  ["episode_timeout_seconds", "evaluation", 0, "any"],
  ["init_fuel", "limits", 1], ["step_fuel", "limits", 1], ["memory_bytes", "limits", 1],
  ["table_elements", "limits", 1], ["init_wall_seconds", "limits", 0, "any"], ["step_wall_seconds", "limits", 0, "any"],
];

function competitionValues(settings) {
  return {...settings.uploads, episode_timeout_seconds: settings.evaluation.episode_timeout_seconds, ...settings.evaluation.limits};
}

function renderSettings() {
  const values = competitionValues(config);
  if (settingsInputs === null) {
    settingsInputs = {};
    for (const [key, , minimum, step = "1"] of SETTINGS_FIELDS) {
      const unit = key === "memory_bytes" ? " (bytes)" : key.endsWith("_seconds") ? " (seconds)" : key === "max_upload_mib" ? " (MiB)" : "";
      const label = node("label", RULES[key][0] + unit);
      label.htmlFor = `setting-${key}`;
      const input = node("input");
      input.id = label.htmlFor;
      input.type = minimum === undefined ? "text" : "number";
      input.required = true;
      if (minimum !== undefined) {
        input.min = minimum;
        input.step = step;
        if (input.step === "1") input.max = Number.MAX_SAFE_INTEGER;
      }
      input.value = values[key];
      const saved = node("span", "", "hint");
      const wrapper = node("div", null, "setting-value");
      wrapper.append(input, saved);
      $("settings-fields").append(label, wrapper);
      settingsInputs[key] = {input, saved};
    }
  }
  for (const [key] of SETTINGS_FIELDS) settingsInputs[key].saved.textContent = `Saved: ${values[key]}`;
}

function renderTeams(teams) {
  for (const team of teams) {
    let controls = teamForms.get(team.id);
    if (!controls) {
      const card = node("div", null, "allowance-card");
      const heading = node("h3");
      const saved = node("p", "", "hint");
      const form = node("form");
      controls = {heading, saved, button: node("button", "Save allowance")};
      for (const [key, text, type] of [["daily_quota", "Daily override (blank = global)", "number"],
                                      ["unlimited", "Unlimited uploads", "checkbox"], ["extra_uploads", "Extra uploads today", "number"]]) {
        const label = node("label", text);
        label.htmlFor = `team-${team.id}-${key}`;
        const input = node("input");
        input.id = label.htmlFor;
        input.type = type;
        if (type === "checkbox") input.checked = team[key];
        else {
          input.min = 0;
          input.step = 1;
          input.max = Number.MAX_SAFE_INTEGER;
          input.required = key === "extra_uploads";
          input.value = team[key] ?? "";
        }
        form.append(label, input);
        controls[key] = input;
      }
      controls.button.type = "submit";
      controls.button.disabled = adminSaving;
      form.append(controls.button);
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        saveAdministration(`teams/${encodeURIComponent(team.id)}/allowance`, {
          daily_quota: controls.daily_quota.value === "" ? null : Number(controls.daily_quota.value),
          unlimited: controls.unlimited.checked,
          extra_uploads: Number(controls.extra_uploads.value),
        });
      });
      card.append(heading, saved, form);
      $("team-allowances").append(card);
      teamForms.set(team.id, controls);
    }
    controls.heading.textContent = `${team.name} (${team.type})`;
    controls.saved.textContent = `Saved: ${team.daily_quota === null ? "global quota" : "daily override"} (${team.effective_daily_quota}/day), ` +
      `${team.extra_uploads} extra; ${team.used} used, ${team.unlimited ? "unlimited" : team.remaining} remaining on ${team.day}.`;
  }
}

async function saveAdministration(path, body) {
  if (adminSaving || config.team_type !== "admin") return;
  const mine = session;
  adminSaving = true;
  clearTimeout(pollTimer);
  generation++;
  detailGeneration++;
  detailPending = false;
  renderAdminButtons();
  try {
    const result = await api(path, {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    if (mine !== session) return;
    if (path === "config") {
      renderConfiguration(result);
      if (mine !== session) refresh();
    } else renderTeams([result]);
    notice(path === "config" ? "Competition settings saved." : "Team allowance saved.", "info");
  } catch (error) {
    if (mine !== session) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    notice(`Cannot save settings: ${error.message}`);
  } finally {
    if (mine === session) {
      adminSaving = false;
      renderAdminButtons();
      refresh();
    }
  }
}

function saveSettings(event) {
  event.preventDefault();
  const body = {uploads: {}, evaluation: {limits: {}}};
  for (const [key, group, minimum] of SETTINGS_FIELDS) {
    const target = group === "limits" ? body.evaluation.limits : body[group];
    target[key] = minimum === undefined ? settingsInputs[key].input.value.trim() : Number(settingsInputs[key].input.value);
  }
  return saveAdministration("config", body);
}

// --- the list of submissions -----------------------------------------------------------------------------------

function schedule(ms) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(() => {
    if (document.hidden) waiting = true;
    else refresh();
  }, ms);
}

async function refresh() {
  if (token === null || adminSaving || deletingSubmission) return;
  clearTimeout(pollTimer);
  const mine = ++generation;
  let rows, evaluations, comparison, teams;
  try {
    const next = await api("config");
    if (mine !== generation) return;
    renderConfiguration(next);
    [rows, evaluations, comparison, teams] = await Promise.all([api("submissions"), config.team_type === "admin" ? api("evaluations") : null,
                                                              api("comparison"), config.team_type === "admin" ? api("teams") : null]);
    if (!Array.isArray(rows)) throw new ApiError(200, "the server sent an unreadable answer");
  } catch (error) {
    if (mine !== generation) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    const connection = $("connection");
    connection.textContent = `Cannot refresh: ${error.message}. Trying again in ${Math.round(retryMs / 1000)} s.`;
    connection.hidden = false;
    schedule(retryMs);
    retryMs = Math.min(retryMs * 2, MAX_RETRY_MS);
    return;
  }
  if (mine !== generation) return;
  retryMs = POLL_MS;
  $("connection").hidden = true;
  if (evaluations) renderEvaluations(evaluations);
  if (teams) renderTeams(teams);
  renderList(rows);
  renderComparison(comparison);
  $("updated").textContent = `updated ${new Date().toLocaleTimeString()}`;
  if (config.team_type !== "admin") renderUploadState();
  schedule(POLL_MS);
  if (shown && !detailPending) showDetails(shown.id, false);
}

function renderList(rows) {
  // The details row stays attached while the others are rebuilt around it, so polling keeps its focus and input.
  const body = $("submissions").tBodies[0], details = $("details");
  for (const entry of [...body.rows]) if (entry !== details) entry.remove();
  let belowDetails = false;
  for (const row of rows) {
    if (!row || typeof row !== "object") continue;
    const summary = row.summary || {};
    const statusText = row.status === "failed" && row.error ? `failed: ${row.error}` : row.status;
    const status = node("span", statusText + (row.partial && row.summary ? " (partial results)" : "") +
                        (row.outdated ? ` (${row.progress.outdated} outdated)` : ""), `status ${row.outdated ? "outdated" : row.status}`);
    const button = node("button", "Details", "details-toggle");
    button.type = "button";
    button.setAttribute("aria-label", `Details of ${row.label || row.id}`);
    button.setAttribute("aria-controls", "details");
    button.addEventListener("click", () => (shown?.id === row.id ? hideDetails() : showDetails(row.id, false)));
    const episodes = row.progress ? `${row.progress.completed}/${row.progress.total} completed` : DASH;
    const progress = node("span", episodes);
    if (row.progress?.failed) {
      progress.append(node("br"), node("span", `${row.progress.failed} failed`, "status failed"));
    }
    progress.title = progressText(row.progress);
    const label = node("span", row.label || DASH);
    if (row.baseline) {
      const badge = node("span", "Baseline", "baseline-badge");
      badge.title = "Shared baseline for the current comparison";
      label.append(" ", badge);
    }
    if (row.is_best) {
      const badge = node("span", "Best solution", "best-solution-badge");
      badge.title = "This team's largest individual area gain over the baselines";
      label.append(" ", badge);
    }
    const entry = tableRow([time(row.created), ...(config.team_type === "admin" ? [row.team_name || DASH, row.team_type] : []),
                            label, status, decimal(summary.ate_rmse_mean),
                            fuel(summary.fuel_per_frame_max), progress, button]);
    if (row.is_best) entry.className = "best-submission";
    entry.dataset.submission = row.id;
    if (belowDetails) body.append(entry);
    else details.before(entry);
    belowDetails ||= row.id === shown?.id;
  }
  $("empty").hidden = body.rows.length > 1;
  markExpanded();
}

function submissionRow(id) {
  return [...$("submissions").tBodies[0].rows].find((row) => row.dataset.submission === id);
}

function markExpanded() {
  for (const button of $("submissions").querySelectorAll(".details-toggle")) {
    const open = button.closest("tr").dataset.submission === shown?.id;
    button.textContent = open ? "Hide details" : "Details";
    button.setAttribute("aria-expanded", String(open));
  }
}

function hideDetails() {
  if (deletingSubmission || adminSaving) return;
  shown = null;
  detailGeneration++;  // discard a pending refresh of the details
  detailPending = false;
  $("details").hidden = true;
  markExpanded();
}

// --- current-set comparison with baselines ---------------------------------------------------------------------

function svgNode(tag, attributes, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes || {})) element.setAttribute(name, String(value));
  if (text !== undefined) element.textContent = text;
  return element;
}

function logTicks(min, max) {
  const low = Math.log10(min), high = Math.log10(max);
  const stride = Math.max(1, Math.ceil((high - low) / 6));
  const ticks = [min];
  for (let exponent = Math.ceil(low / stride) * stride; exponent < high; exponent += stride) {
    const position = (exponent - low) / (high - low);
    if (position > 0.08 && position < 0.92) ticks.push(10 ** exponent); // leave room for endpoint labels
  }
  return [...ticks, max];
}

function comparisonTooltip(container, chart) {
  const tooltip = node("div", null, "comparison-tooltip");
  tooltip.id = "comparison-tooltip";
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;
  container.append(tooltip);
  let activeMark = null, hideTimer = null;
  const hide = () => {
    clearTimeout(hideTimer);
    if (activeMark) activeMark.removeAttribute("aria-describedby");
    activeMark = null;
    tooltip.hidden = true;
  };
  const leave = () => {
    if (document.activeElement !== activeMark) hideTimer = setTimeout(hide, 150);
  };
  tooltip.addEventListener("pointerenter", () => clearTimeout(hideTimer));
  tooltip.addEventListener("pointerleave", leave);
  return (mark, point, onFrontier, canOpen, isBest) => {
    const show = () => {
      hide();
      activeMark = mark;
      const metrics = node("dl");
      metrics.append(node("dt", "Mean ATE"), node("dd", `${point.ate_rmse_mean} m`),
                     node("dt", "Max fuel/frame"), node("dd", String(point.fuel_per_frame_max)));
      tooltip.replaceChildren(node("strong", point.label || point.id),
        node("div", `${point.team_name}${point.own ? " · Your submission" : ""}${point.is_baseline ? " · Baseline" : ""}${isBest ? " · Best solution" : ""}${onFrontier ? " · Scoring frontier" : ""}`, "hint"), metrics);
      if (canOpen) tooltip.append(node("div", "Click the point or press Enter for details.", "hint"));
      mark.setAttribute("aria-describedby", tooltip.id);
      tooltip.hidden = false;
      const bounds = container.getBoundingClientRect(), plot = chart.getBoundingClientRect();
      const target = mark.getBoundingClientRect(), card = tooltip.getBoundingClientRect();
      const gap = 8;
      // Prefer above/right of the point; flip at the edges and stay in the viewport.
      let left = target.right + gap;
      if (left + card.width > plot.right) left = target.left - card.width - gap;
      left = Math.max(plot.left, Math.min(left, plot.right - card.width));
      let top = target.top - card.height - gap;
      if (top < Math.max(gap, plot.top)) top = target.bottom + gap;
      top = Math.max(gap, Math.min(top, window.innerHeight - card.height - gap));
      tooltip.style.left = `${left - bounds.left}px`;
      tooltip.style.top = `${top - bounds.top}px`;
    };
    mark.addEventListener("pointerenter", show);
    mark.addEventListener("pointerleave", leave);
    mark.addEventListener("focus", show);
    mark.addEventListener("blur", hide);
  };
}

function renderComparison(comparison) {
  const container = $("comparison-charts");
  const key = JSON.stringify([comparison, config.team_type, config.evaluation_hashes]);
  // Polling unchanged data must not interrupt hovering or keyboard focus.
  if (container.childElementCount && container.dataset.comparison === key) return;
  container.dataset.comparison = key;
  container.replaceChildren();
  if (JSON.stringify(comparison.evaluation_hashes) !== JSON.stringify(config.evaluation_hashes)) {
    container.append(node("p", "The evaluation set changed. Comparison will update on the next refresh.", "hint"));
    return;
  }
  const points = comparison.points.filter((point) => isNumber(point.fuel_per_frame_max) && point.fuel_per_frame_max >= 0 &&
                                                  isNumber(point.ate_rmse_mean) && point.ate_rmse_mean >= 0);
  if (!points.length) {
    container.append(node("p", "No comparable results for the current set yet.", "hint"));
    return;
  }
  const fuelFloor = comparison.fuel_floor, errorFloor = comparison.error_floor, maxX = comparison.fuel_reference;
  const visiblePoints = points.filter((point) => point.fuel_per_frame_max <= maxX);
  // Zoom the display to one decade below the data, without changing the scoring reference.
  const minX = visiblePoints.length ? Math.max(fuelFloor, Math.min(...visiblePoints.map((point) => point.fuel_per_frame_max)) / 10) : fuelFloor;
  const minY = visiblePoints.length ? Math.max(errorFloor, Math.min(...visiblePoints.map((point) => point.ate_rmse_mean)) / 10) : errorFloor;
  const maxY = Math.max(errorFloor * 1.2, comparison.error_reference || 0, ...visiblePoints.map((point) => point.ate_rmse_mean * 1.1));
  const x = (used) => 76 + Math.log(Math.max(fuelFloor, used) / minX) / Math.log(maxX / minX) * 580;
  const y = (error) => 280 - Math.log(Math.max(errorFloor, error) / minY) / Math.log(maxY / minY) * 256;
  const frontierIds = new Set(comparison.best_frontier);
  const baselineIds = new Set(comparison.baseline_frontier);
  const best = points.find((point) => point.id === comparison.best_submission_id);
  // The envelope begins at its ceiling and drops only when a submission improves it.
  // Include the final horizontal segment through the fixed fuel reference.
  const steps = (ids, ceiling) => {
    const coordinates = [[minX, ceiling]];
    const ordered = visiblePoints.filter((point) => ids.has(point.id))
      .map((point) => [Math.max(fuelFloor, point.fuel_per_frame_max), Math.max(errorFloor, point.ate_rmse_mean)])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    for (const [used, error] of ordered) {
      if (error >= ceiling) continue;
      coordinates.push([used, ceiling], [used, error]);
      ceiling = error;
    }
    coordinates.push([maxX, ceiling]);
    return coordinates;
  };
  const svgPoints = (coordinates) => coordinates.map(([used, error]) => `${x(used)},${y(error)}`).join(" ");
  const chart = svgNode("svg", {viewBox: "0 0 680 340", class: "comparison-chart", role: "group",
                                "aria-label": "Current set: mean unaligned ATE versus maximum fuel per frame, both on logarithmic scales. Lower is better."});
  const attachTooltip = comparisonTooltip(container, chart);
  for (const tick of logTicks(minX, maxX)) {
    const px = x(tick);
    chart.append(svgNode("line", {x1: px, y1: 24, x2: px, y2: 280, class: "comparison-grid"}),
                 svgNode("text", {x: px, y: 300, "text-anchor": "middle"}, fuel(tick)));
  }
  for (const tick of logTicks(minY, maxY)) {
    const py = y(tick);
    chart.append(svgNode("line", {x1: 76, y1: py, x2: 656, y2: py, class: "comparison-grid"}),
                 svgNode("text", {x: 65, y: py + 4, "text-anchor": "end"}, decimal(tick)));
  }
  chart.append(svgNode("text", {x: 366, y: 330, "text-anchor": "middle"}, "Maximum fuel/frame (log scale)"),
               svgNode("text", {x: 18, y: 152, transform: "rotate(-90 18 152)", "text-anchor": "middle"}, "Mean ATE (m, log scale)"));
  if (comparison.claimed_area > 0) {
    const boundary = steps(baselineIds, comparison.error_reference)
      .concat(steps(frontierIds, comparison.error_reference).reverse());
    chart.append(svgNode("polygon", {points: svgPoints(boundary), class: "comparison-area"}));
  }
  for (const [ids, className] of [[frontierIds, "comparison-frontier"], [baselineIds, "comparison-frontier baseline"]]) {
    if (visiblePoints.some((point) => ids.has(point.id))) {
      chart.append(svgNode("polyline", {points: svgPoints(steps(ids, comparison.error_reference ?? maxY)), class: className}));
    }
  }
  const layers = {other: [], baseline: [], own: []};
  for (const point of points) {
    const name = point.label || point.id;
    const onFrontier = frontierIds.has(point.id);
    const isBest = point.id === comparison.best_submission_id;
    const description = `${point.team_name}: ${name}; maximum fuel/frame ${point.fuel_per_frame_max}; mean unaligned ATE ${point.ate_rmse_mean} m${point.is_baseline ? "; baseline" : ""}${isBest ? "; best solution" : ""}${onFrontier ? "; on scoring frontier" : ""}`;
    const canOpen = point.own || config.team_type === "admin";
    const layer = point.own ? "own" : point.is_baseline ? "baseline" : "other";
    const mark = svgNode("g", {class: `comparison-point ${layer}${onFrontier ? " frontier" : ""}`,
                               role: canOpen ? "button" : "img", tabindex: 0, "aria-label": description});
    const px = x(point.fuel_per_frame_max), py = y(point.ate_rmse_mean);
    mark.append(svgNode("circle", {cx: px, cy: py, r: 12, class: "comparison-hit"}), point.is_baseline ?
                svgNode("rect", {x: px - 5, y: py - 5, width: 10, height: 10}) : point.own ?
                svgNode("circle", {cx: px, cy: py, r: 5}) :
                svgNode("polygon", {points: `${px},${py - 6} ${px + 6},${py} ${px},${py + 6} ${px - 6},${py}`}));
    attachTooltip(mark, point, onFrontier, canOpen, isBest);
    if (canOpen) {
      mark.addEventListener("click", () => showDetails(point.id, true));
      mark.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          showDetails(point.id, true);
        }
      });
    }
    if (point.fuel_per_frame_max <= maxX) layers[layer].push(mark);
  }
  // SVG paints in document order: other teams' points stay below baselines, own submissions above everything.
  chart.append(...layers.other, ...layers.baseline, ...layers.own);
  container.append(chart);
  if (comparison.claimed_area === null) {
    container.append(node("p", "Claimed area is unavailable until baseline results are available for the current set.", "hint"));
  } else {
    const fraction = comparison.claimed_area / (Math.log(maxX / fuelFloor) * Math.log(comparison.error_reference / errorFloor));
    const winner = best ? `Best solution: “${best.label || best.id}”. ` : "No eligible submission of your own. ";
    container.append(node("p", winner + `Claimed area: ${decimal(fraction * 100)}% of the log–log reference rectangle. ` +
      `Scoring reference: ${fuel(fuelFloor)}–${fuel(maxX)} fuel/frame and ${decimal(errorFloor)}–${decimal(comparison.error_reference)} m mean unaligned ATE.`, "hint"));
  }
  if (points.some((point) => point.fuel_per_frame_max > maxX)) {
    container.append(node("p", "Submissions beyond the fuel axis are outside the plot's scoring reference.", "hint"));
  }
}

// --- submitting ------------------------------------------------------------------------------------------------

function renderUploadState() {
  $("upload-button").disabled = uploading || Boolean(config.pause_message);
  const hint = $("upload-hint");
  const allowance = config.allowance;
  hint.textContent = `${allowance.used} used; ${allowance.unlimited ? "unlimited uploads" : `${allowance.remaining} remaining`} on ${allowance.day} ` +
    `(${config.uploads.quota_time_zone}). Daily allowance: ${allowance.daily_quota} + ${allowance.extra_uploads} extra; ` +
    `up to ${config.uploads.max_upload_mib} MiB per upload.`;
  hint.hidden = false;
}

async function submit(event) {
  event.preventDefault();
  if (config.pause_message) return notice(config.pause_message);
  const file = $("file").files[0];
  if (!file) return;
  const limit = config.uploads.max_upload_mib;
  if (isNumber(limit) && file.size > limit * 2 ** 20) return notice(`${file.name} is ${size(file.size)}; the limit is ${limit} MiB.`);
  if (file.size === 0) return notice(`${file.name} is empty.`);
  uploading = true;
  $("upload-button").disabled = true;
  const progress = $("upload-progress");
  progress.value = 0;
  progress.hidden = false;
  notice(`Uploading ${file.name} (${size(file.size)}) …`, "info");
  try {
    const submission = await upload(file, $("label").value.trim(), (fraction) => { progress.value = fraction; });
    notice(`Submitted ${file.name}: it is ${submission.status || "queued"}.`, "info");
    $("upload-form").reset();
  } catch (error) {
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    notice(error.status === 0 ? `${error.message}.` : `Not submitted: ${error.message}`);
  } finally {
    uploading = false;
    progress.hidden = true;
    if (token !== null) refresh();
  }
}

// --- one submission --------------------------------------------------------------------------------------------

const SUMMARY_COLUMNS = [
  ["Episodes", (s) => (isNumber(s.episodes) ? `${s.completed}/${s.episodes}` : DASH)],
  ["Mean ATE (m)", (s) => decimal(s.ate_rmse_mean)],
  ["Mean Sim(3) ATE (m)", (s) => decimal(s.sim3_ate_rmse_mean)],
  ["RPE (rad)", (s) => decimal(s.rpe_rotation_rmse_median)],
  ["Median ATE (m)", (s) => decimal(s.ate_rmse_median)],
  ["Velocity (m/s)", (s) => decimal(s.velocity_rmse_median)],
  ["Max fuel/frame", (s) => fuel(s.fuel_per_frame_max)],
  ["Fuel/frame p95", (s) => fuel(s.fuel_per_frame_p95)],
  ["Wall/frame (ms)", (s) => decimal(s.wall_per_frame_median_ms)],
];
const EPISODE_COLUMNS = [
  ["Episode", (e) => episodeHash(e.hash)],
  ["Frames", (e) => e.frames],
  ["Completed", (e) => (e.completed === true ? "yes" : e.completed === false ? "no" : DASH)],
  ["Filled frames", (e) => get(e, "metrics", "filled_frames") ?? DASH],
  ["ATE (m)", (e) => decimal(get(e, "metrics", "ate_rmse"))],
  ["Sim(3) ATE (m)", (e) => decimal(get(e, "metrics", "sim3_ate_rmse"))],
  ["RPE (rad)", (e) => decimal(get(e, "metrics", "rpe_rotation_rmse"))],
  ["Drift/m", (e) => decimal(get(e, "metrics", "drift_per_metre"))],
  ["Max fuel/frame", (e) => fuel(e.fuel_per_frame_max)],
  ["Fuel/frame p95", (e) => fuel(e.fuel_per_frame_p95)],
];

async function showDetails(id, scroll) {
  if (deletingSubmission || adminSaving) return;
  const mine = session;
  const request = ++detailGeneration;
  detailPending = true;
  try {
    const submission = await api(`submissions/${encodeURIComponent(id)}`);
    if (mine !== session || request !== detailGeneration || token === null) return;
    if (shown?.id !== id) $("schedule-hashes").value = "";
    shown = {id};
    renderDetails(submission);
    const entry = submissionRow(id);
    if (entry) {
      $("details-cell").colSpan = entry.cells.length;
      const moved = entry.nextElementSibling !== $("details");
      if (moved) entry.after($("details"));
      // Collapsing details above the row moves it up: keep it in view.
      if (scroll || moved) entry.scrollIntoView({block: scroll ? "start" : "nearest"});
    }
    markExpanded();
  } catch (error) {
    if (mine !== session || request !== detailGeneration) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    if (error.status === 404 && shown?.id === id) {
      shown = null;
      $("details").hidden = true;
      markExpanded();
    }
    notice(`Cannot show the submission: ${error.message}`);
  } finally {
    if (request === detailGeneration) detailPending = false;
  }
}

async function saveBaseline(event) {
  event.preventDefault();
  if (adminSaving || deletingSubmission || config?.team_type !== "admin" || !shown) return;
  const mine = session;
  adminSaving = true;
  clearTimeout(pollTimer);
  generation++;
  detailGeneration++;
  detailPending = false;
  renderAdminButtons();
  try {
    const result = await api(`submissions/${encodeURIComponent(shown.id)}/baseline`, {method: "PUT",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify({baseline: $("submission-baseline").checked})});
    if (mine !== session) return;
    renderDetails(result);
    notice(result.baseline ? "Submission selected as a shared baseline." : "Submission removed from shared baselines.", "info");
  } catch (error) {
    if (mine !== session) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    notice(`Cannot save baseline selection: ${error.message}`);
  } finally {
    if (mine === session) {
      adminSaving = false;
      renderAdminButtons();
      refresh();
    }
  }
}

async function deleteSubmission(submission) {
  if (deletingSubmission || adminSaving || config?.team_type !== "admin") return;
  if (!window.confirm(`Permanently delete “${submission.label || submission.id}”? This removes the upload, all evaluation jobs and results, and its points from everyone's comparisons.`)) return;
  const mine = session;
  deletingSubmission = true;
  clearTimeout(pollTimer);
  generation++; // discard list/comparison responses from before deletion
  detailGeneration++;
  detailPending = false;
  $("delete-submission").disabled = true;
  try {
    await api(`submissions/${encodeURIComponent(submission.id)}`, {method: "DELETE"});
    if (mine !== session) return;
    shown = null;
    $("details").hidden = true;
    notice("Submission deleted.", "info");
  } catch (error) {
    if (mine !== session) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    if (error.status === 0 || error.status === 404 || error.status >= 500) {
      shown = null; // deletion may have committed even if cleanup or the response failed
      $("details").hidden = true;
    }
    notice(`Delete request failed: ${error.message}`);
  } finally {
    if (mine === session) {
      deletingSubmission = false;
      $("delete-submission").disabled = false;
      refresh();
    }
  }
}

async function downloadSubmission(submission) {
  // A link cannot send the token: fetch the file and hand the browser a local copy.
  const mine = session;
  let file;
  try {
    const response = await fetch(`submissions/${encodeURIComponent(submission.id)}/file`,
                                 {headers: {Authorization: `Bearer ${token}`}, cache: "no-store"});
    if (!response.ok) answer(response.status, response.statusText, await response.text());
    file = await response.blob();
  } catch (error) {
    if (mine !== session) return;
    if (error.status === 401) return showSignIn("The token is no longer valid.");
    return notice(`Cannot download the submission: ${error instanceof ApiError ? error.message : STATUS_TEXT[0]}`);
  }
  if (mine !== session) return;
  const link = node("a");
  link.href = URL.createObjectURL(file);
  link.download = `${submission.id}.wasm`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 40000);
}

function renderDetails(submission) {
  $("details-title").textContent = submission.label || submission.id || "Submission";
  const admin = config.team_type === "admin";
  const running = submission.jobs.some((job) => job.status === "running");
  $("download-submission").hidden = !admin;
  $("download-submission").onclick = () => downloadSubmission(submission);
  $("delete-submission").hidden = !admin;
  $("delete-submission").disabled = deletingSubmission || adminSaving || running;
  $("delete-submission").onclick = () => deleteSubmission(submission);
  $("delete-hint").hidden = !admin || !running;
  $("baseline-form").hidden = !admin;
  const checkbox = $("submission-baseline");
  if (checkbox.dataset.submission !== submission.id || checkbox.checked === (checkbox.dataset.saved === "true")) {
    checkbox.checked = Boolean(submission.baseline);
  }
  checkbox.dataset.submission = submission.id;
  checkbox.dataset.saved = String(Boolean(submission.baseline));
  const facts = $("details-facts");
  facts.replaceChildren();
  const account = config.team_type === "admin" ? [["Team", submission.team_name], ["Account", submission.team_type]] : [];
  for (const [label, value] of [["Id", submission.id], ...account,
                                ["Baseline", submission.baseline ? "yes" : "no"],
                                ["File", `${submission.filename || DASH} (${size(submission.bytes)})`],
                                ["SHA-256", submission.sha256], ["Status", submission.status], ["Error", submission.error],
                                ["Submitted", time(submission.created)]]) {
    if (value !== null && value !== undefined) facts.append(node("dt", label), node("dd", value));
  }
  const results = $("details-results");
  results.replaceChildren();
  $("details-progress").textContent = `Current set: ${progressText(submission.progress)}.`;
  $("schedule-form").hidden = config.team_type !== "admin";
  if (get(submission, "results", "outdated")) {
    results.append(node("p", "Outdated results: some selected evaluations used different settings. These metrics remain visible but are excluded from comparison until rerun.", "outdated"));
  }
  if (get(submission, "results", "partial")) {
    results.append(node("p", "Partial results for the current set. Summary numbers will update as more episodes finish.", "hint"));
  }
  const summary = get(submission, "results", "summary");
  if (summary && typeof summary === "object") {
    results.append(node("h3", "Current-set summary"),
                   node("p", "Scoring uses mean unaligned ATE. Sim(3)-aligned ATE and median ATE are diagnostics.", "hint"),
                   table(SUMMARY_COLUMNS.map(([title]) => title), [SUMMARY_COLUMNS.map(([, format]) => format(summary))]));
  }
  const episodes = get(submission, "results", "episodes");
  if (Array.isArray(episodes) && episodes.length) {
    results.append(node("h3", "Current-set results"), table(EPISODE_COLUMNS.map(([title]) => title),
                                                 episodes.map((episode) => EPISODE_COLUMNS.map(([, format]) => format(episode || {})))));
  }
  const jobs = $("details-jobs");
  jobs.replaceChildren();
  const headers = ["Episode", "Status", "Current set", "ATE (m)", "Max fuel/frame", "Error"];
  if (admin) headers.push("Actions");
  jobs.append(table(headers, submission.jobs.map((job) => {
    const cells = [episodeHash(job.episode_hash), node("span", job.status + (job.outdated ? " (outdated settings)" : ""), `status ${job.outdated ? "outdated" : job.status}`),
                   job.selected ? "yes" : "no",
                   decimal(get(job, "result", "metrics", "ate_rmse")), fuel(get(job, "result", "fuel_per_frame_max")), job.error || DASH];
    if (admin) {
      let action = DASH;
      if (job.status === "done" || job.status === "failed") {
        action = node("button", "Rerun", "rerun-job");
        action.type = "button";
        action.disabled = adminSaving;
        action.title = "Rerun this evaluation using current settings";
        action.addEventListener("click", () => updateEvaluations(`evaluations/jobs/${job.id}/rerun`, "POST", {}));
      }
      cells.push(action);
    }
    return cells;
  })));
  $("details-json").textContent = JSON.stringify(submission, null, 2);
  $("details").hidden = false;
}

// --- the rules (GET /config) -----------------------------------------------------------------------------------

const RULES = {
  daily_quota: ["Submissions per day", String],
  quota_time_zone: ["A day starts at midnight in", String],
  max_upload_mib: ["Largest upload", (v) => `${v} MiB`],
  episode_timeout_seconds: ["Time per episode", (v) => `${decimal(v / 60)} min`],
  init_fuel: ["Fuel for init", fuel],
  step_fuel: ["Fuel per step", fuel],
  memory_bytes: ["Memory", (v) => `${decimal(v / 2 ** 30)} GiB`],
  table_elements: ["Table elements", (v) => v.toLocaleString()],
  init_wall_seconds: ["Wall-clock time for init", (v) => `${v} s`],
  step_wall_seconds: ["Wall-clock time per step", (v) => `${v} s`],
};

function renderRules(rules) {
  const list = $("rules");
  list.replaceChildren();
  for (const [key, value] of Object.entries(competitionValues(rules))) {
    const [label, format] = RULES[key] || [key, String];
    list.append(node("dt", label), node("dd", isNumber(value) ? format(value) : String(value)));
  }
}

// --- start -----------------------------------------------------------------------------------------------------

window.addEventListener("error", () => notice("Something went wrong on this page: reloading it should help."));
window.addEventListener("unhandledrejection", () => notice("Something went wrong on this page: reloading it should help."));
document.addEventListener("keydown", (event) => {
  const tooltip = $("comparison-tooltip");
  if (event.key === "Escape" && tooltip && !tooltip.hidden) {
    tooltip.hidden = true;
    $("comparison-charts").querySelector("[aria-describedby]")?.removeAttribute("aria-describedby");
  }
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && waiting && token !== null) {
    waiting = false;
    refresh();
  }
});
$("token-form").addEventListener("submit", (event) => {
  event.preventDefault();
  signIn($("token").value, $("remember").checked);
});
$("upload-form").addEventListener("submit", submit);
$("pause-form").addEventListener("submit", (event) => {
  event.preventDefault();
  setPause($("pause-message").value);
});
$("resume-button").addEventListener("click", () => setPause(null));
$("evaluation-form").addEventListener("submit", saveEvaluations);
$("evaluation-fill").addEventListener("click", () => updateEvaluations("evaluations/schedule", "POST", {}));
$("evaluation-rerun").addEventListener("click", () => updateEvaluations("evaluations/rerun-outdated", "POST", {}));
$("evaluation-rerun-failed").addEventListener("click", () => updateEvaluations("evaluations/rerun-failed", "POST", {}));
$("evaluation-preset").addEventListener("change", renderAdminButtons);
$("settings-form").addEventListener("submit", saveSettings);
$("baseline-form").addEventListener("submit", saveBaseline);
$("schedule-form").addEventListener("submit", scheduleSubmission);
$("refresh").addEventListener("click", () => {
  retryMs = POLL_MS;
  refresh();
});
$("sign-out").addEventListener("click", () => {
  forgetToken();
  showSignIn("Signed out.", "info");
});

const stored = loadToken();
if (stored) signIn(stored, null);
else showSignIn("");
