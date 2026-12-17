"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="studio-token"]').content;
let project = null,
  activeId = null,
  dirty = false,
  previewEnd = null,
  boundaryReview = null,
  previewFrame = null,
  activeJobs = [],
  lastJobs = new Map(),
  transcriptLimit = 120;
let diagnosticBusy = false;
let playbackMode = null, playbackLabel = "", playbackGeneration = 0;
let refreshBusy = false,
  saving = false,
  operationBusy = false,
  editGeneration = 0,
  navigationGeneration = 0,
  workspaceGeneration = 0,
  loadingProject = null;
let projectsSnapshot = [], removeTarget = null, removing = false;
let trimEdge = "start", trimViewport = null;
let repairingCutId = null, displayedClipId = null, noticeTimer = null;
let collectionView = "all";
const MAX_CLIP_SECONDS = 900;
const collectionButtons = {all: "showAllClips", short: "showShortPosts", passages: "showPassages"};
const pendingJobs = new Map();
const textFailureLabels = {
  single_point: "more than one issue", context: "missing context",
  complete_start: "incomplete opening", complete_end: "incomplete ending",
  faithful: "source mismatch", low_usefulness: "low usefulness",
  opening_quote: "opening text mismatch", closing_quote: "ending text mismatch",
  row_coverage: "incomplete source coverage", language: "invalid review language",
  invalid_response: "invalid model response", model_rejected: "model declined the passage",
  source_boundary: "source boundary conflict",
};
const correctiveFailureLabels = {
  confirmed_rejection: "model upheld its rejection",
  source_evidence: "literal source evidence failed",
  cut_checks: "corrected cut failed the required checks",
  invalid_response: "invalid corrective response",
};
const evidenceFailureLabels = {
  evidence_count: "missing setup/answer evidence",
  evidence_role: "invalid source evidence role",
  quote_length: "invalid source quote length",
  quote_not_in_cut: "quoted words absent from the cut",
  evidence_roles: "setup or answer quote missing",
  evidence_order: "setup and answer quotes overlap or are reversed",
  evidence_locator: "invalid source evidence positions",
};
const evidenceChoiceFailureLabels = {
  ...evidenceFailureLabels,
  invalid_response: "invalid excerpt response", language: "invalid excerpt reason language",
  model_declined: "model declined source support", evidence_choice: "invalid excerpt choice",
  prior_decision: "prior rejection retained",
};
const audioCheckLabels = {
  speech_detector_unavailable: "speech detector unavailable",
  speech_detector_failed: "speech detector error", speech_inspection_failed: "speech inspection error",
  unsupported_channels: "unsupported channel count", audio_decode_failed: "audio decoding error",
  invalid_audio_samples: "invalid audio samples", audio_timeout: "audio inspection timeout",
  no_edge_audio_activity: "no audible activity on the selected side of the cut",
  alignment_model_unavailable: "Arabic alignment model unavailable",
  alignment_low_confidence: "words did not match audio reliably",
  alignment_text_unsupported: "unsupported text at an audio edge",
  alignment_window_limit: "edge alignment window too large",
  alignment_failed: "Arabic alignment error",
};
const audioFailureLabels = {
  opening: "opening only", ending: "ending only", both: "both edges",
  length: "length after audio adjustment", timeout: "inspection timeout", inspection_failed: "inspection error",
  caption_source: "caption words do not match the reviewed passage",
};
const alignmentFailureLabels = {
  source_path: "no source alignment path", source_characters: "source letters not covered",
  speech_absent: "no audible edge speech", source_reading: "no readable speech channel",
  text_match: "source words or neighbours did not match", clock_drift: "source clock too far from speech",
  boundary_letters: "boundary letters not verified", neighbour_letters: "neighbour letters not verified",
  boundary_word_match: "boundary word did not match the independent reading",
  word_divider: "between-word join not verified", recording_tail: "recording may end inside a word",
  trailing_join: "final trailing join not verified", neighbour_missing: "neighbouring source speech missing",
};
const speechFailureLabels = {
  word_join_clock: "continuous-speech word clocks disagreed",
  word_join_neighbour: "continuous-speech outside words were inconsistent or weak",
  word_join_confidence: "continuous-speech words need stronger independent readings",
  word_join_cropped_phrase: "complete words did not survive the continuous-speech cut",
  word_join_measurement: "no waveform candidate fit the continuous-speech word clocks",
  word_join_proof: "incomplete continuous-speech proof",
  model_unavailable: "cached speech model unavailable", invalid_numbers: "invalid speech-model numbers",
  decode: "audio decoding failed", samples: "invalid audio samples", window: "unsupported reading window",
  silence: "no audible edge speech", word_times: "overlapping word times", phrase: "edge phrase did not match",
  neighbour: "readings disagreed about the neighbouring word", clock: "readings disagreed about the boundary clock",
  gap: "word times left no room for a quiet join", quiet: "no measured quiet join", short_phrase: "too little edge speech",
  proof: "incomplete speech proof", source: "speech proof did not cover the source", length: "length after speech adjustment",
  timeout: "speech check timed out", reading_failed: "speech reading failed",
  cut_context: "too little complete speech around a quiet cut",
  cut_phrase: "speech did not survive the quiet cut", cut_ambiguous: "more than one quiet cut matched",
  confidence: "matching edge words need a stronger reading",
};
function speechObservation(raw) {
  if (!raw || raw.version !== 1 || typeof raw.opening !== "boolean" ||
      !Number.isFinite(raw.source_clock) || raw.source_clock < 0 || raw.source_clock > 1e8 ||
      !Array.isArray(raw.expected) || raw.expected.length < 3 || raw.expected.length > 4 ||
      raw.expected.some(w => typeof w !== "string" || !w.trim() || w.length > 100) ||
      !Array.isArray(raw.readings)) return null;
  const result = {version:1, opening:raw.opening, source_clock:raw.source_clock,
    expected:[...raw.expected], readings:[]};
  for (const r of raw.readings.slice(0,16)) {
    if (!r || !["context","left","right"].includes(r.kind) ||
        !Number.isFinite(r.window_start) || !Number.isFinite(r.window_end) ||
        r.window_start < 0 || r.window_end <= r.window_start || r.window_end > 1e8 ||
        r.window_end-r.window_start > 30.002 || !Array.isArray(r.words)) continue;
    const words = r.words.slice(0,32).filter(w => w && typeof w.text === "string" && w.text.length <= 100 &&
      ["start","end","probability","avg_logprob","no_speech_prob"].every(k=>Number.isFinite(w[k])) &&
      w.start >= r.window_start && w.end >= w.start && w.end <= r.window_end+.002 &&
      w.probability >= 0 && w.probability <= 1 && w.avg_logprob >= -100 && w.avg_logprob <= 0 &&
      w.no_speech_prob >= 0 && w.no_speech_prob <= 1).map(w => Object.fromEntries(
        ["text","start","end","probability","avg_logprob","no_speech_prob"].map(k=>[k,w[k]])));
    const reading = {kind:r.kind,window_start:r.window_start,window_end:r.window_end,words};
    if (r.words_limited===true || r.words.length>32) reading.words_limited=true;
    result.readings.push(reading);
  }
  if (raw.readings_limited===true || raw.readings.length>16) result.readings_limited=true;
  if (Array.isArray(raw.quiet_candidates)) result.quiet_candidates = raw.quiet_candidates.slice(0,3)
    .filter(p=>Array.isArray(p) && p.length===2 && p.every(Number.isFinite) &&
      p[0]>=Math.max(0,raw.source_clock-4) && p[0]<p[1] && p[1]<=raw.source_clock+4).map(p=>[...p]);
  if (["gap","no_gap","detector_failed"].includes(raw.pause_status)) result.pause_status = raw.pause_status;
  if (["verified","rejected"].includes(raw.word_join_status)) result.word_join_status = raw.word_join_status;
  if (["single_disagreement","join_confidence","join_neighbour","join_clock"].includes(raw.context_retry)) result.context_retry = raw.context_retry;
  if (raw.phrase_policy === "nearest_sufficient_v1") result.phrase_policy = raw.phrase_policy;
  if (Array.isArray(raw.context_pair) && raw.context_pair.length === 2 &&
      raw.context_pair.every(Number.isInteger) && 0 <= raw.context_pair[0] &&
      raw.context_pair[0] < raw.context_pair[1] && raw.context_pair[1] <= 2) result.context_pair = [...raw.context_pair];
  if (["clock","neighbour","confidence","cropped_phrase","measurement","proof"].includes(raw.word_join_check))
    result.word_join_check = raw.word_join_check;
  if ([7,8,9].includes(raw.word_join_candidate_version)) result.word_join_candidate_version = raw.word_join_candidate_version;
  if (Array.isArray(raw.word_join_search)) result.word_join_search = raw.word_join_search.slice(0,3).filter(r =>
    r && Number.isFinite(r.cut) && r.cut>=Math.max(0,raw.source_clock-.4) && r.cut<=raw.source_clock+.4 &&
    ["verified","cropped_phrase","confidence","clock"].includes(r.check)).map(r => ({cut:r.cut,check:r.check}));
  if (raw.pause_detector === "silero-v6-two-contexts-v1") result.pause_detector = raw.pause_detector;
  if (Array.isArray(raw.pause_candidates)) result.pause_candidates = raw.pause_candidates.slice(0,3)
    .filter(p=>Array.isArray(p) && p.length===2 && p.every(Number.isFinite) &&
      p[0]>=Math.max(0,raw.source_clock-4) && p[0]<p[1] && p[1]<=raw.source_clock+4).map(p=>[...p]);
  return result;
}
function storedText(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function storedJSON(key, fallback) {
  try { return JSON.parse(storedText(key)) ?? fallback; } catch { return fallback; }
}
function storeText(key, value) {
  try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch {}
}
function storeJSON(key, value) { storeText(key, JSON.stringify(value)); }
const savedMessages = storedJSON("acs-hidden-messages", {});
const hiddenJobs = new Set(Array.isArray(savedMessages.jobs) ? savedMessages.jobs : []);
const hiddenWarnings = new Set(Array.isArray(savedMessages.warnings) ? savedMessages.warnings : []);
let jobsSnapshot = [];
let processingConnection = "connecting", displayedProcessingJob = null, cancellingProcessingJob = null;
function rememberMessages() {
  storeJSON("acs-hidden-messages", {jobs: [...hiddenJobs].slice(-1000), warnings: [...hiddenWarnings].slice(-1000)});
}
function warningIdentity(message) {
  return `${project.id}:${project.selection_warning_run || "previous"}:${message}`;
}
function drawWarnings() {
  const warnings = (project.warnings || []).filter(w => !hiddenWarnings.has(warningIdentity(w)));
  $("warnings").hidden = !warnings.length;
  $("warnings").textContent = warnings.join("\n");
  $("dismissWarnings").hidden = !warnings.length;
  $("warningPanel").hidden = !warnings.length;
  $("warningSummary").textContent = `${warnings.length} message${warnings.length===1 ? "" : "s"}`;
}
const captionFields = {
  captionPosition: ["caption_position", 2], captionFont: ["font", "Tahoma"],
  fontSize: ["font_size", 56], captionMargin: ["margin", 210],
  captionColour: ["text_colour", "#ffffff"], outlineColour: ["outline_colour", "#101010"],
  outlineWidth: ["outline_width", 3], captionShadow: ["shadow", 1],
  captionBold: ["bold", false], captionBox: ["caption_box", false],
  backgroundColour: ["background_colour", "#000000"], backgroundOpacity: ["background_opacity", 50],
};
function applyCaptionPreset(preset = {}) {
  for (const [id, [field, fallback]] of Object.entries(captionFields)) {
    const value = preset[field] ?? fallback;
    if (typeof fallback === "boolean") $(id).checked = value === true;
    else $(id).value = value;
  }
}
const node = (tag, cls, text) => {
  const item = document.createElement(tag);
  if (cls) item.className = cls;
  if (text !== undefined) item.textContent = text;
  return item;
};
const time = (n) => {
  n = Math.max(0, Number(n) || 0);
  return `${Math.floor(n / 60)}:${String(Math.floor(n % 60)).padStart(2, "0")}`;
};
function notice(text, error = false) {
  if (noticeTimer !== null && typeof clearTimeout !== "undefined") clearTimeout(noticeTimer);
  noticeTimer = null;
  $("notice").textContent = text;
  $("notice").className = "notice" + (error ? " error" : "");
  $("notice").hidden = !text;
  if (text) {
    const close = node("button", "notice-close", "×");
    close.setAttribute("aria-label", "Dismiss message"); close.onclick = () => notice("");
    $("notice").append(close);
    if (!error && typeof setTimeout !== "undefined") noticeTimer = setTimeout(() => notice(""), 6000);
  }
}
async function api(path, data) {
  const options =
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Studio-Token": token,
          },
          body: JSON.stringify(data),
        };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Request failed.");
  return result;
}
function action(fn) {
  return async () => {
    try {
      await fn();
    } catch (error) {
      notice(error.message, true);
    }
  };
}
function currentClip() {
  return project?.clips.find((c) => c.id === activeId);
}
function cutTime(seconds) {
  const ms = Math.max(0, Math.round(seconds*1000));
  const hours = Math.floor(ms/3600000), minutes = Math.floor(ms/60000)%60;
  const tail = `${String(Math.floor(ms/1000)%60).padStart(2,"0")}.${String(ms%1000).padStart(3,"0")}`;
  return hours ? `${hours}:${String(minutes).padStart(2,"0")}:${tail}` : `${minutes}:${tail}`;
}
function parseCutTime(value) {
  const text = String(value).trim();
  if (/^\d+(?:\.\d+)?$/.test(text)) return Number(text);
  if (!/^\d+:\d{1,2}(?::\d{1,2})?(?:\.\d{1,3})?$/.test(text)) return NaN;
  const parts = text.split(":").map(Number);
  if (parts.at(-1)>=60 || (parts.length===3 && parts[1]>=60)) return NaN;
  return parts.length===3 ? parts[0]*3600+parts[1]*60+parts[2] : parts[0]*60+parts[1];
}
function selectTrimEdge(field) {
  trimEdge = field;
  $("trimTarget").textContent = `Adjusting ${field}`;
  $("startTimeLabel").classList.toggle("active-edge", field==="start");
  $("endTimeLabel").classList.toggle("active-edge", field==="end");
  $("startRange").style.zIndex = field==="start" ? "4" : "3";
  $("endRange").style.zIndex = field==="end" ? "4" : "3";
  $("hearEdge").textContent = `Hear ${field}`;
  drawEdgeWords();
}
function editorTab(name) {
  const changed = $(name+"Tab").getAttribute("aria-selected") !== "true";
  for (const section of ["clips","subtitle","output"]) {
    $(section+"Pane").hidden = section!==name;
    $(section+"Tab").setAttribute("aria-selected", String(section===name));
    $(section+"Tab").tabIndex = section===name ? 0 : -1;
  }
  if (name !== "clips") $("previewMode").value = "output";
  if (changed) document.querySelector(".inspector-scroll").scrollTop = 0;
  setPreviewStyle();
}
function syncReviewHeight() {
  // Use the page height naturally: settings never steal height from the video.
  $("reviewPane").style.height = "";
}
function focusPlayer(active) {
  $("reviewPane").classList.toggle("player-focus", active);
  document.body.classList.toggle("player-focused", active);
  $("focusPlayer").setAttribute("aria-pressed", String(active));
  $("focusPlayer").textContent = active ? "Exit focus" : "Focus player";
  syncStickyOffsets();
  setPreviewStyle();
  if (active) document.querySelector(".preview-card").scrollIntoView({block:"start"});
}
function drawEdgeWords() {
  const box = $("edgeWords"), clip = currentClip();
  box.replaceChildren();
  if (!clip) return;
  const edge = clip[trimEdge];
  const words = (project.segments || []).flatMap(s => matchingWordText(s) && s.text === (s.original_text ?? s.text)
    ? s.words : [s]).filter(w => w.end > edge-4 && w.start < edge+4);
  for (const word of words.slice(0,80)) {
    const button = node("button", word.end>clip.start && word.start<clip.end ? "inside" : "", word.text.trim());
    button.title = `Listen at ${cutTime(trimEdge==="start" ? word.start : word.end)}`;
    button.onclick = () => {
      previewEnd = null; clearBoundaryReview(); $("player").pause();
      $("player").currentTime = trimEdge==="start" ? word.start : word.end;
    };
    box.append(button);
  }
}
function commitCutRange(start, end) {
  const clip = currentClip();
  const length = Math.round((end - start) * 1000) / 1000;
  if (!clip || project.busy || !Number.isFinite(start) || !Number.isFinite(end) ||
      start<0 || end>project.meta.duration || length<.2 || length>MAX_CLIP_SECONDS)
    throw Error("The proposed cut has invalid times.");
  clip.start = start; clip.end = end; clip.user_edited = true;
  clip.context_reviewed = clip.single_point_reviewed = clip.cut_audited = clip.boundary_reviewed = false;
  clip.audio_edges_checked = false; clip.timing_review = clip.needs_context = true;
  delete clip.audio_alignment;
  delete clip.caption_timing; delete clip.caption_events;
  previewEnd = null; $("player").pause();
  delete clip.question_start; delete clip.answer_end; delete clip.focus_conflict; delete clip.selection_text;
  clearBoundaryReview(); markDirty(); drawClips(); drawEditor(); drawExports();
}
async function restoreCompletePassage() {
  if (!currentClip() || project.busy || repairingCutId) return;
  const pid = project.id, workspace = workspaceGeneration, id = activeId;
  if (dirty) await save();
  if (dirty || workspace !== workspaceGeneration || id !== activeId)
    throw Error("Save and reopen the intended clip before repairing its edges.");
  const generation = editGeneration;
  repairingCutId = id; drawEditor();
  try {
    const result = await api("/api/repair-cut/"+pid, {clip_id:id,revision:project.revision});
    if (workspace !== workspaceGeneration || id !== activeId || generation !== editGeneration) return;
    if (result.clip_id !== id || result.revision !== project.revision)
      throw Error("This clip changed. Reopen it before repairing.");
    commitCutRange(result.start, result.end);
    $("player").currentTime = result.start;
    notice("Complete passage restored. Listen to both edges, then Save edits.");
  } finally { repairingCutId = null; if (project) drawEditor(); }
}
async function openTimingReview(candidateId) {
  if (!project || project.busy || operationBusy) return;
  operationBusy = true;
  drawTimingReview();
  const pid = project.id, workspace = workspaceGeneration;
  try {
    if (dirty) await save();
    if (dirty || workspace !== workspaceGeneration || project?.id !== pid)
      throw Error("Save your edits and reopen the intended project before reviewing.");
    const generation = editGeneration;
    const result = await api("/api/open-timing-review/"+pid,{candidate_id:candidateId,revision:project.revision});
    if (workspace !== workspaceGeneration || project?.id !== pid) return;
    project.revision = result.revision;
    project.updated = result.updated;
    if (!project.clips.some(c=>c.id===result.clip_id)) project.clips.push(result.clip);
    project.timing_review_candidates = project.timing_review_candidates.filter(c=>c.id!==candidateId);
    if (generation === editGeneration) {
      collectionView = "all";
      activeId = result.clip_id;
    }
    drawProject();
    if (generation === editGeneration) {
      editorTab("clips");
      notice("Manual cut opened. Listen to the opening and ending, adjust the times, then save your edits.");
    } else notice("Manual cut added to the clip list. Your current edits are still here.");
  } finally { operationBusy = false; if (project) drawTimingReview(); }
}
function showCutDetails() {
  const clip = currentClip();
  if (!clip) return;
  $("cutDetailsHeading").textContent = "Cut details";
  $("cutDetailsNote").textContent = "Copy these times and nearby words when reporting a bad cut. The recording path is omitted.";
  $("copyCutText").textContent = "Copy text";
  const text = (project.segments || []).filter(s=>s.end>clip.start-20 && s.start<clip.end+20)
    .map(s=>`${cutTime(s.start)} – ${cutTime(s.end)}  ${s.text}`).join("\n");
  $("cutDetailsText").value = `${project.name}\n${clip.title}\nStart: ${cutTime(clip.start)} (${clip.start}s)\nEnd: ${cutTime(clip.end)} (${clip.end}s)\n\n${text}`;
  $("cutDetailsDialog").showModal();
}
function showSelectionDetails() {
  if (!project?.selection_report) return;
  const report = project.selection_report;
  const details = {};
  const version = report.app_version;
  if (/^\d+\.\d+$/.test(version)) details.app_version = version;
  for (const [key, value] of Object.entries(report)) {
    if ((Number.isFinite(value) && value >= 0) || (key === "outcome" && /^[a-z_]+$/.test(value))) details[key] = value;
  }
  if (typeof report.ollama_version === "string" && /^\d+\.\d+\.\d+(?:[-+][\w.-]+)?$/.test(report.ollama_version)) {
    details.ollama_version = report.ollama_version;
  }
  if (report.kept_existing === true) details.kept_existing = true;
  if (["source_questions", "source_quotes", "row_numbers"].includes(report.mapping_protocol)) details.mapping_protocol = report.mapping_protocol;
  if (report.selection_strategy === "focused_equal_score_v1") details.selection_strategy = report.selection_strategy;
  if (report.final_editorial_evidence === "indexed_source_evidence_v1") details.final_editorial_evidence = report.final_editorial_evidence;
  const interruptionStages = ["review","audit","edges","boundary_context","boundary_content",
    "boundary_proposal_review","final_editorial","final_caption"];
  const readInterruption = value => value && interruptionStages.includes(value.stage) &&
      ["timeout","connection"].includes(value.reason) && Number.isSafeInteger(value.unreviewed_windows) &&
      value.unreviewed_windows>0 && Number.isFinite(value.source_start) && value.source_start>=0 &&
      Number.isFinite(value.source_end) && value.source_end>=value.source_start && value.source_end<=86400
    ? {stage:value.stage,reason:value.reason,unreviewed_windows:value.unreviewed_windows,
       source_start:value.source_start,source_end:value.source_end} : null;
  const interruption = readInterruption(report.review_interruption);
  if (interruption) details.review_interruption=interruption;
  if (Array.isArray(report.review_interruptions)) {
    details.review_interruptions=report.review_interruptions.slice(-32).map(readInterruption).filter(Boolean);
    if (report.review_interruptions.length>32 || report.review_interruptions_limited===true)
      details.review_interruptions_limited=true;
  }
  if (["edge_context_source_v1","selected_edge_content_v1","selected_edge_content_v2","selected_and_context_edges_v1","selected_and_context_edges_v2","selected_and_context_edges_v3","selected_and_context_edges_v4","selected_and_context_edges_v5","selected_and_context_edges_v6","selected_and_context_edges_v7"].includes(report.boundary_context_protocol))
    details.boundary_context_protocol=report.boundary_context_protocol;
  if (["audio_source_points_v1", "audio_source_points_v2"].includes(report.audio_source_repair_protocol)) details.audio_source_repair_protocol = report.audio_source_repair_protocol;
  if (["reason_clips_v1", "fixed_cut_assessment_v1", "fixed_cut_assessment_v2", "source_boundary_assessment_v2"].includes(report.review_protocol)) details.review_protocol = report.review_protocol;
  if (["continuous_source_v1", "continuous_source_v2", "continuous_source_v3", "continuous_source_v4", "continuous_source_v5", "continuous_source_v6", "continuous_source_v7", "continuous_source_v8"].includes(report.source_point_protocol)) details.source_point_protocol = report.source_point_protocol;
  if (report.source_proposal_protocol === "independent_source_v1") details.source_proposal_protocol = report.source_proposal_protocol;
  if (report.selection_trace_available === true) details.selection_trace_available = true;
  if (typeof report.saved_audio_retry_available === "boolean") details.saved_audio_retry_available = report.saved_audio_retry_available;
  for (const field of ["independent_speech_model_unavailable", "automatic_count"])
    if (typeof report[field] === "boolean") details[field] = report[field];
  if (["source_positions_v1", "source_choices_v2", "source_choices_v3", "same_cut_decision_v1", "same_cut_decision_v2"].includes(report.review_evidence_protocol)) details.review_evidence_protocol = report.review_evidence_protocol;
  if (report.section_repair_protocol === "contextual_source_v1") details.section_repair_protocol = report.section_repair_protocol;
  if (["recording_bands_v1","duration_bands_v1"].includes(report.section_repair_distribution)) details.section_repair_distribution = report.section_repair_distribution;
  if (report.recovery_plan?.protocol === "duration_recovery_v1" &&
      Number.isInteger(report.recovery_plan.quality_target) && report.recovery_plan.quality_target >= 1 &&
      Number.isInteger(report.recovery_plan.parent_limit) && report.recovery_plan.parent_limit >= 8 && report.recovery_plan.parent_limit <= 24)
    details.recovery_plan = {protocol:report.recovery_plan.protocol,quality_target:report.recovery_plan.quality_target,parent_limit:report.recovery_plan.parent_limit};
  if (Array.isArray(report.section_repair_bands_used)) details.section_repair_bands_used = [...new Set(
    report.section_repair_bands_used.filter(n=>Number.isSafeInteger(n) && n>=0 && n<8))].slice(0,8);
  if (Array.isArray(report.audio_source_repair_searches)) details.audio_source_repair_searches = report.audio_source_repair_searches.slice(0,8).filter(row =>
    row && Number.isFinite(row.start) && row.start >= 0 && Number.isFinite(row.end) && row.end > row.start &&
    Number.isFinite(row.selectable_start) && row.selectable_start >= 0 && row.selectable_start <= row.start &&
    Number.isFinite(row.selectable_end) && row.selectable_end >= row.end &&
    ["opening","ending","both"].includes(row.failed_edge) && ["proposed","declined","failed"].includes(row.outcome) &&
    Number.isSafeInteger(row.proposals) && row.proposals >= 0 && row.proposals <= 3).map(row => ({
      start:row.start,end:row.end,selectable_start:row.selectable_start,selectable_end:row.selectable_end,
      failed_edge:row.failed_edge,outcome:row.outcome,proposals:row.proposals,
      ...(row.response_retries === 1 ? {response_retries:1} : {}),
      ...(row.rejected_proposals && typeof row.rejected_proposals === "object" ? {rejected_proposals:
        Object.fromEntries(Object.entries(row.rejected_proposals).filter(([code,count]) =>
          /^[a-z_]+$/.test(code) && Number.isSafeInteger(count) && count >= 0))} : {})}));
  if (Array.isArray(report.section_repair_searches)) details.section_repair_searches = report.section_repair_searches.slice(0,8).filter(row =>
    row && Number.isFinite(row.start) && row.start >= 0 && Number.isFinite(row.end) && row.end >= row.start &&
    Number.isFinite(row.selectable_start) && row.selectable_start >= 0 && row.selectable_start <= row.start &&
    Number.isFinite(row.selectable_end) && row.selectable_end >= row.end &&
    ["proposed","declined","failed"].includes(row.outcome) &&
    Number.isSafeInteger(row.proposals) && row.proposals >= 0 && row.proposals <= 8).map(row =>
      ({start:row.start,end:row.end,selectable_start:row.selectable_start,selectable_end:row.selectable_end,
        outcome:row.outcome,proposals:row.proposals,
        ...(Number.isSafeInteger(row.band) && row.band >= 0 && row.band < 8 ? {band:row.band} : {}),
        ...(Number.isSafeInteger(row.extended) && row.extended >= 0 && row.extended <= row.proposals ?
          {extended:row.extended} : {})}));
  if (Array.isArray(report.source_point_searches)) details.source_point_searches = report.source_point_searches.slice(0,64).filter(row =>
    row && Number.isFinite(row.start) && row.start >= 0 && Number.isFinite(row.end) && row.end >= row.start &&
    ["block","page"].includes(row.phase) && ["proposed","partial","declined","budget","limit","interrupted","invalid_response"].includes(row.outcome) &&
    Number.isSafeInteger(row.proposals) && row.proposals >= 0 && row.proposals <= 8).map(row =>
      ({start:row.start,end:row.end,phase:row.phase,outcome:row.outcome,proposals:row.proposals,
        ...(row.purpose === "unselected_source" ? {purpose:row.purpose} : {}),
        ...(Number.isFinite(row.selectable_start) && row.selectable_start >= 0 && row.selectable_start <= row.start &&
            Number.isFinite(row.selectable_end) && row.selectable_end >= row.end ?
          {selectable_start:row.selectable_start,selectable_end:row.selectable_end} : {}),
        ...(row.invalid_reasons && typeof row.invalid_reasons === "object" ? {invalid_reasons:
          Object.fromEntries(Object.entries(row.invalid_reasons).filter(([code,count]) =>
            /^[a-z_]+$/.test(code) && Number.isSafeInteger(count) && count >= 0))} : {})}));
  for (const field of ["mapping_invalid_reasons", "source_point_invalid_reasons", "source_gap_failure_reasons", "section_repair_invalid_reasons", "audio_source_repair_invalid_reasons", "audio_failure_reasons"]) {
    if (report[field] && typeof report[field] === "object") {
      details[field] = Object.fromEntries(Object.entries(report[field]).filter(([reason, count]) =>
        (field === "audio_failure_reasons" ? Object.hasOwn(audioFailureLabels, reason) : /^[a-z_]+$/.test(reason)) &&
        Number.isSafeInteger(count) && count >= 0));
    }
  }
  for (const key of ["mapping_unresolved_ranges", "audio_failures", "source_phrase_rejections"]) {
    if (Array.isArray(report[key])) details[key] = report[key].slice(0, 64).filter(row =>
      row && Number.isFinite(row.start) && row.start >= 0 && Number.isFinite(row.end) && row.end >= row.start).map(row => {
        const shown = {start: row.start, end: row.end, reason:
          (key === "audio_failures" ? Object.hasOwn(audioFailureLabels,row.reason) : /^[a-z_]+$/.test(row.reason)) ? row.reason : "unknown"};
        if (key === "source_phrase_rejections" && ["opening", "ending", "both"].includes(row.edge)) shown.edge = row.edge;
        if (key === "audio_failures") shown.checks = Array.isArray(row.checks)
          ? row.checks.filter(check => Object.hasOwn(audioCheckLabels,check)) : [];
        if (key === "audio_failures" && row.alignment && typeof row.alignment === "object") {
          const alignment = {};
          if (["opening", "ending"].includes(row.alignment.edge)) alignment.edge = row.alignment.edge;
          if (Array.isArray(row.alignment.verified_edges)) alignment.verified_edges = [...new Set(
            row.alignment.verified_edges.filter(edge => ["opening", "ending"].includes(edge)))];
          if (Object.hasOwn(alignmentFailureLabels, row.alignment.detail)) alignment.detail = row.alignment.detail;
          const observation = alignmentObservation(row.alignment.observation);
          if (Object.keys(observation).length) alignment.observation = observation;
          if (Object.keys(alignment).length) shown.alignment = alignment;
        }
        if (key === "audio_failures" && row.speech && Object.hasOwn(speechFailureLabels, row.speech.check)) {
          shown.speech = {check: row.speech.check};
          if (Object.hasOwn(speechFailureLabels, row.speech.pause_check)) shown.speech.pause_check = row.speech.pause_check;
          if (["opening", "ending"].includes(row.speech.edge)) shown.speech.edge = row.speech.edge;
          if (Array.isArray(row.speech.verified_edges)) shown.speech.verified_edges = [...new Set(
            row.speech.verified_edges.filter(edge => ["opening", "ending"].includes(edge)))];
          const observation = speechObservation(row.speech.observation);
          if (observation) shown.speech.observation = observation;
        }
        return shown;
      });
  }
  if (report.audio_check_issues && typeof report.audio_check_issues === "object") {
    details.audio_check_issues = Object.fromEntries(Object.entries(report.audio_check_issues).filter(([check, count]) =>
      Object.hasOwn(audioCheckLabels, check) && Number.isSafeInteger(count) && count >= 0));
  }
  if (report.alignment_failure_reasons && typeof report.alignment_failure_reasons === "object") {
    details.alignment_failure_reasons = Object.fromEntries(Object.entries(report.alignment_failure_reasons).filter(([code, count]) =>
      Object.hasOwn(alignmentFailureLabels, code) && Number.isSafeInteger(count) && count >= 0));
  }
  if (report.independent_speech_failure_reasons && typeof report.independent_speech_failure_reasons === "object")
    details.independent_speech_failure_reasons = Object.fromEntries(
      Object.entries(report.independent_speech_failure_reasons).filter(([code, count]) =>
        Object.hasOwn(speechFailureLabels, code) && Number.isSafeInteger(count) && count >= 0));
  if (report.text_failure_reasons && typeof report.text_failure_reasons === "object") {
    details.text_failure_reasons = Object.fromEntries(Object.entries(report.text_failure_reasons).filter(([reason, count]) =>
      Object.hasOwn(textFailureLabels, reason) && Number.isSafeInteger(count) && count >= 0));
  }
  if (report.semantic_reconciliation_failure_reasons && typeof report.semantic_reconciliation_failure_reasons === "object") {
    details.semantic_reconciliation_failure_reasons = Object.fromEntries(
      Object.entries(report.semantic_reconciliation_failure_reasons).filter(([reason, count]) =>
        Object.hasOwn(correctiveFailureLabels, reason) && Number.isSafeInteger(count) && count >= 0));
  }
  if (report.source_evidence_failure_reasons && typeof report.source_evidence_failure_reasons === "object") {
    details.source_evidence_failure_reasons = Object.fromEntries(
      Object.entries(report.source_evidence_failure_reasons).filter(([reason, count]) =>
        Object.hasOwn(evidenceFailureLabels, reason) && Number.isSafeInteger(count) && count >= 0));
  }
  if (report.evidence_choice_failure_reasons && typeof report.evidence_choice_failure_reasons === "object") {
    details.evidence_choice_failure_reasons = Object.fromEntries(
      Object.entries(report.evidence_choice_failure_reasons).filter(([reason,count]) =>
        Object.hasOwn(evidenceChoiceFailureLabels,reason) && Number.isSafeInteger(count) && count >= 0));
  }
  for (const field of ["text_failures", "corrective_failures"]) {
  if (Array.isArray(report[field])) details[field] = report[field].slice(0, 64).filter(row =>
    row && Number.isFinite(row.start) && row.start >= 0 && Number.isFinite(row.end) && row.end >= row.start &&
    ["review", "audit", "edges", "audio_source", "editorial", "final_editorial",
     "boundary_context", "boundary_content", "boundary_proposal_review", "scene_discovery", "scene_source",
     "scene_proposal_review"].includes(row.stage)).map(row => {
      const result = {start: row.start, end: row.end, stage: row.stage,
        reasons: Array.isArray(row.reasons) ? row.reasons.filter(reason => Object.hasOwn(textFailureLabels, reason)) : []};
      const flags = ["single_point", "standalone", "all_related", "complete_start", "complete_end", "faithful", "readable", "useful"];
      if (typeof row.validation_error === "string") result.validation_error = row.validation_error.slice(0,500);
      if (row.review_checks && typeof row.review_checks === "object") result.review_checks =
        Object.fromEntries(Object.entries(row.review_checks).filter(([flag, value]) => flags.includes(flag) && typeof value === "boolean"));
      if (Array.isArray(row.missing_checks)) result.missing_checks = row.missing_checks.filter(flag => flags.includes(flag));
      for (const field of ["review_empty", "opening_quote_matches", "closing_quote_matches", "issue_rows_complete", "issue_topics_valid", "source_evidence_valid", "candidate_matches", "decision_recheck"])
        if (typeof row[field] === "boolean") result[field] = row[field];
      if (Number.isSafeInteger(row.usefulness) && row.usefulness >= 0 && row.usefulness <= 5) result.usefulness = row.usefulness;
      if (Number.isSafeInteger(row.issue_group_count) && row.issue_group_count >= 0 && row.issue_group_count <= 64)
        result.issue_group_count = row.issue_group_count;
      if (Object.hasOwn(evidenceFailureLabels, row.source_evidence_check)) result.source_evidence_check = row.source_evidence_check;
      if (Object.hasOwn(evidenceChoiceFailureLabels, row.evidence_choice_check)) result.evidence_choice_check = row.evidence_choice_check;
      return result;
    });
  }
  if (report.corrective_cut_failure_reasons && typeof report.corrective_cut_failure_reasons === "object") {
    details.corrective_cut_failure_reasons = Object.fromEntries(
      Object.entries(report.corrective_cut_failure_reasons).filter(([reason, count]) =>
        Object.hasOwn(textFailureLabels, reason) && Number.isSafeInteger(count) && count >= 0));
  }
  $("cutDetailsHeading").textContent = "Selection details";
  $("cutDetailsNote").textContent = "Copy these results when reporting missing suggestions. Recording paths and transcript text are omitted.";
  $("copyCutText").textContent = "Copy text";
  const model = project.settings?.ollama || "Rules";
  const shownModel = /^(?:[\w.-]+\/)*[\w.-]+(?::[\w.-]+)?$/.test(model) ? model : "Custom model";
  $("cutDetailsText").value = `Arabic Clip Studio\nModel: ${shownModel}\n\n${JSON.stringify(details, null, 2)}`;
  $("cutDetailsDialog").showModal();
}
function alignmentObservation(value) {
  if (!value || typeof value !== "object") return {};
  const result = {};
  for (const field of ["window_start", "window_end", "source_clock", "word_start", "word_end", "join"])
    if (Number.isFinite(value[field]) && value[field] >= 0 && value[field] <= 1e8) result[field] = value[field];
  if (Number.isFinite(value.clock_delta) && Math.abs(value.clock_delta) <= 1e8) result.clock_delta = value.clock_delta;
  for (const field of ["average_match", "join_confidence"])
    if (Number.isFinite(value[field]) && value[field] >= 0 && value[field] <= 1) result[field] = value[field];
  for (const field of ["target_unit", "target_word", "context_attempt"])
    if (Number.isSafeInteger(value[field]) && value[field] >= 0 && value[field] <= (field === "context_attempt" ? 2 : 1e9)) result[field] = value[field];
  if (Array.isArray(value.anchors)) result.anchors = value.anchors.slice(0, 7).filter(row =>
    row && ["selected", "neighbour", "anchor"].includes(row.role)).map(row => {
      const anchor = {role: row.role};
      if (["native", "estimated"].includes(row.source_timing)) anchor.source_timing = row.source_timing;
      for (const field of ["unit", "word"])
        if (Number.isSafeInteger(row[field]) && row[field] >= 0 && row[field] <= 1e9) anchor[field] = row[field];
      for (const field of ["score", "match", "minimum_letter", "first_letters", "last_letters"])
        if (Number.isFinite(row[field]) && row[field] >= 0 && row[field] <= 1) anchor[field] = row[field];
      return anchor;
    });
  return result;
}
function showRejectionReasons() {
  const rows = project?.selection_explanations || [];
  if (!rows.length) return;
  $("cutDetailsHeading").textContent = "Rejection reasons";
  $("cutDetailsNote").textContent = "These are the local model's reasons from the last run. They may quote your recording and can be mistaken.";
  $("cutDetailsText").value = rows.slice(0,64).map(row => {
    const checks = (row.reasons || []).map(code => textFailureLabels[code] || code).join(", ");
    return `${cutTime(row.start)}–${cutTime(row.end)} · ${row.stage} · ${checks}\n${row.explanation || "No explanation returned."}`;
  }).join("\n\n");
  $("cutDetailsDialog").showModal();
}
function matchingWordText(segment) {
  return segment.text === (segment.original_text ?? segment.text) &&
    Boolean(segment.words?.length) && segment.words.every((w, i, words) =>
    Number.isFinite(w.start) && Number.isFinite(w.end) && w.start >= 0 && w.end > w.start &&
    typeof w.text === "string" && w.text.trim() &&
    (!i || w.start >= words[i-1].start && w.end >= words[i-1].end)) && segment.words.map((w) => w.text.trim())
    .join("").replace(/\s/g, "") === segment.text.replace(/\s/g, "");
}
function clearBoundaryReview() {
  boundaryReview = null;
  playbackMode = null;
  playbackLabel = "";
  playbackGeneration++;
  $("boundaryStatus").hidden = true;
  updatePlaybackControls();
}

function updateBoundaryReview() {
  if (!boundaryReview) return;
  const video = $("player");
  const clip = currentClip();
  if (!clip) return clearBoundaryReview();
  const state = video.currentTime < clip.start ? "Before clip"
    : video.currentTime >= clip.end ? "After clip" : "Inside clip";
  const rounded = Math.round(boundaryReview.time * 100);
  const seconds = ((rounded % 6000) / 100).toFixed(2).padStart(5, "0");
  const label = boundaryReview.field === "start" ? "Opening" : "Ending";
  const text = `${state} · ${label} at ${Math.floor(rounded / 6000)}:${seconds}`;
  if ($("boundaryStatus").textContent !== text) $("boundaryStatus").textContent = text;
  $("boundaryStatus").hidden = false;
}

function updatePlaybackControls() {
  const video = $("player"), clip = currentClip();
  for (const [id, mode] of [["playStart", "start"], ["playClip", "clip"], ["playEnd", "end"]])
    $(id).setAttribute("aria-pressed", String(!video.paused && previewEnd !== null && playbackMode === mode));
  $("pausePlayback").disabled = video.paused;
  $("playbackStatus").textContent = !clip && playbackMode !== "inventory" ? "Choose a clip to preview"
    : video.ended ? "Playback finished"
    : video.paused ? (playbackLabel ? "Paused · " + playbackLabel : "Ready to preview")
    : playbackLabel || "Playing recording";
}
function finishPreviewAtEnd() {
  const video = $("player");
  if (previewEnd === null || video.currentTime < previewEnd) return false;
  const end = previewEnd;
  previewEnd = null;
  video.pause();
  if (video.currentTime > end) video.currentTime = end;
  updateBoundaryReview();
  updatePlaybackControls();
  return true;
}
function stopPreviewAtEnd() {
  previewFrame = null;
  const video = $("player");
  if (previewEnd === null || video.paused) return;
  updateBoundaryReview();
  if (!finishPreviewAtEnd()) previewFrame = requestAnimationFrame(stopPreviewAtEnd);
}
function updateSaveButton() {
  $("saveButton").disabled = !dirty || saving || !project?.meta || Boolean(project.busy);
}
function markDirty() {
  editGeneration++;
  dirty = true;
  $("saveState").textContent = "Unsaved changes";
  updateSaveButton();
}
let userChoseModel = false;
let availableModels = null;
function describeSelection() {
  const cap = Number($("automaticLimit").value);
  const name = $("ollama").value.trim();
  const unavailable = name && availableModels !== null && !availableModels.includes(name) && !availableModels.includes(name + ":latest");
  const model = !name ? "Pauses and sentence endings only · no AI" :
    unavailable ? name + " not detected · check System and models" : "Local AI · " + name;
  $("modelLine").textContent = model;
  $("modelLine").classList.toggle("warning", Boolean(unavailable));
  const seconds = Number.isInteger(cap) && cap >= 5 && cap <= 900;
  const limit = !seconds ? "Enter 5–900 seconds" : cap % 60 ? cap + " s" : cap / 60 + " min";
  $("nextSelection").textContent = "Next search: " + limit + " · " + model;
  $("lengthHelp").textContent = !seconds ? "Enter a whole number from 5 to 900." :
    (!name ? "Pause-based cuts need a context check." :
    "Longer answers are skipped, never shortened to fit.") +
    (cap === 180 ? " Choose a vertical or square layout for Shorts." :
     cap === 60 ? " One minute is a target, not a TikTok upload limit." : "");
}
function setClipLimit(limit) {
  $("automaticLimit").value = String(limit);
  $("clipPreset").value = [60, 180, 900].includes(+limit) ? String(limit) : "custom";
  $("customTarget").hidden = $("clipPreset").value !== "custom";
  describeSelection();
}
function options() {
  return {
    model: $("model").value,
    device: $("device").value,
    language: $("language").value,
    ollama: $("ollama").value.trim(),
    automatic_limit: Number($("automaticLimit").value),
    min_length: Number($("minLength").value),
    max_length: Number($("maxLength").value),
    vocabulary: $("vocabulary").value,
  };
}
function renderOptions() {
  const result = {
    mode: $("layout").value,
    height: Number($("quality").value),
    encoder: $("encoder").value,
    captions: $("burnCaptions").checked,
    font_size: Number($("fontSize").value),
    margin: Number($("captionMargin").value),
    crop_x: Number($("cropPosition").value),
  };
  for (const [id, [field, fallback]] of Object.entries(captionFields))
    result[field] = typeof fallback === "boolean" ? $(id).checked
      : typeof fallback === "number" ? Number($(id).value) : $(id).value;
  return result;
}
function setOptions(opts, previous) {
  if (!opts) return;
  if ($("automaticLimit")) {
    if (!previous || Number($("automaticLimit").value) === (previous.automatic_limit ?? 900)) {
      setClipLimit(opts.automatic_limit ?? 900);
    }
  }
  const incoming = { ...opts, language: opts.language || "auto" };
  const last = previous && { ...previous, language: previous.language || "auto" };
  for (const [id, field] of Object.entries({
    model: "model",
    device: "device",
    language: "language",
    ollama: "ollama",
    minLength: "min_length",
    maxLength: "max_length",
    vocabulary: "vocabulary",
  })) {
    const input = $(id);
    if (incoming[field] !== undefined && (!last || input.value === String(last[field]))) {
      input.value = incoming[field];
    }
  }
  if ($("automaticLimit")) describeSelection();
}
function upload(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload");
    xhr.setRequestHeader("X-Studio-Token", token);
    xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        $("uploadProgress").value = (e.loaded / e.total) * 100;
        notice(`Copying recording… ${Math.round((e.loaded / e.total) * 100)}%`);
      }
    };
    xhr.onload = () => {
      try {
        const value = JSON.parse(xhr.responseText);
        if (xhr.status >= 400) reject(Error(value.error));
        else resolve(value);
      } catch {
        reject(Error("Upload response was invalid."));
      }
    };
    xhr.onerror = () =>
      reject(Error("Upload failed. Keep the app terminal open."));
    xhr.send(file);
  });
}
async function createProject() {
  if (operationBusy) return;
  operationBusy = true;
  $("createButton").disabled = true;
  try {
    if (dirty) await save();
    if (dirty) throw Error("Save the latest edits before adding a recording.");
    const workspace = workspaceGeneration;
    const navigation = navigationGeneration;
    const youtube = $("sourceType").value === "youtube";
    const url = youtube ? $("youtubeUrl").value.trim() : "";
    const downloadHeight = Number($("downloadHeight").value);
    let path = youtube ? "" : $("sourcePath").value.trim(),
      name = "";
    const file = $("sourceFile").files[0];
    const subtitle = $("srtFile").files[0];
    const settings = options();
    if (youtube && !url) throw Error("Paste a YouTube video link.");
    if (!youtube && path && file) throw Error("Choose a file or enter a path, not both.");
    if (!$("automaticLimit").checkValidity()) throw Error("Set a clip limit from 5 to 900 seconds.");
    if (!youtube && !path && !file)
      throw Error("Choose a recording or enter a local path.");
    if (!youtube && !path) {
      $("uploadProgress").hidden = false;
      const item = await upload(file);
      path = item.path;
      name = file.name;
    }
    let srt = "";
    if (subtitle) {
      if (subtitle.size > 10 * 1024 * 1024)
        throw Error("The SRT file is too large.");
      srt = await subtitle.text();
    }
    const result = await api("/api/create", {
      path,
      name,
      settings,
      srt,
      url,
      download_height: downloadHeight,
    });
    const canOpen =
      workspace === workspaceGeneration &&
      navigation === navigationGeneration &&
      !dirty && !saving && !loadingProject;
    if (canOpen) await openProject(result.project.id);
    notice(
      canOpen
        ? "Project added to the queue. You can leave this page open while it processes."
        : "Project added to the queue and sidebar. Your current edits are still open.",
    );
    await refresh();
  } finally {
    $("uploadProgress").hidden = true;
    $("createButton").disabled = false;
    operationBusy = false;
  }
}
async function openProject(pid, quiet = false) {
  if (quiet && (loadingProject || dirty || saving || repairingCutId || project?.id !== pid))
    return false;
  if (
    !quiet &&
    dirty &&
    !confirm("Open another project and discard unsaved edits?")
  )
    return false;
  const request = ++navigationGeneration;
  const generation = editGeneration;
  loadingProject = pid;
  let next;
  try {
    next = await api("/api/project/" + pid);
    if (request !== navigationGeneration) return false;
    if (quiet && (dirty || saving)) return false;
    if (
      !quiet && dirty && generation !== editGeneration &&
      !confirm("Discard the edits made while this project was loading?"))
      return false;
  } finally {
    if (request === navigationGeneration) loadingProject = null;
  }
  workspaceGeneration++;
  const changingProject = project?.id !== next.id;
  // A job finishing can refresh this project while its selection form is open.
  const previousSettings = quiet ? project?.settings : null;
  project = next;
  if (changingProject) {
    collectionView = "all";
    focusPlayer(false);
    $("previewMode").value = "output";
    $("layout").value = "crop";
  }
  project.busy = project.busy || pendingJobs.has(pid);
  dirty = false;
  activeId = project.clips.some((c) => c.id === activeId)
    ? activeId
    : project.clips[0]?.id || null;
  transcriptLimit = 120;
  $("workspace").hidden = false;
  $("empty").hidden = true;
  $("importPanel").hidden = true;
  $("projectName").textContent = project.name;
  setOptions(project.settings, previousSettings);
  const player = $("player"),
    source = project.source ? "/media/" + project.id + "?v=" + (project.media_revision || 0) : "";
  if (
    player.getAttribute("src") !== source ||
    player.dataset.recording !== project.source ||
    player.dataset.preview !== String(Boolean(project.preview))
  ) {
    previewEnd = null;
    clearBoundaryReview();
    displayedClipId = null;
    if (source) player.src = source;
    else {
      player.removeAttribute("src");
      player.load();
    }
    player.dataset.preview = String(Boolean(project.preview));
    player.dataset.recording = project.source;
    $("previewError").hidden = true;
  }
  drawProject();
  storeText("acs-project", pid);
  return true;
}
function drawTimingReview() {
  if (!project) return;
  const candidates = Array.isArray(project.timing_review_candidates) ? project.timing_review_candidates : [];
  $("timingReviewPanel").hidden = !candidates.length;
  $("timingReviewSummary").textContent = `Unaccepted passages · ${candidates.length}`;
  $("timingReviewList").replaceChildren();
  for (const candidate of candidates) {
    const button = node("button","quiet timing-candidate");
    const title = node("span","",`\u2066${time(candidate.start)} – ${time(candidate.end)}\u2069 · \u2068${candidate.title}\u2069`);
    title.dir = "auto";
    const edge = {opening:"Opening needs checking",ending:"Ending needs checking",both:"Both edges need checking",
      length:"Length needs checking",caption_source:"Caption words need checking"}[candidate.audio_failure_reason] || "Audio timing needs checking";
    button.append(title,node("small","",`${edge} · Open manual cut`));
    button.disabled = project.busy || operationBusy || project.clips.length>=100;
    button.onclick = action(()=>openTimingReview(candidate.id));
    $("timingReviewList").append(button);
  }
}
function updateDiagnosticsButton() {
  const button = $("downloadDiagnostics");
  button.disabled = diagnosticBusy || !!project?.busy;
  button.setAttribute("aria-busy", String(diagnosticBusy));
  button.textContent = diagnosticBusy ? "Preparing diagnostics…" : "Download diagnostics";
}
function drawRunOverview(report) {
  const count = field => Number.isSafeInteger(report?.[field]) && report[field] >= 0 ? report[field] : 0;
  const rejected = count("rejected")+count("edge_rejected")+count("source_rejected")+count("audio_rejected");
  const total = project?.clips?.length || 0;
  if (report?.passage_inventory) {
    const posts = project.clips.filter(isShortPost).length;
    $("collectionCount").textContent = total + (total === 1 ? " clip" : " clips") +
      " · " + posts + (posts === 1 ? " short post" : " short posts");
    return;
  }
  $("collectionCount").textContent = report?.kept_existing === true && count("accepted") === 0 && total > 0
    ? `0 new clips · ${total} saved · ${rejected} rejected`
    : `${total} clip${total === 1 ? "" : "s"} · ${rejected} rejected`;
}
function bindTabKeyboard(ids, activate) {
  ids.forEach((id,index) => $(id).addEventListener("keydown", event => {
    const next = event.key === "ArrowRight" ? (index+1)%ids.length : event.key === "ArrowLeft"
      ? (index+ids.length-1)%ids.length : event.key === "Home" ? 0 : event.key === "End" ? ids.length-1 : -1;
    if (next < 0) return;
    event.preventDefault();
    activate(ids[next]);
    $(ids[next]).focus();
  }));
}
function drawProject() {
  if (!project) return;
  $("projectMeta").textContent = project.meta
    ? `${time(project.meta.duration)} recording` : project.youtube_url ? "YouTube recording" : "Recording";
  $("saveState").textContent = dirty ? "Unsaved changes" : "Saved";
  $("retryTranscription").hidden =
    project.imported || (!project.segments.length && !["partial", "error"].includes(project.state));
  $("recognitionRepair").hidden = $("retryTranscription").hidden;
  $("retryTranscription").disabled = project.busy;
  $("retryTranscription").textContent = project.youtube_url && !project.segments.length
    ? "Retry YouTube import" : project.segments.length ? "Re-transcribe audio" : "Start transcription";
  $("previewButton").disabled = project.busy || !project.source;
  drawWarnings();
  updateSaveButton();
  $("addClip").disabled = project.busy || !project.meta;
  $("suggestAgain").disabled = project.busy || !project.segments.length;
  $("rebuildSuggestions").disabled = project.busy || !project.segments.length;
  $("includeShortAnswers").disabled = project.busy;
  $("importReviewedClips").disabled = project.busy || !project.segments.length;
  const report = project.selection_report;
  $("includeShortAnswers").hidden = Boolean(report?.passage_inventory);
  drawRunOverview(report);
  updateDiagnosticsButton();
  drawTimingReview();
  const minimum = report?.min_length ?? project.settings?.min_length;
  const shortRecovery = Number.isSafeInteger(report?.too_short) && report.too_short > 0 &&
    Number.isFinite(minimum) && minimum > 5;
  $("selectionRecovery").hidden = !shortRecovery;
  $("retryShortAnswers").disabled = project.busy || !project.segments.length;
  if (shortRecovery) $("selectionRecoveryText").textContent = `${report.too_short} complete answers were below the minimum. Retry with 5–${Math.max(180, Number($("maxLength").value) || 180)}s lengths using the saved transcript.`;
  $("copySelectionDetails").hidden = !report;
  $("readSelectionReasons").hidden = !(project.selection_explanations || []).length;
  const savedRetryAvailable = report?.saved_audio_retry_available ??
    (report?.selection_trace_available === true && report?.audio_rejected > 0);
  $("retrySavedAudio").hidden = savedRetryAvailable !== true ||
    !(report?.audio_rejected > 0 || report?.outcome === "selection_failed");
  $("retrySavedAudio").disabled = project.busy || project.clips.length >= 100;
  const recoverChecked = report?.saved_audio_retry_recovers_checked === true;
  $("retrySavedAudio").textContent = recoverChecked ? "Recover checked clips" : "Retry saved audio checks";
  $("savedAudioRetryNote").textContent = recoverChecked
    ? "Rechecks the finished cuts from the interrupted run using saved text reviews and the original audio."
    : "Reuses saved text decisions. Find clips automatically reassesses rejected points.";
  $("savedAudioRetryNote").hidden = $("retrySavedAudio").hidden;
  $("renameProject").disabled = project.busy;
  drawClips();
  drawEditor();
  drawTranscript();
  drawExports();
  setPreviewStyle();
  drawProcessingStatus();
}
function drawProjects(items) {
  projectsSnapshot = items;
  const search = $("projectSearch").value.trim().toLocaleLowerCase();
  const matches = items.filter((item) => item.name.toLocaleLowerCase().includes(search));
  const box = $("projects");
  box.replaceChildren();
  if (!matches.length) {
    box.append(node("p", "muted", items.length ? "No projects match this name." : "Your recordings will appear here."));
    return;
  }
  for (const item of matches) {
    const b = node("button", item.id === project?.id ? "active" : "");
    b.append(
      node("span", "", item.name),
      node("small", "", `${item.clips} clips · ${item.state}`),
    );
    b.onclick = action(() => openProject(item.id));
    box.append(b);
  }
}
function closeProject() {
  navigationGeneration++;
  workspaceGeneration++;
  loadingProject = null;
  project = null;
  collectionView = "all";
  focusPlayer(false);
  updateDiagnosticsButton();
  activeId = null;
  dirty = false;
  previewEnd = null;
  clearBoundaryReview();
  const player = $("player");
  player.pause();
  player.removeAttribute("src");
  player.load();
  delete player.dataset.recording;
  delete player.dataset.preview;
  $("captionText").textContent = "";
  $("previewError").hidden = true;
  $("workspace").hidden = true;
  $("empty").hidden = false;
  storeText("acs-project", null);
  drawProcessingStatus();
}
function askRemove(pid, name, permanent = false) {
  if (saving || operationBusy || loadingProject)
    throw Error("Wait for the current action to finish before removing a project.");
  removeTarget = { pid, name, permanent };
  $("removeHeading").textContent = permanent ? "Delete permanently?" : "Remove project?";
  $("removeName").textContent = name;
  $("removeMessage").textContent = permanent
    ? "This deletes the saved transcript, clip edits, exports and app-owned recording copies. You cannot undo it. Files used by another project and original recordings outside the app are kept."
    : "The project will move to Trash, where you can restore it. Any queued or running job for this project will be cancelled. Unsaved edits will be discarded; saved edits and files will stay in Trash.";
  $("removeError").hidden = true;
  $("confirmRemove").textContent = permanent ? "Delete permanently" : "Move to Trash";
  $("cancelRemove").textContent = permanent ? "Keep in Trash" : "Keep project";
  $("removeDialog").showModal();
  $("cancelRemove").focus();
}
async function removeProject() {
  if (!removeTarget || removing) return;
  const target = { ...removeTarget };
  removing = true;
  $("confirmRemove").disabled = true;
  $("cancelRemove").disabled = true;
  try {
    const result = await api((target.permanent ? "/api/purge/" : "/api/trash/") + target.pid,
      target.permanent ? { confirm: target.pid } : {});
    pendingJobs.delete(target.pid);
    if (project?.id === target.pid) closeProject();
    $("removeDialog").close();
    removeTarget = null;
    notice(target.permanent
      ? "Project deleted permanently." + (result.kept_shared.length ? " Files used by another project were kept." : "")
      : "Project moved to Trash. Open Trash to restore it.");
    await refresh();
    if ($("trashDialog").open) await drawTrash();
  } catch (error) {
    $("removeError").textContent = error.message;
    $("removeError").hidden = false;
  } finally {
    removing = false;
    $("confirmRemove").disabled = false;
    $("cancelRemove").disabled = false;
  }
}
async function drawTrash() {
  let state;
  try { state = await api("/api/trash"); }
  catch (error) {
    $("trashError").textContent = error.message;
    $("trashError").hidden = false;
    return;
  }
  $("trashError").hidden = true;
  const box = $("trashProjects");
  box.replaceChildren();
  if (!state.projects.length) box.append(node("p", "muted", "Trash is empty."));
  for (const item of state.projects) {
    const row = node("div", "trash-row");
    const title = node("h3", "", item.name);
    title.dir = "auto";
    const buttons = node("div", "actions");
    const restore = node("button", "quiet", "Restore");
    restore.onclick = action(async () => {
      restore.disabled = true;
      try {
        await api("/api/restore/" + item.id, {});
        await refresh();
        await drawTrash();
        notice("Project restored. Choose it from your projects.");
      } catch (error) {
        $("trashError").textContent = error.message;
        $("trashError").hidden = false;
      } finally { restore.disabled = false; }
    });
    const remove = node("button", "danger", "Delete permanently");
    remove.onclick = action(() => askRemove(item.id, item.name, true));
    buttons.append(restore, remove);
    row.append(title, node("p", "muted", `${item.clips} clips · removed ${new Date(item.deleted_at * 1000).toLocaleString()}`), buttons);
    box.append(row);
  }
}
async function renameProject() {
  if (!project || project.busy) return;
  const pid = project.id, workspace = workspaceGeneration;
  const name = prompt("Project name:", project.name);
  if (name === null) return;
  if (dirty) await save();
  if (dirty || workspace !== workspaceGeneration || project?.id !== pid)
    throw Error("Save your latest edits and rename the intended project.");
  const updated = await api("/api/rename/" + pid, { name, revision: project.revision });
  if (workspace === workspaceGeneration && project?.id === pid) {
    project.name = updated.name;
    project.revision = updated.revision;
    project.updated = updated.updated;
    $("projectName").textContent = updated.name;
  }
  await refresh();
  notice("Project renamed.");
}
function currentProcessingJob() {
  const visible = jobsSnapshot.filter(job => ["queued", "running"].includes(job.state) || !hiddenJobs.has(job.id));
  const own = visible.filter(job => job.project_id === project?.id);
  const live = visible.filter(job => ["queued", "running"].includes(job.state));
  const ownLive = own.find(job => job.state === "running") || own.find(job => job.state === "queued");
  if (ownLive) return ownLive;
  if (project && pendingJobs.has(project.id))
    return {project_id:project.id, state:"queued", message:"Adding job…"};
  const latest = rows => [...rows].sort((a, b) => (b.updated || b.created || 0)-(a.updated || a.created || 0))[0];
  return live.find(job => job.state === "running") || live[0] || latest(own) || (!project && latest(visible)) || null;
}
function processingStage(job) {
  if (!job) return "";
  if (job.kind === "select" && job.replay_recover_checked === true) return "Recovering clips";
  const saved = projectsSnapshot.find(item => item.id === job.project_id);
  const state = saved?.state || (project?.id === job.project_id ? project.state : "");
  if (["youtube", "transcribe"].includes(job.kind)) {
    if (state === "selecting") return "Finding clips";
    if (state === "transcribing") return "Transcribing";
  }
  return {youtube:"Importing video", transcribe:"Transcribing", select:"Finding clips", render:"Exporting",
    reviewed:"Checking reviewed clips", preview:"Preparing preview"}[job.kind] || "Preparing job";
}
function drawProcessingStatus() {
  const job = currentProcessingJob();
  displayedProcessingJob = job;
  let state = job?.state || (project && ["error", "partial"].includes(project.state) ? "interrupted" : "idle");
  if (processingConnection !== "online") state = processingConnection === "connecting" ? "connecting" : "offline";
  const live = ["queued", "running"].includes(state);
  const labels = {connecting:"Connecting…", offline:"Connection lost", idle:"Idle", queued:"Queued", running:"Running", done:"Finished", error:"Failed", cancelled:"Cancelled", interrupted:"Stopped"};
  const set = (id, value) => { if ($(id).textContent !== String(value)) $(id).textContent = value; };
  $("processingStatus").dataset.state = state;
  set("processingState", labels[state] || state);
  const stage = live ? processingStage(job) : "";
  set("processingStage", stage);
  $("processingStage").hidden = !stage;
  const progress = $("processingProgress"), measured = typeof job?.progress === "number" && Number.isFinite(job.progress);
  const percent = measured ? Math.max(0, Math.min(100, Math.round(job.progress))) : null;
  const numeric = state === "running" && percent !== null;
  set("processingPercent", numeric ? percent+"%" : "");
  $("processingPercent").hidden = !numeric;
  progress.hidden = !live;
  if (numeric) progress.value = percent;
  else progress.removeAttribute("value");
  const detail = state === "offline" ? "Retrying connection…" : typeof job?.message === "string" ? job.message.split(/\r?\n/)[0] : "";
  const message = Array.from(detail).slice(0,180).join("");
  set("processingMessage", message);
  $("processingMessage").title = detail;
  $("processingMessage").hidden = !message || ["idle", "connecting", "cancelled"].includes(state) ||
    (state === "done" && job?.kind !== "select");
  const recording = job && job.project_id !== project?.id ? projectsSnapshot.find(item => item.id === job.project_id)?.name : "";
  set("processingRecording", recording || "");
  $("processingRecording").hidden = !recording;
  const elapsed = job && Number.isFinite(job.updated) ? Math.max(0, Math.floor(Date.now()/1000-job.updated)) : null;
  const age = elapsed === null ? "" : elapsed < 60 ? elapsed+"s" : elapsed < 3600 ? Math.floor(elapsed/60)+"m" : Math.floor(elapsed/3600)+"h";
  set("processingUpdated", age ? "Updated "+age+" ago" : "");
  $("processingUpdated").hidden = !age || !live;
  const count = jobsSnapshot.filter(item => ["queued", "running"].includes(item.state)).length;
  set("processingJobs", count ? `Jobs (${count})` : "Jobs");
  const cancel = $("processingCancel");
  cancel.hidden = !live || !job?.id;
  cancel.disabled = processingConnection !== "online" || cancellingProcessingJob === job?.id;
  set("processingCancel", cancellingProcessingJob === job?.id ? "Cancelling…" : "Cancel");
}
function syncStickyOffsets() {
  const root = document.documentElement.style;
  for (const [name, element] of [["--header-height", document.querySelector("header")], ["--status-height", $("processingStatus")]]) {
    const height = Math.ceil(element.getBoundingClientRect().height)+"px";
    if (root.getPropertyValue(name) !== height) root.setProperty(name, height);
  }
}
function drawJobs(jobs) {
  jobsSnapshot = jobs;
  drawProcessingStatus();
  const shown = jobs
    .filter(
      (j) =>
        ["queued", "running"].includes(j.state) || (!hiddenJobs.has(j.id) && (
        j.id === displayedProcessingJob?.id ||
        (j.state === "error" && Date.now() / 1000 - j.updated < 3600) ||
        Date.now() / 1000 - j.updated < 12)),
    )
    .sort((a, b) => {
      if (a.id === displayedProcessingJob?.id) return -1;
      if (b.id === displayedProcessingJob?.id) return 1;
      const order = { running: 0, queued: 1, error: 2 };
      return (order[a.state] ?? 3) - (order[b.state] ?? 3);
    })
    .slice(0, 4);
  $("jobsPanel").hidden = !shown.length;
  $("jobCount").textContent = shown.length ? `(${shown.length})` : "";
  $("jobsPanel").open = shown.some(j => ["queued","running"].includes(j.state));
  $("jobs").replaceChildren();
  for (const job of shown) {
    const row = node("div", "job"),
      line = node("div", "job-text");
    const name = {youtube: "YouTube import", transcribe: "Transcription", select: "Clip suggestions",
      render: "Export", preview: "Preview", reviewed:"Reviewed clips"}[job.kind] || job.kind;
    const recording = projectsSnapshot.find((p) => p.id === job.project_id)?.name;
    line.append(node("span", "", `${recording ? recording + " · " : ""}${name} · ${job.state}`));
    if (["queued", "running"].includes(job.state)) {
      const cancel = node("button", "quiet", "Cancel");
      cancel.onclick = action(async () => {
        await api("/api/cancel/" + job.id, {});
        await refresh();
      });
      line.append(cancel);
    } else {
      const dismiss = node("button", "quiet", "Dismiss");
      dismiss.onclick = () => { hiddenJobs.add(job.id); rememberMessages(); drawJobs(jobsSnapshot); notice(""); };
      line.append(dismiss);
    }
    row.append(line, node("p", "muted", job.message));
    if (job.state === "running") {
      const bar = node("progress");
      bar.max = 100;
      bar.value = job.progress;
      row.append(bar);
    }
    $("jobs").append(row);
  }
}
async function refresh() {
  if (refreshBusy) return;
  refreshBusy = true;
  try {
    const state = await api("/api/state");
    runtimeVersionNotice(state.app_version);
    processingConnection = "online";
    activeJobs = state.jobs.filter((j) =>
      ["queued", "running"].includes(j.state),
    );
    for (const [pid, jid] of pendingJobs) {
      if (jid && state.jobs.some((j) => j.id === jid)) pendingJobs.delete(pid);
    }
    drawProjects(state.projects);
    drawJobs(state.jobs);
    let reload = false;
    for (const job of state.jobs) {
      const prior = lastJobs.get(job.id);
      if (
        prior &&
        prior !== job.state &&
        ["done", "error", "cancelled", "interrupted"].includes(job.state) &&
        job.project_id === project?.id
      )
        reload = true;
      lastJobs.set(job.id, job.state);
    }
    if (project) {
      const busy = pendingJobs.has(project.id) ||
        activeJobs.some((j) => j.project_id === project.id);
      if (project.busy && !busy) reload = true;
      const saved = state.projects.find((p) => p.id === project.id);
      if (!saved) {
        if (!dirty && !saving && !removing) {
          closeProject();
          notice("This project was removed in another window. Open Trash to restore it.");
        } else if (!removing) {
          notice("This project was removed in another window. Your unsaved edits stay on this page. Copy any edits you want to keep before reopening the restored project.", true);
        }
        return;
      }
      if (saved && saved.state !== project.state) reload = true;
      if (!busy && saved && saved.updated > project.updated) reload = true;
      if (project.busy && !busy && !dirty && !saving) {
        // Keep edits locked until the completed job's latest revision arrives.
        await openProject(project.id, true);
        return;
      }
      if (project.busy !== busy) {
        project.busy = busy;
        drawProject();
      }
      if (reload && !dirty && !saving) {
        await openProject(project.id, true);
      }
    }
  } catch (error) {
    processingConnection = "offline";
    drawProcessingStatus();
    notice(
      "Connection lost. Keep the app terminal open. " + error.message,
      true,
    );
  } finally {
    refreshBusy = false;
  }
}
function runtimeVersionNotice(serverVersion) {
  const box = $("runtimeVersionNotice");
  const pageVersion = document.querySelector("h1 small")?.textContent.trim();
  if (!box || !/^\d+\.\d+$/.test(pageVersion || "")) return;
  box.hidden = serverVersion === pageVersion;
  box.textContent = box.hidden ? "" : `This page is ${pageVersion}, but ${serverVersion ? `app ${serverVersion}` : "an older app process"} is running. When processing finishes, stop the app terminal with Ctrl+C and reopen Start Arabic Clip Studio.bat.`;
}
function isShortPost(clip) {
  return clip.publication_review?.eligible === true && clip.audio_edges_checked === true &&
    clip.boundary_reviewed === true && !clip.needs_context && !clip.user_edited;
}
function visibleClips() {
  return collectionView === "short" ? project.clips.filter(isShortPost) : project.clips;
}
function checkedClips() {
  return visibleClips().filter((clip) => clip.selected);
}
function updateCheckedExports() {
  const count = checkedClips().length;
  const button = $("renderChecked");
  button.disabled = project.busy || count === 0;
  button.textContent = count ? "Export checked clips (" + count + ")" : "Export checked clips";
}
function selectClip(id) {
  previewEnd = null;
  clearBoundaryReview();
  $("player").pause();
  activeId = id;
  drawClips();
  drawEditor();
}
function showCollection(view) {
  if (!project || view === collectionView) return;
  collectionView = view;
  $("clips").parentElement.scrollTop = 0;
  const visible = visibleClips();
  selectClip(visible.some((clip) => clip.id === activeId) ? activeId : visible[0]?.id ?? null);
}
const passageStatuses = {
  verified: "Audio checked", needs_listening: "Listen to both cuts", held_text: "Read the context",
  needs_reply: "Reply start needs checking", needs_ending: "Ending needs checking",
  unread_ending: "Ending check incomplete", outside_limits: "Outside clip limits",
  already_reviewed: "Range reviewed separately", interrupted: "Search interrupted",
  interleaved: "Questions and answers overlap", overlap_needs_review: "Overlaps another passage",
  same_passage: "Part of another passage", found: "Proposed range", text_verified: "Text checked",
};
function drawPassageList(entries) {
  const list = $("passageList");
  list.replaceChildren();
  if (!entries.length) {
    list.append(node("p", "muted", "No passages found in this search."));
    return;
  }
  for (const entry of [...entries].sort((a,b) => a.start - b.start)) {
    if (!Number.isFinite(entry.start)) continue;
    const saved = project.clips.find((clip) => clip.start === entry.cut_start && clip.end === entry.cut_end);
    const start = saved?.start ?? entry.start;
    const end = saved?.end ?? entry.end;
    const finish = Number.isFinite(end) && end > start;
    const row = node("article", "passage-row");
    const kind = {question: "Question", explanation: "Explanation", incident: "Incident"}[entry.kind] || "Passage";
    const clock = time(start) + (finish ? " – " + time(end) : "");
    const title = node("p", "", entry.title || entry.opening_text || kind);
    title.dir = "auto";
    row.append(node("small", "muted", clock + " · " + kind), title,
      node("small", "muted", passageStatuses[entry.outcome] || "Review source"));
    const controls = node("div", "actions");
    const play = node("button", "quiet", "Play");
    play.type = "button";
    play.disabled = !project.source || !project.meta;
    play.onclick = () => playPreviewRange(start,
      Math.min(project.meta.duration, finish ? end : start + 12), "inventory", kind);
    controls.append(play);
    const size = finish ? Math.round((end - start) * 1000) / 1000 : 0;
    if (saved || (project.meta && start >= 0 && end <= project.meta.duration && size >= .2 &&
        size <= MAX_CLIP_SECONDS)) {
      const edit = node("button", "quiet", saved ? "Open clip" : "Edit as clip");
      edit.type = "button";
      edit.disabled = !saved && (project.busy || project.clips.length >= 100);
      edit.onclick = () => {
        collectionView = "all";
        if (saved) return selectClip(saved.id);
        const clip = {
          id: crypto.randomUUID().replaceAll("-", ""),
          start, end, title: (entry.opening_text || kind).slice(0, 150),
          method: "manual", selected: false,
        };
        project.clips.push(clip);
        markDirty();
        selectClip(clip.id);
      };
      controls.append(edit);
    }
    row.append(controls);
    list.append(row);
  }
}
function drawClips() {
  const entries = project.selection_report?.passage_inventory?.entries;
  $("showPassages").hidden = !Array.isArray(entries);
  if ((collectionView === "passages" && $("showPassages").hidden) ||
      (collectionView === "short" && currentClip()?.user_edited)) collectionView = "all";
  const visible = visibleClips();
  if (!visible.some((clip) => clip.id === activeId)) activeId = visible[0]?.id ?? null;
  for (const [view, id] of Object.entries(collectionButtons))
    $(id).setAttribute("aria-pressed", String(collectionView === view));
  $("clips").hidden = collectionView === "passages";
  $("passageList").hidden = collectionView !== "passages";
  if (collectionView === "passages") drawPassageList(entries);
  $("clipCount").textContent = project.clips.length;
  $("reviewPane").classList.toggle("empty-clips", !project.clips.length);
  drawRunOverview(project.selection_report);
  updateCheckedExports();
  const picker = $("clipPicker");
  picker.replaceChildren();
  for (const clip of visible) {
    const option = node("option", "", `\u2066${time(clip.start)} – ${time(clip.end)}\u2069 · \u2068${clip.title}\u2069`);
    option.value = clip.id;
    picker.append(option);
  }
  if (!visible.length) picker.append(node("option", "", "No clip selected"));
  else picker.value = activeId || "";
  picker.disabled = !visible.length;
  $("suggestAgain").disabled = project.busy || !project.segments.length || project.clips.length >= 100;
  const box = $("clips");
  const scroller = box.parentElement;
  const scrollTop = scroller.scrollTop;
  const focused = box.contains(document.activeElement) ? document.activeElement : null;
  const focusedId = focused?.closest(".clip-row")?.dataset.clipId;
  let restoredFocus;
  box.replaceChildren();
  if (!visible.length) {
    box.append(
      node(
        "p",
        "muted",
        project.busy ? "Processing…" : collectionView === "short" ? "No verified short posts yet. All clips also includes longer answers and manual edits." : "No clips yet.",
      ),
    );
  }
  for (const clip of visible) {
    const row = node(
      "div",
      "clip-row" + (clip.id === activeId ? " active" : ""),
    );
    row.dataset.clipId = clip.id;
    const choice = node("label", "clip-check");
    const check = node("input");
    check.type = "checkbox";
    check.checked = clip.selected;
    check.disabled = project.busy;
    check.setAttribute("aria-label", "Select " + clip.title + " for export");
    check.dataset.clipAction = "check";
    check.onchange = () => {
      clip.selected = check.checked;
      markDirty();
      updateCheckedExports();
    };
    choice.append(check);
    const open = node("button", "clip-open");
    open.type = "button";
    open.dataset.clipAction = "open";
    open.setAttribute("aria-label", "Preview " + clip.title);
    if (clip.id === activeId) open.setAttribute("aria-current", "true");
    open.onclick = () => selectClip(clip.id);
    const title = node("span", "clip-title", clip.title);
    title.dir = "auto";
    const meta = node("span", "clip-meta");
    meta.id = "clip-meta-" + clip.id;
    open.setAttribute("aria-describedby", meta.id);
    const tags = node("span");
    tags.append(
      node(
        "span",
        "tag",
        clip.reviewed_plan ? "Reviewed clips" : clip.method === "ollama"
          ? "Local AI"
          : clip.method === "manual"
            ? "Manual"
            : "Rule-based",
      ),
    );
    if (clip.needs_context || (clip.method === "ollama" && !clip.boundary_reviewed))
      tags.append(node("span", "tag warning-tag", "Review cut"));
    if (collectionView === "all" && isShortPost(clip)) tags.append(node("span", "tag", "Short post"));
    if (clip.from_timing_review)
      tags.append(node("span", "tag warning-tag", "Check timing"));
    if (clip.focus_conflict)
      tags.append(node("span", "tag warning-tag", "Question/topic boundary inside"));
    if (Number.isFinite(clip.question_start))
      tags.append(node("span", "tag warning-tag", "Question starts earlier"));
    if (Number.isFinite(clip.answer_end))
      tags.append(node("span", "tag warning-tag", "Answer edge needs repair"));
    meta.append(
      tags,
      node(
        "span",
        "clip-time",
        `${time(clip.start)} – ${time(clip.end)} · ${(clip.end - clip.start).toFixed(1)}s`,
      ),
    );
    const reviewReason = clip.boundary_review_failure?.explanation || clip.reason;
    if (reviewReason) {
      const reason = node("span", "clip-reason", reviewReason);
      reason.dir = "auto";
      meta.append(reason);
    }
    open.append(title, meta);
    const remove = node("button", "clip-remove", "×");
    remove.type = "button";
    remove.dataset.clipAction = "remove";
    remove.title = "Remove clip";
    remove.setAttribute("aria-label", "Remove " + clip.title);
    remove.disabled = project.busy;
    remove.onclick = () => {
      project.clips = project.clips.filter((c) => c.id !== clip.id);
      if (activeId === clip.id) activeId = visibleClips()[0]?.id || null;
      markDirty();
      drawClips();
      drawEditor();
      drawExports();
    };
    row.append(open, choice, remove);
    if (clip.id === focusedId) restoredFocus = { open, check, remove }[focused.dataset.clipAction];
    box.append(row);
  }
  scroller.scrollTop = scrollTop;
  if (focusedId) {
    if (restoredFocus && !restoredFocus.disabled) restoredFocus.focus({ preventScroll: true });
    else (box.querySelector(".clip-open[aria-current='true']") || $("addClip")).focus();
  }
}
function drawEditor() {
  const clip = currentClip();
  if (boundaryReview && boundaryReview.clipId !== clip?.id) clearBoundaryReview();
  $("clipEditor").hidden = !clip;
  for (const id of ["playStart", "playClip", "playEnd", "playContext", "hearEdge", "hearStartContext", "hearEndContext", "copyCutDetails", "renderActive"])
    $(id).disabled = !clip || (id === "renderActive" && project.busy);
  for (const id of [
    "clipTitle",
    "clipStart",
    "clipEnd",
    "startRange",
    "endRange",
    "trimEarlier",
    "trimLater",
    "trimPlayhead",
    "setStartHere",
    "setEndHere",
    "includeQuestion",
  ])
    $(id).disabled = !clip || project.busy || Boolean(repairingCutId);
  $("clipPicker").disabled = !visibleClips().length || Boolean(repairingCutId);
  $("includeQuestion").hidden = !clip;
  $("includeQuestion").textContent = repairingCutId ? "Checking complete passage…" : "Restore complete passage";
  if (!clip) {
    $("player").pause(); previewEnd = null; clearBoundaryReview();
    displayedClipId = null;
    $("clipTitle").value=""; $("contextText").replaceChildren(); $("edgeWords").replaceChildren();
    updatePlaybackControls();
    return;
  }
  if (displayedClipId !== clip.id) {
    $("player").pause(); previewEnd = null; clearBoundaryReview();
    displayedClipId = clip.id;
    const workspace = workspaceGeneration, id = clip.id;
    const seek = () => { if (workspace === workspaceGeneration && activeId === id) $("player").currentTime=clip.start; };
    if ($("player").readyState >= 1) seek();
    else $("player").addEventListener("loadedmetadata", seek, {once:true});
  }
  $("clipTitle").value = clip.title;
  $("clipStart").value = cutTime(clip.start);
  $("clipEnd").value = cutTime(clip.end);
  $("clipLength").textContent = `${(clip.end - clip.start).toFixed(1)}s`;
  if (!trimViewport || trimViewport.id!==clip.id)
    trimViewport = {id:clip.id, min:Math.max(0, clip.start-20), max:Math.min(project.meta.duration, clip.end+20)};
  trimViewport.min = Math.min(trimViewport.min, clip.start);
  trimViewport.max = Math.max(trimViewport.max, clip.end);
  for (const [id, field] of [
    ["startRange", "start"],
    ["endRange", "end"],
  ]) {
    $(id).min = trimViewport.min;
    $(id).max = trimViewport.max;
    $(id).value = clip[field];
  }
  const span = trimViewport.max-trimViewport.min;
  $("trimSelection").style.left = `${100*(clip.start-trimViewport.min)/span}%`;
  $("trimSelection").style.width = `${100*(clip.end-clip.start)/span}%`;
  $("trimScaleStart").textContent = time(trimViewport.min);
  $("trimScaleEnd").textContent = time(trimViewport.max);
  selectTrimEdge(trimEdge);
  drawContext();
  updatePlaybackControls();
}
function drawContext() {
  const clip = currentClip();
  if (!clip) return;
  const box = $("contextText");
  box.replaceChildren();
  let coarse = false;
  for (const [label, start, end, cls] of [
    ["Before the opening", Math.max(0, clip.start - 20), clip.start, ""],
    ["Opening inside the clip", clip.start, Math.min(clip.end, clip.start + 20), "selected-text"],
    ["Ending inside the clip", Math.max(clip.start, clip.end - 20), clip.end, "selected-text"],
    ["After the ending", clip.end, Math.min(project.meta.duration, clip.end + 20), ""],
  ]) {
    const speech = project.segments
      .filter((s) => s.end > start + 0.01 && s.start < end - 0.01)
      .map((s) => {
        if (matchingWordText(s) && s.text === (s.original_text ?? s.text)) {
          return s.words.filter((w) => w.end > start + 0.01 && w.start < end - 0.01)
            .map((w) => w.text.trim()).join(" ");
        }
        if (s.start < start - 0.01 || s.end > end + 0.01) coarse = true;
        return s.text;
      })
      .join(" ");
    const paragraph = node("p", cls, speech || "—");
    paragraph.dir = "auto";
    box.append(node("h4", "", label), paragraph);
  }
  if (coarse) box.prepend(node("p", "muted", "Some transcript entries cross the cut times. Their text can extend beyond the clip. Hear the opening and ending to check the actual words."));
}
function changeBoundary(field, value) {
  const c = currentClip();
  if (!c || project.busy || repairingCutId) return;
  const n = Number(value);
  if (String(value).trim() === "" || !Number.isFinite(n) || n < 0 || n > project.meta.duration) {
    notice("Choose a time within the recording.", true);
    drawEditor();
    return;
  }
  const changed = Math.min(Math.floor(project.meta.duration * 1000) / 1000,
                           Math.round(n * 1000) / 1000);
  if (changed === c[field]) return;
  const start = field === "start" ? changed : c.start;
  const end = field === "end" ? changed : c.end;
  const length = Math.round((end - start) * 1000) / 1000;
  if (length < 0.2 || length > MAX_CLIP_SECONDS) {
    notice("Keep the end after the start, with a clip length from 0.2 to " + MAX_CLIP_SECONDS + " seconds.", true);
    drawEditor();
    return;
  }
  c[field] = changed;
  previewEnd = null;
  $("player").pause();
  clearBoundaryReview();
  c.user_edited = true;
  c.context_reviewed = false;
  c.single_point_reviewed = false;
  c.cut_audited = false;
  c.boundary_reviewed = false;
  c.audio_edges_checked = false;
  c.timing_review = true;
  c.needs_context = true;
  for (const field of ["audio_alignment", "audio_edge_methods", "caption_timing", "caption_events"]) delete c[field];
  delete c.focus_conflict;
  delete c.question_start;
  delete c.answer_end;
  delete c.selection_text;
  markDirty();
  drawClips();
  drawEditor();
  drawExports();
}
async function save() {
  if (!project) return;
  if (saving)
    throw Error("A save is already running. Try again when it finishes.");
  saving = true;
  updateSaveButton();
  const generation = editGeneration;
  const workspace = workspaceGeneration;
  const pid = project.id;
  try {
    const updated = await api("/api/save/" + project.id, {
      revision: project.revision,
      segments: project.segments.map((s) => ({ text: s.text })),
      clips: project.clips,
    });
    if (project?.id !== pid || workspace !== workspaceGeneration) return;
    if (generation === editGeneration) {
      project = { ...updated, busy: false };
      dirty = false;
    } else {
      project.revision = updated.revision;
      project.updated = updated.updated;
    }
    $("saveState").textContent = dirty
      ? "Newer edits are not saved yet"
      : "Saved";
    drawClips();
    drawEditor();
    drawExports();
    drawTimingReview();
    notice(dirty ? "The earlier edits were saved. Save again to include your latest changes." : "");
  } finally {
    saving = false;
    updateSaveButton();
  }
}
function addClip() {
  if (!project?.meta || project.busy) return;
  if (project.clips.length >= 100) {
    notice("This project already has 100 clips. Remove one before adding another.", true);
    return;
  }
  const start = Math.min(
    $("player").currentTime || 0,
    Math.max(0, project.meta.duration - 0.5),
  );
  const c = {
    id: crypto.randomUUID().replaceAll("-", ""),
    start: Math.round(start * 10) / 10,
    end: Math.min(project.meta.duration, start + 45),
    title: "New clip",
    method: "manual",
    reason: "Manually selected passage.",
    selected: false,
  };
  project.clips.push(c);
  collectionView = "all";
  activeId = c.id;
  markDirty();
  drawClips();
  drawEditor();
}
async function submit(kind, extra = {}) {
  if (!project) return;
  const pid = project.id;
  const workspace = workspaceGeneration;
  if (project.busy) throw Error("This project already has a job in progress.");
  if (dirty) await save();
  if (workspace !== workspaceGeneration || project?.id !== pid)
    throw Error("The open project changed. Start the job from the intended project.");
  if (dirty) throw Error("Save the latest edits before starting this job.");
  project.busy = true;
  pendingJobs.set(pid, null);
  drawProject();
  let job;
  try {
    job = await api("/api/job/" + pid, { kind, ...extra,
      ...(extra.replay === true ? {revision:project.revision} : {}) });
    pendingJobs.set(pid, job.id);
  } catch (error) {
    pendingJobs.delete(pid);
    if (workspace === workspaceGeneration && project?.id === pid) {
      project.busy = false;
      drawProject();
    }
    throw error;
  }
  await refresh();
  notice("Added to the queue.");
  return job;
}
async function exportClips(checked) {
  if (operationBusy) return;
  operationBusy = true;
  try {
    const ids = checked
      ? checkedClips().map((c) => c.id)
      : [activeId];
    if (!ids.length || !ids[0]) throw Error("Choose at least one clip.");
    await submit("render", { clip_ids: ids, options: renderOptions() });
  } finally {
    operationBusy = false;
  }
}
function playPreviewRange(start, end, mode, label, boundary = null) {
  if ((mode !== "inventory" && !currentClip()) || !Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
  const video = $("player"), workspace = workspaceGeneration;
  video.pause();
  clearBoundaryReview();
  const generation = playbackGeneration;
  playbackMode = mode;
  playbackLabel = label;
  boundaryReview = boundary;
  previewEnd = end;
  video.currentTime = start;
  updateBoundaryReview();
  updatePlaybackControls();
  video.play().catch((error) => {
    if (generation !== playbackGeneration || workspace !== workspaceGeneration || error.name === "AbortError") return;
    notice("Playback could not start. Try making a compatible preview. " + error.message, true);
    updatePlaybackControls();
  });
  if (!video.paused && previewFrame === null) stopPreviewAtEnd();
}
function play(context = false) {
  const clip = currentClip();
  if (!clip) return;
  playPreviewRange(context ? Math.max(0, clip.start - 15) : clip.start,
    context ? Math.min(project.meta.duration, clip.end + 15) : clip.end,
    context ? "context" : "clip", context ? "Context · 15s outside each cut" : "Complete clip");
}
function playClipEdge(field) {
  const clip = currentClip();
  if (!clip) return;
  const seconds = Math.min(8, clip.end - clip.start);
  playPreviewRange(field === "start" ? clip.start : clip.end - seconds,
    field === "start" ? clip.start + seconds : clip.end, field,
    `${field === "start" ? "Start" : "End"} preview · ${Number(seconds.toFixed(1))}s inside clip`);
}
function playBoundary(field) {
  const clip = currentClip();
  if (!clip) return;
  const cut = clip[field];
  playPreviewRange(Math.max(0, cut - 4), Math.min(project.meta.duration, cut + 4),
    "boundary-" + field, `${field === "start" ? "Start" : "End"} context · across the cut`,
    { clipId: clip.id, field, time: cut });
}
function captionAt(t) {
  if (!$("burnCaptions").checked || !project) return "";
  const clip = currentClip();
  if (Array.isArray(clip?.caption_events) && t >= clip.start && t < clip.end) {
    const event = clip.caption_events.find(([start, end]) => t >= clip.start+start && t < clip.start+end);
    return event?.[2] || "";
  }
  const seg = project.segments.find((s) => s.start <= t && s.end > t);
  if (!seg) return "";
  if (!matchingWordText(seg)) return seg.text.trim();
  const words = seg.words;
  let group = [];
  for (const w of [...words, { start: Infinity, end: Infinity, text: "" }]) {
    if (
      group.length &&
      ([...group, w].map((x) => x.text).join(" ").length > 34 ||
        w.end - group[0].start > 3.6 ||
        w.start - group[group.length - 1].end > 0.7)
    ) {
      if (t >= group[0].start && t <= group[group.length - 1].end)
        return group.map((x) => x.text).join(" ");
      group = [];
    }
    group.push(w);
  }
  return "";
}
function setPreviewStyle() {
  syncReviewHeight();
  const sourceView = $("previewMode").value !== "output";
  const mode = sourceView ? "original" : $("layout").value;
  $("videoFrame").className =
    "video-frame" +
    (mode !== "original" ? " portrait" : "") +
    (mode === "crop" ? " crop" : "");
  $("cropControl").hidden = $("layout").value !== "crop";
  $("player").style.objectPosition = `${$("cropPosition").value}% 50%`;
  const frame = $("videoFrame");
  const ratio = project?.meta?.display_aspect || 16/9;
  frame.style.aspectRatio = mode === "original" ? String(ratio) : "9 / 16";
  const stage = $("previewStage"), aspect = mode === "original" ? ratio : 9/16;
  const height = Math.min(stage.clientHeight || 320, (stage.clientWidth || 640)/aspect);
  frame.style.width = `${height*aspect}px`;
  frame.style.height = `${height}px`;
  frame.style.maxWidth = "100%";
  const landscape = mode === "original" && ratio >= 1;
  const opts = renderOptions(), overlay = $("captionOverlay"), text = $("captionText");
  // ASS style values use a design height, then scale to the export canvas.
  const baseline = landscape ? 1080 : 1920;
  const scale = height/baseline, position = opts.caption_position;
  const row = Math.floor((position-1)/3), col = (position-1)%3;
  // Keep the preview proportional to the export canvas. A 10px floor made
  // different small/medium settings identical in the portrait preview.
  overlay.style.fontSize = opts.font_size*scale+"px";
  overlay.style.fontFamily = `"${opts.font}", "DejaVu Sans", sans-serif`;
  overlay.style.fontWeight = opts.bold ? "700" : "400";
  overlay.style.color = opts.text_colour;
  overlay.style.textAlign = ["left", "center", "right"][col];
  const spacing = (opts.margin/baseline)*100+"%";
  overlay.style.top = row === 2 ? spacing : row === 1 ? "50%" : "auto";
  overlay.style.bottom = row === 0 ? spacing : "auto";
  overlay.style.transform = row === 1 ? "translateY(-50%)" : "none";
  overlay.style.webkitTextStroke = opts.caption_box ? "0px" : `${opts.outline_width*scale}px ${opts.outline_colour}`;
  overlay.style.paintOrder = "stroke fill";
  overlay.style.textShadow = opts.shadow ? `${opts.shadow*scale}px ${opts.shadow*scale}px ${opts.shadow*scale}px ${opts.outline_colour}` : "none";
  const alpha = (255-Math.round(255*(1-opts.background_opacity/100)))/255;
  const rgb = opts.background_colour.match(/[a-f\d]{2}/gi)?.map(h => parseInt(h, 16)) || [0,0,0];
  text.style.backgroundColor = opts.caption_box ? `rgba(${rgb.join(",")},${alpha})` : "transparent";
  text.style.padding = opts.caption_box ? `${opts.outline_width*scale}px` : "0px";
  $("captionMargin").disabled = row === 1;
  $("captionSpacingLabel").textContent = row === 2 ? "Top spacing" : row === 1 ? "Spacing (centred)" : "Bottom spacing";
  $("outlineColour").disabled = opts.caption_box;
  $("backgroundColour").disabled = $("backgroundOpacity").disabled = !opts.caption_box;
  overlay.hidden = sourceView || !$("burnCaptions").checked;
}
function tab(name) {
  for (const [pane, button] of [
    ["review", "reviewTab"],
    ["transcript", "transcriptTab"],
    ["exports", "exportsTab"],
  ]) {
    $(pane + "Pane").hidden = pane !== name;
    $(button).setAttribute("aria-selected", String(pane === name));
    $(button).tabIndex = pane === name ? 0 : -1;
  }
  if (name === "review") setPreviewStyle();
}
function invalidateSourceReviews() {
  const flags = ["context_reviewed", "single_point_reviewed", "cut_audited", "boundary_reviewed", "audio_edges_checked"];
  for (const clip of project.clips) {
    const reviewed = clip.method === "ollama" || flags.some(f => clip[f]) ||
      clip.audio_alignment != null || clip.caption_timing != null;
    if (reviewed) {
      for (const field of flags) clip[field] = false;
      clip.timing_review = clip.needs_context = true;
      for (const field of ["selection_text", "opening_review", "ending_review", "boundary_review_method",
        "question_start", "answer_end", "focus_conflict"]) delete clip[field];
    }
    for (const field of ["audio_alignment", "audio_edge_methods", "caption_timing", "caption_events"]) delete clip[field];
  }
  for (const field of ["selection_structure", "selection_run_structure", "selection_report", "selection_explanations",
    "selection_decisions", "selection_decisions_key", "timing_review_candidates", "timing_review_key", "selection_warning_run"]) delete project[field];
  const obsolete = project.selection_warnings || [];
  if (project.warnings) project.warnings = project.warnings.filter(w => !obsolete.includes(w));
  delete project.selection_warnings;
}
function drawTranscript() {
  const box = $("transcript");
  box.replaceChildren();
  const search = $("transcriptSearch").value.trim().toLowerCase();
  const matches = project.segments
    .map((s, i) => ({ s, i }))
    .filter(({ s }) => !search || s.text.toLowerCase().includes(search));
  for (const { s, i } of matches.slice(0, transcriptLimit)) {
    const row = node("div", "transcript-entry" + (s.review ? " low" : ""));
    const seek = node("button", "", time(s.start));
    seek.title = "Play from this entry";
    seek.onclick = () => {
      tab("review");
      previewEnd = null;
      clearBoundaryReview();
      $("player").currentTime = s.start;
      $("player")
        .play()
        .catch(() => {});
    };
    const text = node("textarea");
    text.dir = "auto";
    text.value = s.text;
    text.disabled = project.busy;
    text.setAttribute("aria-label", "Transcript at " + time(s.start));
    text.oninput = () => {
      project.segments[i].text = text.value;
      for (const item of project.exports || []) {
        if (s.end > item.start && s.start < item.end) item.edited_locally = true;
      }
      invalidateSourceReviews();
      markDirty();
      drawWarnings(); drawTimingReview();
      for (const id of ["copySelectionDetails", "readSelectionReasons", "retrySavedAudio", "savedAudioRetryNote"])
        $(id).hidden = true;
      drawClips();
      drawContext();
      drawExports();
    };
    row.append(seek, text);
    box.append(row);
  }
  $("moreTranscript").hidden = matches.length <= transcriptLimit;
  $("downloadTranscript").href = "/transcript/" + project.id;
  $("downloadTranscript").hidden = !project.segments.length;
}
function drawExports() {
  const box = $("exports");
  box.replaceChildren();
  const exports = project.exports || [];
  $("exportCount").textContent = exports.length;
  if (!exports.length)
    box.append(node("p", "muted", "Finished videos will appear here."));
  for (const item of [...exports].reverse()) {
    const row = node("div", "export-row");
    const title = node("h4", "", item.title);
    title.dir = "auto";
    row.append(
      title,
      node(
        "p",
        "muted",
        `${time(item.start)} – ${time(item.end)} · ${item.encoder} · ${(item.bytes / 1024 / 1024).toFixed(1)} MB`,
      ),
    );
    const clip = project.clips.find((c) => c.id === item.clip_id);
    const status = !clip ? "removed" : item.edited_locally ||
      clip.start !== item.start || clip.end !== item.end ? "changed" : item.status;
    if (status === "changed")
      row.append(node("p", "warning-tag", "Earlier clip version · export again to include your latest edits."));
    else if (status === "removed")
      row.append(node("p", "muted", "Saved from an earlier cut."));
    else if (status === "legacy")
      row.append(node("p", "muted", "Saved with an earlier app version · compare captions after transcript edits."));
    if (item.cut_needs_review)
      row.append(node("p", "warning-tag", "Review the cut before reusing this export."));
    const links = node("div", "actions");
    for (const ext of ["mp4", "srt", "ass"]) {
      const a = node(
        "a",
        "button " + (ext === "mp4" ? "primary" : "quiet"),
        "Download " + ext.toUpperCase(),
      );
      a.href = `/export/${project.id}/${item.id}.${ext}`;
      a.download = "";
      links.append(a);
    }
    row.append(links);
    box.append(row);
  }
}
function modelChoices(info) {
  $("ollamaModels").replaceChildren();
  for (const name of info.ollama_models) {
    const option = node("option");
    option.value = name;
    $("ollamaModels").append(option);
  }
  availableModels = info.ollama_models;
  if (!project && !userChoseModel && !$("ollama").value) {
    const preferred = ["qwen3.5:9b", "qwen3.5:4b", "qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b", "qwen2.5:7b"]
      .find((name) => info.ollama_models.includes(name));
    if (preferred) $("ollama").value = preferred;
  }
  describeSelection();
}
async function systemCheck(force = false) {
  if (!$("systemDialog").open) $("systemDialog").showModal();
  $("systemResults").textContent = "Checking the installation…";
  const info = await api("/api/diagnostics", force ? {} : undefined);
  const box = $("systemResults");
  box.replaceChildren();
  for (const [name, value] of [
    ["FFmpeg", info.ffmpeg ? "Found" : "Missing"],
    [
      "Arabic subtitle rendering",
      info.subtitles ? "libass available" : "libass missing",
    ],
    ["Whisper", info.whisper || "Not installed"],
    ["YouTube downloader", info.youtube || "Not installed"],
    ["YouTube JavaScript runtime", info.youtube_runtime || "Not installed"],
    ["NVIDIA GPU", info.gpu.join(" | ") || "Not detected"],
    [
      "CUDA",
      `${info.cuda_devices} device(s); ${info.compute_types.join(", ") || "no GPU compute types detected"}`,
    ],
    [
      "NVIDIA encoder in FFmpeg",
      info.nvenc_build ? "Available in this FFmpeg build" : "Not available",
    ],
    ["Ollama version", info.ollama_version || "Not reported"],
    ["Ollama models", info.ollama_models.join(", ") || "None detected"],
    ["Project folder", info.data_folder],
    ["Saving project and job files", info.storage_writable ? "Passed" : "Failed; check the details below"],
  ]) {
    const p = node("p");
    p.append(node("strong", "", name + ": "), document.createTextNode(value));
    box.append(p);
  }
  for (const note of info.notes) box.append(node("p", "muted", note));
  if (!info.storage_writable) box.prepend(node("p", "warning",
    "Close and reopen the app using Open Arabic Clip Studio.bat. This version tests saving before startup and copies blocked saved work to local storage. Original files stay intact. Keep the terminal open to see repair progress or its error."));
  modelChoices(info);
}
$("retryTranscription").onclick = action(async () => {
  if (!project || project.busy) return;
  if (project.segments.length && !confirm("Recognise this recording again using the chosen speech language? This replaces the saved transcript, including text corrections, and rebuilds automatic suggestions. Checked, edited and exported cuts keep their times. Hear their boundaries afterwards.")) return;
  if ($("selectionSettingsDialog").open) $("selectionSettingsDialog").close();
  await submit(project.youtube_url && !project.segments.length ? "youtube" : "transcribe",
               {restart: Boolean(project.segments.length), options: options()});
});
$("clipPreset").onchange = () => {
  const selected = $("clipPreset").value;
  if (selected !== "custom") return setClipLimit(Number(selected));
  $("customTarget").hidden = false;
  $("automaticLimit").select();
};
$("automaticLimit").oninput = describeSelection;
$("ollama").oninput = () => { userChoseModel = true; describeSelection(); };
$("chooseLocalModel").onclick = () => {
  if (!$("selectionSettingsDialog").open) $("importProcessingOptions").open = true;
  $("ollama").focus();
};
$("sourceType").onchange = () => {
  const youtube = $("sourceType").value === "youtube";
  $("localSourceFields").hidden = youtube;
  $("youtubeSourceFields").hidden = !youtube;
  $("createButton").textContent = youtube ? "Download and create project" : "Create project";
};
$("createButton").onclick = action(createProject);
$("openRecordings").onclick = () => $("recordingsDrawer").showModal();
$("closeRecordings").onclick = () => $("recordingsDrawer").close();
$("processingJobs").onclick = () => {
  $("jobsPanel").open = true;
  $("recordingsDrawer").showModal();
};
$("processingCancel").onclick = action(async () => {
  const job = displayedProcessingJob;
  if (!job?.id || !["queued", "running"].includes(job.state) || cancellingProcessingJob) return;
  cancellingProcessingJob = job.id;
  drawProcessingStatus();
  try {
    await api("/api/cancel/"+job.id, {});
    await refresh();
  } finally {
    cancellingProcessingJob = null;
    drawProcessingStatus();
  }
});
$("projects").addEventListener("click", event => {
  if (event.target.closest("button")) $("recordingsDrawer").close();
});
$("focusPlayer").onclick = () => focusPlayer(!$("reviewPane").classList.contains("player-focus"));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("reviewPane").classList.contains("player-focus") &&
      !document.querySelector("dialog[open]")) {
    focusPlayer(false);
    $("focusPlayer").focus();
  }
});
$("newButton").onclick = () => {
  $("recordingsDrawer").close();
  focusPlayer(false);
  $("player").pause(); previewEnd = null; clearBoundaryReview();
  $("importPanel").hidden = false;
  $("workspace").hidden = true;
  $("empty").hidden = true;
  $("closeImport").hidden = !project;
  $("importPanel").scrollIntoView({ behavior: "smooth" });
};
$("closeImport").onclick = () => {
  $("importPanel").hidden = true;
  $("workspace").hidden = !project;
  $("empty").hidden = Boolean(project);
  setPreviewStyle();
};
$("saveButton").onclick = action(save);
$("projectSearch").oninput = () => drawProjects(projectsSnapshot);
$("renameProject").onclick = action(renameProject);
$("deleteProject").onclick = action(() => project && askRemove(project.id, project.name));
$("trashButton").onclick = action(async () => {
  $("trashDialog").showModal();
  $("trashProjects").textContent = "Loading removed projects…";
  await drawTrash();
});
$("closeTrash").onclick = () => $("trashDialog").close();
$("cancelRemove").onclick = () => $("removeDialog").close();
$("confirmRemove").onclick = removeProject;
$("removeDialog").addEventListener("cancel", (event) => {
  if (removing) event.preventDefault();
});
$("addClip").onclick = addClip;
$("suggestAgain").onclick = action(() =>
  submit("select", { options: options() }),
);
$("rebuildSuggestions").onclick = action(() =>
  submit("select", { options: options(), rebuild: true }),
);
function includeShortAnswerLengths() {
  $("minLength").value = "5";
  $("maxLength").value = String(Math.max(180, Number($("maxLength").value) || 180));
}
$("includeShortAnswers").onclick = () => {
  if (project?.busy) return;
  includeShortAnswerLengths();
  notice(`Lengths set to 5–${$("maxLength").value}s. Rebuild suggestions to include complete short answers.`);
};
$("retryShortAnswers").onclick = action(async () => {
  if (!project || project.busy || !project.segments.length) return;
  includeShortAnswerLengths();
  await submit("select", { options: options(), rebuild: true });
});
$("selectionSettings").onclick = () => {
  $("selectionSettingsContent").append($("clipTarget"), $("processingFields"));
  $("selectionSettingsDialog").showModal();
};
$("closeSelectionSettings").onclick = () => $("selectionSettingsDialog").close();
$("selectionSettingsDialog").addEventListener("close", () => {
  $("targetHome").after($("clipTarget"));
  $("processingFieldsHome").after($("processingFields"));
});
$("renderActive").onclick = action(() => exportClips(false));
$("renderChecked").onclick = action(() => exportClips(true));
$("previewButton").onclick = action(() => submit("preview"));
$("relinkButton").onclick = action(async () => {
  const path = prompt("Full path to the original recording:");
  if (path) {
    const pid = project.id;
    const workspace = workspaceGeneration;
    if (dirty) await save();
    if (dirty || workspace !== workspaceGeneration)
      throw Error("Save the latest edits in the intended project before locating its recording.");
    await api("/api/relink/" + pid, { path });
    if (workspace === workspaceGeneration) await openProject(pid, true);
  }
});
$("clipTitle").oninput = () => {
  const c = currentClip();
  if (c) {
    c.title = $("clipTitle").value;
    c.user_edited = true;
    c.context_reviewed = false;
    c.single_point_reviewed = false;
    c.cut_audited = false;
    c.boundary_reviewed = false;
    c.needs_context = true;
    markDirty();
    drawClips();
  }
};
for (const [id, field] of [
  ["clipStart", "start"],
  ["clipEnd", "end"],
  ["startRange", "start"],
  ["endRange", "end"],
]) {
  $(id).onfocus = () => selectTrimEdge(field);
  const update = () => changeBoundary(field, id.endsWith("Range") ? Number($(id).value) : parseCutTime($(id).value));
  if (id.endsWith("Range")) {
    $(id).oninput = update;
    $(id).onkeydown = (event) => {
      const delta = {ArrowLeft:-.05, ArrowDown:-.05, ArrowRight:.05, ArrowUp:.05}[event.key];
      if (!Number.isFinite(delta)) return;
      event.preventDefault();
      const clip = currentClip();
      if (clip) changeBoundary(field, clip[field]+delta);
    };
  } else $(id).onchange = update;
}
$("trimPlayhead").onclick = () => changeBoundary(trimEdge, $("player").currentTime);
$("setStartHere").onclick = () => { selectTrimEdge("start"); changeBoundary("start", $("player").currentTime); };
$("setEndHere").onclick = () => { selectTrimEdge("end"); changeBoundary("end", $("player").currentTime); };
$("trimEarlier").onclick = () => {
  const clip = currentClip();
  if (clip) changeBoundary(trimEdge, Math.max(0, clip[trimEdge] - .5));
};
$("trimLater").onclick = () => {
  const clip = currentClip();
  if (clip) changeBoundary(trimEdge, Math.min(project.meta.duration, clip[trimEdge] + .5));
};
$("includeQuestion").onclick = action(restoreCompletePassage);
$("clipPicker").onchange = () => selectClip($("clipPicker").value);
for (const [view, id] of Object.entries(collectionButtons)) $(id).onclick = () => showCollection(view);
for (const name of ["clips","subtitle","output"]) $(name+"Tab").onclick = () => editorTab(name);
$("playStart").onclick = () => playClipEdge("start");
$("playClip").onclick = () => play(false);
$("playEnd").onclick = () => playClipEdge("end");
$("pausePlayback").onclick = () => $("player").pause();
$("playContext").onclick = () => play(true);
$("hearEdge").onclick = () => playBoundary(trimEdge);
$("hearStartContext").onclick = () => playBoundary("start");
$("hearEndContext").onclick = () => playBoundary("end");
$("previewMode").onchange = setPreviewStyle;
$("copyCutDetails").onclick = showCutDetails;
$("copySelectionDetails").onclick = showSelectionDetails;
$("readSelectionReasons").onclick = showRejectionReasons;
$("retrySavedAudio").onclick = action(() =>
  submit("select", {replay:true}));
$("importReviewedClips").onclick = action(async () => {
  if (!project || project.busy || operationBusy || saving) return;
  if (dirty) throw Error("Save your edits before importing reviewed clips.");
  $("reviewedClipsFile").click();
});
$("reviewedClipsFile").onchange = action(async () => {
  const input = $("reviewedClipsFile"), file = input.files[0];
  input.value = "";
  if (!file || !project || project.busy || operationBusy || saving) return;
  if (dirty) throw Error("Save your edits before importing reviewed clips.");
  if (file.size > 32768) throw Error("Choose a reviewed clips JSON file smaller than 32 KB.");
  const pid = project.id, revision = project.revision, workspace = workspaceGeneration;
  operationBusy = true;
  $("importReviewedClips").disabled = true;
  try {
    let plan;
    try { plan = JSON.parse(await file.text()); }
    catch { throw Error("This is not a valid reviewed clips file."); }
    if (workspace !== workspaceGeneration || project?.id !== pid) return;
    await submit("reviewed", {revision, plan});
  } finally {
    operationBusy = false;
    $("importReviewedClips").disabled = !project || project.busy || !project.segments.length;
  }
});
$("downloadDiagnostics").onclick = action(async () => {
  if (diagnosticBusy || project?.busy) return;
  const snapshot = project, pid = snapshot?.id, revision = snapshot?.revision;
  diagnosticBusy = true;
  updateDiagnosticsButton();
  try {
    const response = await fetch("/api/diagnostic-bundle"+(pid ? "/"+pid : ""), {method:"POST",
      headers:{"Content-Type":"application/json","X-Studio-Token":token},
      body:JSON.stringify({revision,client:{app_version:document.querySelector("h1 small").textContent,
        preview_mode:$("previewMode").value, active_tab:document.querySelector(".tabs [aria-selected='true']")?.id,
        unsaved_changes:dirty}})});
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.error || "Could not prepare the diagnostic download.");
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = "ArabicClipStudio_Diagnostics.zip";
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    notice(pid ? "Diagnostics downloaded: reports, saved AI replies, logs and audio around both cut edges. This ZIP may contain private speech. Review it before sharing. Unsaved edits are excluded."
      : "System diagnostics downloaded. Open a project to include its clip decisions, transcript and audio context.");
  } finally {
    diagnosticBusy = false;
    updateDiagnosticsButton();
  }
});
$("closeCutDetails").onclick = () => $("cutDetailsDialog").close();
$("copyCutText").onclick = action(async () => {
  try { await navigator.clipboard.writeText($("cutDetailsText").value); $("copyCutText").textContent="Copied"; }
  catch { $("cutDetailsText").focus(); $("cutDetailsText").select(); notice("Text selected. Press Ctrl+C to copy it."); }
});
$("player").addEventListener("playing", () => {
  updatePlaybackControls();
  if (previewFrame === null) stopPreviewAtEnd();
});
$("player").addEventListener("pause", () => {
  if (previewFrame !== null) cancelAnimationFrame(previewFrame);
  previewFrame = null;
  updatePlaybackControls();
});
$("player").addEventListener("ended", () => {
  previewEnd = null;
  if (previewFrame !== null) cancelAnimationFrame(previewFrame);
  previewFrame = null;
  updatePlaybackControls();
});
$("player").ontimeupdate = () => {
  const video = $("player");
  $("clock").textContent = time(video.currentTime);
  $("captionText").textContent = captionAt(video.currentTime);
  updateBoundaryReview();
  finishPreviewAtEnd();
};
$("player").onerror = () => {
  const code = $("player").error?.code;
  $("previewError").hidden = !project?.source || code === 1;
  $("previewErrorText").textContent = code === 2
    ? "Playback lost its connection. Keep the app terminal open and try Retry playback. If you moved the recording, use Locate moved recording."
    : "The browser could not read this recording. Try Retry playback or Make compatible preview. If you moved the file, use Locate moved recording.";
};
$("player").onloadeddata = () => { $("previewError").hidden = true; setPreviewStyle(); };
$("player").onloadedmetadata = () => {
  const clip = currentClip(), player = $("player");
  if (clip && player.dataset.recording === project?.source) {
    player.currentTime = clip.start;
    displayedClipId = clip.id;
  }
  setPreviewStyle();
};
$("retryPlayback").onclick = () => {
  const player = $("player"), position = player.currentTime;
  const workspace = workspaceGeneration;
  player.addEventListener("loadedmetadata", () => {
    if (workspace === workspaceGeneration)
      player.currentTime = Math.min(position, player.duration || position);
  }, { once: true });
  player.load();
};
$("player").onkeydown = (e) => {
  if (e.key.toLowerCase() === "i") {
    e.preventDefault();
    changeBoundary("start", $("player").currentTime);
  }
  if (e.key.toLowerCase() === "o") {
    e.preventDefault();
    changeBoundary("end", $("player").currentTime);
  }
};
$("speed").onchange = () => {
  $("player").playbackRate = Number($("speed").value);
};
for (const id of [
  "layout",
  "quality",
  "cropPosition",
  "fontSize",
  "captionMargin",
  "burnCaptions",
  ...Object.keys(captionFields),
])
  $(id).oninput = () => { setPreviewStyle(); storeJSON("acs-caption-preset", renderOptions()); };
$("resetCaptionStyle").onclick = () => { applyCaptionPreset(); storeJSON("acs-caption-preset", renderOptions()); setPreviewStyle(); };
$("clearMessages").onclick = () => {
  for (const job of jobsSnapshot) if (!["queued", "running"].includes(job.state)) hiddenJobs.add(job.id);
  rememberMessages(); drawJobs(jobsSnapshot); notice("");
};
$("dismissWarnings").onclick = () => {
  for (const message of project?.warnings || []) hiddenWarnings.add(warningIdentity(message));
  rememberMessages(); drawWarnings();
};
bindTabKeyboard(["reviewTab","transcriptTab","exportsTab"], id => tab(id.replace("Tab","")));
bindTabKeyboard(["clipsTab","subtitleTab","outputTab"], id => editorTab(id.replace("Tab","")));
$("reviewTab").onclick = () => tab("review");
$("transcriptTab").onclick = () => tab("transcript");
$("exportsTab").onclick = () => tab("exports");
$("transcriptSearch").oninput = () => {
  transcriptLimit = 120;
  drawTranscript();
};
$("moreTranscript").onclick = () => {
  transcriptLimit += 120;
  drawTranscript();
};
$("diagnosticsButton").onclick = action(() => systemCheck());
$("refreshSystem").onclick = action(() => systemCheck(true));
$("closeSystem").onclick = () => $("systemDialog").close();
$("startLocalAI").onclick = action(async () => {
  $("startLocalAI").disabled = true;
  try {
    const info = await api("/api/local-ai", {model: $("ollama").value.trim()});
    modelChoices(info);
    if ($("systemDialog").open) await systemCheck(true);
    notice("Local AI is available. Rebuild suggestions to reuse the saved transcript.");
  } catch (error) {
    $("systemResults").append(node("p", "warning", error.message));
    throw error;
  } finally { $("startLocalAI").disabled = false; }
});
window.addEventListener("beforeunload", (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});
window.addEventListener("resize", () => { syncStickyOffsets(); setPreviewStyle(); });
syncStickyOffsets();
if (typeof ResizeObserver !== "undefined") {
  const stickySizes = new ResizeObserver(syncStickyOffsets);
  stickySizes.observe(document.querySelector("header"));
  stickySizes.observe($("processingStatus"));
}
if (typeof ResizeObserver !== "undefined") new ResizeObserver(setPreviewStyle).observe($("previewStage"));
(async () => {
  applyCaptionPreset(storedJSON("acs-caption-preset", {}));
  await refresh();
  const remembered = storedText("acs-project");
  if (remembered) {
    try {
      await openProject(remembered);
    } catch {
      storeText("acs-project", null);
    }
  }
  api("/api/diagnostics")
    .then(modelChoices)
    .catch(() => { availableModels = []; describeSelection(); });
  setInterval(refresh, 1800);
})().catch((e) => notice(e.message, true));
