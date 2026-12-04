"use strict";

const element = id => document.getElementById(id);
const state = { workspaces: [], captures: [], scans: [], visitFilter: "", survey: null, current: null, spots: [], tools: {}, points: [], pixel: null, results: [], visibleResults: null, active: null, tab: "measure", batch: null };
const labels = {
  x:"Native detector column", y:"Native detector row", fit_x:"Fitting column", fit_y:"Fitting row",
  check_x:"Verification column", check_y:"Verification row", window:"Apodization",
  band_lower_per_um:"Lower band · cycles/µm", band_upper_per_um:"Upper band · cycles/µm",
  minimum_line_dn:"Minimum measured line · DN",

  minimum_cover:"Required coverage", min_coverage:"Required scale support",
  minimum_support:"Required image support", blue_trace_threshold:"Blue trace-cue threshold",
  half_width_mm:"Sample half-width (mm)", spacing_mm:"Station spacing (mm)",
  min_change:"Minimum crossing contrast", shift_x:"Horizontal shift (px)", shift_y:"Vertical shift (px)",
  second_shift_x:"Second photo horizontal shift (px)", second_shift_y:"Second photo vertical shift (px)",
  overlap_difference:"Overlap light difference", dark_limit:"Maximum groove light",
  datum_span_mm:"Datum span (mm)", level_tolerance_mm:"Allowed repeat difference (mm)",
  carrier_bin:"Physical sideband centre (bin)", half_band_bins:"Retained half-band (bins)",
  distance_um:"Signed plane distance (µm)", fringe_visibility:"Measured fringe visibility",
  ruler_tick_step_mm:"Marked ruler interval (mm)",
  hole_floor:"Opening light floor", pressure_dark:"Dark contact code", min_contact_px:"Minimum contact (px)",
  code_delta:"Reportable code difference", minimum_pair_support:"Minimum common support",
  gap_ceiling:"Dark gap light threshold",
  cell_px:"Section cell size (px)", rim_px:"Optical border width (px)", minimum_light:"Minimum original light",
  descriptor:"Image cue", radius:"Sampling radius (px)", gain_limit:"Maximum channel gain",
  max_conflict:"Maximum luminance difference", delta_light:"Luminance change limit",
  footprint_px:"Search footprint (px)", minimum_pixels:"Minimum pixels", reference_area_mm2:"Known area (mm²)",
  magenta_floor:"Copper tone colour cue", cyan_floor:"Cyan contrast", threshold_margin:"Cue ambiguity",
  minimum_clearance_mm:"Minimum image margin (mm)", maximum_blue_trace_cue:"Maximum blue trace cue",
};
const palettes = {
  relief:"linear-gradient(90deg,#1a2632,#315856,#769071,#d2bd83,#fcf0ca)",
  icefire:"linear-gradient(90deg,#0a2953,#61b4de,#f5f6f1,#bb3a45,#5b0a21)",
  gray:"linear-gradient(90deg,#161719,#f8f8f8)",
  moss:"linear-gradient(90deg,#0a181a,#167053,#abc069,#f9efa7)",
};
const tabs = ["measure", "results", "exchange"];

const fetchJSON = async (url, opts = {}) => {
  const response = await fetch(url, opts);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request did not complete.");
  return data;
};
const json = (body, method = "POST") => ({ method, headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
const capURL = (id, suffix) => "/api/captures/" + id + "/" + suffix;
const resURL = (id, suffix = "") => "/api/results/" + id + (suffix ? "/" + suffix : "");
const surveyURL = (suffix = "") => "/api/workspaces/" + state.survey.id + (suffix ? "/" + suffix : "");
const operation = () => element("operation").value;
const op = () => state.tools[operation()];
const make = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const itemLabel = (key) => labels[key] || key.replaceAll("_", " ");
const valueLabel = value => value === null || value === undefined ? "—" : typeof value === "boolean" ? (value ? "Yes" : "No") : typeof value === "object" ? JSON.stringify(value) : String(value);
const err = error => notice(error.message, true);

function notice(value, error = false) {
  element("notice").textContent = value;
  element("notice").classList.toggle("error", error);
}
function longDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString([], {hour12:false});
}
function option(value, title) {
  const item = make("option", title);
  item.value = value;
  return item;
}
function settings(values) {
  return new URLSearchParams(values).toString();
}
function setTools(tools) {
  state.tools = tools;
  const groups = new Map();
  const options = [];
  for (const [id, tool] of Object.entries(tools)) {
    if (!groups.has(tool.group)) {
      const group = make("optgroup");
      group.label = tool.group;
      groups.set(tool.group, group);
      options.push(group);
    }
    groups.get(tool.group).append(option(id, tool.title));
  }
  const selector = element("operation");
  selector.replaceChildren(...options);
  selector.value = "stage-card";
}
async function listSurveys() {
  const data = await fetchJSON("/api/workspaces");
  state.workspaces = data.workspaces;
  const picker = element("survey-select");
  picker.replaceChildren(option("", "Choose a batch"), ...data.workspaces.map(item => option(item.id, item.title)));
  if (state.survey) picker.value = state.survey.id;
}
async function loadSurvey(id, selected) {
  const [data, index] = await Promise.all([fetchJSON("/api/workspaces/" + id),fetchJSON("/api/workspaces/" + id + "/delay-scans")]);
  state.scans = index.scans;
  state.visitFilter = String(state.scans.find(scan => scan.members.includes(selected))?.id || state.scans[0]?.id || "");
  const visit = element("capture-sweep");
  visit.replaceChildren(option("","All captures"), ...state.scans.map(scan => option(scan.id,scan.name + " · " + scan.count)));
  visit.value = state.visitFilter;
  element("capture-sweep-wrap").hidden = state.scans.length === 0;
  state.survey = data.workspace;
  state.captures = data.captures;
  state.current = null;
  state.active = null;
  state.visibleResults = null;
  state.results = [];
  state.spots = [];
  element("findings-filter").reset();
  element("filter-count").hidden = true;
  element("capture-history").open = false;
  element("capture-history-list").replaceChildren();
  element("survey-select").value = id;
  element("survey-title").textContent = data.workspace.title;
  element("survey-location").textContent = data.workspace.location || "Local optical batch";
  element("upload-capture").disabled = false;
  element("saved-detail").hidden = true;
  resetMarks();
  paintCaptures();
  if (state.captures.length) {
    await selectCapture(state.captures.find(item => item.id === selected) || state.captures[0]);
  } else {
    element("download-native-photo").hidden = true;
    element("download-native-mask").hidden = true;
    element("figure").hidden = true;
    element("empty-view").hidden = false;
    element("capture-name").textContent = "Original detector image";
    element("capture-info").textContent = "Import a detector image.";
    updateFields();
  }
  await listFindings();
  updateFields();
  remember();
}
function remember() {
  if (state.survey) localStorage.setItem("delayatlas-last", JSON.stringify({survey:state.survey.id,capture:state.current?.id}));
}
function paintCaptures() {
  const current = state.current?.id;
  const group = state.scans.find(scan => String(scan.id) === state.visitFilter);
  const listed = group ? group.members.map(id => state.captures.find(item => item.id === id)).filter(Boolean) : state.captures;
  const list = listed.map(item => {
    const button = make("button", undefined, "capture-button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(item.id === current));
    const preview = make("img");
    preview.alt = "";
    preview.loading = "lazy";
    preview.src = capURL(item.id, "view.png") + "?view=original";
    const desc = make("span");
    const name = make("strong", item.measurement.name);
    const timestamp = make("small", item.measurement.captured_at.substring(11,16) + " UTC · " + item.width + "×" + item.height);
    desc.append(name, timestamp);
    button.append(preview, desc);
    button.addEventListener("click", () => selectCapture(item).catch(err));
    return button;
  });
  element("capture-list").replaceChildren(...list);
}
async function selectCapture(item) {
  state.current = item;
  resetMarks();
  paintCaptures();
  element("capture-name").textContent = item.measurement.name;
  const stock = item.measurement.specimen_kind === "unrecorded" ? "" : " · " + item.measurement.specimen_kind;
  const light = (item.measurement.light_mode === "unrecorded" ? "" : " · " + item.measurement.light_mode) + stock;
  element("capture-info").textContent = longDate(item.measurement.captured_at) + light + " · " + item.measurement.mm_per_pixel + " mm/px · " + Math.round(item.valid_fraction * 100) + "% valid" + (item.measurement.synthetic ? " · Synthetic exercise" : "");

  element("empty-view").hidden = true;
  element("figure").hidden = false;
  updateFields();
  showTab("measure");
  await Promise.all([paintView(), listSpots()]);
  remember();
}
async function paintView() {
  const item = state.current;
  if (!item) return;
  element("download-native-photo").href = capURL(item.id,"original");
  element("download-native-mask").href = capURL(item.id,"original?kind=mask");
  element("download-native-mask").hidden = !item.measurement.support_sha256;
  element("download-native-photo").hidden = false;
  const view = element("view-style").value;
  const palette = element("palette").value;
  const response = await fetch(capURL(item.id,"view.png") + "?" + settings({view,palette}));
  if (!response.ok) throw new Error("The selected frame could not be displayed.");
  const blob = await response.blob();
  if (state.current?.id !== item.id || view !== element("view-style").value || palette !== element("palette").value) return;
  const image = element("capture-image");
  const fresh = URL.createObjectURL(blob);
  if (image.dataset.blob) URL.revokeObjectURL(image.dataset.blob);
  image.dataset.blob = fresh;
  image.src = fresh;
  const lower = response.headers.get("X-Display-Lower"), upper = response.headers.get("X-Display-Upper");
  element("scale-left").textContent = lower === null ? (view === "support" ? "Detector support" : "Original image") : lower + " luminance";
  element("scale-right").textContent = upper === null ? "" : upper;
  element("gradient").hidden = lower === null;
  element("gradient").style.background = palettes[palette];
  drawOverlay();
}
function resetMarks() {
  state.points = [];
  state.pixel = null;
  element("clear-marks").disabled = true;
  element("save-spot").disabled = true;
  element("point-reading").textContent = "";
  element("marks-status").textContent = "";
  drawOverlay();
}
function drawOverlay() {
  const canvas = element("overlay");
  const active = state.current;
  if (!active) return;
  canvas.width = active.width;
  canvas.height = active.height;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.points.length) return;
  const coords = state.points;
  context.strokeStyle = "#ecf4c2";
  context.fillStyle = "#e9d48d55";
  context.lineWidth = Math.max(1, canvas.width / 450);
  context.beginPath();
  context.moveTo(coords[0][0], coords[0][1]);
  for (const [x,y] of coords.slice(1)) context.lineTo(x,y);
  if (op()?.drawing === "polygon" && coords.length >= 3) {
    context.closePath();
    context.fill();
  }
  context.stroke();
  for (const [x,y] of coords) {
    context.fillStyle = "#faeec7";
    context.beginPath();
    context.arc(x,y,Math.max(2,canvas.width / 200),0,2*Math.PI);
    context.fill();
  }
}
function pointer(event) {
  const bounds = element("overlay").getBoundingClientRect();
  const item = state.current;
  if (!item || !bounds.width || !bounds.height) return null;
  const x = Math.max(0, Math.min(item.width - 1, Math.floor((event.clientX - bounds.left) * item.width / bounds.width)));
  const y = Math.max(0, Math.min(item.height - 1, Math.floor((event.clientY - bounds.top) * item.height / bounds.height)));
  return [x,y];
}
async function pick(event) {
  const item = state.current;
  const mark = pointer(event);
  if (!mark || !item) return;
  state.pixel = mark;
  if (op().drawing !== "none") {
    if ((op().drawing === "pair" && state.points.length === 2) || op().drawing === "point") state.points = [];
    if (state.points.length < 24) state.points.push(mark);
    element("clear-marks").disabled = !state.points.length;
    element("marks-status").textContent = state.points.length + (state.points.length === 1 ? " mark" : " marks");
    drawOverlay();
  }
  await readNativePoint(item,mark);
}
async function readNativePoint(item,mark) {
  const observed = await fetchJSON(capURL(item.id,"read") + "?" + settings({x:mark[0],y:mark[1]}));
  if (state.current?.id !== item.id || state.pixel !== mark) return;
  element("point-reading").textContent = "Pixel " + mark.join(", ") + " · " + (observed.centre_rgb === null ? "Unmeasured" : "RGB " + observed.centre_rgb.join(" / "));
  element("save-spot").disabled = !observed.valid;
}
async function listSpots() {
  const item = state.current;
  if (!item) {
    element("spots").replaceChildren();
    return;
  }
  const data = await fetchJSON(capURL(item.id,"spots"));
  if (state.current?.id !== item.id) return;
  state.spots = data.spots;
  const sheet = element("spot-contact");
  sheet.hidden = !state.spots.length;
  sheet.href = capURL(item.id,"spot-sheet.png");
  element("spots").replaceChildren(...data.spots.map(spot => {
    const marker = make("div", spot.title, "spot-item");
    marker.append(make("small", spot.x + ", " + spot.y + " · " + "RGB " + valueLabel(spot.observed.median_rgb)));
    return marker;
  }));
}
function configureField(key, initial) {
  const label = make("label", itemLabel(key), "field");
  const options = {window:["hann","rectangular","common"], descriptor:["blue_trace","copper_tone","shade"], model:["translation","rigid","affine"], palette:Object.keys(palettes)};
  const entry = options[key] ? make("select") : make("input");
  if (options[key]) entry.append(...options[key].map(value => option(value,value)));
  if (typeof initial === "number") {
    entry.type = "number";
    entry.step = "any";
  }
  entry.value = initial;
  entry.dataset.parameter = key;
  label.append(entry);
  return label;
}
function updateFields() {
  const tool = op();
  if (!tool) return;
  const instructions = {
    polygon:"Click three or more vertices to draw a measurement area. No marks selects the full frame.",
    line:"Click along the trace to add vertices. No marks uses the suggested line.",
    pair:"Click the two required locations on the image.",
    point:"Choose the measured source pixel.",
    none:"Click a pixel for a RGB reading.",
  };
  element("drawing-instructions").textContent = {
    "stage-card":"Decode the photographed path marks and detector locators on the selected original.",
    "scan-audit":"Choose a visit. Review the actual signed range, step, and detector positions observed at every delay.",
    "original-trace":"Click a native detector site. The trace leaves gaps where its original mask excludes an observation.",
    "positive-spectrum":"Click a detector site. The selected visit must retain uniform observed optical delays at that position.",
    "band-map":"Select a wavenumber interval and native detector region. The map preserves missing support.",
    "spatial-origin":"Set two competing bands and click a detector site to read its attributed sample zone.",
    "reference-calibration":"Enter separate fitting and verification references. The second line checks the estimated OPD scale.",
    "range-resolution":"Choose a detector site and shorter OPD range. Both spectra reuse actual positions from one visit.",
    "alias-witness":"Choose two independent visits with different encoded increments to test whether the coarse line is folded.",
    "repeat-spectrum":"Choose a base and independent return. The check compares spectral phase at signed zero and modulation.",
    "aperture-budget":"Compare originally acquired apertures, windows and steps against frequency, width and exposure limits.",
    "common-apodization-folio":"One adopted nonnegative symmetric unit-sum window is applied to every card site. Choose the originating visit; the folio reports which promises it certifies and the measured cost.",
    "folio-return":"Choose the originating visit and one independent return. Every promised line is rechecked at its own native site under the same adopted window; a strong line never certifies a missing weak one and gaps stay unproven.",
  }[operation()] || instructions[tool.drawing];
  element("parameter-fields").replaceChildren(...Object.entries(tool.defaults).map(([field, value]) => configureField(field,value)));
  element("advanced").value = "";
  const examples = {
    scale:{references:[{points:[[23,35],[236,35]],length_mm:21.3}]},

  };
  element("advanced").placeholder = JSON.stringify(examples[operation()] || {});
  configureControlPatches(state.current?.measurement.synthetic && examples[operation()]);
  const others = state.captures.filter(item => item.id !== state.current?.id);
  const extra = element("other-captures");
  if (tool.scan_groups) {
    const available = state.scans.filter(scan => scan.count >= 9 && scan.count <= 42);
    const current = available.find(scan => scan.members.includes(state.current?.id));
    const withId = id => available.find(scan => scan.id === id);
    const preferred = operation() === "reference-calibration" && state.current?.measurement.synthetic ? withId(3) : current;
    const left = preferred || available[0];
    const preferredReturn = ["alias-witness","aperture-budget"].includes(operation()) ? withId(2) : withId(6);
    const right = (state.current?.measurement.synthetic && preferredReturn?.id !== left?.id ? preferredReturn : null)
      || available.find(scan => scan.id !== left?.id);
    const fields = (tool.scan_groups === 1 ? [left] : [left,right]).map((scan,index) => {
      const label = make("label",index ? "Independent optical visit" : "Optical visit");
      const choice = make("select");
      choice.classList.add("sweep-source");
      choice.append(option("","Choose an optical visit"), ...available.map(group =>
        option(group.id,group.name + " · " + group.count + " originals")));
      choice.value = scan?.id || "";
      label.append(choice);
      return label;
    });
    extra.replaceChildren(...fields);
  } else if (tool.maximum === 2) {
    const choice = make("select");
    choice.id = "secondary";
    choice.append(option("","Choose a capture"), ...others.map(x => option(x.id,x.measurement.name)));
    const label = make("label","Second capture");
    label.append(choice);
    extra.replaceChildren(label);
  } else {
    extra.replaceChildren();
  }
  element("preview").disabled = !state.current;
  element("save").disabled = !state.current;
  element("analysis-result").hidden = true;
}
function configureControlPatches(example) {
  const container = element("control-patches");
  container.replaceChildren();
  container.hidden = !example;
  if (!example) return;
  const demo = make("button", "Load exercise positions");
  demo.type = "button";
  demo.addEventListener("click", () => {
    element("advanced").value = JSON.stringify(example,null,2);
    element("clear-marks").click();
    notice("Exercise positions loaded.");
  });
  container.append(demo);
}

function inputForMeasurement(save) {
  const selected = state.current;
  const tool = op();
  if (!selected) throw new Error("Choose a capture first.");
  let captures = [selected.id];
  if (tool.scan_groups) {
    const chosen = [...document.querySelectorAll(".sweep-source")].map(select => Number(select.value));
    if (chosen.includes(0) || new Set(chosen).size !== tool.scan_groups) throw new Error("Choose distinct optical visits.");
    captures = chosen.flatMap(id => state.scans.find(scan => scan.id === id).members);
  } else if (tool.maximum === 2 && element("secondary")?.value) {
    captures.push(element("secondary").value);
  }
  const params = {};
  for (const input of document.querySelectorAll("[data-parameter]")) {
    if (!input.value || input.disabled) continue;
    params[input.dataset.parameter] = input.type === "number" ? Number(input.value) : input.value;
  }
  const custom = element("advanced").value.trim();
  if (custom || operation() === "scale") {
    const advanced = JSON.parse(custom || element("advanced").placeholder);
    if (!advanced || typeof advanced !== "object" || Array.isArray(advanced)) throw new Error("Advanced parameters must be a JSON object.");
    Object.assign(params, advanced);
  }
  if (state.points.length) {
    if (tool.drawing === "pair" && state.points.length !== 2) throw new Error("Mark two locations on the image.");
    if (tool.drawing === "line" && state.points.length < 2) throw new Error("Mark at least two profile points.");
    if (tool.drawing === "polygon" && state.points.length < 3) throw new Error("Mark at least three polygon vertices.");
    if (tool.drawing === "pair") params.markers = state.points;
    else if (tool.drawing === "point") [params.x,params.y] = state.points[0].map(Math.round);
    else if (tool.drawing !== "none") params.points = state.points;
  }
  if (captures.length < tool.minimum) throw new Error("Select at least " + tool.minimum + " captures.");
  return { operation:operation(), captures, params, save };
}
function metrics(target, statistics) {
  const stats = make("div",undefined,"metrics");
  for (const [name,value] of Object.entries(statistics || {})) {
    const metric = make("div", undefined, "metric");
    metric.append(make("strong",valueLabel(value)), make("small",itemLabel(name)));
    stats.append(metric);
  }
  target.replaceChildren(stats);
}
function profileChart(item) {
  const values =  item.blue_trace_cue || item.reference_blue_trace_cue || item.luminance;
  if (!Array.isArray(values)) return null;
  const finite = values.filter(x => x !== null);
  if (!finite.length) return null;
  const canvas = make("canvas",undefined,"profile-chart");
  canvas.width = 360;
  canvas.height = 120;
  const draw = canvas.getContext("2d");
  const min = Math.min(...finite), max = Math.max(...finite);
  draw.strokeStyle = "#a9e5ae";
  draw.lineWidth = 1.7;
  draw.beginPath();
  let pen = false;
  for (const [index,value] of values.entries()) {
    if (value === null) {pen = false; continue;}
    const x = 8 + index / Math.max(1, values.length - 1) * 344;
    const y = 109 - (value - min) / Math.max(0.01,max - min) * 98;
    if (!pen) draw.moveTo(x,y);
    else draw.lineTo(x,y);
    pen = true;
  }
  draw.stroke();
  return canvas;
}
function opticalChart(profile) {
  const figure = make("figure",undefined,"spectral-figure");
  const canvas = make("canvas");
  canvas.width = 580;
  canvas.height = 228;
  canvas.setAttribute("role","img");
  canvas.setAttribute("aria-label",profile.value_label + " by " + profile.axis_label);
  const draw = canvas.getContext("2d");
  const traces = [profile.amplitude,profile.reference_amplitude].filter(Boolean);
  const values = traces.flat().filter(Number.isFinite);
  const xMin = profile.axis[0], xMax = profile.axis.at(-1);
  const lower = Math.min(...values,0);
  const upper = Math.max(...values,1);
  const x = value => 50 + (value-xMin) / Math.max(.001,xMax-xMin) * 510;
  const y = value => 190 - (value-lower) / Math.max(.001,upper-lower) * 162;
  draw.font = "15px system-ui";
  draw.fillStyle = "#56707c";
  draw.fillText(profile.value_label,50,19);
  draw.fillText(profile.axis_label,185,222);
  for (let it=0; it<=4; it++) {
    const sample=xMin + it * (xMax-xMin) / 4;
    draw.beginPath();
    draw.strokeStyle = "#d4e2e4";
    draw.moveTo(x(sample),28);
    draw.lineTo(x(sample),190);
    draw.stroke();
    draw.fillText(Number(sample.toPrecision(3)).toString(),x(sample)-13,207);
  }
  for (let it=0; it<=4; it++) {
    const amplitude=lower + it * (upper-lower) / 4;
    draw.beginPath();
    draw.moveTo(50,y(amplitude));
    draw.lineTo(560,y(amplitude));
    draw.stroke();
    draw.fillText(Number(amplitude.toPrecision(3)).toString(),3,y(amplitude)+5);
  }
  traces.forEach((trace,index) => {
    draw.strokeStyle = index ? "#ae4e23" : "#146884";
    draw.lineWidth = 2.5;
    draw.beginPath();
    let open = false;
    trace.forEach((value,ix) => {
      if (!Number.isFinite(value)) {open=false; return;}
      const pt = [x(profile.axis[ix]),y(value)];
      if (open) draw.lineTo(...pt); else draw.moveTo(...pt);
      open = true;
    });
    draw.stroke();
  });
  figure.append(canvas);
  if (profile.reference_label) figure.append(make("figcaption","Blue: full measured aperture. Rust: "+profile.reference_label+"."));
  return figure;
}
function verdictBanner(held, heldText, failedText) {
  const node = make("p", held ? heldText : failedText, "verdict " + (held ? "verdict-ok" : "verdict-warn"));
  return node;
}
function folioCriteria(card) {
  const block = make("div", undefined, "folio-card");
  const fine = card.doublet, weak = card.weak_line;
  block.append(verdictBanner(weak.weak_line_promise_held,
    "Weak-line promise HELD: the 4-DN 0.57 line is supported against a ≤ 1 DN strong-line leakage floor.",
    "Weak-line promise NOT held on these originals."));
  block.append(verdictBanner(fine.fine_doublet_promise_held,
    "Fine-doublet promise HELD: two narrow actual responses pass every doublet margin.",
    "Fine-doublet promise NOT fully held: the two lines stay distinct but the strict side-ratio margin is exceeded."));
  const rows = [
    ["Reference gain at 0.47 (DN)", card.reference_gain_dn, card.reference_gain_in_band, card.reference_gain_band.join(" – ")],
    ["Reference leakage max (DN)", card.reference_leakage_max_dn, card.reference_leakage_within_cap, "≤ " + card.reference_leakage_cap_dn + " at " + card.reference_leakage_at_per_um],
    ["Doublet 0.45/0.49 response (DN)", fine.response_0p45_dn + " / " + fine.response_0p49_dn, fine.reference_response_within_cap, "≤ " + fine.reference_response_cap_dn],
    ["Doublet centers 0.265 / 0.345 (DN)", fine.center_0p265_dn + " / " + fine.center_0p345_dn, fine.centers_above_minimum, "≥ " + fine.center_minimum_dn.join(" / ")],
    ["Worst doublet side/center ratio", Math.max(...Object.values(fine.side_to_center_ratios)), fine.side_ratio_within_cap, "≤ " + fine.side_ratio_cap],
    ["Two distinct actual doublet peaks", fine.two_distinct_actual_peaks ? "yes" : "no", fine.two_distinct_actual_peaks, "0.265 and 0.345 separately resolved"],
    ["Weak peak at 0.57 (DN)", weak.detected_peak ? weak.detected_peak.magnitude_dn : "none", weak.peak_above_minimum, "≥ " + weak.minimum_peak_dn + " within ±" + weak.location_tolerance_per_um],
  ];
  const table = make("table");
  table.append(make("tr"));
  table.querySelector("tr").append(make("th", "Card check"), make("th", "Measured"), make("th", "Pass"), make("th", "Card margin"));
  for (const [name, value, pass, margin] of rows) {
    const tr = make("tr");
    tr.append(make("td", name), make("td", valueLabel(value)),
      make("td", pass ? "pass" : "fail", pass ? "pass" : "fail"), make("td", margin));
    table.append(tr);
  }
  block.append(table);
  const peakDetail = make("details");
  peakDetail.append(make("summary", "Resolved doublet and weak-line peak detail"));
  const detail = make("div", undefined, "table-scroll");
  const dt = make("table");
  dt.append(make("tr"));
  dt.querySelector("tr").append(make("th", "Feature"), make("th", "Wavenumber"), make("th", "DN"), make("th", "Offset"));
  for (const [label, peak] of [["Doublet peak 1", fine.peak_near_0p265], ["Doublet peak 2", fine.peak_near_0p345], ["Weak-line peak", weak.detected_peak]]) {
    const tr = make("tr");
    tr.append(make("td", label), make("td", peak ? peak.sigma_per_um : "—"),
      make("td", peak ? peak.magnitude_dn : "—"), make("td", peak ? peak.offset_per_um : "—"));
    dt.append(tr);
  }
  detail.append(dt);
  peakDetail.append(detail);
  block.append(peakDetail);
  return block;
}
function returnVerdictTable(report) {
  const block = make("div", undefined, "folio-card");
  const stat = report.statistics;
  block.append(verdictBanner(stat.every_promised_line_present,
    "Every promised line is present on this independent return under the adopted window.",
    stat.any_line_unproven
      ? "At least one promised line is unproven because required native observations are missing."
      : "At least one promised line is not established on this independent return."));
  for (const [site, detail] of Object.entries(report.return_verdicts)) {
    const section = make("details");
    section.open = true;
    const summary = make("summary", `${site} · native (${detail.xy.join(", ")})${detail.missing_exposures ? " · " + detail.missing_exposures + " missing exposures" : ""}`);
    section.append(summary);
    const table = make("table");
    table.append(make("tr"));
    table.querySelector("tr").append(make("th", "Target /µm"), make("th", "Status"),
      make("th", "Detected peak"), make("th", "Exact DN"), make("th", "Phase °"), make("th", "Note"));
    for (const line of detail.lines) {
      const tr = make("tr");
      const peak = line.detected_peak;
      tr.append(make("td", line.target_per_um),
        make("td", line.status, "status " + line.status.replace("_", "-")),
        make("td", peak ? `${peak.sigma_per_um} (${peak.magnitude_dn} DN)` : "—"),
        make("td", line.exact_response ? line.exact_response.magnitude_dn : "—"),
        make("td", line.exact_response ? line.exact_response.phase_deg : "—"),
        make("td", line.reason || ""));
      table.append(tr);
    }
    section.append(table);
    block.append(section);
  }
  return block;
}
function windowTable(report) {
  const details = make("details");
  details.append(make("summary", "Adopted common window · one weight per original OPD (" + report.common_window_weights.length + ")"));
  const wrap = make("div", undefined, "table-scroll");
  const table = make("table");
  table.append(make("tr"));
  table.querySelector("tr").append(make("th", "OPD µm"), make("th", "Weight"), make("th", "Original"));
  for (const row of report.weight_by_original) {
    const tr = make("tr");
    tr.append(make("td", row.recorded_opd_um), make("td", row.common_weight), make("td", row.source_name));
    table.append(tr);
  }
  wrap.append(table);
  details.append(wrap);
  return details;
}
function reportData(target, report, showDecision = true) {
  const result = [];
  if (report.legend) result.push(make("p",report.legend));
  if (showDecision && report.decision?.reason) result.push(make("p",report.decision.reason));
  if (report.card_criteria) result.push(folioCriteria(report.card_criteria));
  if (report.return_verdicts) result.push(returnVerdictTable(report));
  if (report.weight_by_original) result.push(windowTable(report));
  if (report.spectral_profile) result.push(opticalChart(report.spectral_profile));
  if (report.doublet_profile) result.push(opticalChart(report.doublet_profile));
  if (report.reference_profile) result.push(opticalChart(report.reference_profile));
  if (report.interferogram) result.push(opticalChart({
    axis:report.interferogram.map(row => row.recorded_opd_um),
    amplitude:report.interferogram.map(row => row.detector_dn),
    axis_label:"Signed optical path difference (µm)",
    value_label:"Native detector DN"
  }));
  if (report.profile) {
    const profile = profileChart(report.profile);
    if (profile) result.push(profile);
  }
  for (const [key, rows] of Object.entries(report)) {
    if (key === "captures" || !Array.isArray(rows) || !rows.length || Array.isArray(rows[0]) || typeof rows[0] !== "object") continue;
    const detail = make("details",undefined,"data-block");
    detail.open = ["spectral_lines", "reference_evidence", "spectral_trace", "spectral_candidates", "observed_candidates"].includes(key);
    const summary = make("summary",itemLabel(key) + " · " + rows.length);
    const content = make("div",undefined,"table-scroll");
    const table = make("table");
    const header = make("tr");
    const cols = [...new Set(rows.flatMap(row => Object.keys(row)))];
    const coordinates = row => [[row.source_x, row.source_y], [row.read_x, row.read_y], [row.x_px, row.y_px],
      [row.native_x, row.native_y], row.native_xy, row.point].find(value => Array.isArray(value) &&
        value.length === 2 && value.every(Number.isInteger));
    const hasSource = rows.some(row => Array.isArray(coordinates(row)) && coordinates(row).length === 2);
    header.append(...cols.map(name => make("th",itemLabel(name))));
    if (hasSource) header.append(make("th", "Source"));
    table.append(header);
    for (const row of rows.slice(0, 120)) {
      const tr = make("tr");
      tr.append(...cols.map(name => make("td",valueLabel(row[name]))));
      if (hasSource) {
        const td = make("td");
        const point = coordinates(row);
        const reference = report.captures?.[(row.capture_index || 1) - 1];
        if (point && reference) {
          const link = make("button", "View pixel", "native-jump");
          link.type = "button";
          link.addEventListener("click", () => jumpToNative(reference.id, point).catch(err));
          td.append(link);
        }
        tr.append(td);
      }
      table.append(tr);
    }
    content.append(table);
    detail.append(summary,content);
    result.push(detail);
  }
  target.replaceChildren(...result);
}
async function jumpToNative(captureId, point) {
  const capture = state.captures.find(item => item.id === captureId);
  if (!capture) throw new Error("This source capture is not in the active batch.");
  await selectCapture(capture);
  state.points = [point];
  state.pixel = point;
  drawOverlay();
  await readNativePoint(capture, point);
  element("figure").scrollIntoView({block:"nearest"});
}
async function measure(save) {
  const body = inputForMeasurement(save);
  notice(save ? "Saving finding…" : "Measuring…");
  element("save").disabled = element("preview").disabled = true;
  try {
    const response = await fetchJSON(surveyURL("measure"), json(body));
    const report = response.report;
    element("analysis-result").hidden = false;
    element("analysis-title").textContent = report.title;
    metrics(element("analysis-stats"), report.statistics);
    reportData(element("analysis-details"), report);
    notice(save ? "Finding saved." : "Measurement complete.");
    if (save) {
      await listFindings();
      await showFinding(response.id);
      showTab("results");
    }
  } finally {
    element("save").disabled = element("preview").disabled = !state.current;
  }
}
function showTab(key) {
  state.tab = key;
  for (const tab of tabs) {
    element(tab + "-panel").hidden = tab !== key;
    if (tab === key) element(tab + "-tab").setAttribute("aria-current", "page");
    else element(tab + "-tab").removeAttribute("aria-current");
  }
}
async function captureHistory() {
  if (!state.survey || !element("capture-history").open) return;
  const batch = state.survey.id;
  const documentTrail = await fetchJSON(surveyURL("timeline"));
  if (state.survey?.id !== batch) return;
  const days = documentTrail.timeline.map(day => {
    const group = make("section", undefined, "date-group");
    group.append(make("h3", day.day), make("p", Math.round(day.valid_fraction * 100) + "% measured" +
      (day.synthetic_only ? " · Synthetic" : "")));
    for (const reading of day.items) {
      const linked = make("button", reading.name);
      linked.type = "button";
      linked.addEventListener("click", () => {
        const capture = state.captures.find(item => item.id === reading.capture_id);
        if (capture) selectCapture(capture).catch(err);
      });
      group.append(linked);
    }
    return group;
  });
  element("capture-history-list").replaceChildren(...days.length ? days : [make("p", "No captures in this batch.")]);
}
async function filterFindings() {
  if (!state.survey) return;
  const batch = state.survey.id;
  const form = element("findings-filter");
  const query = new URLSearchParams(new FormData(form));
  if (!query.get("query").trim() && query.get("review") === "any") {
    state.visibleResults = null;
    element("filter-count").hidden = true;
  } else {
    query.set("limit","96");
    const selection = await fetchJSON(surveyURL("findings") + "?" + query);
    if (state.survey?.id !== batch || !Array.from(new FormData(form)).every(([key,val]) => query.get(key) === val)) return;
    state.visibleResults = selection.items.map(item => item.id);
    element("filter-count").textContent = selection.count + " matching findings";
    element("filter-count").hidden = false;
  }
  paintFindings();
}
async function listFindings() {
  if (!state.survey) return;
  const data = await fetchJSON(surveyURL("results"));
  state.results = data.results;
  element("result-count").textContent = data.results.length || "";
  paintFindings();
  if (state.visibleResults !== null) await filterFindings();
}
function paintFindings() {
  const byId = new Map(state.results.map(item => [item.id,item]));
  const shown = state.visibleResults === null ? state.results : state.visibleResults.map(id => byId.get(id)).filter(Boolean);
  const choices = shown.map(item => {
    const button = make("button",item.title + (item.review ? " · " + item.review.status : ""));
    button.setAttribute("aria-pressed", String(item.id === state.active?.id));
    button.addEventListener("click", () => showFinding(item.id).catch(err));
    return button;
  });
  element("saved-list").replaceChildren(...choices.length ? choices : [make("p",
    state.visibleResults === null ? "No findings have been saved." : "No findings match the current filter.")]);
  element("exchange-items").replaceChildren(...state.results.map(item => {
    const label = make("label",undefined,"check exchange-choice");
    const checkbox = make("input");
    checkbox.type = "checkbox";
    checkbox.value = item.id;
    const title = make("strong",item.title);
    const lastSource = item.report.captures.at(-1)?.name;
    const review = item.review?.status || (item.report.decision?.usable === false ? "needs evidence" : "unreviewed");
    const detail = make("small",[lastSource,review,longDate(item.created_at)].filter(Boolean).join(" · "));
    const copy = make("span");
    copy.append(title,detail);
    label.append(checkbox,copy);
    return label;
  }));
}
async function showFinding(id) {
  const [data, layers] = await Promise.all([fetchJSON(resURL(id)),fetchJSON(resURL(id,"layers"))]);
  state.active = data;
  element("saved-detail").hidden = false;
  element("saved-title").textContent = data.report.title;
  element("saved-info").textContent = longDate(data.created_at) + " · " + data.report.unit + " · " + data.report.captures.map(cap => cap.name).join(", ");
  element("result-layer").replaceChildren(option("none","Measurements only"), ...layers.layers.map(layer => option(layer,itemLabel(layer))));
  if (layers.layers.includes(data.report.default_layer)) element("result-layer").value = data.report.default_layer;
  element("table-choice").replaceChildren(...data.tables.map(table => option(table,itemLabel(table))));
  element("eligible").textContent = data.review.eligibility.reason;
  element("verify-result").disabled = !data.review.eligibility.eligible;
  element("status-history").replaceChildren(...data.review.history.map(row => make("p",row.status + " · " + row.reviewer + " · " + longDate(row.recorded_at) + (row.note ? " · " + row.note : ""))));
  const decision = data.report.decision;
  const disposition = element("saved-disposition");
  disposition.hidden = !decision?.reason;
  if (decision?.reason) {
    disposition.textContent = decision.reason;
    disposition.classList.toggle("withheld",decision.usable === false);
  }
  metrics(element("saved-stats"), data.report.statistics);
  reportData(element("saved-data"), data.report, false);
  updateEvidenceLinks();
  paintFindings();
}
function updateEvidenceLinks() {
  const id = state.active?.id;
  if (!id) return;
  const layer = element("result-layer").value;
  const selected = {layer};
  element("saved-image").src = resURL(id,"view.png") + "?" + settings(selected);
  element("download-plate").href = resURL(id,"plate.png") + "?" + settings(selected);
  const trace = element("download-spectral-plate");
  trace.hidden = !(state.active.report.spectral_profile || state.active.report.interferogram);
  if (!trace.hidden) trace.href = resURL(id,"spectral-plate.png");
  element("download-grid").href = resURL(id,"grid.csv");
  element("download-table").href = resURL(id,"table.csv") + "?" + settings({name:element("table-choice").value});
}
async function review(status) {
  const data = state.active;
  if (!data) return;
  const payload = {
    status, revision:data.review.decision?.revision || 0, reviewer:element("reviewer").value,
    note:element("review-note").value,
  };
  await fetchJSON(resURL(data.id,"review"),json(payload));
  await listFindings();
  await showFinding(data.id);
  notice("Inspection decision saved.");
}
async function saveBundle() {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("exchange"), json({results:ids,include_captures:element("with-original").checked}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"delayatlas-evidence.zip");
}
async function saveDownload(response, name) {
  const anchor = make("a");
  const href = URL.createObjectURL(await response.blob());
  anchor.href = href;
  anchor.download = name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(href),3000);
}
const on = (id,event,handler) => element(id).addEventListener(event,handler);
const click = (id,action) => on(id,"click",() => Promise.resolve().then(action).catch(err));
const submit = (id,action) => on(id,"submit",ev => {ev.preventDefault(); Promise.resolve().then(action).catch(err);});
on("overlay","pointermove",ev => {
  const point = pointer(ev);
  if (point) element("cursor-position").textContent = "x " + point[0] + " · y " + point[1];
});
on("overlay","click",ev => pick(ev).catch(err));
on("capture-image","load",drawOverlay);
on("operation","change",() => {resetMarks(); updateFields();});
on("survey-select","change",ev => {if (ev.target.value) loadSurvey(ev.target.value).catch(err);});
on("view-style","change",() => paintView().catch(err));
on("palette","change",() => paintView().catch(err));
on("result-layer","change",updateEvidenceLinks);
on("table-choice","change",updateEvidenceLinks);
click("clear-marks",resetMarks);
click("open-demo",async () => {
  notice("Rendering separate overhead and side photographs…");
  const survey = await fetchJSON("/api/workspaces/demo",json({}));
  await listSurveys();
  await loadSurvey(survey.id);
  notice("Six synthetic optical visits are ready.");
});
click("new-survey",() => element("survey-dialog").showModal());
click("upload-capture",() => element("upload-dialog").showModal());
click("save-spot",() => element("spot-dialog").showModal());
for (const key of tabs) click(key + "-tab",() => showTab(key));
for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click",() => element(button.dataset.close).close());
click("preview",() => measure(false));
click("save",() => measure(true));
click("retake-result",() => review("retake"));
on("capture-history","toggle",() => captureHistory().catch(err));
submit("findings-filter",filterFindings);
click("clear-findings-filter",async () => {element("findings-filter").reset(); await filterFindings();});
click("reproduce-result",async () => {
  if (!state.active) return;
  const data = await fetchJSON(resURL(state.active.id,"reproduce"),json({}));
  notice(data.match ? "The rerun matches the saved report and all measurement planes." : "One or more saved measurements differ from a rerun.", !data.match);
});
click("export-exchange",saveBundle);
click("export-field-sheet",async () => {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("field-sheet.pdf"),json({results:ids}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"delayatlas-field-sheet.pdf");
});
submit("batch-form",async () => {
  if (!state.survey) throw new Error("Open the target survey first.");
  const form = element("batch-form");
  const data = await fetchJSON(surveyURL("intake/preview"),{method:"POST",body:new FormData(form)});
  state.batch = {survey:state.survey.id, file:form.elements.bundle.files[0], checksum:data.checksum};
  element("batch-verification").replaceChildren(
    make("p",data.title + " · " + data.count + " capture(s)"),
    ...data.captures.map(item => make("p",item.name + " · " + item.measured_pixels + " measured pixels"))
  );
  element("batch-commit").disabled = false;
});
click("batch-commit",async () => {
  const form = element("batch-form");
  const batch = state.batch;
  if (!state.survey || !batch || batch.survey !== state.survey.id || batch.file !== form.elements.bundle.files[0]) {
    throw new Error("Preview the selected capture archive in this survey first.");
  }
  const body = new FormData(form);
  body.set("checksum",batch.checksum);
  const data = await fetchJSON(surveyURL("intake/commit"),{method:"POST",body});
  await loadSurvey(state.survey.id);
  element("batch-commit").disabled = true;
  notice(data.previously_imported ? "This capture archive was previously imported." : "Capture archive imported.");
});
submit("survey-form",async () => {
  const form = element("survey-form");
  const survey = await fetchJSON("/api/workspaces",json(Object.fromEntries(new FormData(form))));
  element("survey-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(survey.id);
});
submit("upload-form",async () => {
  if (!state.survey) return;
  const form = element("upload-form");
  const item = await fetchJSON(surveyURL("captures"),{method:"POST",body:new FormData(form)});
  element("upload-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(state.survey.id,item.id);
  notice("Capture saved.");
});
submit("spot-form",async () => {
  if (!state.current || !state.pixel) return;
  const form = element("spot-form");
  const body = Object.fromEntries(new FormData(form));
  [body.x,body.y] = state.pixel;
  await fetchJSON(capURL(state.current.id,"spots"),json(body));
  element("spot-dialog").close();
  form.reset();
  await listSpots();
});
submit("review-form",() => review("verified"));
submit("check-exchange",async () => {
  const form = element("check-exchange");
  const response = await fetchJSON("/api/exchange/verify",{method:"POST",body:new FormData(form)});
  element("restore-exchange").hidden = !response.originals.every(item => item.original_included);
  element("exchange-verification").replaceChildren(
    make("p",response.survey + " · " + response.results.length + " findings · all declared checksums verified."),
    ...response.originals.map(item => make("p",item.name + " · " + (item.original_included ? "Original plane checked" : "Reference only")))
  );
});
click("restore-exchange",async () => {
  const form = element("check-exchange");
  const data = await fetchJSON("/api/exchange/restore",{method:"POST",body:new FormData(form)});
  await listSurveys();
  await loadSurvey(data.survey.id);
  notice("Restored " + data.results + " findings for independent review.");
});
async function boot() {
  const toolData = await fetchJSON("/api/tools");
  setTools(toolData.tools);
  updateFields();
  await listSurveys();
  let recent = null;
  try { recent = JSON.parse(localStorage.getItem("delayatlas-last")); } catch {}
  if (recent?.survey && state.workspaces.some(item => item.id === recent.survey)) await loadSurvey(recent.survey,recent.capture);
}
boot().catch(err);

element("capture-sweep").addEventListener("change", () => {
  state.visitFilter = element("capture-sweep").value;
  const group = state.scans.find(scan => String(scan.id) === state.visitFilter);
  const choice = state.captures.find(item => item.id === group?.members.at(Math.floor((group?.members.length || 0)/2)));
  if (choice) selectCapture(choice).catch(err); else paintCaptures();
});
