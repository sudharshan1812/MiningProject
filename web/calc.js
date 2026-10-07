const CLASSES = ["Sandstone","Shale","Sandstone/Shale","Marl","Dolomite","Limestone","Chalk","Tuff","Coal"];
const KH = {"Sandstone":45.72,"Shale":41.2,"Sandstone/Shale":43.3,"Marl":40.05,
            "Dolomite":45.74,"Limestone":42.36,"Chalk":17.6,"Tuff":28.43,"Coal":43.8};
const H_LO = 17.61, H_HI = 45.72;
const W = {geo:0.30, mach:0.40, inter:0.30,
           mfp:0.60, mload:0.40,
           ltorque:0.30, lrpm:0.30, lwear:0.25, ltemp:0.15,
           itorque:0.50, iwear:0.30, ifp:0.20};
const MACH = [
  {key:"torque", label:"Torque",   cap:"3.8 – 76.6 Nm",    lo:3.8,  hi:76.6,  def:40.1,  step:0.1},
  {key:"rpm",    label:"Rotational speed", cap:"1168 – 2886 rpm", lo:1168, hi:2886, def:1503, step:1},
  {key:"wear",   label:"Tool wear", cap:"0 – 253 min",     lo:0,    hi:253,   def:108,   step:1},
  {key:"temp",   label:"Temperature delta", cap:"7.6 – 12.1 K", lo:7.6, hi:12.1, def:9.8,  step:0.1},
  {key:"fp",     label:"Failure probability (model output)", cap:"calibrated XGBoost", lo:0, hi:1, def:0.003, step:0.001},
];
const G_PRESETS = {
  shale:     [0.002,0.99,0.004,0.001,0.001,0.001,0.001,0.001,0.001],
  sandstone: [0.99,0.003,0.003,0.001,0.001,0.001,0.001,0.001,0.001],
  mix:       [0.35,0.35,0.28,0.005,0.005,0.005,0.005,0.005,0.005],
  chalk:     [0.001,0.001,0.001,0.001,0.001,0.001,0.992,0.001,0.003],
  hard:      [0.02,0.02,0.02,0.05,0.48,0.40,0.01,0.01,0.01],
  uniform:   Array(9).fill(1/9),
};
const M_PRESETS = {
  normal:   {torque:40.1, rpm:1503, wear:108, temp:9.8,  fp:0.003},
  highload: {torque:70,   rpm:2500, wear:150, temp:11,   fp:0.02},
  highwear: {torque:55,   rpm:1800, wear:240, temp:10.5, fp:0.05},
  failing:  {torque:68,   rpm:2000, wear:200, temp:11.5, fp:0.9},
};
const P = {vals:{}};

function clamp(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }
function norm(x, lo, hi) { return clamp((x - lo) / (hi - lo), 0, 1); }
function $id(x) { return document.getElementById(x); }

function fillSlider(el) {
  const pct = (parseFloat(el.value) - parseFloat(el.min)) / (parseFloat(el.max) - parseFloat(el.min)) * 100;
  el.style.background = "linear-gradient(90deg, #4C72B0 " + pct + "%, rgba(148,163,184,.18) " + pct + "%)";
}

function buildSliders() {
  const gs = $id("geoSliders");
  gs.innerHTML = "";
  CLASSES.forEach(function (c) {
    P.vals[c] = 1 / CLASSES.length;
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML =
      '<div class="rh"><span class="name">' + c + '</span><span class="val mono" id="pct_' + c + '">11.1%</span></div>' +
      '<input type="range" id="p_' + c + '" min="0" max="1" step="0.001" value="0.111">';
    gs.appendChild(row);
    const input = row.querySelector("input");
    fillSlider(input);
    input.addEventListener("input", function () { renorm(c); });
  });
  const ms = $id("machSliders");
  ms.innerHTML = "";
  MACH.forEach(function (m) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML =
      '<div class="rh"><span class="name">' + m.label + '</span><span class="val mono" id="mlbl_' + m.key + '">' +
      m.def.toFixed(m.step < 0.01 ? 3 : (m.step < 1 ? 1 : 0)) + '</span></div>' +
      '<input type="range" id="m_' + m.key + '" min="' + m.lo + '" max="' + m.hi + '" step="' + m.step +
      '" value="' + m.def + '">' +
      '<div class="cap mono">' + m.cap + '</div>';
    ms.appendChild(row);
    const input = row.querySelector("input");
    fillSlider(input);
    input.addEventListener("input", render);
  });
}

function renorm(active) {
  const a = parseFloat($id("p_" + active).value);
  let sumO = 0;
  CLASSES.forEach(function (c) { if (c !== active) sumO += parseFloat($id("p_" + c).value); });
  CLASSES.forEach(function (c) {
    if (c === active) { P.vals[c] = a; return; }
    P.vals[c] = sumO > 0 ? parseFloat($id("p_" + c).value) * ((1 - a) / sumO) : (1 - a) / (CLASSES.length - 1);
  });
  CLASSES.forEach(function (c) {
    const el = $id("p_" + c);
    el.value = P.vals[c].toFixed(3);
    fillSlider(el);
  });
  render();
}

function compute() {
  let expH = 0;
  CLASSES.forEach(function (c) { expH += P.vals[c] * KH[c]; });
  const hardN = norm(expH, H_LO, H_HI);
  const t = {}, n = {};
  MACH.forEach(function (m) {
    t[m.key] = parseFloat($id("m_" + m.key).value);
    n[m.key] = m.key === "fp" ? t[m.key] : norm(t[m.key], m.lo, m.hi);
  });
  const rLoad = W.ltorque * n.torque + W.lrpm * n.rpm + W.lwear * n.wear + W.ltemp * n.temp;
  const rG = hardN;
  const rM = W.mfp * t.fp + W.mload * rLoad;
  const rI = W.itorque * hardN * n.torque + W.iwear * hardN * n.wear + W.ifp * hardN * t.fp;
  const final = clamp(W.geo * rG + W.mach * rM + W.inter * rI, 0, 1);
  return {expH, hardN, rLoad, rG, rM, rI, final, norms:n, raws:t};
}

function level(s) {
  if (s < 0.30) return "LOW";
  if (s < 0.60) return "MODERATE";
  if (s < 0.80) return "HIGH";
  return "CRITICAL";
}
const LVCOL = {LOW:"#55A868", MODERATE:"#DD8452", HIGH:"#f0ad4e", CRITICAL:"#C44E52"};

function render() {
  const r = compute();
  const lv = level(r.final);
  const col = LVCOL[lv];

  $id("scoreBig").textContent = r.final.toFixed(3);
  const b = $id("badgeLvl");
  b.className = "badge-lvl " + lv;
  b.textContent = lv;

  const ring = $id("ringC");
  ring.style.strokeDashoffset = 527.8 * (1 - r.final);
  ring.style.stroke = col;

  const hm = $id("hardMarker");
  hm.style.left = clamp(norm(r.expH, H_LO, H_HI), 0, 1) * 100 + "%";
  $id("t_expH").textContent = r.expH.toFixed(2);
  $id("t_expH2").textContent = r.expH.toFixed(2);
  $id("t_hardN").textContent = r.hardN.toFixed(4);
  $id("t_norms").textContent = [r.norms.torque, r.norms.rpm, r.norms.wear, r.norms.temp].map(function (v) { return v.toFixed(3); }).join(" · ");
  $id("t_pload").textContent = r.rLoad.toFixed(4);
  $id("t_pload2").textContent = r.rLoad.toFixed(4);
  $id("t_rM").textContent = r.rM.toFixed(4);
  $id("t_rI").textContent = r.rI.toFixed(4);
  $id("t_final").textContent = r.final.toFixed(4);

  const cg = W.geo * r.rG, cm = W.mach * r.rM, ci = W.inter * r.rI;
  const tot = cg + cm + ci;
  $id("c_geo_v").textContent = cg.toFixed(4);
  $id("c_mach_v").textContent = cm.toFixed(4);
  $id("c_inter_v").textContent = ci.toFixed(4);
  $id("cb_geo").style.width = (tot > 0 ? cg / tot : 0) * 100 + "%";
  $id("cb_mach").style.width = (tot > 0 ? cm / tot : 0) * 100 + "%";
  $id("cb_inter").style.width = (tot > 0 ? ci / tot : 0) * 100 + "%";

  const contrib = [["geological hardness", cg], ["machine condition", cm], ["geology-machine interaction", ci]]
    .sort(function (a, b2) { return b2[1] - a[1]; });
  const rock = r.hardN > 0.5 ? "hard" : "soft";
  $id("explain").textContent =
    "Risk " + r.final.toFixed(3) + " (" + lv + "). Driven primarily by " + contrib[0][0] + ". " +
    "Lithology is " + rock + "-dominated (Hardness_N " + r.hardN.toFixed(3) + "), operating-load risk " + r.rLoad.toFixed(3) +
    ", interaction component " + r.rI.toFixed(3) + ".";

  CLASSES.forEach(function (c) {
    $id("pct_" + c).textContent = (P.vals[c] * 100).toFixed(1) + "%";
  });
  let sum = 0;
  CLASSES.forEach(function (c) { sum += P.vals[c]; });
  $id("pSum").textContent = "= " + sum.toFixed(3);
  MACH.forEach(function (m) {
    const el = $id("m_" + m.key);
    $id("mlbl_" + m.key).textContent = Number(el.value).toFixed(m.step < 0.01 ? 3 : (m.step < 1 ? 1 : 0));
    fillSlider(el);
  });
}

function setGeo(vals) {
  CLASSES.forEach(function (c, i) { $id("p_" + c).value = vals[i]; });
  renorm(CLASSES[0]);
}
function geoPreset(name) { setGeo(G_PRESETS[name]); }
function machPreset(name) {
  const v = M_PRESETS[name];
  MACH.forEach(function (m) { $id("m_" + m.key).value = v[m.key]; });
  render();
}
function chipActive(containerId) {
  const cos = document.querySelectorAll("#" + containerId + " .chip");
  cos.forEach(function (x) { x.classList.remove("on"); });
  return cos;
}
function showTab(id) {
  document.querySelectorAll("button.tab").forEach(function (t) { t.classList.toggle("active", t.dataset.tab === id); });
  document.querySelectorAll("section.panel").forEach(function (p) { p.classList.toggle("active", p.id === id); });
}

document.querySelectorAll("button.tab").forEach(function (t) {
  t.addEventListener("click", function () { showTab(t.dataset.tab); });
});
document.querySelectorAll(".chip[data-geo]").forEach(function (ch) {
  ch.addEventListener("click", function () {
    chipActive("geoChips").forEach(function (x) { if (x === ch) x.classList.add("on"); });
    geoPreset(ch.dataset.geo);
  });
});
document.querySelectorAll(".chip[data-mach]").forEach(function (ch) {
  ch.addEventListener("click", function () {
    chipActive("machChips").forEach(function (x) { if (x === ch) x.classList.add("on"); });
    machPreset(ch.dataset.mach);
  });
});
const SCEN = {
  soft_normal:   [["geo","chalk"],   ["mach","normal"]],
  hard_normal:   [["geo","hard"],    ["mach","normal"]],
  soft_failing:  [["geo","chalk"],   ["mach","failing"]],
  hard_failing:  [["geo","hard"],    ["mach","failing"]],
};
document.querySelectorAll(".scen").forEach(function (s) {
  s.addEventListener("click", function () {
    SCEN[s.dataset.scen].forEach(function (pair) {
      if (pair[0] === "geo") {
        chipActive("geoChips").forEach(function (x) { x.classList.remove("on"); });
        geoPreset(pair[1]);
      } else {
        chipActive("machChips").forEach(function (x) { x.classList.remove("on"); });
        machPreset(pair[1]);
      }
    });
    showTab("tab-result");
  });
});

buildSliders();
geoPreset("mix");
machPreset("normal");
render();