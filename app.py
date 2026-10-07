#!/usr/bin/env python3
"""
Mining Risk Intelligence - terminal pipeline app
================================================

Chains the entire Geology-Aware Mining Risk pipeline end-to-end:

  [1] Train XGBoost lithology model   component1_geology/pipeline.py
      train.csv -> xgboost_lithology.json + lithology_codes.json + predictions.csv
  [2] Build geological state vectors  component1_geology/build_geological_state.py
      predictions.csv -> geological_state.csv / geological_state_full.csv
  [3] Train machine maintenance model component2_machine/train_maintenance.py
      predictive_maintenance.csv -> maintenance_xgboost.json + metadata
  [4] Infer machine state             component2_machine/infer_maintenance.py
      predictive_maintenance.csv -> output/machine_state.csv
  [5] Run fusion risk prediction      component3_fusion/fusion.py
      geo + machine state -> output/risk_predictions.csv
                            + output/scenario_2x2.csv
                            + output/sensitivity_results.csv
  [6] Train LSTM lithology model      lstm_model/train_lstm.py
      seq_train.npz -> lstm_lithology.pt + lithology_codes.json
  [7] Run LSTM inference              lstm_model/infer_lstm.py
      seq_test.npz -> lstm_model/predictions.csv (LSTM state vectors)

Stages 2 and 4 push their outputs into component3_fusion/data/ so stage 5
always consumes the freshly generated state vectors (the fusion config.json
points at those copies). Stages 6-7 are the LSTM alternative lithology
classifier, independent of the XGBoost chain (its state vectors live in
lstm_model/predictions.csv).

Interactive risk explorer (terminal form UI):
  option 8 in the menu, or
  python3 app.py --ui      launch the risk explorer directly

The explorer takes machine telemetry + a lithology mix, clamps every value
within its live data range, and computes the risk with the REAL trained
maintenance XGBoost + fusion config (via risk_engine.py subprocess).

Control loop / operating advisor (option 9, or python3 app.py --control):
  replays machine_state.csv rows; each step the controller (controller.py)
  proposes ranked actions with the predicted risk drop (re-run against the
  real model). Advisory (you approve) or auto-apply toggle.

Usage:
  python3 app.py            interactive menu
  python3 app.py --full     run the whole pipeline (1 -> 2 -> ... -> 7)
  python3 app.py --stage N  run a single stage (N in 1..7)
  python3 app.py --status   show pipeline status / artifacts
  python3 app.py --ui       interactive risk explorer
  python3 app.py --control  control loop / operating advisor
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# Pipeline definition
# --------------------------------------------------------------------------
# Each stage runs its script with cwd = component dir (the stage scripts
# resolve relative paths against their own directory).  `sync` lists
# (source_relative, target_relative_to_root) copies performed after a
# successful run so downstream components see fresh data.
STAGES = [
    {
        "num": 1,
        "title": "Train XGBoost lithology model",
        "component": "component1_geology",
        "script": "pipeline.py",
        "args": [],
        "inputs": ["train.csv", "test.csv", "hardness_lookup.csv"],
        "outputs": ["xgboost_lithology.json", "lithology_codes.json",
                    "predictions.csv"],
        "needs": ("numpy", "xgboost"),
        "sync": [],
    },
    {
        "num": 2,
        "title": "Build geological state vectors",
        "component": "component1_geology",
        "script": "build_geological_state.py",
        "args": [],
        "inputs": ["predictions.csv", "xgboost_lithology.json",
                   "lithology_codes.json", "hardness_lookup.csv"],
        "outputs": ["geological_state.csv", "geological_state_full.csv"],
        "needs": ("numpy", "xgboost"),
        "sync": [("geological_state.csv",
                  os.path.join("component3_fusion", "data", "geological_state.csv"))],
    },
    {
        "num": 3,
        "title": "Train machine maintenance model",
        "component": "component2_machine",
        "script": "train_maintenance.py",
        "args": [],
        "inputs": ["data/predictive_maintenance.csv"],
        "outputs": ["maintenance_xgboost.json",
                    "maintenance_feature_metadata.json"],
        "needs": ("numpy", "xgboost"),
        "sync": [],
    },
    {
        "num": 4,
        "title": "Infer machine state",
        "component": "component2_machine",
        "script": "infer_maintenance.py",
        "args": [],
        "inputs": ["data/predictive_maintenance.csv",
                   "maintenance_xgboost.json",
                   "maintenance_feature_metadata.json"],
        "outputs": ["output/machine_state.csv"],
        "needs": ("numpy", "xgboost"),
        "sync": [("output/machine_state.csv",
                  os.path.join("component3_fusion", "data", "machine_state.csv"))],
    },
    {
        "num": 5,
        "title": "Run fusion risk prediction",
        "component": "component3_fusion",
        "script": "fusion.py",
        "args": [],
        "inputs": ["config.json",
                   os.path.join("data", "geological_state.csv"),
                   os.path.join("data", "machine_state.csv")],
        "outputs": ["output/risk_predictions.csv",
                    "output/scenario_2x2.csv",
                    "output/sensitivity_results.csv"],
        "needs": ("numpy",),
        "sync": [],
    },
    {
        "num": 6,
        "title": "Train LSTM lithology model",
        "component": "lstm_model",
        "script": "train_lstm.py",
        "args": [],
        "inputs": ["seq_train.npz", "seq_test.npz"],
        "outputs": ["lstm_lithology.pt", "lithology_codes.json"],
        "needs": ("numpy", "torch"),
        "sync": [],
    },
    {
        "num": 7,
        "title": "Run LSTM inference",
        "component": "lstm_model",
        "script": "infer_lstm.py",
        "args": [],
        "inputs": ["lstm_lithology.pt", "lithology_codes.json",
                   "feature_names.json", "seq_test.npz",
                   "hardness_lookup.csv"],
        "outputs": ["predictions.csv"],
        "needs": ("numpy", "torch"),
        "sync": [],
    },
]
STAGE_NUMS = [s["num"] for s in STAGES]

# Candidate interpreters, checked lazily for the modules each stage needs.
# The root .venv is the unified environment; the per-component venvs are kept
# as backups for a smooth transition.
VENV_PATHS = [
    ".venv/bin/python",
    "component1_geology/.venv/bin/python",
    "random_forest_lithology/.venv/bin/python",
    "component2_machine/.venv/bin/python",
    "component3_fusion/.venv/bin/python",
]

# --------------------------------------------------------------------------
# Terminal helpers
# --------------------------------------------------------------------------
COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
BOLD, DIM, GREEN, YELLOW, RED, CYAN, MAGENTA, RESET = (
    "\033[1m", "\033[2m", "\033[32m", "\033[33m",
    "\033[31m", "\033[36m", "\033[35m", "\033[0m")


def c(code, text):
    return f"{code}{text}{RESET}" if COLOR else str(text)


def banner(text, char="="):
    width = min(74, len(text) + 4)
    line = f"{(' ' + text + ' '):{char}^{width}}"
    print(c(BOLD + CYAN, "\n" + line))


def human_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def fmt_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s"


def ask(prompt, default="y"):
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        answer = ""
    if not answer:
        answer = default
    return answer in ("y", "yes")

# --------------------------------------------------------------------------
# Environment / interpreter resolution
# --------------------------------------------------------------------------
_python_cache = {}


def has_modules(python, mods):
    """True if `python` can actually import every module in `mods`."""
    try:
        return subprocess.call([python, "-c", "import %s" % ", ".join(mods)],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def find_python(modules):
    """Return a python that can import every module in `modules`, or None."""
    key = ",".join(sorted(modules))
    if key in _python_cache:
        return _python_cache[key]
    found = None
    for rel in VENV_PATHS:
        py = os.path.join(ROOT, rel)
        if os.path.exists(py) and has_modules(py, modules):
            found = py
            break
    if found is None and has_modules(sys.executable, modules):
        found = sys.executable
    _python_cache[key] = found
    return found

# --------------------------------------------------------------------------
# Stage execution
# --------------------------------------------------------------------------
def stage_paths(stage):
    comp = os.path.join(ROOT, stage["component"])
    return comp, [os.path.join(comp, i) for i in stage["inputs"]], \
        [os.path.join(comp, o) for o in stage["outputs"]]


def check_inputs(stage, inputs):
    missing = [i for i in inputs if not os.path.exists(i)]
    if missing:
        rel = [os.path.relpath(m, ROOT) for m in missing]
        print(c(RED, f"  missing input(s): {', '.join(rel)}"))
        # only suggest upstream stages if the missing file is actually produced
        # by an earlier stage (static data files get no misleading hint)
        produced = {os.path.join(ROOT, s["component"], o)
                    for s in STAGES if s["num"] < stage["num"]
                    for o in s["outputs"]}
        if any(m in produced for m in missing):
            print(c(YELLOW, "  run the earlier stage(s) first to generate them."))
        return False
    return True


def sync_outputs(stage):
    for src_rel, dst_rel in stage["sync"]:
        src = os.path.join(ROOT, stage["component"], src_rel)
        dst = os.path.join(ROOT, dst_rel)
        if not os.path.exists(src):
            print(c(YELLOW, f"  sync skipped: {src_rel} not found"))
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        print(c(CYAN, f"  synced {src_rel} -> {os.path.relpath(dst, ROOT)}"))


def verify_outputs(stage, outputs):
    missing = [o for o in outputs if not os.path.exists(o)]
    for o in missing:
        print(c(RED, f"  WARNING: expected output missing: "
                     f"{os.path.relpath(o, ROOT)}"))
    return not missing


def run_stage(stage):
    """Run one pipeline stage; return exit code (0 = ok)."""
    num, title = stage["num"], stage["title"]
    comp, inputs, outputs = stage_paths(stage)

    banner(f"STAGE {num}: {title}", "-")
    if not check_inputs(stage, inputs):
        return 1

    py = find_python(stage["needs"])
    if py is None:
        need = " + ".join(stage["needs"])
        print(c(RED, f"  no python with {need} found."))
        print("  create the project venv, e.g.:")
        print("    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt")
        return 2
    print(c(DIM, f"  interpreter: {os.path.relpath(py, ROOT)}"))

    script = os.path.join(comp, stage["script"])
    t0 = time.perf_counter()
    print(c(BOLD, f"  running {stage['script']} ..."))
    try:
        rc = subprocess.run([py, script] + stage["args"], cwd=comp).returncode
    except KeyboardInterrupt:
        print(c(YELLOW, f"\n  interrupted during stage {num}."))
        return 130
    elapsed = time.perf_counter() - t0

    if rc != 0:
        print(c(RED, f"  stage {num} FAILED (exit {rc}) after {fmt_time(elapsed)}"))
        return rc

    ok = verify_outputs(stage, outputs)
    sync_outputs(stage)
    if ok:
        print(c(GREEN, f"  stage {num} OK in {fmt_time(elapsed)}"))
    return 0 if ok else 3


def run_full():
    """Run all stages in order; stop on first failure."""
    print(c(BOLD + CYAN, "\n" + "=" * 74))
    print(c(BOLD + CYAN, "  M I N I N G   R I S K   I N T E L L I G E N C E"))
    print(c(BOLD + CYAN, "  full pipeline: XGBoost -> geological state -> "
                         "maintenance -> fusion risk -> LSTM"))
    print(c(BOLD + CYAN, "=" * 74))
    results = []
    failed = None
    for stage in STAGES:
        rc = run_stage(stage)
        results.append((stage, rc))
        if rc != 0:
            failed = stage
            break

    print(c(BOLD + CYAN, "\n" + "=" * 74))
    print(c(BOLD + CYAN, "  PIPELINE SUMMARY"))
    print(c(BOLD + CYAN, "=" * 74))
    for stage, rc in results:
        mark = c(GREEN, "OK  ") if rc == 0 else c(RED, "FAIL")
        print(f"  {stage['num']}  {mark}  {stage['title']}")
    if failed is None:
        print(c(GREEN, "\n  All stages completed successfully."))
        fusion = next(s for s in STAGES if s["num"] == 5)
        print("\n  Final risk outputs:")
        for o in fusion["outputs"]:
            p = os.path.join(ROOT, fusion["component"], o)
            if os.path.exists(p):
                print(f"    - {os.path.relpath(p, ROOT)}  "
                      f"({human_size(os.path.getsize(p))})")
        print(c(DIM, "\n  NOTE: risk score is a knowledge-informed 'geology-aware "
                     "operational risk index',"))
        print(c(DIM, "        not a calibrated failure probability."))
    else:
        print(c(RED, f"\n  Pipeline stopped at stage {failed['num']} "
                     f"({failed['title']})."))
    return 1 if failed else 0

# --------------------------------------------------------------------------
# Status screen
# --------------------------------------------------------------------------
def status():
    banner("PIPELINE STATUS")
    print(f"  {'':<6}{'artifact':<52}{'size':>10}  state")
    print("  " + "-" * 78)
    for stage in STAGES:
        comp = os.path.join(ROOT, stage["component"])
        for out in stage["outputs"]:
            p = os.path.join(comp, out)
            rel = os.path.relpath(p, ROOT)
            if os.path.exists(p):
                st = os.stat(p)
                print(f"  {stage['num']:<6}{rel:<52}"
                      f"{human_size(st.st_size):>10}  {c(GREEN, 'ok')}")
            else:
                print(f"  {stage['num']:<6}{rel:<52}{'-':>10}  "
                      f"{c(RED, 'missing')}")

    banner("SYNCED FUSION INPUTS", "-")
    for stage in STAGES:
        for src_rel, dst_rel in stage["sync"]:
            src = os.path.join(ROOT, stage["component"], src_rel)
            dst = os.path.join(ROOT, dst_rel)
            if not os.path.exists(dst):
                print(f"  {os.path.relpath(dst, ROOT):<52}{c(RED, 'missing')}")
                continue
            fresh = (os.path.exists(src) and
                     os.path.getmtime(dst) >= os.path.getmtime(src) - 1)
            print(f"  {os.path.relpath(dst, ROOT):<52}"
                  f"{c(GREEN, 'fresh') if fresh else c(YELLOW, 'STALE - rerun stage ' + str(stage['num']))}")

# --------------------------------------------------------------------------
# Interactive risk explorer (terminal form UI)
# --------------------------------------------------------------------------
def run_engine(py, engine, mode, payload=None):
    """Call risk_engine.py and return parsed JSON (stdin payload optional)."""
    data = None if payload is None else json.dumps(payload).encode()
    out = subprocess.run([py, engine, mode], input=data,
                         capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace")[:400])
    return json.loads(out.stdout.decode())


def _fmt(v, dec):
    return f"{v:.{dec}f}"


def _bar(v, width=20, th=None):
    filled = int(round(max(0.0, min(1.0, v)) * width))
    if th:
        col = GREEN if v < th["low"] else YELLOW if v < th["high"] else RED
    else:
        col = GREEN if v < 0.4 else YELLOW if v < 0.7 else RED
    return c(BOLD + col, "█" * filled) + c(DIM, "░" * (width - filled))


# lithology probability preset vectors (class order = fusion config order)
GEO_PRESETS = {
    "mix":       [0.35, 0.35, 0.28, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005],
    "shale":     [0.002, 0.99, 0.004, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
    "sandstone": [0.99, 0.003, 0.003, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
    "chalk":     [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.992, 0.001, 0.003],
    "hard":      [0.02, 0.02, 0.02, 0.05, 0.48, 0.40, 0.01, 0.01, 0.01],
    "uniform":   [1 / 9] * 9,
}


def risk_explorer():
    """Terminal form UI: machine telemetry + lithology mix -> live risk."""
    banner("INTERACTIVE RISK EXPLORER")
    print(c(DIM, "  machine telemetry + lithology mix -> live risk score "
                 "(real XGBoost models)"))
    print(c(DIM, "  every value is clamped to its live data range; "
                 "lithology auto-normalizes to 1.000\n"))

    py = find_python(("numpy", "xgboost"))
    if py is None:
        print(c(RED, "  no python with numpy/xgboost found - create the "
                     "project venv first."))
        return 1
    engine = os.path.join(ROOT, "risk_engine.py")
    try:
        meta = run_engine(py, engine, "--ranges")
    except RuntimeError as e:
        print(c(RED, f"  engine failed: {e}"))
        return 1

    fields = meta["fields"]
    fkeys = [f["key"] for f in fields]
    lith = meta["lithology"]
    types = meta["types"]
    hard = meta["hardness"]
    th = meta["thresholds"]
    fmap = {f["key"]: f for f in fields}
    name_aliases = {"air": "air_temp", "process": "process_temp",
                    "pt": "process_temp", "speed": "rpm", "wear": "tool_wear",
                    "tool_wear": "tool_wear", "rpm": "rpm", "torque": "torque"}
    lith_lookup = {c.lower(): c for c in lith}

    # state
    st = {f["key"]: f["default"] for f in fields}
    st["type"] = meta["default_type"]
    lithv = {c: 1.0 / len(lith) for c in lith}

    def pctl(name):
        return {f["key"]: f[name] for f in fields}

    mach_presets = {
        "normal":   {**pctl("p50")},
        "highload": {**pctl("p50"), "torque": fmap["torque"]["p95"],
                      "rpm": fmap["rpm"]["p95"],
                      "process_temp": fmap["process_temp"]["p90"],
                      "tool_wear": fmap["tool_wear"]["p75"]},
        "highwear": {**pctl("p50"), "tool_wear": fmap["tool_wear"]["p95"],
                      "torque": fmap["torque"]["p90"],
                      "process_temp": fmap["process_temp"]["p90"]},
        "failing":  {**pctl("p50"), "air_temp": fmap["air_temp"]["p75"],
                      "process_temp": fmap["process_temp"]["p95"],
                      "rpm": fmap["rpm"]["p95"],
                      "torque": fmap["torque"]["p90"],
                      "tool_wear": fmap["tool_wear"]["max"]},
    }

    def apply_geo(name):
        vals = GEO_PRESETS[name]
        s = sum(vals) or 1.0
        for cls, v in zip(lith, vals):
            lithv[cls] = v / s  # normalize so the mix sums to exactly 1.000

    def set_lith(cls, v):
        v = max(0.0, min(1.0, v))
        others = [x for x in lith if x != cls]
        s = sum(lithv[x] for x in others) or 1.0
        for x in others:
            lithv[x] = lithv[x] * (1.0 - v) / s
        lithv[cls] = v

    result = {}
    msg = ""

    def recompute(why):
        nonlocal result, msg
        payload = {"type": st["type"], "lithology": dict(lithv),
                   **{k: st[k] for k in fkeys}}
        try:
            result = run_engine(py, engine, "--compute", payload)
            msg = c(CYAN, why)
        except RuntimeError as e:
            result = {}
            msg = c(RED, f"compute failed: {e}")

    def render_form():
        if sys.stdout.isatty():
            print("\033[H\033[J", end="")
        else:
            print("\n" + "-" * 74)
        banner("INTERACTIVE RISK EXPLORER")
        print("\n  MACHINE  (ranges from predictive_maintenance.csv)")
        idx = 1
        print(f"    [{idx}] Machine type        {st['type']:<12} ({' / '.join(types)})")
        for f in fields:
            idx += 1
            lo, hi = f["min"], f["max"]
            v = _fmt(st[f["key"]], f["decimals"])
            print(f"    [{idx}] {f['key'].replace('_', ' ').title():<20} "
                  f"{v:>8} {f['unit']:<4} ({lo:g} – {hi:g})")
        print("\n  LITHOLOGY  (auto-normalized; median hardness MPa)")
        for i, cls in enumerate(lith):
            print(f"    [{7 + i}] {cls:<18} {lithv[cls]:.3f}   {hard[cls]:.1f}")
        s = sum(lithv.values())
        print(f"  sum = {s:.3f}" + c(GREEN, "  ✓") if abs(s - 1) < 1e-6
              else f"  sum = {s:.3f}" + c(YELLOW, "  (renormalizing)"))

    def result_line():
        if not result:
            return ""
        lv = result["risk_level"]
        col = GREEN if lv == "LOW" else YELLOW if lv == "HIGH" else RED
        return (f"Risk {result['final_risk']:.4f} "
                f"{c(BOLD + col, lv):<9} · FP {result['failure_probability']:.4f} "
                f"· ExpHard {result['expected_hardness']:.2f} MPa "
                f"· R_Load {result['r_load']:.3f}")

    def show_result():
        if not result:
            print(c(YELLOW, "  nothing computed yet - edit a field first."))
            return
        r = result
        lv = r["risk_level"]
        col = GREEN if lv == "LOW" else YELLOW if lv == "HIGH" else RED
        w = meta["weights"]
        print()
        banner("RISK RESULT")
        print(f"  Final risk score    {r['final_risk']:.4f}  "
              f"{c(BOLD + col, lv)}  [{_bar(r['final_risk'], th=th)}] "
              f"{r['final_risk'] * 100:.0f}%")
        print(f"  Expected hardness   {r['expected_hardness']:.3f} MPa  ->  "
              f"Hardness_N {r['hardness_n']:.4f}")
        cal = "Platt-calibrated" if meta["calibration_applied"] else "raw"
        pred = (c(GREEN, "OK") if r["failure_prediction"] == 0
                else c(RED, "FAIL"))
        print(f"  Failure probability {r['failure_probability']:.6f}  "
              f"(prediction {pred}, threshold {r['threshold']:.2f}, {cal})")
        print(f"  Temperature delta   {r['temperature_delta']:.1f} K\n")
        for label, key, wgt in (("R_G geology", "r_geo", w["geological"]),
                                ("R_M machine", "r_mach", w["machine"]),
                                ("R_I interaction", "r_inter", w["interaction"])):
            v = r[key]
            print(f"  {label:<16} {v:.4f}  x {wgt:.2f} = {v * wgt:.4f}"
                  f"  [{_bar(v, th=th)}]")
        n = r["norms"]
        print(f"  Operating load      R_Load {r['r_load']:.4f}  "
              f"(T {n['torque']:.2f} · R {n['rpm']:.2f} · "
              f"W {n['wear']:.2f} · ΔT {n['temp']:.2f})")
        print(f"  Levels: LOW < {th['low']:.2f} | MODERATE < {th['moderate']:.2f} "
              f"| HIGH < {th['high']:.2f} | CRITICAL ≥ {th['high']:.2f}")

    def help_text():
        print(c(DIM, "  Commands:"))
        print(c(DIM, "    [n]=value      set a field  (n = 1..15; 1 type, 2-6 machine,"
                     "7-15 lithology)"))
        print(c(DIM, "    name=value     e.g. torque=55, wear=200, shale=0.9"))
        print(c(DIM, "    p <preset>     machine: normal|highload|highwear|failing  "
                     "geo: mix|shale|sandstone|chalk|hard|uniform"))
        print(c(DIM, "    r              full result breakdown"))
        print(c(DIM, "    q              back to menu"))

    # initial state: normal machine + sandstone/shale mix
    apply_geo("mix")
    st.update(mach_presets["normal"])
    recompute("defaults: machine=normal, lithology=mix")

    while True:
        render_form()
        print()
        print("  " + (result_line() or c(DIM, "  (waiting for input)")))
        if msg:
            print("  " + msg)
        print(c(DIM, "  > [n]=value | p <preset> | r result | h help | q quit"))
        try:
            cmd = input(c(CYAN, "  explorer> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print(c(DIM, "\n  leaving explorer."))
            break
        if not cmd:
            continue
        low = cmd.lower()
        if low in ("q", "quit", "exit"):
            break
        if low in ("r", "result"):
            show_result()
            input(c(DIM, "  (press Enter to continue)"))
            continue
        if low in ("h", "help", "?"):
            help_text()
            continue
        if low.startswith("p ") or low in set(list(mach_presets) + list(GEO_PRESETS)):
            tokens = low.split()[1:] if low.startswith("p ") else [low]
            applied = []
            for t in tokens:
                if t in mach_presets:
                    st.update(mach_presets[t])
                    applied.append(f"machine:{t}")
                elif t in GEO_PRESETS:
                    apply_geo(t)
                    applied.append(f"geo:{t}")
                else:
                    print(c(YELLOW, f"  unknown preset: {t}"))
            recompute("presets " + ", ".join(applied))
            continue
        if "=" in cmd:
            k, _, v = cmd.partition("=")
            k, v = k.strip().lower(), v.strip()
            # machine type
            if k in ("1", "type", "t"):
                val = v.upper()
                if val in types:
                    st["type"] = val
                    recompute(f"type = {val}")
                else:
                    print(c(YELLOW, f"  type must be one of {'/'.join(types)}"))
                continue
            try:
                num = float(v)
            except ValueError:
                print(c(YELLOW, f"  invalid number: {v!r}"))
                continue
            # lithology fields (7-15 or class name)
            if k in (str(i) for i in range(7, 7 + len(lith))) or k in lith_lookup:
                cls = lith[int(k) - 7] if k.isdigit() else lith_lookup[k]
                clamped = max(0.0, min(1.0, num))
                if clamped != num:
                    print(c(YELLOW, f"  clamped {num:.4f} -> {clamped:.4f} "
                                    f"(probability in [0,1])"))
                set_lith(cls, clamped)
                recompute(f"{cls} = {clamped:.3f}")
                continue
            # machine fields (2-6 or name)
            key = fkeys[int(k) - 2] if k in (str(i) for i in range(2, 7)) \
                else name_aliases.get(k, k)
            if key in fmap:
                f = fmap[key]
                clamped = max(f["min"], min(f["max"], num))
                if clamped != num:
                    print(c(YELLOW, f"  clamped to range [{f['min']:g}, "
                                    f"{f['max']:g}]: {num:g} -> {clamped:g}"))
                st[key] = clamped
                recompute(f"{key} = {clamped:g}")
                continue
            print(c(YELLOW, f"  unknown field: {k}"))
            continue
        print(c(YELLOW, f"  unrecognized command: {cmd!r}  (try h)"))
    return 0


# --------------------------------------------------------------------------
# Control loop / operating advisor
# --------------------------------------------------------------------------
def control_loop():
    """Replay machine_state.csv rows; per-step ranked control suggestions."""
    banner("CONTROL LOOP - OPERATING ADVISOR")
    print(c(DIM, "  replays machine_state.csv rows and suggests actions to keep "
                 "risk within target"))
    print(c(DIM, "  every suggestion is evaluated against the real models\n"))

    py = find_python(("numpy", "xgboost"))
    if py is None:
        print(c(RED, "  no python with numpy/xgboost found - create the project "
                     "venv first."))
        return 1
    controller = os.path.join(ROOT, "controller.py")
    state_path = os.path.join(ROOT, "component2_machine", "output",
                              "machine_state.csv")
    if not os.path.exists(state_path):
        print(c(RED, f"  missing {os.path.relpath(state_path, ROOT)} - "
                     f"run stage 4 (infer machine state) first."))
        return 1

    try:
        meta = run_engine(py, controller, "--ranges")
        rows = list(csv.DictReader(open(state_path, encoding="utf-8-sig")))
    except RuntimeError as e:
        print(c(RED, f"  engine failed: {e}"))
        return 1
    lith = meta["lithology"]

    def askf(prompt, default):
        try:
            v = input(prompt).strip()
        except EOFError:
            v = ""
        return v or default

    preset = askf(f"  lithology preset {c(DIM, '(mix/shale/sandstone/chalk/hard/uniform)' )} [mix]: ", "mix")
    if preset not in GEO_PRESETS:
        print(c(YELLOW, f"  unknown preset {preset!r} - using mix"))
        preset = "mix"
    lithology = dict(zip(lith, GEO_PRESETS[preset]))
    try:
        target = float(askf("  risk target [0.30]: ", "0.30"))
    except ValueError:
        target = 0.30
        print(c(YELLOW, "  invalid target - using 0.30"))
    auto = askf("  auto-apply top suggestion? (closed loop) [y/N]: ", "n").lower() in ("y", "yes")
    try:
        start = int(askf(f"  start row [0] (0-{len(rows) - 1}): ", "0"))
    except ValueError:
        start = 0
    try:
        steps = int(askf("  number of steps [20]: ", "20"))
    except ValueError:
        steps = 20

    n = min(steps, max(0, len(rows) - start))
    if n <= 0:
        print(c(YELLOW, "  no rows to replay."))
        return 1
    print(c(DIM, f"\n  replaying {n} rows from row {start} "
                 f"(preset {preset}, target {target:.2f}, "
                 f"{'auto-apply' if auto else 'advisory'})"))

    applied = 0
    raw_risks, ctrl_risks = [], []
    raw_met = ctrl_met = 0
    met_msg = ""
    stop = False

    for k in range(n):
        r = rows[start + k]
        tel = {
            "type": r["Machine_Type"],
            "air_temp": float(r["Air_Temperature"]),
            "process_temp": float(r["Process_Temperature"]),
            "rpm": float(r["Rotational_Speed"]),
            "torque": float(r["Torque"]),
            "tool_wear": float(r["Tool_Wear"]),
        }
        try:
            res = run_engine(py, controller, "--suggest",
                             {"lithology": lithology, "telemetry": tel,
                              "target": target})
        except RuntimeError as e:
            print(c(RED, f"  step {k + 1}: controller failed: {e}"))
            break
        cur = res["current"]
        lv = cur["risk_level"]
        col = GREEN if lv == "LOW" else YELLOW if lv == "HIGH" else RED
        raw_risks.append(cur["final_risk"])
        if cur["final_risk"] <= target:
            raw_met += 1

        print()
        banner(f"STEP {k + 1}/{n}  (sample {r['Sample_ID']})", "-")
        print(f"  machine {tel['type']} · T {tel['torque']:.1f} Nm · "
              f"R {tel['rpm']:.0f} rpm · W {tel['tool_wear']:.0f} min · "
              f"ΔT {cur['temperature_delta']:.1f} K")
        print(f"  risk {cur['final_risk']:.4f} {c(BOLD + col, lv):<9} "
              f"target {target:.2f} · FP {cur['failure_probability']:.4f} · "
              f"Hardness_N {cur['hardness_n']:.3f}")
        print(c(DIM, f"  advisory: {res['guidance']}"))

        sugg = res["suggestions"]
        controlled = cur["final_risk"]
        if res["target_met"]:
            print(c(GREEN, "  within target - no action needed."))
            met_msg = "within target"
        elif not sugg:
            print(c(YELLOW, "  no effective suggestion found."))
            met_msg = "no suggestion"
        else:
            for i, s in enumerate(sugg, 1):
                tag = c(RED, "STOP") if s["kind"] == "stop" else c(CYAN, "act")
                print(f"  [{i}] {tag} {s['action']:<56} "
                      f"risk {cur['final_risk']:.3f}->{s['risk_after']:.3f} "
                      f"({s['level_after']})")
            if auto:
                top = sugg[0]
                if top["kind"] == "machine":
                    controlled = top["risk_after"]
                    applied += 1
                    met_msg = f"AUTO-APPLIED: {top['action']}"
                else:
                    met_msg = f"AUTO (advisory): {top['action']}"
            else:
                try:
                    choice = input(c(CYAN, "  apply [1-3] | s skip | a auto-on | q quit: ")).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    choice = "s"
                if choice in ("q", "quit"):
                    stop = True
                    met_msg = "stopped by operator"
                elif choice == "a":
                    auto = True
                    top = sugg[0]
                    if top["kind"] == "machine":
                        controlled = top["risk_after"]
                        applied += 1
                        met_msg = f"AUTO-APPLIED (from now on): {top['action']}"
                    else:
                        met_msg = f"AUTO (advisory): {top['action']}"
                elif choice in ("1", "2", "3"):
                    if int(choice) - 1 < len(sugg):
                        top = sugg[int(choice) - 1]
                        if top["kind"] == "machine":
                            controlled = top["risk_after"]
                            applied += 1
                            met_msg = f"applied: {top['action']}"
                        else:
                            met_msg = f"applied advice: {top['action']}"
                    else:
                        print(c(YELLOW, f"  only {len(sugg)} suggestions "
                                        f"available."))
                        met_msg = "skipped"
                else:
                    met_msg = "skipped"
        ctrl_risks.append(controlled)
        if controlled <= target:
            ctrl_met += 1
        print(c(DIM, f"  -> {met_msg}"))
        if stop:
            break

    if raw_risks:
        print()
        banner("CONTROL LOOP SUMMARY")
        print(f"  steps:              {len(raw_risks)}")
        print(f"  within target:      {raw_met}/{len(raw_risks)} (raw)  ->  "
              f"{ctrl_met}/{len(ctrl_risks)} (controlled)")
        print(f"  avg risk:           {sum(raw_risks) / len(raw_risks):.4f} (raw)  ->  "
              f"{sum(ctrl_risks) / len(ctrl_risks):.4f} (controlled)")
        if applied:
            print(c(GREEN, f"  control actions applied: {applied}"))
        else:
            print(c(DIM, "  no control actions applied (advisory run)."))
        print(c(DIM, "  NOTE: advisory only - the loop proposes actions and "
                     "reports their predicted effect;"))
        print(c(DIM, "        it never executes control on real equipment."))
    return 0


# --------------------------------------------------------------------------
# Menu
# --------------------------------------------------------------------------
def print_menu():
    print(c(BOLD + CYAN, "\n" + "=" * 74))
    print(c(BOLD + CYAN, "  M I N I N G   R I S K   I N T E L L I G E N C E"))
    print(c(BOLD + CYAN, "  terminal pipeline app  -  geology-aware mining risk"))
    print(c(BOLD + CYAN, "=" * 74))
    print("\n  Pipeline stages")
    for s in STAGES:
        print(f"    {s['num']}  {s['title']:<40} ({s['component']})")
    print("\n  Commands")
    print("    8  Interactive risk explorer (terminal form UI)")
    print("    9  Control loop / operating advisor")
    print("    10  Run FULL pipeline  (1 -> 2 -> ... -> 7)")
    print("    11  Show pipeline status / artifacts")
    print("    12  Exit")


def menu_loop():
    while True:
        print_menu()
        try:
            choice = input("\n  Choose an option [1-12]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if choice in ("12", "q", "quit", "exit"):
            print("  bye.")
            break
        if choice == "8":
            risk_explorer()
            continue
        if choice == "9":
            control_loop()
            continue
        if choice == "10":
            if ask("\n  This retrains all models (incl. LSTM) and regenerates "
                   "every output (a few minutes). Continue? [y/N] ",
                   default="n"):
                run_full()
            continue
        if choice == "11":
            status()
            continue
        if choice in (str(n) for n in STAGE_NUMS):
            stage = next(s for s in STAGES if str(s["num"]) == choice)
            run_stage(stage)
            continue
        print(c(YELLOW, f"  invalid choice: {choice!r}"))

# --------------------------------------------------------------------------
# CLI entry
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true",
                    help="run the whole pipeline non-interactively")
    ap.add_argument("--stage", type=int, choices=STAGE_NUMS,
                    help="run a single pipeline stage")
    ap.add_argument("--status", action="store_true",
                    help="show pipeline status and exit")
    ap.add_argument("--no-color", action="store_true", help="disable colors")
    ap.add_argument("--ui", action="store_true",
                    help="launch the interactive risk explorer")
    ap.add_argument("--control", action="store_true",
                    help="launch the control loop / operating advisor")
    args = ap.parse_args()

    if args.no_color:
        global COLOR
        COLOR = False

    if args.control:
        return control_loop()
    if args.ui:
        return risk_explorer()
    if args.status:
        status()
        return 0
    if args.stage:
        stage = next(s for s in STAGES if s["num"] == args.stage)
        return run_stage(stage)
    if args.full:
        return run_full()
    menu_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
