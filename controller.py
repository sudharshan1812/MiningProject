#!/usr/bin/env python3
"""controller.py - operating advisor + control loop for the fusion risk system.

Evaluates candidate control actions against the REAL models (imports
risk_engine in-process) and proposes ranked, actionable suggestions that reduce
the fusion risk score, e.g.:

  [1] Reduce torque to p50 (76.6 -> 40.1 Nm)     risk 0.76 -> 0.52
  [2] Reduce torque & RPM to p50 (power-down)    risk 0.76 -> 0.41
  [3] Immediate stop - failure probability 0.79 >= 0.50

Modes (JSON on stdin):
  --suggest  {"lithology": {...}, "telemetry": {...}, "target": 0.30}
             -> current risk + ranked suggestions (each with predicted risk
                after applying it, computed by re-running the model)
  --run      {"lithology": {...}, "n_steps": N, "start_row": i,
              "target": 0.30, "auto": true|false}
             -> replay machine_state.csv rows and build a control trajectory
                (raw risk per row; controlled risk when the top suggestion is
                applied in auto mode)

telemetry: {"type": "L"|"M"|"H", "air_temp": .., "process_temp": ..,
            "rpm": .., "torque": .., "tool_wear": ..}

Advisory only - never executes control; it proposes actions and reports the
predicted effect. Apply decisions stay with the operator (or the app's loop).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import risk_engine  # noqa: E402
from risk_engine import compute, ranges_payload, load_rows  # noqa: E402

MACHINE_STATE = os.path.join(ROOT, "component2_machine", "output",
                             "machine_state.csv")


def stop_action(action, cur, note=""):
    return {
        "action": action, "kind": "stop", "fields": {},
        "risk_after": cur["final_risk"], "level_after": cur["risk_level"],
        "fp_after": cur["failure_probability"], "impact": 0.0, "note": note,
    }


def suggest(lithology, tel, target=0.30):
    """One control step: current risk + ranked suggestions."""
    meta = ranges_payload()
    fmap = {f["key"]: f for f in meta["fields"]}
    cur = compute({**tel, "lithology": lithology})
    risk = cur["final_risk"]
    level = cur["risk_level"]
    fp = cur["failure_probability"]
    threshold = meta["machine_threshold"]

    def eval_action(name, modified, note=""):
        new = compute({**tel, **modified, "lithology": lithology})
        return {
            "action": name, "kind": "machine", "fields": modified,
            "risk_after": new["final_risk"], "level_after": new["risk_level"],
            "fp_after": new["failure_probability"],
            "impact": risk - new["final_risk"], "note": note,
        }

    cands = []
    p = lambda k, q: fmap[k][q]  # noqa: E731
    tq, tr = tel["torque"], tel["rpm"]
    if tq > p("torque", "p50"):
        cands.append(eval_action(
            f"Reduce torque to p50 ({p('torque', 'p50'):.1f} Nm)",
            {"torque": p("torque", "p50")}))
    if tr > p("rpm", "p50"):
        cands.append(eval_action(
            f"Reduce RPM to p50 ({p('rpm', 'p50'):.0f})",
            {"rpm": p("rpm", "p50")}))
    if tq > p("torque", "p50") and tr > p("rpm", "p50"):
        cands.append(eval_action(
            "Reduce torque & RPM to p50 (power-down)",
            {"torque": p("torque", "p50"), "rpm": p("rpm", "p50")}))
    if tel["process_temp"] > p("process_temp", "p50"):
        cands.append(eval_action(
            f"Cool process temperature to p50 ({p('process_temp', 'p50'):.1f} K)",
            {"process_temp": p("process_temp", "p50")}))
    if level == "CRITICAL":
        cands.append(eval_action(
            "Full power-down (torque & RPM to p25)",
            {"torque": p("torque", "p25"), "rpm": p("rpm", "p25")},
            note="critical level"))

    # hard formations amplify interaction risk -> operational note
    # (skipped at CRITICAL: the full power-down above is the same p25 action)
    if cur["hardness_n"] >= 0.85 and level != "CRITICAL":
        cands.append(eval_action(
            "Cut speed in hard formation (torque & RPM to p25)",
            {"torque": p("torque", "p25"), "rpm": p("rpm", "p25")},
            note="hard rock amplifies R_I"))

    # stops first: failure probability already past threshold, or worn tool
    if fp >= threshold:
        cands.insert(0, stop_action(
            f"Immediate stop - failure probability {fp:.2f} >= {threshold:.2f}",
            cur, note="FP above failure threshold"))
    elif tel["tool_wear"] >= p("tool_wear", "p90"):
        cands.insert(0, stop_action(
            f"Stop & inspect tool - wear {tel['tool_wear']:.0f} min >= "
            f"{p('tool_wear', 'p90'):.0f} min", cur, note="wear limit"))

    # rank: stops first, then biggest risk reduction
    cands.sort(key=lambda s: (0 if s["kind"] == "stop" else 1, -s["impact"]))
    kept = [s for s in cands if s["kind"] == "stop" or s["impact"] > 0.002]
    top = kept[:3]

    guidance = {
        "LOW": "Continue normal operation; monitor telemetry.",
        "MODERATE": "Caution - ease load (reduce torque/RPM); watch tool wear.",
        "HIGH": "Act - reduce torque/RPM, check tool wear; go slow in hard rock.",
        "CRITICAL": "STOP - cut load or shut down now; inspect tool and cooling.",
    }[level]

    return {
        "current": cur,
        "target": target,
        "target_met": risk <= target,
        "guidance": guidance,
        "suggestions": top,
    }


def run_loop(lithology, n_steps, start_row, target, auto):
    rows = load_rows(MACHINE_STATE)
    end = min(start_row + n_steps, len(rows))
    traj = []
    for i in range(start_row, end):
        r = rows[i]
        tel = {
            "type": r["Machine_Type"],
            "air_temp": float(r["Air_Temperature"]),
            "process_temp": float(r["Process_Temperature"]),
            "rpm": float(r["Rotational_Speed"]),
            "torque": float(r["Torque"]),
            "tool_wear": float(r["Tool_Wear"]),
        }
        res = suggest(lithology, tel, target)
        top = res["suggestions"][0] if res["suggestions"] else None
        applied = None
        controlled = res["current"]["final_risk"]
        if auto and top and top["kind"] == "machine" and not res["target_met"]:
            applied = top["action"]
            controlled = top["risk_after"]
        traj.append({
            "step": len(traj) + 1,
            "sample_id": r["Sample_ID"],
            "telemetry": {k: (round(v, 1) if isinstance(v, float) else v)
                            for k, v in tel.items()},
            "raw_risk": res["current"]["final_risk"],
            "raw_level": res["current"]["risk_level"],
            "fp": res["current"]["failure_probability"],
            "target_met": res["target_met"],
            "suggestion": top["action"] if top else None,
            "suggestion_kind": top["kind"] if top else None,
            "applied": applied,
            "controlled_risk": controlled,
        })
    return {"trajectory": traj, "target": target, "auto": auto, "n": len(traj)}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--ranges":
        print(json.dumps(ranges_payload(), indent=1))
        return
    payload = json.load(sys.stdin)
    if len(sys.argv) > 1 and sys.argv[1] == "--run":
        out = run_loop(payload["lithology"], int(payload.get("n_steps", 20)),
                       int(payload.get("start_row", 0)),
                       float(payload.get("target", 0.30)),
                       bool(payload.get("auto", False)))
    else:
        out = suggest(payload["lithology"], payload["telemetry"],
                      float(payload.get("target", 0.30)))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
