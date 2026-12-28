import csv, sys

P = ["P_Sandstone","P_Shale","P_Sandstone_Shale","P_Limestone","P_Chalk","P_Dolomite","P_Marl","P_Coal","P_Tuff"]

def load(path):
    rows, header = [], None
    with open(path) as f:
        r = csv.DictReader(f)
        header = r.fieldnames
        for row in r:
            rows.append(row)
    return header, rows

def check1(rows):
    bad, worst = [], 0.0
    for row in rows:
        s = sum(float(row[p]) for p in P)
        d = abs(s - 1.0)
        worst = max(worst, d)
        if d > 1e-4:
            bad.append((row["Sample_ID"], s))
    print(f"[1] Probability sum ~1: rows={len(rows)}  max_abs_dev={worst:.2e}")
    print(f"    violations (|sum-1|>1e-4): {len(bad)}")
    for x in bad[:5]:
        print("   ", x)

NAME_MAP = {"Sandstone_Shale": "Sandstone/Shale"}

def check2(rows):
    bad = []
    for row in rows:
        pred = row["Predicted_Lithology"]
        name = max(P, key=lambda p: float(row[p]))[2:]
        argmax = NAME_MAP.get(name, name)
        if pred != argmax:
            bad.append((row["Sample_ID"], pred, argmax, row["Lithology_Confidence"]))
    print(f"[2] Predicted == argmax(P): violations: {len(bad)}")
    for x in bad[:5]:
        print("   ", x)

def check3(rows):
    n = len(rows)
    lo = min(float(r["RMSI"]) for r in rows)
    hi = max(float(r["RMSI"]) for r in rows)
    out = [r["Sample_ID"] for r in rows if not 0.0 <= float(r["RMSI"]) <= 1.0]
    print(f"[3] RMSI range: [{lo:.4f}, {hi:.4f}]  out-of-range: {len(out)}")
    for id_ in out[:5]:
        print("   ", id_)
    if hi > lo:
        rmin = [r for r in rows if float(r["RMSI"]) == lo][0]
        rmax = [r for r in rows if float(r["RMSI"]) == hi][0]
        for r in (rmin, rmax):
            print(f"    RMSI={float(r['RMSI']):.4f}  rock_stat(median)={r['Rock_Median']}  lithology={r['Predicted_Lithology']}")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "geological_state.csv"
    header, rows = load(path)
    check1(rows)
    check2(rows)
    check3(rows)
