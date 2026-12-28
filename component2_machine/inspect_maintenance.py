import csv
from collections import Counter

path = "data/predictive_maintenance.csv"
with open(path, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

header = list(rows[0].keys())
print(f"shape: {len(rows)} rows x {len(header)} cols")
print("columns:", header)

missing = {c: sum(1 for r in rows if r[c].strip() == "") for c in header}
print("missing values:", {k: v for k, v in missing.items() if v})

tgt = Counter(r["Machine failure"] for r in rows)
fail = tgt["1"]
print(f"target Machine failure: failures={fail}  non-failures={tgt['0']}  ratio 0:1 = {tgt['0']/fail:.1f}:1")

print("Type unique values:", sorted(Counter(r["Type"] for r in rows)))

udis = [r["UDI"] for r in rows]
print("duplicate UDI rows:", len(udis) - len(set(udis)))
key = tuple(tuple(r[c] for c in header) for r in rows)
print("fully duplicate rows:", len(key) - len(set(key)))

invalid = []
for r in rows:
    for c in ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
              "Torque [Nm]", "Tool wear [min]", "Machine failure"]:
        try:
            float(r[c])
        except ValueError:
            invalid.append((r["UDI"], c, r[c]))
print("invalid numeric values:", invalid[:10] if invalid else "none")

air = sorted(float(r["Air temperature [K]"]) for r in rows)
proc = sorted(float(r["Process temperature [K]"]) for r in rows)
rpm = sorted(float(r["Rotational speed [rpm]"]) for r in rows)
tor = sorted(float(r["Torque [Nm]"]) for r in rows)
wear = sorted(float(r["Tool wear [min]"]) for r in rows)
print(f"Air temp range: [{air[0]}, {air[-1]}]  Process temp: [{proc[0]}, {proc[-1]}]")
print(f"RPM range: [{rpm[0]}, {rpm[-1]}]  Torque: [{tor[0]}, {tor[-1]}]  Tool wear: [{wear[0]}, {wear[-1]}]")

pm2 = sum(1 for r in rows if float(r["Air temperature [K]"]) >= float(r["Process temperature [K]"]))
print(f"rows with Air_T >= Process_T: {pm2}")
twf = Counter(r["TWF"] for r in rows); hdf = Counter(r["HDF"] for r in rows)
pwf = Counter(r["PWF"] for r in rows); osf = Counter(r["OSF"] for r in rows)
rnf = Counter(r["RNF"] for r in rows)
print("TWF:", twf, " HDF:", hdf, " PWF:", pwf, " OSF:", osf, " RNF:", rnf)
