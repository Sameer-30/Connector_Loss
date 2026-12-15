"""Section 2.2, check (e): connector fracture in the bridge-scale girders of Kwon et al. (2007).

Source: Kwon, Hungerford, Kayir, Schaap, Ju, Klingner and Engelhardt (2007), TxDOT report
0-4124-1, Chapter 5.
  38 ft simply supported span, midspan point load; W30x99 (A992), measured static yield stress
  56.9 ksi (flange) and 60.9 ksi (web) (Table 5.2); slab 84 in x 7 in (Fig. 5.1).
  NON-00BS: no connectors, f'c = 6250 psi on the test day (Table 5.1); peak 163 kip (Fig. 5.14).
  DBLNB-30BS and HASAA-30BS: 32 post-installed 7/8 in connectors, 16 in each shear span, spaced
  uniformly (Section 5.3.2); design capacity 30.1 kip per connector (Section 5.2.1.2), 30 %
  connection; f'c = 3680 and 3610 psi (Table 5.1). Peaks 231 and 239 kip, with many connectors
  fracturing at once at end slips of about 0.22 to 0.28 in (Figs. 5.14, 5.24, 5.25).
W30x99 dimensions from the AISC Steel Construction Manual: d = 29.7, bf = 10.5, tf = 0.670,
tw = 0.520 in.

Output: results/verify_kwon.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
import openseespy.opensees as ops
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm

RESULTS = Path(__file__).resolve().parent.parent / "results"
L = 38 * 12.0
BASE = dict(L=L, ds=29.7, bf=10.5, tf=0.670, tw=0.520, Fy=56.9, Fy_bot=56.9, Fy_web=60.9, Es=29000.0,
            ts=7.0, beff=84.0, stud_d=0.875, studs_per_row=1, pitch=L / 32, Q_stud=30.1,
            K_stud_ref=1500.0, ks_ratio=1.0, su=0.30, Fu_stud=65.0, RgRp=0.75)
CASES = [  # name, f'c (ksi), connectors, measured peak (kip), measured end slip at fracture (in)
    ("NON-00BS", 6.25, False, 163.0, None),
    ("DBLNB-30BS", 3.68, True, 231.0, "0.22-0.28"),
    ("HASAA-30BS", 3.61, True, 239.0, "0.22-0.28"),
]


def point_load_to_failure(g, connected, dlam0=0.02, dlam_min=1e-4, lam_max=2.0):
    """Midspan point load raised until the first connector fractures, the deck top reaches
    -0.003, or no increment converges. Returns the peak load (kip), mode and largest slip."""
    n = bm.n_elements(g, bm.design_connection(g, None))
    c = None if connected else np.zeros(n + 1)
    model = bm.build(g, eta=None, conn_factor=c)
    Mp = bm.plastic_moment(g); Pref = 4 * Mp / L
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    ops.load(model["S"] + model["n"] // 2, 0.0, -Pref, 0.0)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30); ops.algorithm("Newton"); ops.integrator("LoadControl", dlam0)
    ops.analysis("Static")
    algos = (("Newton",), ("ModifiedNewton",), ("NewtonLineSearch", "-type", "Bisection"))
    lam, step, mode, smax, dmax = 0.0, dlam0, "no convergence", 0.0, 0.0
    sp = model["springs"]
    while lam < lam_max:
        ops.integrator("LoadControl", step); ok = -1
        for a in algos:
            ops.algorithm(*a); ok = ops.analyze(1)
            if ok == 0: break
        if ok != 0:
            step /= 2
            if step < dlam_min: break
            continue
        lam += step
        v, s = bm.response(model); dmax = v.max()
        smax = np.abs(s[sp]).max() if (connected and sp) else 0.0
        if connected and smax >= g["su"]:
            mode = "connector fracture"; break
        if bm.deck_top_strain(model, g) <= -0.003:
            mode = "deck crushing"; break
        step = min(step * 1.5, dlam0)
        if smax > 0.6 * g["su"]: step = min(step, 0.005)
    if mode == "no convergence":
        mode = "connector fracture" if (connected and smax >= 0.95 * g["su"]) else "flexure (limit point)"
    return dict(P=lam * Pref, mode=mode, slip_end=smax, delta=dmax, n_conn=len(sp) if connected else 0)


if __name__ == "__main__":
    rows = []
    for name, fc, connected, P_meas, s_meas in CASES:
        g = dict(BASE, fc=fc)
        r = point_load_to_failure(g, connected)
        rows.append(dict(specimen=name, P_model_kip=r["P"], P_test_kip=P_meas, model_over_test=r["P"] / P_meas,
                         mode_model=r["mode"], end_slip_model_in=r["slip_end"], end_slip_test_in=s_meas or "-",
                         deflection_model_in=r["delta"]))
    print("Kwon et al. (2007): beam-level model against the bridge-scale girder tests")
    print(f"  {'specimen':<11} {'model kip':>9} {'test kip':>9} {'ratio':>6}  {'model mode':<24} {'end slip model':>14} {'test':>10}")
    for r in rows:
        print(f"  {r['specimen']:<11} {r['P_model_kip']:9.0f} {r['P_test_kip']:9.0f} {r['model_over_test']:6.2f}  "
              f"{r['mode_model']:<24} {r['end_slip_model_in']:14.3f} {r['end_slip_test_in']:>10}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_kwon.csv"
    keys = list(rows[0].keys())
    with open(out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], str) else f"{r[k]:.6g}" for k in keys) + "\n")
    print(f"  saved {out.name}")
