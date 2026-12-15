"""Section 2.2, check (d): connector fracture in beam A6 of Chapman and Balakrishnan (1964).

A6 is the one beam of the series designed so that its studs fail when the beam reaches its
nominal plastic moment ("100 per cent design"), and it failed by the studs of one half span
shearing off, at a jack load of 42.5 tons (Chapman and Balakrishnan 1964, Table 1, p. 376).
It is the check of the failure mode this study turns on.

Specimen (Chapman and Balakrishnan 1964, Fig. 1 and Table 1):
  span 18 ft, central point load; slab 48 in x 6 in, 6 x 12 in cylinder strength 3440 psi;
  steel 12 in x 6 in x 44 lb/ft B.S.B.; measured yield stress 17.33 t/in2 (web) and
  15.55 t/in2 (flange), Young's modulus 13 400 t/in2 (flange);
  32 headed studs 3/4 in x 4 in, in pairs at 14.88 in; ultimate stud capacity 12.5 tons from
  their push-out tests (the value used to design A6).
Units: 1 long ton = 2.24 kip.

Output: results/verify_chapman_A6.csv and a printed table.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
import openseespy.opensees as ops
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
TON = 2.24                                               # kip per long ton
L = 216.0
P_TEST = 42.5 * TON                                      # ultimate jack load, kip
M_TEST = P_TEST * L / 4

BASE = dict(L=L, ds=12.0, bf=6.0, ts=6.0, beff=48.0, fc=3.44,
            Fy=15.55 * TON, Fy_bot=15.55 * TON, Fy_web=17.33 * TON, Es=13400 * TON,
            stud_d=0.75, studs_per_row=2, pitch=14.88, Q_stud=12.5 * TON, K_stud_ref=1500.0, ks_ratio=1.0,
            su=0.30, Fu_stud=65.0, RgRp=0.75)
SPLITS = {"tf 0.717 in, tw 0.40 in": (0.717, 0.40), "tf 0.66 in, tw 0.42 in": (0.66, 0.42)}


def run_point_load_to_failure(g, n_ele=48, dlam0=0.02, dlam_min=1e-4, lam_max=2.0):
    """Midspan point load raised until the first stud fractures or no increment converges;
    lam is the load as a fraction of the load at the plastic moment."""
    model = bm.build(g, eta=None, n_ele=n_ele)
    Mp = bm.plastic_moment(g)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    ops.load(model["S"] + model["n"] // 2, 0.0, -4 * Mp / L, 0.0)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30); ops.algorithm("Newton"); ops.integrator("LoadControl", dlam0)
    ops.analysis("Static")
    algos = (("Newton",), ("ModifiedNewton",), ("NewtonLineSearch", "-type", "Bisection"))
    lam, step, mode, smax = 0.0, dlam0, "no convergence", 0.0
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
        v, s = bm.response(model); smax = np.abs(s[model["springs"]]).max()
        if smax >= g["su"]:
            mode = "connector fracture"; break
        if bm.deck_top_strain(model, g) <= -0.003:
            mode = "deck crushing"; break
        step = min(step * 1.5, dlam0)
        if smax > 0.6 * g["su"]: step = min(step, 0.005)
    if mode == "no convergence":
        mode = "connector fracture" if smax >= 0.95 * g["su"] else "flexure (limit point)"
    return dict(Mp=Mp, Mu=lam * Mp, mode=mode, slip_end=smax)


if __name__ == "__main__":
    rows = []
    for name, (tf, tw) in SPLITS.items():
        g = dict(BASE, tf=tf, tw=tw)
        r = run_point_load_to_failure(g)
        area = bm.steel_area(g)
        rows.append(dict(section=name, steel_area_in2=area, Mp_kip_in=r["Mp"], Mu_model_kip_in=r["Mu"],
                         M_test_kip_in=M_TEST, model_over_test=r["Mu"] / M_TEST, test_over_Mp=M_TEST / r["Mp"],
                         model_over_Mp=r["Mu"] / r["Mp"], mode_model=r["mode"], slip_at_end_in=r["slip_end"]))
    print("Chapman and Balakrishnan (1964), beam A6: test failure by stud shearing at 42.5 tons "
          f"(M = {M_TEST:.0f} kip in)")
    for r in rows:
        print(f"  {r['section']}: area {r['steel_area_in2']:.2f} in2, Mp {r['Mp_kip_in']:.0f} kip in")
        print(f"     model Mu = {r['Mu_model_kip_in']:.0f} kip in ({r['mode_model']}), model/test = {r['model_over_test']:.2f};"
              f" test/Mp = {r['test_over_Mp']:.2f}, model/Mp = {r['model_over_Mp']:.2f}; largest slip {r['slip_at_end_in']:.3f} in")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_chapman_A6.csv"
    keys = list(rows[0].keys())
    with open(out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], str) else f"{r[k]:.6g}" for k in keys) + "\n")
    print(f"  saved {out.name}")
