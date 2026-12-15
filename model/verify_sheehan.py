"""Section 2.2, check (c): service deflection of the composite beam tested by Sheehan et al. (2018).

Specimen (Sheehan, Dai and Lam 2018, Section 2): 11.2 m simply supported span; asymmetric
welded steel I-section 450 mm deep, top flange 180 x 10 mm, web 425 x 10 mm, bottom flange
180 x 15 mm; measured yield stress 440 MPa (top flange and web) and 400 MPa (bottom flange).
Slab 150 mm deep on 80 mm trapezoidal decking with ribs transverse to the beam, 2800 mm wide;
concrete cube strength 25 MPa. One 19 mm stud per rib at 300 mm; stud strength 68 kN
(Sheehan et al., Section 4.1); degree of shear connection 0.33.
Stud stiffness 70 kN/mm from the DISCCO push tests (Lawson et al. 2017).

Modelling choices: concrete within the transverse ribs is neglected (Eurocode 4), so the
deck is the 70 mm topping, raised 80 mm above the steel flange; cylinder strength
0.8 x cube strength = 20 MPa; slab mesh reinforcement neglected, as in the beam model.

Measured response (Sheehan et al., Tables 1 and 2): maximum midspan deflection and end slip in
each loading cycle at applied loads of 3 to 15 kN/m2 (self-weight not included).

Output: results/verify_sheehan.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
import openseespy.opensees as ops
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm

RESULTS = Path(__file__).resolve().parent.parent / "results"
MM, MPA, KN = 1 / 25.4, 0.145038, 0.224809              # to in, ksi, kip

SHEEHAN = dict(
    L=11200 * MM,
    ds=450 * MM, bf=180 * MM, tf=15 * MM, bf_top=180 * MM, tf_top=10 * MM, tw=10 * MM,
    Fy=440 * MPA, Fy_bot=400 * MPA, Es=200000 * MPA,
    ts=70 * MM, deck_offset=80 * MM, beff=2800 * MM, fc=0.8 * 25 * MPA,
    stud_d=19 * MM, studs_per_row=1, pitch=300 * MM, Q_stud=68 * KN, K_stud=70 * KN / MM,
    su=6.0 * MM,                                          # not reached in the service range
)
LOADS = (3.0, 5.0, 7.5, 10.0, 12.0, 15.0)                 # kN/m2
DEFL_MEASURED = (11.2, 16.4, 26.7, 37.4, 50.9, 72.3)      # mm, Table 1, maximum in each cycle
SLIP_MEASURED = (0.017, 0.045, 0.27, 1.41, 2.58, 4.62)    # mm, Table 2, maximum in each cycle


if __name__ == "__main__":
    g = SHEEHAN
    model = bm.build(g, eta=None)
    w_unit = 2.8 * KN / (1000 * MM)                       # kip/in for 1 kN/m2 over the 2.8 m slab width
    bm.apply_uniform_load(model, w_unit)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30); ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1); ops.analysis("Static")
    rows, lam = [], 0.0
    for q, dm, sm in zip(LOADS, DEFL_MEASURED, SLIP_MEASURED):
        lam = bm.solve_to(q, lam, 0.1)
        if lam < q - 1e-9:
            print(f"  stopped at {lam:.2f} kN/m2"); break
        v, s = bm.response(model)
        d = v[model["n"] // 2] / MM; se = max(abs(s[0]), abs(s[-1])) / MM
        rows.append(dict(load_kN_m2=q, deflection_model_mm=d, deflection_measured_mm=dm, ratio=d / dm,
                         end_slip_model_mm=se, end_slip_measured_mm=sm))
    print("Sheehan et al. (2018) beam, eta = 0.33, uniform load: beam-level model against the test")
    print(f"  elements = {model['n']}, studs per spring = {model['studs_per_spring']:.2f}")
    print(f"  {'load kN/m2':>10} {'model mm':>9} {'measured mm':>12} {'ratio':>6} {'end slip model mm':>18} {'measured mm':>12}")
    for r in rows:
        print(f"  {r['load_kN_m2']:10.1f} {r['deflection_model_mm']:9.1f} {r['deflection_measured_mm']:12.1f} {r['ratio']:6.2f}"
              f" {r['end_slip_model_mm']:18.3f} {r['end_slip_measured_mm']:12.3f}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_sheehan.csv"
    with open(out, "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" for v in r.values()) + "\n")
    print(f"  saved {out.name}")
