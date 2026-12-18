"""Section 3.2: the tapered composite beam of Nijgh et al. (2019), Engineering Structures 183, 366-374,
tested with six shear connector arrangements (also analysed by Nijgh & Veljkovic 2019, Int J Mech Sci 159).

The beam is modelled with the formulation of beam_model.build (two fibre chains on coincident nodes,
Concrete02 deck, Steel02 steel, one spring per connector, vertical and rotation ties at every node pair),
extended for this test with a steel depth that varies along the span, connectors at their positions and
two point loads. Units: N, mm, MPa. One of the two steel beams is modelled with half the deck width
(1300 mm) and half of each jack force.

Test data (Nijgh et al. 2019):
  span 14 400 mm; jack loads F at 4050 mm from each support (four-point bending);
  welded steel beam S355, depth 590 mm at the supports rising linearly to 725 mm at midspan,
  flanges 300 x 12 mm (top) and 300 x 10 mm (bottom), web 4.5 mm;
  prefabricated C30/37 decks 120 mm thick, 2.6 m wide, on two beams 2.6 m apart; the deck joint at
  midspan transfers normal force but no bending moment (modelled as a moment release of the deck);
  connector positions every 300 mm, 24 per half span, first at 150 mm (Fig. 5); connector stiffness
  55 kN/mm (push-out tests, Fig. 4b); slip kept below 1 mm in the tests (linear range).
  Arrangements (positions per half span, from the support): U-24 all 24; C-12 positions 1-12;
  C-6 positions 1-6; U-12 every second position; U-6 every fourth position; U-0 none.
  Measured effective bending stiffness k_b,eff = dF/dw(midspan) and effective shear stiffness
  k_s,eff = dF/du(support), u the end slip, F the force of one jack (Table 1, Eqs. 1-2).
  Both are taken here between F = 20 and 60 kN, in the linear range of the connectors.
Concrete strength taken as f_cm = 38 MPa (C30/37).

Output: results/verify_nijgh.csv and a printed table.
"""
import math
from pathlib import Path
import numpy as np
import openseespy.opensees as ops

RESULTS = Path(__file__).resolve().parent.parent / "results"
G = dict(L=14400.0, a_load=4050.0, h_sup=590.0, h_mid=725.0, bf=300.0, tft=12.0, tfb=10.0, tw=4.5,
         fy=355.0, Es=210000.0, b=1300.0, ts=120.0, fc=38.0, k_sc=55e3, Q=100e3, pitch=300.0, first=150.0)
ARRANGEMENTS = {"U-24": range(1, 25), "C-12": range(1, 13), "C-6": range(1, 7),
                "U-12": range(1, 25, 2), "U-6": range(1, 25, 4), "U-0": []}
TEST = {  # k_b,eff (kN/mm): experiment, finite element model of Nijgh et al. (2019)
    "U-24": (6.89, 7.13), "C-12": (6.69, 6.96), "C-6": (6.18, 6.28),
    "U-12": (6.35, 6.53), "U-6": (5.82, 5.87), "U-0": (4.10, 4.07)}
TEST_KS = {  # k_s,eff (kN/mm): experiment, finite element model of Nijgh et al. (2019)
    "U-24": (514, 301), "C-12": (487, 294), "C-6": (389, 188),
    "U-12": (330, 190), "U-6": (199, 128), "U-0": (98, 51)}


def build(arr, n=144):
    g = G; ops.wipe(); ops.model("basic", "-ndm", 2, "-ndf", 3)
    L = g["L"]; dx = L / n; x = np.linspace(0, L, n + 1); mid = n // 2
    D, S, DR = 1, 10001, 30001                      # deck, steel, deck node right of the midspan joint
    for i, xi in enumerate(x):
        ops.node(D + i, xi, 0.0); ops.node(S + i, xi, 0.0)
    ops.node(DR, x[mid], 0.0)
    fc = g["fc"]; Ec = 4733.0 * math.sqrt(fc)
    ops.uniaxialMaterial("Concrete02", 1, -fc, -0.002, -0.2 * fc, -0.005, 0.1, 0.551 * math.sqrt(fc), 0.05 * Ec)
    ops.uniaxialMaterial("Steel02", 2, g["fy"], g["Es"], 0.01, 20.0, 0.925, 0.15)
    ops.section("Fiber", 1, "-noCentroid"); ops.patch("rect", 1, 40, 1, 0.0, -g["b"] / 2, g["ts"], g["b"] / 2)
    ops.beamIntegration("Lobatto", 1, 1, 5); ops.geomTransf("Linear", 1)
    for i in range(n):                              # tapered steel: one section per element (depth at its middle)
        xm = 0.5 * (x[i] + x[i + 1]); h = g["h_sup"] + (g["h_mid"] - g["h_sup"]) * min(xm, L - xm) / (L / 2)
        sec = 100 + i
        ops.section("Fiber", sec, "-noCentroid")
        ops.patch("rect", 2, 10, 1, -g["tft"], -g["bf"] / 2, 0.0, g["bf"] / 2)
        ops.patch("rect", 2, 40, 1, -(h - g["tfb"]), -g["tw"] / 2, -g["tft"], g["tw"] / 2)
        ops.patch("rect", 2, 10, 1, -h, -g["bf"] / 2, -(h - g["tfb"]), g["bf"] / 2)
        ops.beamIntegration("Lobatto", sec, sec, 5)
        j_left, j_right = (DR if i == mid else D + i), D + i + 1
        ops.element("forceBeamColumn", 1 + i, j_left, j_right, 1, 1)
        ops.element("forceBeamColumn", 5001 + i, S + i, S + i + 1, 1, sec)
    ops.fix(S, 1, 1, 0); ops.fix(S + n, 0, 1, 0); ops.fix(D, 0, 1, 0); ops.fix(D + n, 0, 1, 0)
    ops.equalDOF(D + mid, DR, 1, 2)                 # deck joint: normal force and shear, no moment
    for i in range(n + 1):
        if i in (0, n):
            ops.equalDOF(S + i, D + i, 3)
        elif i == mid:
            ops.equalDOF(S + i, D + i, 2)
        else:
            ops.equalDOF(S + i, D + i, 2, 3)
    pos = [g["first"] + g["pitch"] * (k - 1) for k in ARRANGEMENTS[arr]]
    pos = pos + [L - p for p in pos]
    count = {}
    for p in pos:
        k = int(round(p / dx)); count[k] = count.get(k, 0) + 1
    K, Q = g["k_sc"], g["Q"]; s1 = 0.5 * Q / K
    for k, m in count.items():
        mat = 1000 + k
        ops.uniaxialMaterial("Hysteretic", mat, 0.5 * m * Q, s1, 0.9 * m * Q, 4 * s1, m * Q, 10 * s1,
                             -0.5 * m * Q, -s1, -0.9 * m * Q, -4 * s1, -m * Q, -10 * s1, 1.0, 1.0, 0.0, 0.0)
        ops.element("zeroLength", 20001 + k, S + k, D + k, "-mat", mat, "-dir", 1)
    if not count:                                   # no connector: hold the deck horizontally at midspan
        ops.equalDOF(S + mid, D + mid, 1)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for xl in (g["a_load"], L - g["a_load"]):
        ops.load(S + int(round(xl / dx)), 0.0, -0.5, 0.0)   # half of one jack force per beam; factor = F (N)
    ops.constraints("Penalty", 1e14, 1e14); ops.numberer("RCM"); ops.system("UmfPack")   # penalty: the deck joint chains two ties
    ops.test("NormDispIncr", 1e-8, 30); ops.algorithm("Newton"); ops.analysis("Static")
    return dict(S=S, D=D, mid=mid, n=n)


def kb(arr, F1=20e3, F2=60e3, nstep=20):
    """Effective bending stiffness dF/dw at midspan and effective shear stiffness dF/du at the support
    (u the end slip) between jack forces F1 and F2 (linear range)."""
    m = build(arr); F, w, u = 0.0, {}, {}
    for target in (F1, F2):
        ops.integrator("LoadControl", (target - F) / nstep)
        assert ops.analyze(nstep) == 0
        F = target; w[target] = -ops.nodeDisp(m["S"] + m["mid"], 2)
        u[target] = abs(ops.nodeDisp(m["D"], 1) - ops.nodeDisp(m["S"], 1))
    return (F2 - F1) / (w[F2] - w[F1]) / 1e3, (F2 - F1) / (u[F2] - u[F1]) / 1e3, w[F2], u[F2]


if __name__ == "__main__":
    rows = []
    for arr in ARRANGEMENTS:
        k, ks, w, s = kb(arr); e, fe = TEST[arr]; es, fes = TEST_KS[arr]
        rows.append(dict(arrangement=arr, kb_model=k, kb_test=e, kb_fe_nijgh=fe, diff_test_pct=100 * (k / e - 1),
                         ks_model=ks, ks_test=es, ks_fe_nijgh=fes, ks_diff_test_pct=100 * (ks / es - 1),
                         ks_diff_fe_pct=100 * (ks / fes - 1), w_mid_60kN_mm=w, end_slip_60kN_mm=s))
    print("Nijgh et al. (2019): effective bending stiffness k_b,eff (kN/mm), model against test")
    print(f"  {'arrangement':<11} {'model':>7} {'test':>7} {'diff (%)':>9} {'FE, Nijgh':>10}")
    for r in rows:
        print(f"  {r['arrangement']:<11} {r['kb_model']:7.2f} {r['kb_test']:7.2f} {r['diff_test_pct']:+9.1f} {r['kb_fe_nijgh']:10.2f}")
    by = {r["arrangement"]: r for r in rows}
    print("  same number of connectors, concentrated near the supports against uniform (ratio of k_b,eff):")
    for c, u in (("C-12", "U-12"), ("C-6", "U-6")):
        print(f"  {c}/{u}: model {by[c]['kb_model'] / by[u]['kb_model']:.3f}, test {by[c]['kb_test'] / by[u]['kb_test']:.3f}")
    print("Nijgh et al. (2019): effective shear stiffness k_s,eff = dF/d(end slip) (kN/mm)")
    print(f"  {'arrangement':<11} {'model':>7} {'test':>7} {'diff (%)':>9} {'FE, Nijgh':>10} {'diff FE (%)':>12}")
    for r in rows:
        print(f"  {r['arrangement']:<11} {r['ks_model']:7.0f} {r['ks_test']:7.0f} {r['ks_diff_test_pct']:+9.1f}"
              f" {r['ks_fe_nijgh']:10.0f} {r['ks_diff_fe_pct']:+12.1f}")
    print("  same number of connectors, concentrated near the supports against uniform (ratio of k_s,eff):")
    for c, u in (("C-12", "U-12"), ("C-6", "U-6")):
        print(f"  {c}/{u}: model {by[c]['ks_model'] / by[u]['ks_model']:.2f}, test {by[c]['ks_test'] / by[u]['ks_test']:.2f},"
              f" FE {by[c]['ks_fe_nijgh'] / by[u]['ks_fe_nijgh']:.2f}")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "verify_nijgh.csv", "w") as f:
        keys = list(rows[0].keys()); f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print("  saved verify_nijgh.csv")
