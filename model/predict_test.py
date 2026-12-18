"""Section 3.3: predicted results of the proposed confirmatory test.

Specimen: the girder of Kwon et al. (2007) (38 ft span, W30x99, slab 84 in x 7 in, midspan point
load), with nominal materials (F_y = 50 ksi, f'c = 4 ksi) and a connection of demountable 7/8 in
bolted connectors, one per row, designed for eta = 0.5 (24 rows per half span), so that rows can be
taken out and put back between tests on one specimen.
Connector law: that of Section 2.1, with the strength of the post-installed 7/8 in connectors of
Kwon et al. (30.1 kip) and the stiffness of a 7/8 in stud, 1500 (7/8 / 3/4)^2 kip/in; the
prediction is repeated at half and twice that stiffness, since the push-out stiffness of the
connector actually used would be measured before the test.

Tests predicted:
  elastic: intact, patterns (a) to (d) at f = 0.25 (12 of the 48 connectors), all at M_max/M_p = 0.1-0.3
  to failure: intact and each pattern at f = 0.25

Output: results/predict_test.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
import patterns as pt

RESULTS = Path(__file__).resolve().parent.parent / "results"
L = 38 * 12.0
SPEC = dict(bm.G0)
SPEC.update(L=L, ds=29.7, bf=10.5, tf=0.670, tw=0.520, Fy=50.0, ts=7.0, beff=84.0, fc=4.0,
            stud_d=0.875, studs_per_row=1, Q_stud=30.1, K_stud_ref=1500.0, su=0.30)
Q_BOLT = 30.1                                   # kip, Kwon et al. (2007), Section 5.2.1.2
ROWS_HALF = 24                                  # rows per half span: eta = 2 x 24 x 30.1 / C_f
N_ELE = 2 * ROWS_HALF                           # one node per row
F = 0.25
LEVELS = (0.1, 0.2, 0.3)


def spec(k_factor=1.0):
    g = dict(SPEC, ks_ratio=k_factor, pitch=(L / 2) / ROWS_HALF)
    return g


def service(g, c):
    model = bm.build(g, None, conn_factor=c, n_ele=N_ELE)
    bm.apply_load(model, g, "point")
    bm.ops.constraints("Transformation"); bm.ops.numberer("RCM"); bm.ops.system("UmfPack")
    bm.ops.test("NormDispIncr", 1e-8, 30); bm.ops.algorithm("Newton")
    bm.ops.integrator("LoadControl", 0.01); bm.ops.analysis("Static")
    out, lam = {}, 0.0
    for lv in LEVELS:
        lam = bm.solve_to(lv, lam, 0.01)
        v, s = bm.response(model)
        out[lv] = (v.max(), abs(s[0]), abs(s[-1]))
    return out


if __name__ == "__main__":
    g0 = spec()
    Cf, Mp = bm.Cf(g0), bm.plastic_moment(g0)
    eta = ROWS_HALF * Q_BOLT / Cf
    print(f"Specimen: C_f = {Cf:.0f} kip, M_p = {Mp:.0f} kip in, P at M_p = {4 * Mp / L:.0f} kip, "
          f"eta = {eta:.2f}, pitch = {L / 2 / ROWS_HALF:.1f} in, M_nc/M_p = {bm.plastic_moment_noncomposite(g0) / Mp:.3f}")
    sps = 1.0                                   # bolts per node (one row)
    cases = {"intact": np.ones(N_ELE + 1)}
    for p in pt.PATTERNS:
        cases[p] = pt.pattern(p, F, N_ELE + 1, sps)
    rows = []
    for kf in (1.0, 0.5, 2.0):
        g = spec(kf)
        ref = service(g, cases["intact"])
        for name, c in cases.items():
            r = service(g, c) if name != "intact" else ref
            eg, eo = pt.connection_ratios(c, eta)
            row = dict(k_factor=kf, case=name, bolts_removed=round(pt.removed_fraction(c) * N_ELE),
                       eta_global=eg, eta_gov=eo)
            for lv in LEVELS:
                row[f"delta_{lv}_in"] = r[lv][0]
                row[f"R_{lv}"] = ref[lv][0] / r[lv][0]
                row[f"slip_end_max_{lv}_in"] = max(r[lv][1], r[lv][2])
            if kf == 1.0:
                fl = bm.run_to_failure(g, None, conn_factor=c, n_ele=N_ELE, load="point")
                row.update(Mu_over_Mp=fl["Mu_over_Mp"], P_u_kip=fl["Mu_over_Mp"] * 4 * Mp / L, mode=fl["mode"])
            rows.append(row)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "predict_test.csv", index=False)
    print(f"\nPredicted: P at 0.3M_p = {0.3 * 4 * Mp / L:.0f} kip; f = {F}")
    print(f"  {'case':<18} {'removed':>7} {'eta_gov':>7} {'delta (in)':>10} {'R_loss':>7} {'R, K/2':>7} {'R, 2K':>7} {'P_u (kip)':>9}  mode")
    for name in cases:
        a = df[(df.k_factor == 1.0) & (df.case == name)].iloc[0]
        b = df[(df.k_factor == 0.5) & (df.case == name)].iloc[0]
        c2 = df[(df.k_factor == 2.0) & (df.case == name)].iloc[0]
        print(f"  {name:<18} {a.bolts_removed:7d} {a.eta_gov:7.3f} {a['delta_0.3_in']:10.3f} {a['R_0.3']:7.3f} "
              f"{b['R_0.3']:7.3f} {c2['R_0.3']:7.3f} {a.P_u_kip:9.0f}  {a['mode']}")
    for kf in (1.0, 0.5, 2.0):
        s = df[(df.k_factor == kf) & (df.case != "intact")]
        print(f"  Pi at 0.3M_p, stiffness x{kf}: {100 * (s['R_0.3'].max() - s['R_0.3'].min()):.1f} points")
    print("  saved predict_test.csv")
