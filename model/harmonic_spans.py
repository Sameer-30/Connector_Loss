"""Section 2.8: harmonic combination of the two shear spans, checked on G0.

Under a load symmetric about midspan, each shear span contributes its own share of the deflection,
and a loss in one span adds flexibility only through that span. If the two spans act independently,
the stiffness retained by a girder whose two spans have lost different amounts is the harmonic mean
of the stiffnesses retained by the two symmetric girders built from each span:

    1/R = (1/R_left + 1/R_right) / 2

Check: loss at one end at fraction f, pattern (d), has R_left = R of the girder with the same loss at
both ends, which is pattern (c) at fraction 2f, and R_right = 1 (intact span). So

    R_(d)(f)  predicted =  2 / (1/R_(c)(2f) + 1)

G0, both designs, midspan point load, at M_max/M_p = 0.01 (elastic) and 0.3 (service);
f = 0.15, 0.25, 0.40 (2f = 0.30, 0.50, 0.80).
R is computed from the largest deflection over the span and from the deflection at midspan.
Output: results/harmonic_spans_G0.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import openseespy.opensees as ops
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
import patterns as P

RESULTS = Path(__file__).resolve().parent.parent / "results"


def service(g, eta, c, LEVEL):
    """Largest and midspan deflection at M_max/M_p = LEVEL under the midspan point load."""
    m = bm.build(g, eta, conn_factor=c)
    bm.apply_load(m, g, "point")
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30); ops.algorithm("Newton")
    ops.integrator("LoadControl", LEVEL / 10); ops.analysis("Static")
    lam = bm.solve_to(LEVEL, 0.0, LEVEL / 10)
    if lam < LEVEL - 1e-9:
        return np.nan, np.nan
    v, _ = bm.response(m)
    return v.max(), v[m["n"] // 2]


if __name__ == "__main__":
    g = bm.G0; rows = []
    for eta in (1.0, 0.5):
        pitch = bm.design_connection(g, eta); n = bm.n_elements(g, pitch)
        sps = g["studs_per_row"] * (g["L"] / n) / pitch
        for LEVEL in (0.01, 0.3):
            d0 = service(g, eta, np.ones(n + 1), LEVEL)
            for f in (0.15, 0.25, 0.40):
                dd = service(g, eta, P.pattern("(d) one end", f, n + 1, sps), LEVEL)
                dc = service(g, eta, P.pattern("(c) near supports", 2 * f, n + 1, sps), LEVEL)
                for k, name in ((0, "largest"), (1, "midspan")):
                    Rd, Rc = d0[k] / dd[k], d0[k] / dc[k]
                    Rpred = 2 / (1 / Rc + 1)
                    rows.append(dict(eta=eta, M_over_Mp=LEVEL, f=f, deflection=name, R_c_2f=Rc, R_d_f=Rd, R_d_harmonic=Rpred,
                                     diff_points=100 * (Rpred - Rd), R_weaker_span=Rc,
                                     diff_weaker_points=100 * (Rc - Rd)))
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True); out.to_csv(RESULTS / "harmonic_spans_G0.csv", index=False)
    print("G0, midspan point load: loss at one end, f, against loss at both ends, 2f")
    print(f"  {'eta':>4} {'M/Mp':>5} {'f':>5} {'deflection':>10} {'R (c) 2f':>9} {'R (d) f':>8} {'harmonic':>9} "
          f"{'diff (pts)':>11} {'weaker-span rule diff':>22}")
    for _, r in out.iterrows():
        print(f"  {r.eta:4.1f} {r.M_over_Mp:5.2f} {r.f:5.2f} {r.deflection:>10} {r.R_c_2f:9.3f} {r.R_d_f:8.3f} {r.R_d_harmonic:9.3f} "
              f"{r.diff_points:11.2f} {r.diff_weaker_points:22.2f}")
    print("  (weaker-span rule: the girder takes the stiffness of its weaker span, R = R_(c)(2f))")
    print(f"  saved harmonic_spans_G0.csv")
