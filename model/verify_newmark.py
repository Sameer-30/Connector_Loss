"""Section 2.2, check (a): beam-level model against an independent solution of Newmark's
partial-interaction equations.

For a connection of uniform stiffness k per unit length, the deck force N(x) satisfies

    N'' - alpha^2 N = -alpha^2 N_full,   N(0) = N(L) = 0,
    alpha^2 = k (1/EA* + r^2/EI0),   N_full = EA* r M / EI_full,

with EA* = 1/(1/EAc + 1/EAs), EI0 = EcIc + EsIs, EI_full = EI0 + EA* r^2 and r the distance
between the centroids of deck and steel. It is solved by central finite differences; then
slip s = N'/k, curvature kappa = (M - N r)/EI0 and deflection from v'' = -kappa.

G0 under the midspan point load (main load case, Section 2.6).

Output: results/verify_newmark_G0.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
import openseespy.opensees as ops
sys.path.insert(0, str(Path(__file__).resolve().parent))   # find beam_model.py next to this file
import beam_model as bm

RESULTS = Path(__file__).resolve().parent.parent / "results"


# ------------------------------------------------------------------ independent solution
def section(g):
    Ec = 2 * g["fc"] / 0.002                                  # initial stiffness of Concrete02
    Es = g["Es"]
    Ac, Ic = g["beff"] * g["ts"], g["beff"] * g["ts"] ** 3 / 12
    ds, bf, tf, tw = g["ds"], g["bf"], g["tf"], g["tw"]
    As = bm.steel_area(g)
    Is = bf * ds ** 3 / 12 - (bf - tw) * (ds - 2 * tf) ** 3 / 12   # doubly symmetric I-section
    r = g["ts"] / 2 + ds / 2
    EA_star = 1 / (1 / (Ec * Ac) + 1 / (Es * As))
    EI0 = Ec * Ic + Es * Is
    return dict(EA_star=EA_star, EI0=EI0, EI_full=EI0 + EA_star * r ** 2, r=r)


def newmark_uniform(g, k, w, n=4001, load="uniform"):
    """Simply supported span with connection stiffness k (kip/in per in) under a uniform load w
    (load="uniform") or a midspan point load w (load="point").
    Returns x, deflection v (downward +), slip s and deck force N."""
    S = section(g); L = g["L"]
    x = np.linspace(0, L, n); h = x[1] - x[0]
    M = w * x * (L - x) / 2 if load == "uniform" else w * np.minimum(x, L - x) / 2
    a2 = k * (1 / S["EA_star"] + S["r"] ** 2 / S["EI0"])
    Nfull = S["EA_star"] * S["r"] * M / S["EI_full"]
    # interior unknowns N_1 .. N_{n-2}; N_0 = N_{n-1} = 0
    m = n - 2
    A = (np.diag(np.full(m, -2.0 / h ** 2 - a2)) + np.diag(np.full(m - 1, 1.0 / h ** 2), 1)
         + np.diag(np.full(m - 1, 1.0 / h ** 2), -1))
    N = np.zeros(n); N[1:-1] = np.linalg.solve(A, -a2 * Nfull[1:-1])
    s = np.gradient(N, h) / k
    kap = (M - N * S["r"]) / S["EI0"]
    th = np.concatenate(([0.0], np.cumsum(0.5 * (kap[1:] + kap[:-1]) * h)))
    v0 = np.concatenate(([0.0], np.cumsum(0.5 * (th[1:] + th[:-1]) * h)))
    v = v0[-1] * x / L - v0                                   # v(0) = v(L) = 0, sagging positive
    return x, v, s, N


# ------------------------------------------------------------------ beam-level model, elastic
def beam_elastic(g, eta, lam=0.01):
    model = bm.build(g, eta)
    Mp = bm.plastic_moment(g)
    w = 4 * Mp / g["L"]                                      # midspan point load at which M_max = M_p
    bm.apply_point_load(model, w)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-10, 50); ops.algorithm("Newton")
    ops.integrator("LoadControl", lam); ops.analysis("Static")
    assert ops.analyze(1) == 0
    v, s = bm.response(model)
    return model, lam * w, v, s


def compare(g, eta):
    model, w, v_b, s_b = beam_elastic(g, eta)
    k = g["studs_per_row"] * bm.stud_stiffness(g) / model["pitch"]   # smeared connection stiffness
    x, v_n, s_n, _ = newmark_uniform(g, k, w, n=8001, load="point")
    S = section(g)
    s_n_nodes = np.interp(model["x"], x, s_n)
    aL = np.sqrt(k * (1 / S["EA_star"] + S["r"] ** 2 / S["EI0"])) * g["L"]
    return dict(eta=eta, alphaL=aL,
                delta_beam_in=v_b.max(), delta_newmark_in=v_n.max(),
                delta_diff_pct=100 * (v_b.max() / v_n.max() - 1),
                slip_end_beam_in=abs(s_b[0]), slip_end_newmark_in=abs(s_n[0]),
                slip_end_diff_pct=100 * (abs(s_b[0]) / abs(s_n[0]) - 1),
                slip_rms_diff_pct=100 * np.sqrt(np.mean((np.abs(s_b) - np.abs(s_n_nodes)) ** 2)) / abs(s_n[0]))


if __name__ == "__main__":
    g = bm.G0
    rows = [compare(g, eta) for eta in (1.0, 0.5)]
    print("G0, midspan point load, M_max = 0.01 M_p: beam-level model against the Newmark solution")
    print(f"  {'eta':>4} {'alpha L':>8} {'delta beam':>11} {'delta Newmark':>14} {'diff %':>7}"
          f" {'end slip beam':>14} {'end slip Newmark':>17} {'diff %':>7} {'slip profile, rms %':>20}")
    for r in rows:
        print(f"  {r['eta']:4.1f} {r['alphaL']:8.1f} {r['delta_beam_in']:11.5f} {r['delta_newmark_in']:14.5f}"
              f" {r['delta_diff_pct']:7.2f} {r['slip_end_beam_in']:14.3e} {r['slip_end_newmark_in']:17.3e}"
              f" {r['slip_end_diff_pct']:7.2f} {r['slip_rms_diff_pct']:20.2f}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_newmark_G0.csv"
    with open(out, "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" for v in r.values()) + "\n")
    print(f"  saved {out.name}")
