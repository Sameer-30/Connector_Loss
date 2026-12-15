"""Section 2.2, check (a) continued: beam-level model against Newmark's equations with lost zones.

The independent solution now lets the connection stiffness vary along the span, k(x), so that a
lost zone is a length with k = 0. In terms of the slip s,

    s'' - alpha^2(x) s = -r V / EI0,   s'(0) = s'(L) = 0,   alpha^2(x) = k(x) (1/EA* + r^2/EI0),

solved by central finite differences; then N(x) = integral of k s, curvature
kappa = (M - N r)/EI0 and deflection from v'' = -kappa. k(x) is the connection of the beam model
smeared over the tributary length of each node (c_i n_r K / p).

G0 under the midspan point load at M_max = 0.01 M_p (elastic), eta = 1.0 and 0.5, intact and with the
four loss patterns at f = 0.15, 0.25 and 0.40. Compared: largest deflection, stiffness retained
R_loss = delta_intact / delta_loss, and largest slip.

Output: results/verify_newmark_loss_G0.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
import openseespy.opensees as ops
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
import patterns as P
from verify_newmark import section

RESULTS = Path(__file__).resolve().parent.parent / "results"


def newmark_variable_k(g, x_nodes, k_nodes, w, n=8001, load="uniform"):
    """Uniform load w (load="uniform") or midspan point load w (load="point"); connection stiffness
    k given per node (smeared over each node's tributary length). Returns grid x, deflection v
    (downward +) and slip s."""
    S = section(g); L = g["L"]
    x = np.linspace(0, L, n); h = x[1] - x[0]
    # piecewise-constant k: each grid point takes the value of the nearest node
    idx = np.clip(np.rint(x / (x_nodes[1] - x_nodes[0])).astype(int), 0, len(x_nodes) - 1)
    k = k_nodes[idx]
    if load == "uniform":
        V = w * (L / 2 - x); M = w * x * (L - x) / 2
    else:
        V = w / 2 * np.sign(L / 2 - x); M = w * np.minimum(x, L - x) / 2
    a2 = k * (1 / S["EA_star"] + S["r"] ** 2 / S["EI0"])
    ab = np.zeros((3, n))                                     # tridiagonal matrix in banded form
    ab[0, 1:] = 1.0 / h ** 2; ab[1, :] = -2.0 / h ** 2 - a2; ab[2, :-1] = 1.0 / h ** 2
    ab[0, 1] = 2.0 / h ** 2; ab[2, -2] = 2.0 / h ** 2          # s' = 0 at both ends (ghost points)
    s = solve_banded((1, 1), ab, -S["r"] * V / S["EI0"])
    q = k * s
    N = np.concatenate(([0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * h)))
    kap = (M - N * S["r"]) / S["EI0"]
    th = np.concatenate(([0.0], np.cumsum(0.5 * (kap[1:] + kap[:-1]) * h)))
    v0 = np.concatenate(([0.0], np.cumsum(0.5 * (th[1:] + th[:-1]) * h)))
    return x, v0[-1] * x / L - v0, s


def beam_elastic(g, eta, c, lam=0.01):
    model = bm.build(g, eta, conn_factor=c)
    Mp = bm.plastic_moment(g); w = 4 * Mp / g["L"]          # midspan point load at which M_max = M_p
    bm.apply_point_load(model, w)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-10, 50); ops.algorithm("Newton")
    ops.integrator("LoadControl", lam); ops.analysis("Static")
    assert ops.analyze(1) == 0
    v, s = bm.response(model)
    return model, lam * w, v, s


if __name__ == "__main__":
    g = bm.G0
    rows = []
    for eta in (1.0, 0.5):
        pitch = bm.design_connection(g, eta); n = bm.n_elements(g, pitch)
        sps = g["studs_per_row"] * (g["L"] / n) / pitch
        k_full = g["studs_per_row"] * bm.stud_stiffness(g) / pitch          # smeared, intact
        cases = [("intact", 0.0, np.ones(n + 1))] + [(p, f, P.pattern(p, f, n + 1, sps))
                                                     for f in (0.15, 0.25, 0.40) for p in P.PATTERNS]
        ref = {}
        for name, f, c in cases:
            model, w, v_b, s_b = beam_elastic(g, eta, c)
            x, v_n, s_n = newmark_variable_k(g, model["x"], k_full * c, w, load="point")
            if name == "intact":
                ref = dict(b=v_b.max(), n=v_n.max())
            rows.append(dict(eta=eta, pattern=name, f=f,
                             delta_beam_in=v_b.max(), delta_newmark_in=v_n.max(),
                             delta_diff_pct=100 * (v_b.max() / v_n.max() - 1),
                             R_beam=ref["b"] / v_b.max(), R_newmark=ref["n"] / v_n.max(),
                             R_diff_points=100 * (ref["b"] / v_b.max() - ref["n"] / v_n.max()),
                             slip_max_beam_in=np.abs(s_b).max(), slip_max_newmark_in=np.abs(s_n).max(),
                             slip_diff_pct=100 * (np.abs(s_b).max() / np.abs(s_n).max() - 1)))
    print("G0, midspan point load, M_max = 0.01 M_p: beam-level model against Newmark with lost zones")
    print(f"  {'eta':>4} {'pattern':<19} {'f':>5} {'delta diff %':>13} {'R beam':>7} {'R Newmark':>10}"
          f" {'R diff (points)':>16} {'max slip diff %':>16}")
    for r in rows:
        print(f"  {r['eta']:4.1f} {r['pattern']:<19} {r['f']:5.2f} {r['delta_diff_pct']:13.2f} {r['R_beam']:7.3f}"
              f" {r['R_newmark']:10.3f} {r['R_diff_points']:16.2f} {r['slip_diff_pct']:16.2f}")
    a = np.array([abs(r["delta_diff_pct"]) for r in rows]); b = np.array([abs(r["R_diff_points"]) for r in rows])
    c = np.array([abs(r["slip_diff_pct"]) for r in rows])
    print(f"  largest differences over {len(rows)} cases: deflection {a.max():.2f} %, "
          f"stiffness retained {b.max():.2f} points, largest slip {c.max():.2f} %")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_newmark_loss_G0.csv"
    keys = list(rows[0].keys())
    with open(out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], str) else f"{r[k]:.6g}" for k in keys) + "\n")
    print(f"  saved {out.name}")
