"""Section 2.3: characteristic length of the interface, lambda = 1/alpha.

For a connection of stiffness k per unit length, the deck force obeys N'' - alpha^2 N = -alpha^2 N_full
with alpha^2 = k (1/EA* + r^2/EI0); away from a change in the connection, the deficit of deck force
D = N_intact - N_damaged decays as exp(-|x - x_e| / lambda) from the edge x_e of a lost zone.

This script
  (1) gives alpha, lambda and alpha*L for G0 (both designs);
  (2) checks the decay: G0 with 25 % of the connectors lost at one end, uniform load, Newmark
      solution with lost zones (independent of OpenSees); the deficit D(x) beyond the zone edge is
      fitted with A exp(-(x - x_e)/l_fit) and l_fit is compared with lambda;
  (3) gives the distance from the zone edge within which the deficit falls to 5 % and 1 % of its
      value at the edge.

Output: results/characteristic_length_G0.csv (summary), results/characteristic_length_decay_G0.csv
        (deficit beyond the zone edge, for Fig. S2) and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
import patterns as P
from verify_newmark import section
from verify_newmark_loss import newmark_variable_k

RESULTS = Path(__file__).resolve().parent.parent / "results"


def deck_force(g, x_nodes, k_nodes, w, n=8001):
    """Deck force N(x) of the Newmark solution (from the slip: N = integral of k s)."""
    x, v, s = newmark_variable_k(g, x_nodes, k_nodes, w, n)
    idx = np.clip(np.rint(x / (x_nodes[1] - x_nodes[0])).astype(int), 0, len(x_nodes) - 1)
    q = k_nodes[idx] * s; h = x[1] - x[0]
    return x, np.concatenate(([0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * h)))


if __name__ == "__main__":
    g = bm.G0; L = g["L"]; rows = []; curves = []
    S = section(g)
    for eta in (1.0, 0.5):
        pitch = bm.design_connection(g, eta); n = bm.n_elements(g, pitch)
        k = g["studs_per_row"] * bm.stud_stiffness(g) / pitch
        alpha = np.sqrt(k * (1 / S["EA_star"] + S["r"] ** 2 / S["EI0"])); lam = 1 / alpha
        x_nodes = np.linspace(0, L, n + 1)
        sps = g["studs_per_row"] * (L / n) / pitch
        c = P.pattern("(d) one end", 0.25, n + 1, sps)
        w = 0.01 * 8 * bm.plastic_moment(g) / L ** 2
        x, N0 = deck_force(g, x_nodes, k * np.ones(n + 1), w)
        _, N1 = deck_force(g, x_nodes, k * c, w)
        D = N0 - N1
        xe = x_nodes[np.flatnonzero(c > 0.999)[0]] - 0.5 * (L / n)    # edge of the lost zone (tributary)
        m = (x > xe + 0.5 * lam) & (x < xe + 4 * lam)                # fit range beyond the edge
        slope, icpt = np.polyfit(x[m] - xe, np.log(np.abs(D[m])), 1)
        l_fit = -1 / slope
        De = np.abs(D[np.argmin(np.abs(x - xe))])
        beyond = (x > xe)
        d5 = x[beyond][np.flatnonzero(np.abs(D[beyond]) < 0.05 * De)[0]] - xe
        d1 = x[beyond][np.flatnonzero(np.abs(D[beyond]) < 0.01 * De)[0]] - xe
        sel = beyond & (x < xe + 6 * lam)
        curves += [dict(eta=eta, xi=(xx - xe) / lam, D_over_De=abs(dd) / De) for xx, dd in zip(x[sel][::10], D[sel][::10])]
        rows.append(dict(eta=eta, k_kip_in2=k, alpha_per_in=alpha, lambda_in=lam, lambda_over_L=lam / L, alphaL=alpha * L,
                         zone_edge_x_over_L=xe / L, decay_length_fit_in=l_fit, fit_over_lambda=l_fit / lam,
                         dist_to_5pct_in=d5, dist_to_5pct_over_lambda=d5 / lam,
                         dist_to_1pct_in=d1, dist_to_1pct_over_lambda=d1 / lam))
    print("G0: characteristic length of the interface and decay of the deck-force deficit beside a lost zone")
    print("(25 % lost at one end, uniform load, Newmark solution)")
    for r in rows:
        print(f"  eta = {r['eta']:.1f}: k = {r['k_kip_in2']:.1f} kip/in2, lambda = {r['lambda_in']:.1f} in "
              f"({r['lambda_over_L']:.3f} L), alpha L = {r['alphaL']:.1f}")
        print(f"     fitted decay length beyond the zone edge = {r['decay_length_fit_in']:.1f} in "
              f"= {r['fit_over_lambda']:.2f} lambda; deficit below 5 % at {r['dist_to_5pct_over_lambda']:.1f} lambda, "
              f"below 1 % at {r['dist_to_1pct_over_lambda']:.1f} lambda")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "characteristic_length_G0.csv"
    with open(out, "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" for v in r.values()) + "\n")
    import pandas as pd
    pd.DataFrame(curves).to_csv(RESULTS / "characteristic_length_decay_G0.csv", index=False)
    print(f"  saved {out.name} and characteristic_length_decay_G0.csv")
