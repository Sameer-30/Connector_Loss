"""Section 2.5: population of composite steel girders (Latin Hypercube sample).

Twelve continuous design variables are sampled by Latin Hypercube over the ranges of RANGES.
A girder is kept only if it is a realistic steel highway girder:
    web slenderness d_s/t_w <= 150, flange slenderness b_f/(2 t_f) <= 12,
    span-to-depth 12 <= L/(d_s + t_s) <= 30, deck thickness t_s >= 5 in.
The sample is enlarged until N_GIRDERS girders pass; the first N_GIRDERS are kept.

Each girder gets an intact stud layout for its sampled degree of composite action eta_design:
studs of 0.75 in (0.875 in if needed) in rows of 2, 3, 1, 4, 5 or 6 (first that fits), at a
uniform pitch of 4 in to 36 in such that each half span develops eta_design * C_f. A light girder
whose layout would need a pitch above 36 in gets 36 in and the higher eta that gives (eta_achieved).

Output: results/population.csv, one row per girder, and a printed summary.
"""
import math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
from verify_newmark import section

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED, N_GIRDERS = 2026, 1000
PITCH_MIN, PITCH_MAX = 4.0, 36.0

RANGES = {                                   # name: (low, high)
    "L_ft": (20, 240), "ts": (4.5, 12.0), "beff_over_S": (0.25, 1.0), "S_ft": (5, 12),
    "fc": (3, 10), "ks_ratio": (0.10, 1.0), "Fy": (36, 100), "ds": (12, 84),
    "bf_over_ds": (0.30, 0.70), "tf_over_bf": (0.04, 0.12), "tw_over_ds": (0.015, 0.04),
    "eta_design": (0.25, 1.0)}


def passes(r):
    bf = r.bf_over_ds * r.ds; tf = r.tf_over_bf * bf; tw = r.tw_over_ds * r.ds
    return (r.ds / tw <= 150 and bf / (2 * tf) <= 12
            and 12 <= r.L_ft * 12 / (r.ds + r.ts) <= 30 and r.ts >= 5.0)


def girder(r):
    """Girder dict in the form used by beam_model (no studs yet)."""
    bf = r.bf_over_ds * r.ds
    g = dict(bm.G0)
    g.update(L=r.L_ft * 12, ds=r.ds, bf=bf, tf=r.tf_over_bf * bf, tw=r.tw_over_ds * r.ds, Fy=r.Fy,
             ts=r.ts, beff=r.beff_over_S * r.S_ft * 12, fc=r.fc, ks_ratio=r.ks_ratio)
    return g


def layout(g, eta):
    """Stud diameter, studs per row and pitch so that each half span develops eta*Cf."""
    need = eta * bm.Cf(g)
    for d in (0.75, 0.875):
        for n in (2, 3, 1, 4, 5, 6):
            q = bm.stud_strength(dict(g, stud_d=d))
            pitch = (g["L"] / 2) / (need / (q * n))
            if PITCH_MIN <= pitch <= PITCH_MAX:
                return d, n, pitch
    q = bm.stud_strength(dict(g, stud_d=0.75))
    if (g["L"] / 2) / (need / q) > PITCH_MAX:          # light girder: maximum pitch, one stud per row
        return 0.75, 1, PITCH_MAX
    return 0.875, 6, PITCH_MIN                         # very heavy girder: densest layout


if __name__ == "__main__":
    names = list(RANGES)
    lo = np.array([RANGES[k][0] for k in names]); hi = np.array([RANGES[k][1] for k in names])
    n = 3000
    while True:
        u = qmc.LatinHypercube(d=len(names), seed=SEED).random(n)
        df = pd.DataFrame(lo + u * (hi - lo), columns=names)
        ok = df.apply(passes, axis=1)
        if ok.sum() >= N_GIRDERS:
            break
        n = int(n * 1.2 * N_GIRDERS / max(ok.sum(), 1))
    pop = df[ok].head(N_GIRDERS).reset_index(drop=True)

    rows = []
    for i, r in pop.iterrows():
        g = girder(r)
        d, spr, pitch = layout(g, r.eta_design)
        g.update(stud_d=d, studs_per_row=spr)
        q = bm.stud_strength(g); C = bm.Cf(g)
        eta_ach = (g["L"] / 2 / pitch) * spr * q / C
        S = section(g)
        k = spr * bm.stud_stiffness(g) / pitch
        alphaL = g["L"] * math.sqrt(k * (1 / S["EA_star"] + S["r"] ** 2 / S["EI0"]))
        rows.append(dict(girder=i, **r.to_dict(), L=g["L"], bf=g["bf"], tf=g["tf"], tw=g["tw"], beff=g["beff"],
                         L_over_d=g["L"] / (g["ds"] + g["ts"]), stud_d=d, studs_per_row=spr, pitch=pitch,
                         Q_stud=q, K_stud=bm.stud_stiffness(g), eta_achieved=eta_ach,
                         n_ele=bm.n_elements(g, pitch), Cf=C, Mp=bm.plastic_moment(g),
                         Mnc_over_Mp=bm.plastic_moment_noncomposite(g) / bm.plastic_moment(g), alphaL=alphaL))
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "population.csv", index=False)

    print(f"Latin Hypercube sample of {n}: {int(ok.sum())} pass the filter, first {len(out)} kept")
    cols = ["L_ft", "ds", "ts", "beff", "fc", "Fy", "ks_ratio", "L_over_d", "pitch", "studs_per_row",
            "eta_design", "eta_achieved", "n_ele", "alphaL", "Mnc_over_Mp"]
    print(out[cols].describe(percentiles=[0.5]).loc[["min", "50%", "max"]].T.round(3).to_string())
    off = (out.eta_achieved - out.eta_design).abs() > 0.02
    print(f"eta_achieved differs from eta_design by more than 0.02 in {int(off.sum())} girders "
          f"(maximum pitch reached)")
    print("studs per row:", out.studs_per_row.value_counts().sort_index().to_dict(),
          " stud diameter:", out.stud_d.value_counts().sort_index().to_dict())
    print(f"saved {RESULTS / 'population.csv'}")
