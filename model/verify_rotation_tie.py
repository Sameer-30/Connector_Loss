"""Section 2.2, check (f): effect of tying the rotations of each deck-steel node pair.

The model ties the vertical displacement and the rotation of every node pair (Section 2.1).
This check repeats G0, under the midspan point load and under the uniform load, with the vertical displacement tied alone:
  (1) service: largest deflection at M_max/M_p = 0.3, intact and with the four loss patterns
      at f = 0.25, for eta = 1.0 and 0.5 - the tie should change almost nothing;
  (2) to failure: intact and with 25 % lost at one end - where the deck spans a lost zone
      unconnected, the vertical tie alone is expected to stop the analysis early.

Output: results/verify_rotation_tie.csv and a printed table.
"""
import sys
from pathlib import Path
import numpy as np
import openseespy.opensees as ops
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm
import patterns as P

RESULTS = Path(__file__).resolve().parent.parent / "results"


def service_deflection(g, eta, c, load, lam=0.3):
    model = bm.build(g, eta, conn_factor=c)
    bm.apply_load(model, g, load)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30); ops.algorithm("Newton"); ops.integrator("LoadControl", 0.01)
    ops.analysis("Static")
    reached = bm.solve_to(lam, 0.0, 0.01)
    v, _ = bm.response(model)
    return v.max() if reached >= lam - 1e-9 else np.nan


if __name__ == "__main__":
    rows = []
    for load, eta in ((ld, e) for ld in ("point", "uniform") for e in (1.0, 0.5)):
        pitch = bm.design_connection(bm.G0, eta); n = bm.n_elements(bm.G0, pitch)
        sps = bm.G0["studs_per_row"] * (bm.G0["L"] / n) / pitch
        cases = [("intact", np.ones(n + 1))] + [(p, P.pattern(p, 0.25, n + 1, sps)) for p in P.PATTERNS]
        for name, c in cases:
            d_both = service_deflection(dict(bm.G0, tie_rotation=True), eta, c, load)
            d_vert = service_deflection(dict(bm.G0, tie_rotation=False), eta, c, load)
            rows.append(dict(load=load, kind="service 0.3Mp", eta=eta, case=name, with_rotation_tie=d_both,
                             vertical_tie_only=d_vert, diff_pct=100 * (d_vert / d_both - 1)))
        for name, c in (("intact", None), ("(d) one end", P.pattern("(d) one end", 0.25, n + 1, sps))):
            r_both = bm.run_to_failure(dict(bm.G0, tie_rotation=True), eta, conn_factor=c, load=load)
            r_vert = bm.run_to_failure(dict(bm.G0, tie_rotation=False), eta, conn_factor=c, load=load)
            rows.append(dict(load=load, kind="failure Mu/Mp", eta=eta, case=name, with_rotation_tie=r_both["lam_reached"],
                             vertical_tie_only=r_vert["lam_reached"],
                             diff_pct=100 * (r_vert["lam_reached"] / r_both["lam_reached"] - 1),
                             mode_both=r_both["mode"], mode_vert=r_vert["mode"]))
    print("G0: vertical + rotation tie (model) against vertical tie only")
    for r in rows:
        extra = f"   modes: {r['mode_both']} | {r['mode_vert']}" if "mode_both" in r else ""
        unit = "in" if r["kind"].startswith("service") else ""
        print(f"  {r['load']:<7} {r['kind']:<14} eta {r['eta']:.1f}  {r['case']:<18} both {r['with_rotation_tie']:8.4f} {unit:<2}"
              f" vertical only {r['vertical_tie_only']:8.4f} {unit:<2} diff {r['diff_pct']:+7.3f} %{extra}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_rotation_tie.csv"
    keys = ["load", "kind", "eta", "case", "with_rotation_tie", "vertical_tie_only", "diff_pct", "mode_both", "mode_vert"]
    with open(out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) if not isinstance(r.get(k), float) else f"{r[k]:.6g}" for k in keys) + "\n")
    print(f"  saved {out.name}")
