"""Section 2.2, check (b): mesh refinement of the beam-level model on G0.

G0 is analysed with 26, 52, 104, 208 and 416 elements per chain, intact, under the midspan
point load: service response at M_max/M_p = 0.3 (maximum deflection, end slip) and strength M_u
(analysis to failure), for eta = 1.0 and 0.5. The finest mesh is the reference.
The mesh rule of the model (one element per stud pitch) gives 104 elements for eta = 1.0
and 52 for eta = 0.5.

Output: results/verify_mesh_G0.csv and a printed table.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beam_model as bm

RESULTS = Path(__file__).resolve().parent.parent / "results"
MESHES = (26, 52, 104, 208, 416)


def run(g, eta, n):
    _, _, rows = bm.run_intact_uniform(g, eta, n_ele=n, load="point")
    r3 = [r for r in rows if abs(r["M_over_Mp"] - 0.3) < 1e-9][0]
    f = bm.run_to_failure(g, eta, n_ele=n, load="point")
    return dict(eta=eta, n_ele=n, delta_03_in=r3["delta_max_in"], slip_end_03_in=r3["slip_end_in"],
                Mu_over_Mp=f["Mu_over_Mp"], mode=f["mode"])


if __name__ == "__main__":
    g = bm.G0
    rows = []
    for eta in (1.0, 0.5):
        rule = bm.n_elements(g, bm.design_connection(g, eta))
        res = [run(g, eta, n) for n in MESHES]
        ref = res[-1]
        for r in res:
            r["delta_diff_pct"] = 100 * (r["delta_03_in"] / ref["delta_03_in"] - 1)
            r["slip_diff_pct"] = 100 * (r["slip_end_03_in"] / ref["slip_end_03_in"] - 1)
            r["Mu_diff_pct"] = 100 * (r["Mu_over_Mp"] / ref["Mu_over_Mp"] - 1)
            r["mesh_rule"] = "yes" if r["n_ele"] == rule else ""
        rows += res
    print("G0, intact, midspan point load: mesh refinement (reference: 416 elements)")
    print(f"  {'eta':>4} {'elements':>9} {'delta 0.3Mp':>12} {'diff %':>7} {'end slip':>10} {'diff %':>7}"
          f" {'Mu/Mp':>7} {'diff %':>7}  mode")
    for r in rows:
        tag = "  <- mesh rule" if r["mesh_rule"] else ""
        print(f"  {r['eta']:4.1f} {r['n_ele']:9d} {r['delta_03_in']:12.4f} {r['delta_diff_pct']:7.2f}"
              f" {r['slip_end_03_in']:10.5f} {r['slip_diff_pct']:7.2f} {r['Mu_over_Mp']:7.3f} {r['Mu_diff_pct']:7.2f}"
              f"  {r['mode']}{tag}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "verify_mesh_G0.csv"
    keys = list(rows[0].keys())
    with open(out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], str) else f"{r[k]:.6g}" for k in keys) + "\n")
    print(f"  saved {out.name}")
