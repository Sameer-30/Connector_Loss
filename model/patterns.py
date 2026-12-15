"""Connector loss patterns (Section 2.4).

Each pattern removes a fraction f of the connectors of a girder at a different position:
  (a) near midspan        one zone centred at midspan
  (b) spread              single rows removed at even spacing along the span
  (c) near supports       two equal zones, one at each support
  (d) one end             one zone at one support

Equal-count rule: the connector content of each spring is counted (half a row at each
support, one row elsewhere, per row of studs); springs are removed in the order the pattern
defines until the content removed equals f times the total, rounded to whole studs, and the
last spring taken is removed only in part. Every pattern therefore removes exactly the same
number of studs.

The result is the connector factor c_i of every node pair (1 intact, 0 lost, in between for a
row that has lost some of its studs), passed to beam_model.build(..., conn_factor=c).
"""
import numpy as np

PATTERNS = ("(a) near midspan", "(b) spread", "(c) near supports", "(d) one end")


def content(n_node):
    """Rows of studs at each node: half at the two supports, one elsewhere."""
    w = np.ones(n_node); w[0] = w[-1] = 0.5
    return w


def _remove(order, w, target_rows):
    """Remove spring content in the given order until target_rows rows are removed."""
    c = np.ones(w.size); left = target_rows
    for i in order:
        if left <= 1e-12:
            break
        take = min(w[i] * c[i], left)
        c[i] -= take / w[i]; left -= take
    return c


def pattern(name, f, n_node, studs_per_spring):
    """Connector factor c_i for pattern `name` with a fraction f of the connectors lost.
    studs_per_spring: studs at an interior spring (rows per spring x studs per row), used
    to round the loss to whole studs."""
    w = content(n_node)
    studs_total = w.sum() * studs_per_spring
    target = round(f * studs_total) / studs_per_spring          # rows to remove, whole studs
    i = np.arange(n_node); mid = (n_node - 1) / 2
    if name == "(a) near midspan":                               # outward from midspan
        order = np.argsort(np.abs(i - mid), kind="stable")
    elif name == "(c) near supports":                            # inward from both supports in turn
        order = np.argsort(np.minimum(i, n_node - 1 - i) + 0.1 * (i > mid), kind="stable")
    elif name == "(d) one end":                                  # inward from the left support
        order = i
    elif name == "(b) spread":                                   # interior springs at even spacing
        k = int(np.ceil(target - 1e-9))
        n_int = n_node - 2
        order = 1 + np.round((np.arange(k) + 0.5) * n_int / k - 0.5).astype(int) if k > 0 else np.array([], int)
    else:
        raise ValueError(name)
    return _remove(order, w, target)


def removed_fraction(c):
    w = content(c.size)
    return float(np.sum(w * (1 - c)) / w.sum())


def connection_ratios(c, eta_design):
    """eta_global (whole girder) and eta_gov (weaker half span), as fractions of C_f.
    A midspan spring is shared equally by the two half spans."""
    w = content(c.size); keep = w * c; n = c.size; mid = (n - 1) / 2
    share = np.where(np.isclose(np.arange(n), mid), 0.5, 1.0)
    left, right = np.arange(n) <= mid, np.arange(n) >= mid
    gl = np.sum((keep * share)[left]) / np.sum((w * share)[left])
    gr = np.sum((keep * share)[right]) / np.sum((w * share)[right])
    return eta_design * keep.sum() / w.sum(), eta_design * min(gl, gr)


if __name__ == "__main__":
    # check on G0: every pattern removes the same number of studs
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import beam_model as bm
    g = bm.G0
    for eta in (1.0, 0.5):
        pitch = bm.design_connection(g, eta); n = bm.n_elements(g, pitch)
        sps = g["studs_per_row"] * (g["L"] / n) / pitch
        total = content(n + 1).sum() * sps
        print(f"G0, eta = {eta}: {n} elements, {total:.1f} studs in the girder")
        print(f"  {'pattern':<20} {'f':>5} {'studs removed':>14} {'removed fraction':>17} {'eta_global':>11} {'eta_gov':>8}")
        for f in (0.15, 0.25, 0.40):
            for p in PATTERNS:
                c = pattern(p, f, n + 1, sps)
                eg, eo = connection_ratios(c, eta)
                print(f"  {p:<20} {f:5.2f} {removed_fraction(c) * total:14.2f} {removed_fraction(c):17.4f} {eg:11.3f} {eo:8.3f}")
