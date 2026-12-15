"""Beam-level model of a composite steel girder with discrete shear connectors (Section 2.1).

The intact reference girder G0 under the midspan point load (main load case, Section 2.6)
or the uniform load (load-case sensitivity, Section 5).

Model
  - deck and steel girder: two chains of force-based beam-column elements with fiber
    sections, on two rows of nodes at the same x; both sections are referred to the
    steel-deck interface (y = 0, deck above, steel below)
  - connection: one zeroLength spring per node pair (horizontal), three-point backbone,
    stud fracture at s_u = 0.30 in; half a stud row at each support
  - coupling: vertical displacement and rotation of each node pair tied (equalDOF 2, 3);
    at the supports both nodes are restrained vertically and only the rotation is tied
  - load: point load P on the steel node at midspan, or uniform load w on the steel nodes
  - service: load control to M_max/M_p = 0.1, 0.2, 0.3, 0.4
  - failure: adaptive load control to the first stud fracture or deck crushing (0.003)

Units: kip, in.
Output: results/G0_<case>_<load>_eta<eta>.csv and a printed table.
"""
import math, sys
from pathlib import Path
import numpy as np
import openseespy.opensees as ops

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

# ------------------------------------------------------------------ reference girder G0
G0 = dict(
    L=1080.0,                                   # span (90 ft)
    ds=36.0, bf=12.0, tf=1.0, tw=0.60,          # steel section (doubly symmetric)
    Fy=50.0, Es=29000.0,
    ts=8.0, beff=96.0, fc=4.0,                  # deck
    stud_d=0.75, studs_per_row=2, Fu_stud=65.0, RgRp=0.75,
    K_stud_ref=1500.0, ks_ratio=1.0,            # stud stiffness, 0.75 in stud (Ollgaard)
    su=0.30,                                    # slip at stud fracture
)


# ------------------------------------------------------------------ section properties
def Ec_ksi(fc):
    return 57.0 * math.sqrt(fc * 1000.0)        # 57 000 sqrt(f'c psi) psi, in ksi


def steel_area(g):
    btf, ttf = g.get("bf_top", g["bf"]), g.get("tf_top", g["tf"])
    return btf * ttf + g["bf"] * g["tf"] + g["tw"] * (g["ds"] - ttf - g["tf"])


def stud_strength(g):
    """AISC 360 I8.2a, one stud (kip); a measured value g["Q_stud"] is used if given."""
    if "Q_stud" in g:
        return g["Q_stud"]
    Asc = math.pi * g["stud_d"] ** 2 / 4
    return min(0.5 * Asc * math.sqrt(g["fc"] * Ec_ksi(g["fc"])), g["RgRp"] * Asc * g["Fu_stud"])


def stud_stiffness(g):
    if "K_stud" in g:
        return g["K_stud"]
    return g["K_stud_ref"] * (g["stud_d"] / 0.75) ** 2 * g["ks_ratio"]


def Cf(g):
    """Interface force for full composite action."""
    return min(0.85 * g["fc"] * g["beff"] * g["ts"], steel_area(g) * g["Fy"])


def plastic_moment(g, C=None):
    """Plastic moment in positive bending (kip in) with the deck force limited to C
    (default: full composite action, C = Cf). Rectangular stress block in the deck,
    steel fully yielded; the plastic neutral axis of the steel is found by force balance."""
    C = Cf(g) if C is None else min(C, Cf(g))
    ds, bf, tf, tw, Fy, ts = g["ds"], g["bf"], g["tf"], g["tw"], g["Fy"], g["ts"]
    a = C / (0.85 * g["fc"] * g["beff"])                   # depth of the deck stress block
    # steel strips from the top of the steel (z downward), width b(z)
    z = np.linspace(0, ds, 20001); dz = z[1] - z[0]; zc = z[:-1] + dz / 2
    b = np.where((zc < tf) | (zc > ds - tf), bf, tw)
    # steel compression above the steel PNA: As_c*Fy - (As - As_c)*Fy = -C  ->  As_c = (As*Fy - C)/(2 Fy)
    Asc_needed = (steel_area(g) * Fy - C) / (2 * Fy)
    cum = np.cumsum(b * dz)
    k = int(np.searchsorted(cum, Asc_needed))
    sign = np.where(np.arange(zc.size) < k, -1.0, 1.0)     # -1 compression, +1 tension
    Fs = sign * b * dz * Fy
    # moments about the top of the steel (interface), sagging positive
    M = np.sum(Fs * zc) + C * (ts - a / 2)          # deck block centroid at ts - a/2 above the interface
    return M


# ------------------------------------------------------------------ connection design
def design_connection(g, eta):
    """Uniform stud pitch so that each half span develops eta*Cf; returns the pitch (in).
    A given pitch g["pitch"] (a tested beam) is used as it is."""
    if "pitch" in g:
        return g["pitch"]
    rows_half = eta * Cf(g) / (stud_strength(g) * g["studs_per_row"])
    return (g["L"] / 2) / rows_half


def n_elements(g, pitch):
    n = max(40, int(math.ceil(g["L"] / pitch)))
    n += n % 2                                             # even, so a node sits at midspan
    return min(n, 160)


# ------------------------------------------------------------------ model
def build(g, eta, conn_factor=None, n_ele=None):
    """Build the model. conn_factor: array of c_i per node pair (1 intact, 0 lost).
    n_ele: number of elements per chain (default: the mesh rule of n_elements)."""
    ops.wipe(); ops.model("basic", "-ndm", 2, "-ndf", 3)
    pitch = design_connection(g, eta)
    n = n_elements(g, pitch) if n_ele is None else int(n_ele); L = g["L"]; dx = L / n
    x = np.linspace(0, L, n + 1)
    c = np.ones(n + 1) if conn_factor is None else np.asarray(conn_factor, float)
    D, S = 1, 10001                                        # node tag offsets: deck, steel
    for i, xi in enumerate(x):
        ops.node(D + i, xi, 0.0); ops.node(S + i, xi, 0.0)

    # materials
    fc, Ec = g["fc"], Ec_ksi(g["fc"])
    ops.uniaxialMaterial("Concrete02", 1, -fc, -0.002, -0.2 * fc, -0.005, 0.1, 0.21 * math.sqrt(fc), 0.05 * Ec)
    ops.uniaxialMaterial("Steel02", 2, g["Fy"], g["Es"], 0.01, 20.0, 0.925, 0.15)
    ops.uniaxialMaterial("Steel02", 3, g.get("Fy_bot", g["Fy"]), g["Es"], 0.01, 20.0, 0.925, 0.15)   # bottom flange
    ops.uniaxialMaterial("Steel02", 4, g.get("Fy_web", g["Fy"]), g["Es"], 0.01, 20.0, 0.925, 0.15)   # web

    # fiber sections referred to the interface (y = 0)
    ds, bf, tf, tw, ts, b = g["ds"], g["bf"], g["tf"], g["tw"], g["ts"], g["beff"]
    btf, ttf = g.get("bf_top", bf), g.get("tf_top", tf)      # top flange (asymmetric sections)
    y0 = g.get("deck_offset", 0.0)                          # deck raised above the flange (rib height)
    ops.section("Fiber", 1, "-noCentroid")                  # keep the interface as reference axis
    ops.patch("rect", 1, 40, 1, y0, -b / 2, y0 + ts, b / 2)                   # deck
    ops.section("Fiber", 2, "-noCentroid")
    ops.patch("rect", 2, 10, 1, -ttf, -btf / 2, 0.0, btf / 2)                 # top flange
    ops.patch("rect", 4, 40, 1, -(ds - tf), -tw / 2, -ttf, tw / 2)            # web
    ops.patch("rect", 3, 10, 1, -ds, -bf / 2, -(ds - tf), bf / 2)             # bottom flange
    ops.beamIntegration("Lobatto", 1, 1, 5)
    ops.beamIntegration("Lobatto", 2, 2, 5)
    ops.geomTransf("Linear", 1)
    for i in range(n):
        ops.element("forceBeamColumn", 1 + i, D + i, D + i + 1, 1, 1)
        ops.element("forceBeamColumn", 5001 + i, S + i, S + i + 1, 1, 2)

    # supports: pin (left) and roller (right) on the steel; deck restrained vertically
    ops.fix(S, 1, 1, 0); ops.fix(S + n, 0, 1, 0)
    ops.fix(D, 0, 1, 0); ops.fix(D + n, 0, 1, 0)
    # coupling of each node pair
    hold_mid = not np.any(c > 0)                           # no connector at all: hold the deck at midspan,
    tie_rot = g.get("tie_rotation", True)                  # False: vertical tie only (for the check of 2.2)
    for i in range(n + 1):                                 # where the slip is zero by symmetry
        if i in (0, n):
            if tie_rot:
                ops.equalDOF(S + i, D + i, 3)
        elif hold_mid and i == n // 2:
            ops.equalDOF(S + i, D + i, 1, 2, 3)
        else:
            ops.equalDOF(S + i, D + i, *((2, 3) if tie_rot else (2,)))

    # connector springs: studs lumped at each node pair, half a row at the supports
    Qn, Ks = stud_strength(g), stud_stiffness(g)
    studs_per_spring = g["studs_per_row"] * dx / pitch
    s1 = 0.5 * Qn / Ks; s2 = max(0.05, 2 * s1); s3 = max(0.30, 2 * s2)
    springs = []
    for i in range(n + 1):
        m = studs_per_spring * (0.5 if i in (0, n) else 1.0) * c[i]
        if m <= 1e-9:
            continue                                       # lost: no spring
        Q = m * Qn
        mat = 100 + i
        ops.uniaxialMaterial("Hysteretic", mat, 0.5 * Q, s1, 0.9 * Q, s2, Q, s3,
                             -0.5 * Q, -s1, -0.9 * Q, -s2, -Q, -s3, 1.0, 1.0, 0.0, 0.0)
        ops.uniaxialMaterial("MinMax", 10000 + mat, mat, "-min", -g["su"], "-max", g["su"])
        ops.element("zeroLength", 20001 + i, S + i, D + i, "-mat", 10000 + mat, "-dir", 1)
        springs.append(i)
    return dict(n=n, x=x, dx=dx, pitch=pitch, D=D, S=S, springs=springs, Qn=Qn,
                studs_per_spring=studs_per_spring)


def apply_uniform_load(model, w):
    """Uniform load w (kip/in, downward) as nodal loads on the steel nodes."""
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    n, dx, S = model["n"], model["dx"], model["S"]
    for i in range(n + 1):
        trib = dx * (0.5 if i in (0, n) else 1.0)
        ops.load(S + i, 0.0, -w * trib, 0.0)


def apply_point_load(model, P):
    """Point load P (kip, downward) on the steel node at midspan."""
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    ops.load(model["S"] + model["n"] // 2, 0.0, -P, 0.0)


def apply_load(model, g, load):
    """Load at which M_max = M_p (load factor 1): 'point' (P = 4M_p/L) or 'uniform' (w = 8M_p/L^2)."""
    Mp, L = plastic_moment(g), g["L"]
    if load == "point":
        apply_point_load(model, 4 * Mp / L)
    elif load == "uniform":
        apply_uniform_load(model, 8 * Mp / L ** 2)
    else:
        raise ValueError(load)


def solve_to(lam_target, lam_now, dlam):
    """Load control from lam_now to lam_target; tries three algorithms, then halves the step
    (down to 1/16 of dlam). Returns the load factor reached."""
    algos = (("Newton",), ("ModifiedNewton",), ("NewtonLineSearch", "-type", "Bisection"))
    step = dlam
    while lam_now < lam_target - 1e-12:
        h = min(step, lam_target - lam_now)
        ops.integrator("LoadControl", h)
        ok = -1
        for a in algos:
            ops.algorithm(*a)
            ok = ops.analyze(1)
            if ok == 0:
                break
        if ok == 0:
            lam_now += h
            step = min(dlam, step * 1.5)
        else:
            step /= 2
            if step < dlam / 16:
                return lam_now
    return lam_now


def response(model):
    n, D, S = model["n"], model["D"], model["S"]
    v = np.array([-ops.nodeDisp(S + i, 2) for i in range(n + 1)])        # downward +
    slip = np.array([ops.nodeDisp(D + i, 1) - ops.nodeDisp(S + i, 1) for i in range(n + 1)])
    return v, slip


def run_intact_uniform(g, eta, levels=(0.1, 0.2, 0.3, 0.4), nsub=10, all_lost=False, n_ele=None, load="uniform"):
    """all_lost=True removes every connector (non-composite limit); the deck is then held
    horizontally at midspan only (build)."""
    c = None
    if all_lost:
        n = n_elements(g, design_connection(g, eta)) if n_ele is None else n_ele; c = np.zeros(n + 1)
    model = build(g, eta, c, n_ele)
    Mp = plastic_moment(g)
    apply_load(model, g, load)                              # load factor 1: M_max = M_p
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30)
    ops.algorithm("Newton"); ops.integrator("LoadControl", 0.01)
    ops.analysis("Static")
    rows, lam = [], 0.0
    for lv in levels:
        lam = solve_to(lv, lam, lv / nsub if not rows else (lv - rows[-1]["M_over_Mp"]) / nsub)
        if lam < lv - 1e-9:
            print(f"  stopped at M/Mp = {lam:.3f}"); break
        v, s = response(model)
        rows.append(dict(M_over_Mp=lv, delta_max_in=v.max(), delta_mid_in=v[model["n"] // 2],
                         slip_max_in=np.abs(s).max(), slip_end_in=abs(s[0]), slip_mid_in=abs(s[model["n"] // 2])))
    return model, Mp, rows


# ------------------------------------------------------------------ analysis to failure
def plastic_moment_noncomposite(g):
    """Plastic moment of the steel section alone (the deck carries no moment of its own
    without tension): the strength floor of a girder whose connection has unzipped."""
    Z = g["bf"] * g["tf"] * (g["ds"] - g["tf"]) + g["tw"] * (g["ds"] - 2 * g["tf"]) ** 2 / 4
    return Z * g["Fy"]


def deck_top_strain(model, g):
    """Most compressive strain at the top of the deck over all deck element end sections.
    Section deformation (eps0, kappa) is about the interface; strain at y is eps0 - y*kappa."""
    e = np.inf
    for i in range(model["n"]):
        for ip in (1, 5):
            eps0, kap = ops.eleResponse(1 + i, "section", ip, "deformation")[:2]
            e = min(e, eps0 - (g.get("deck_offset", 0.0) + g["ts"]) * kap)
    return e


def run_to_failure(g, eta, dlam0=0.02, dlam_min=1e-4, lam_max=1.5, eps_cu=-0.003, n_ele=None, conn_factor=None,
                   load="uniform"):
    """Load ('point' or 'uniform') raised with an adaptive step until (i) the first stud fractures (slip
    reaches s_u), (ii) the deck top reaches eps_cu, or (iii) no increment converges.
    The step starts at dlam0 (fraction of the load at M_p), is halved on failure down to
    dlam_min, grows by half after each converged step, and is kept at or below 0.005 once
    the largest slip exceeds 0.6 s_u. If the last increment fails to converge, the cause is
    taken from the last converged step: connector fracture if the largest slip is within 5 %
    of s_u, otherwise the limit point of the girder in flexure. Returns M_u/M_p (not below M_nc/M_p), the mode and
    the load-deflection curve."""
    model = build(g, eta, conn_factor=conn_factor, n_ele=n_ele)
    Mp = plastic_moment(g)
    apply_load(model, g, load)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-8, 30)
    ops.algorithm("Newton"); ops.integrator("LoadControl", dlam0)
    ops.analysis("Static")
    algos = (("Newton",), ("ModifiedNewton",), ("NewtonLineSearch", "-type", "Bisection"))
    lam, step, mode, curve = 0.0, dlam0, "no convergence", []
    sp = model["springs"]
    while lam < lam_max:
        ops.integrator("LoadControl", step)
        ok = -1
        for a in algos:
            ops.algorithm(*a)
            ok = ops.analyze(1)
            if ok == 0:
                break
        if ok != 0:
            step /= 2
            if step < dlam_min:
                break
            continue
        lam += step
        v, s = response(model)
        smax = np.abs(s[sp]).max()
        curve.append((lam, v.max(), smax))
        if smax >= g["su"]:
            mode = "connector fracture"; break
        if deck_top_strain(model, g) <= eps_cu:
            mode = "deck crushing"; break
        step = min(step * 1.5, dlam0)
        if smax > 0.6 * g["su"]:
            step = min(step, 0.005)
    eps_top = deck_top_strain(model, g)
    if mode == "no convergence" and curve:
        # the last increment failed: name the cause from the state at the last converged step
        smax = curve[-1][2]
        mode = "connector fracture" if smax >= 0.95 * g["su"] else "flexure (limit point of the girder)"
    Mnc = plastic_moment_noncomposite(g) / Mp
    Mu = max(lam, Mnc)
    return dict(Mu_over_Mp=Mu, mode=mode if lam >= Mnc else "non-composite floor",
                lam_reached=lam, Mnc_over_Mp=Mnc, eps_top=eps_top, curve=np.array(curve), model=model)


def report_service(g, eta, all_lost=False, load="point"):
    model, Mp, rows = run_intact_uniform(g, eta, all_lost=all_lost, load=load)
    case = "all_lost" if all_lost else "intact"
    print(f"\nG0, eta = {eta}, {case}, {load} load")
    print(f"  Cf = {Cf(g):.0f} kip, Mp = {Mp:.0f} kip in, Qn = {model['Qn']:.1f} kip/stud, "
          f"pitch = {model['pitch']:.2f} in, elements = {model['n']}, studs per spring = {model['studs_per_spring']:.2f}")
    print(f"  {'M/Mp':>5} {'delta_max (in)':>15} {'slip_max (in)':>14} {'slip_end (in)':>14} {'slip_mid (in)':>14}")
    for r in rows:
        print(f"  {r['M_over_Mp']:5.1f} {r['delta_max_in']:15.3f} {r['slip_max_in']:14.4f} {r['slip_end_in']:14.4f} {r['slip_mid_in']:14.5f}")
    out = RESULTS / f"G0_{case}_{load}_eta{eta:.1f}.csv"
    with open(out, "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" for v in r.values()) + "\n")
    print(f"  saved {out.name}")


def report_failure(g, eta, load="point"):
    r = run_to_failure(g, eta, load=load)
    print(f"\nG0, eta = {eta}, intact, {load} load, analysis to failure")
    print(f"  M_u/M_p = {r['Mu_over_Mp']:.3f}   mode: {r['mode']}   (M_nc/M_p = {r['Mnc_over_Mp']:.3f})")
    last = r["curve"][-1]
    print(f"  at the last step: max deflection {last[1]:.2f} in, max slip {last[2]:.3f} in, "
          f"deck-top strain {r['eps_top']:.4f}")
    out = RESULTS / f"G0_intact_{load}_eta{eta:.1f}_failure.csv"
    np.savetxt(out, r["curve"], delimiter=",", header="M_over_Mp,delta_max_in,slip_max_in", comments="")
    print(f"  saved {out.name}")


if __name__ == "__main__":
    g = G0
    RESULTS.mkdir(exist_ok=True)
    if len(sys.argv) == 1:
        # Run button / no options: the five cases of G0 under the midspan point load (main load case)
        report_service(g, 1.0)
        report_service(g, 0.5)
        report_service(g, 1.0, all_lost=True)
        report_failure(g, 1.0)
        report_failure(g, 0.5)
    else:
        # options: eta [all_lost | fail] [point | uniform]
        eta = float(sys.argv[1])
        opts = sys.argv[2:]
        load = "uniform" if "uniform" in opts else "point"
        if "fail" in opts:
            report_failure(g, eta, load=load)
        else:
            report_service(g, eta, all_lost=("all_lost" in opts), load=load)
