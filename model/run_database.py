"""Database of the study (Section 2.5): G0 and the 1000 girders of population.csv, each analysed
intact, with the four loss patterns of Section 2.4 at f = 0.15, 0.25 and 0.40, and with every
connector lost, under the midspan point load (Section 2.6).

  service  (14 per girder): M_max/M_p = 0.1, 0.2, 0.3, 0.4
  failure  (13 per girder): every case but all connectors lost

  g0:        results/G0_database_service.csv, G0_database_failure.csv, G0_profiles.csv, G0_failure_curves.csv
  test, all: results/database_service.csv, database_failure.csv
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beam_model as bm
import patterns as pt

MODE = "all"                                   # g0, test or all
VERSION = 2                                    # records of an older version are run again
N_WORKERS = 4                                  # for 8 GB of memory; max(1, (os.cpu_count() or 2) - 1) uses every core
RESULTS = HERE.parent / "results"
DB = RESULTS / "database"
LEVELS = (0.1, 0.2, 0.3, 0.4)
FRACTIONS = (0.15, 0.25, 0.40)
LOAD = "point"
CASES = ["intact"] + [f"{p[1]}_{f:.2f}" for f in FRACTIONS for p in pt.PATTERNS] + ["all_lost"]
PNAME = {p[1]: p for p in pt.PATTERNS}       # "a" -> "(a) near midspan"


# ------------------------------------------------------------------ girders
def g0_girders():
    return {f"G0_eta{eta:.1f}": (dict(bm.G0), eta) for eta in (1.0, 0.5)}


def population_girders(n=None):
    pop = pd.read_csv(RESULTS / "population.csv")
    if n is not None:
        pop = pop.head(n)
    out = {}
    for _, r in pop.iterrows():
        g = dict(bm.G0)
        g.update(L=r.L, ds=r.ds, bf=r.bf, tf=r.tf, tw=r.tw, Fy=r.Fy, ts=r.ts, beff=r.beff, fc=r.fc,
                 ks_ratio=r.ks_ratio, stud_d=r.stud_d, studs_per_row=int(r.studs_per_row), pitch=r.pitch)
        out[f"P{int(r.girder):04d}"] = (g, float(r.eta_achieved))
    return out


def conn_factor(g, eta, case):
    """Connector factor c_i of every node pair for a case, and the mesh."""
    pitch = bm.design_connection(g, eta); n = bm.n_elements(g, pitch)
    sps = g["studs_per_row"] * (g["L"] / n) / pitch
    if case == "intact":
        c = np.ones(n + 1)
    elif case == "all_lost":
        c = np.zeros(n + 1)
    else:
        p, f = case.split("_")
        c = pt.pattern(PNAME[p], float(f), n + 1, sps)
    return c, n


# ------------------------------------------------------------------ one analysis
def spring_state(model, g, c):
    """Force and utilisation of every remaining spring (force / strength m_i c_i Q_n)."""
    n, sps, Qn = model["n"], model["studs_per_spring"], model["Qn"]
    F, U = np.zeros(n + 1), np.zeros(n + 1)
    for i in model["springs"]:
        F[i] = abs(bm.ops.eleForce(20001 + i)[0])
        m = sps * (0.5 if i in (0, n) else 1.0) * c[i]
        U[i] = F[i] / (m * Qn)
    return F, U


def run_service(g, eta, case, profiles=False):
    c, n = conn_factor(g, eta, case)
    model = bm.build(g, eta, conn_factor=c)
    bm.apply_load(model, g, LOAD)
    bm.ops.constraints("Transformation"); bm.ops.numberer("RCM"); bm.ops.system("UmfPack")
    bm.ops.test("NormDispIncr", 1e-8, 30); bm.ops.algorithm("Newton")
    bm.ops.integrator("LoadControl", 0.01); bm.ops.analysis("Static")
    eg, eo = pt.connection_ratios(c, eta)
    rows, prof, lam = [], [], 0.0
    x = model["x"] / g["L"]
    for k, lv in enumerate(LEVELS):
        lam = bm.solve_to(lv, lam, (lv - (LEVELS[k - 1] if k else 0.0)) / 10)
        if lam < lv - 1e-9:
            break
        v, s = bm.response(model)
        F, U = spring_state(model, g, c)
        sp = model["springs"]
        frac = bool(sp) and bool(np.any(np.abs(s[sp]) >= g["su"] - 1e-9))
        rows.append(dict(M_over_Mp=lv, delta_max_in=float(v.max()), x_dmax_over_L=float(x[v.argmax()]),
                         delta_mid_in=float(v[n // 2]), slip_max_in=float(np.abs(s).max()),
                         slip_end_in=float(max(abs(s[0]), abs(s[n]))),
                         F_max_kip=float(F.max()), x_Fmax_over_L=float(x[F.argmax()]),
                         U_max=float(U.max()), x_Umax_over_L=float(x[U.argmax()]), fracture=frac))
        if profiles:
            for i in range(n + 1):
                prof.append(dict(M_over_Mp=lv, x_over_L=float(x[i]), c=float(c[i]), deflection_in=float(v[i]),
                                 slip_in=float(s[i]), force_kip=float(F[i]), U=float(U[i])))
    return dict(n_ele=n, removed_fraction=pt.removed_fraction(c), eta_global=eg, eta_gov=eo, rows=rows), prof


def run_failure(g, eta, case):
    c, n = conn_factor(g, eta, case)
    r = bm.run_to_failure(g, eta, conn_factor=c, load=LOAD)
    curve = [tuple(map(float, row)) for row in r["curve"]]
    lam, eps = float(r["lam_reached"]), float(r["eps_top"])
    # the step in which a stud fractures can end in a meaningless state (spring lost within the step):
    # the strength is then taken at the last step before it, conservative by less than one step
    if r["mode"] == "connector fracture" and len(curve) > 1 and curve[-1][2] >= g["su"] - 1e-9:
        curve = curve[:-1]; lam = curve[-1][0]; eps = float("nan")
    last = curve[-1] if curve else (np.nan, np.nan, np.nan)
    Mu = max(lam, float(r["Mnc_over_Mp"]))
    mode = r["mode"] if lam >= float(r["Mnc_over_Mp"]) else "non-composite floor"
    return dict(Mu_over_Mp=Mu, mode=mode, lam_reached=lam, Mnc_over_Mp=float(r["Mnc_over_Mp"]),
                delta_last_in=float(last[1]), slip_last_in=float(last[2]), eps_top=eps), curve


def quiet():
    """Send OpenSees warnings to a log file of this process instead of the screen."""
    import tempfile
    bm.ops.logFile(str(Path(tempfile.gettempdir()) / f"opensees_{os.getpid()}.log"), "-noEcho")


def done(out):
    """True if the analysis has a saved record of the current version."""
    try:
        rec = json.loads(out.read_text())
        return rec.get("version") == VERSION and not rec.get("crashed")       # crashed cases are tried again
    except (OSError, ValueError):
        return False


def task(key, g, eta, case, detail):
    """Service and failure analyses of one case of one girder; saved as results/database/<key>/<case>.json."""
    out = DB / key / f"{case}.json"
    if done(out):
        return key, case, 0.0
    quiet()
    t0 = time.time()
    serv, prof = run_service(g, eta, case, profiles=detail)
    rec = dict(version=VERSION, girder=key, eta_design=eta, case=case, service=serv)
    if case != "all_lost":
        fail, curve = run_failure(g, eta, case)
        rec["failure"] = fail
        if detail:
            rec["curve"] = np.asarray(curve).tolist()
    if detail:
        rec["profiles"] = prof
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec)); tmp.replace(out)
    return key, case, time.time() - t0


CASE_TIMEOUT = 1200                            # s; a case taking longer is stopped and marked


def girder_task(key, g, eta):
    """All cases of one population girder (one worker per girder). Each case runs in its own Python
    process, so a case that crashes OpenSees (or hangs) is recorded as crashed and the run goes on."""
    import subprocess
    t0, bad = time.time(), []
    for case in CASES:
        out = DB / key / f"{case}.json"
        if done(out):
            continue
        err = ""
        try:
            pr = subprocess.run([sys.executable, str(Path(__file__).resolve()), "one", key, case],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                timeout=CASE_TIMEOUT)
            rc = pr.returncode
            err = "\n".join(l for l in (pr.stderr or "").splitlines()
                            if not l.startswith(("WARNING", "OpenSees", "Process 0")))[-1500:]
        except subprocess.TimeoutExpired:
            rc = "timeout"
        if not done(out):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(dict(version=VERSION, girder=key, eta_design=eta, case=case,
                                           crashed=True, returncode=str(rc), error=err)))
            bad.append(case)
    return key, "all cases" + (f" (crashed: {', '.join(bad)})" if bad else ""), time.time() - t0


# ------------------------------------------------------------------ collect
def collect(keys, prefix):
    serv, fail, prof, curves, crashed = [], [], [], [], []
    for key in keys:
        for case in CASES:
            rec = json.loads((DB / key / f"{case}.json").read_text())
            if rec.get("crashed"):
                crashed.append((key, case)); continue
            pat, f = (case.split("_") if "_" in case and case != "all_lost" else (case, 0.0 if case == "intact" else 1.0))
            base = dict(girder=key, eta_design=rec["eta_design"], case=case, pattern=pat, f=float(f))
            s = rec["service"]
            for r in s["rows"]:
                serv.append(dict(base, n_ele=s["n_ele"], removed_fraction=s["removed_fraction"],
                                 eta_global=s["eta_global"], eta_gov=s["eta_gov"], **r))
            if "failure" in rec:
                fail.append(dict(base, eta_global=s["eta_global"], eta_gov=s["eta_gov"], **rec["failure"]))
            for r in rec.get("profiles", []):
                prof.append(dict(base, **r))
            for lam, d, sl in rec.get("curve", []):
                curves.append(dict(base, M_over_Mp=lam, delta_max_in=d, slip_max_in=sl))
    S, F = pd.DataFrame(serv), pd.DataFrame(fail)
    if crashed:
        pd.DataFrame(crashed, columns=["girder", "case"]).to_csv(RESULTS / f"{prefix}database_crashed.csv", index=False)
        print(f"{len(crashed)} case(s) crashed and are left out; listed in {prefix}database_crashed.csv")
    # stiffness retained, R_loss = delta_max,intact / delta_max,loss at equal load (Eq. 6)
    ref = S[S.case == "intact"].set_index(["girder", "M_over_Mp"])
    idx = pd.MultiIndex.from_frame(S[["girder", "M_over_Mp"]])
    S["R_loss"] = ref.delta_max_in.reindex(idx).values / S.delta_max_in.values
    S["AF"] = S.F_max_kip.values / ref.F_max_kip.reindex(idx).values
    S["intact_fractured"] = ref.fracture.reindex(idx).values
    Fi = F[F.case == "intact"].set_index("girder").Mu_over_Mp
    F["Mu_ratio"] = F.Mu_over_Mp / F.girder.map(Fi)
    S.to_csv(RESULTS / f"{prefix}database_service.csv", index=False)
    F.to_csv(RESULTS / f"{prefix}database_failure.csv", index=False)
    if prof:
        pd.DataFrame(prof).to_csv(RESULTS / f"{prefix}profiles.csv", index=False)
    if curves:
        pd.DataFrame(curves).to_csv(RESULTS / f"{prefix}failure_curves.csv", index=False)
    return S, F


def summary_g0(S, F):
    s3 = S[S.M_over_Mp == 0.3]
    for key in sorted(S.girder.unique()):
        print(f"\n{key}: stiffness retained R_loss at M/Mp = 0.3, and strength Mu/Mp (mode)")
        print(f"  {'f':>5} " + " ".join(f"{'(' + p + ')':>8}" for p in "abcd") + f" {'Pi (pts)':>9}")
        for f in FRACTIONS:
            r = [s3[(s3.girder == key) & (s3.case == f"{p}_{f:.2f}")].R_loss.iloc[0] for p in "abcd"]
            print(f"  {f:5.2f} " + " ".join(f"{v:8.3f}" for v in r) + f" {100 * (max(r) - min(r)):9.1f}")
        al = s3[(s3.girder == key) & (s3.case == "all_lost")].R_loss
        print(f"  all connectors lost: R_loss = {al.iloc[0]:.3f}" if len(al) else "  all connectors lost: not reached")
        for _, r in F[F.girder == key].iterrows():
            print(f"  {r.case:<9} Mu/Mp = {r.Mu_over_Mp:.3f}  ({r['mode']})")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    mode = sys.argv[1] if len(sys.argv) > 1 else MODE
    if mode == "one":                                  # one case of one girder, run by girder_task
        key, case = sys.argv[2], sys.argv[3]
        g, eta = population_girders()[key]
        task(key, g, eta, case, False)
        raise SystemExit(0)
    if mode == "g0":
        gird = g0_girders()
        jobs = [(task, (k, g, eta, case, True)) for k, (g, eta) in gird.items() for case in CASES]
        prefix = "G0_"
    elif mode in ("test", "all"):
        gird = population_girders(5 if mode == "test" else None)
        jobs = [(girder_task, (k, g, eta)) for k, (g, eta) in gird.items()
                if not all(done(DB / k / f"{c}.json") for c in CASES)]
        prefix = "test_" if mode == "test" else ""
    else:
        raise SystemExit("mode must be g0, test or all")
    done_before = len(gird) * (1 if mode != "g0" else len(CASES)) - len(jobs)
    print(f"{mode}: {len(gird)} girder(s), {len(jobs)} job(s) to run ({done_before} already done), {N_WORKERS} workers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(fn, *args) for fn, args in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                key, case, dt = fut.result()
            except Exception as e:                     # should not happen: cases run in their own process
                key, case, dt = "?", f"error: {e}", 0.0
            el = time.time() - t0
            print(f"  [{k}/{len(jobs)}] {key} {case}: {dt:.0f} s   (elapsed {el / 60:.1f} min, "
                  f"about {el / k * (len(jobs) - k) / 60:.0f} min left)", flush=True)
    S, F = collect(list(gird), prefix)
    print(f"collected {len(S)} service rows and {len(F)} failure rows")
    if mode == "g0":
        summary_g0(S, F)
    else:
        print(F["mode"].value_counts().to_string())
