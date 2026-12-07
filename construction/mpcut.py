"""Row-generation loop with the multiprecision simplex (mplp2) on a dumped system (scan4.py dump).
   python3 mpcut.py <npz> [--Emax 24] [--Jcap 8] [--margin 0.02] [--noerr] [--step 0.05] [--prec 192]
All scalings are powers of two, so the LP data are the double-double kernel values exactly."""
import sys, time, json, numpy as np
from flint import arb, ctx
import mplp2, inserted3 as I3

DDEPS = 1e-30


def p2(x):
    return 2.0 ** np.round(np.log2(x))


def cut_mp(D, cols, margin=0.02, use_err=True, rowmask=None, prec=192, rounds=60, verbose=True, start=12):
    a, g = float(D["a"]), float(D["g"]); oJ = D["oJ"]; m = len(oJ)
    rowmask = np.ones(m, bool) if rowmask is None else rowmask
    scale = np.maximum(np.abs(D["mO"]), np.exp(4 * np.pi * np.sqrt(a * g))); sc2 = p2(scale)
    mterm = margin * np.minimum(1.0, np.abs(D["mO"]) / scale) * scale          # required density
    Rh = D["Rh"][:, cols]; Rl = D["Rl"][:, cols] - (D["err"][:, cols] if use_err else 0.0)
    cs = p2(1.0 / np.abs(Rh / sc2[:, None]).max(axis=0))
    rr = p2(np.abs(Rh / sc2[:, None] * cs).max(axis=1))
    f = 1.0 / (sc2 * rr)                                                         # exact row factors
    ctx.prec = prec
    z = [(arb(float(D["zeta"][k, 0])) + arb(float(D["zeta"][k, 1]))) * arb(float(cs[j])) for j, k in enumerate(cols)]
    e = -(arb(float(D["thr0"][0])) + arb(float(D["thr0"][1])))
    active = np.zeros(m, bool); active[::start] = True
    for J in np.unique(oJ):
        idx = np.where(oJ == J)[0]; active[idx[:42:6]] = True; active[idx[0]] = True
    active &= rowmask
    tot = 0
    for it in range(rounds):
        t = time.time(); rows = np.where(active)[0]
        Mh = Rh[rows] * f[rows, None] * cs; Ml = Rl[rows] * f[rows, None] * cs
        b = [(-(arb(float(D["r0h"][i])) - arb(float(-D["r0l"][i]))) + arb(float(mterm[i]))) * arb(float(f[i])) for i in rows]
        res = mplp2.solve(Mh, Ml, b, z, e, prec=prec)
        tot += res["its"]
        if res["s"] > 0 or res["q"] > 0:
            if verbose:
                print("   round %d: rows %d, pivots %d, INFEASIBLE s %.3e q %.3e (%.0fs)" % (it, len(rows), res["its"], res["s"], res["q"], time.time() - t), flush=True)
            return dict(result="infeasible", s=res["s"], q=res["q"], rounds=it, pivots=tot)
        nz = sorted(res["d"]); sel = np.array(nz)
        dh = np.zeros((len(nz), 1)); dl = np.zeros((len(nz), 1))
        for i, j in enumerate(nz):
            dh[i, 0], dl[i, 0] = I3.to_dd(res["d"][j] * arb(float(cs[j])))
        pos = dh[:, 0] > 0; sel, dh, dl = sel[pos], dh[pos], dl[pos]
        ph, pl = I3.dd_matmul(np.ascontiguousarray(D["Rh"][:, cols[sel]]), np.ascontiguousarray(D["Rl"][:, cols[sel]]), dh, dl)
        rh, _ = I3.dd_addm(D["r0h"][:, None], D["r0l"][:, None], ph, pl)
        kerr = D["err"][:, cols[sel]] @ dh[:, 0] if use_err else 0.0
        mag = np.abs(D["r0h"]) + np.abs(D["Rh"][:, cols[sel]]) @ dh[:, 0]
        ratio = (rh[:, 0] - kerr - DDEPS * mag - mterm) / scale
        bad = np.where((ratio < 0) & rowmask)[0]
        if verbose:
            print("   round %d: rows %d, pivots %d, atoms %d, max weight %.1e, min ratio %.2e, violated %d (%.0fs)" % (it, len(rows), res["its"], len(sel), dh.max(), ratio[rowmask].min(), len(bad), time.time() - t), flush=True)
        if len(bad) == 0:
            aJ, aE = D["aJ"][cols[sel]], D["aE"][cols[sel]]
            return dict(result="feasible", rounds=it, pivots=tot, n_atoms=len(sel), topE=float(aE.max()), topJ=int(aJ.max()), maxw=float(dh.max()),
                        aJ=aJ, aE=aE, d=dh[:, 0], d_lo=dl[:, 0], allowance=float(np.max(kerr / scale)) if use_err else 0.0, cancel=float((mag / scale).max()))
        for run_ in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
            i = run_[np.argmin(ratio[run_])]
            active[i] = True
            if len(run_) > 12:
                active[run_[::max(len(run_) // 3, 1)]] = True
    return dict(result="undecided", rounds=rounds, pivots=tot)


if __name__ == "__main__":
    def opt(name, default):
        return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    D = dict(np.load(sys.argv[1]))
    Emax, Jcap, margin, step = opt("--Emax", 24.0), opt("--Jcap", 8), opt("--margin", 0.02), opt("--step", 0.05)
    g = float(D["g"]); ng = 2 if g > 1 else 1
    isgap = np.zeros(len(D["aJ"]), bool); isgap[:ng] = True
    ongrid = np.abs(D["aE"] / step - np.round(D["aE"] / step)) < 1e-6
    cols = np.where(((D["aE"] <= Emax + 1e-9) & (D["aJ"] <= Jcap) & ongrid) | isgap)[0]
    t = time.time()
    r = cut_mp(D, cols, margin=margin, use_err="--noerr" not in sys.argv, prec=opt("--prec", 192))
    rec = dict(a=float(D["a"]), g=g, Emax=Emax, Jcap=Jcap, step=step, margin=margin, allowance="--noerr" not in sys.argv, cols=len(cols),
               **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)}, seconds=round(time.time() - t))
    print("MP", json.dumps(rec), flush=True)
    with open("mpcut_results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
