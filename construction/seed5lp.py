"""LP experiments on a dumped seed system (seed5.py --dump).  python3 seed5lp.py <npz>"""
import sys, time, json, itertools, numpy as np
from scipy.optimize import linprog
D = dict(np.load(sys.argv[1])); nA = int(D["nA"]); Rh, err, scale, sJ = D["Rh"], D["err"], D["scale"], D["sJ"]
a_, g_ = [float(v) for v in sys.argv[1].split("/")[-1][:-4].split("_")[1:3]]
scale0 = float(D["scale0"]); zeta = D["zeta"]; thr0 = float(D["thr0"])


def lp(use0, use1, margin, U, Emax=10.0, step=0.1):
    ongrid = (np.abs(D["aE"] / step - np.round(D["aE"] / step)) < 1e-6) | (np.arange(nA) < 1)
    cols = np.concatenate([np.where((D["aE"] <= Emax + 1e-9) & ongrid)[0], nA + np.where(((sJ == 0) & use0) | ((sJ == 1) & use1))[0]])
    free = cols >= nA
    M = (Rh[:, cols] - err[:, cols]) / scale[:, None]
    b = -D["rho0"] / scale + margin * np.minimum(1.0, np.abs(D["mO"]) / scale)
    cs = 1.0 / np.abs(M).max(axis=0); M = M * cs
    r = np.abs(M).max(axis=1); kp = b / r > -1e6
    M2 = M[kp] / r[kp, None]; bb = b[kp] / r[kp]
    zs = zeta[cols] * cs; zn = np.abs(zs).max(); n = M2.shape[1]
    c = np.zeros(n + 1); c[-1] = 1
    bounds = [(((None if U is None else -U * scale0 / cs[k]) if f else 0), (None if (U is None or not f) else U * scale0 / cs[k])) for k, f in enumerate(free)] + [(0, None)]
    out = []
    for meth, pre in (("highs", True), ("highs-ds", False), ("highs-ipm", True)):
        t = time.time()
        res = linprog(c, A_ub=np.hstack([-M2, -np.ones((len(bb), 1))]), b_ub=-bb, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-thr0 / zn],
                      bounds=bounds, method=meth, options={"time_limit": 200, "presolve": pre})
        out.append("%s:%d" % (meth, res.status))
        if res.status == 0:
            d = res.x[:-1] * cs
            dens = D["rho0"] + Rh[:, cols] @ d - err[:, cols] @ np.abs(d)
            ratio = (dens - margin * np.minimum(scale, np.abs(D["mO"]))) / scale
            return ("feasible" if res.x[-1] <= 1e-9 else "infeasible"), dict(sigma=float(res.x[-1]), min_ratio=float(ratio.min()), solver=" ".join(out),
                    umax=float(np.abs(d[free]).max() / scale0) if free.any() else 0.0, n_atoms=int((d[~free] > 0).sum()), max_atom=float(d[~free].max()), secs=round(time.time() - t))
    return "undecided", dict(solver=" ".join(out))


for name, u0, u1 in [("no seeds", False, False), ("J=+-1 seed", False, True), ("scalar seed", True, False), ("both seeds", True, True)]:
    for U in ((None,) if name == "no seeds" else (1.0, 30.0, 1000.0, None)):
        for mg in (0.02, 0.0):
            tag, info = lp(u0, u1, mg, U)
            print("SEEDLP a %g g %g margin %g %-12s |u|<=%-6s: %-10s %s" % (a_, g_, mg, name, U, tag, json.dumps(info)), flush=True)
            with open("seed5_results.jsonl", "a") as f:
                f.write(json.dumps(dict(a=a_, g=g_, margin=mg, seeds=name, U=U, Emax=10, step=0.1, node_rows=True, result=tag, info=info)) + "\n")
