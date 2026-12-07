"""Solve the fit produced by zfit_run.py.  python3 zfit_solve.py <tag> [holdout]"""
import sys, pickle, numpy as np
import zfit, kernel2 as k2
from flint import arb, arb_mat, ctx

tag = sys.argv[1]; hold = int(sys.argv[2]) if len(sys.argv) > 2 else 40
D = pickle.load(open("_cache/zfit_%s.pkl" % tag, "rb"))
Js, NS, bits = D["Js"], D["NS"], D["bits"]
zfit.setprec(max(bits, 1200))
unk = [(J, n) for J in Js for n in range(NS + 1)]
idx = {u: i for i, u in enumerate(unk)}
eqs = []
for (tx, ty), rr in zip(D["taus"], D["rows"]):
    for coef, rhs in rr:
        for part in (0, 1):
            if part == 1 and tx[0] == 0:
                continue
            eqs.append(([zfit.dec(coef[u][part]) for u in unk], zfit.dec(rhs[part])))
m, n = len(eqs), len(unk)
print("equations", m, "unknowns", n, flush=True)
# column scaling
sc = []
for j in range(n):
    s = max(abs(float(e[0][j])) for e in eqs)
    sc.append(arb(s) if s > 0 else arb(1))
ntr = m - hold
A = arb_mat(ntr, n, [eqs[i][0][j] / sc[j] for i in range(ntr) for j in range(n)])
b = arb_mat(ntr, 1, [eqs[i][1] for i in range(ntr)])
At = A.transpose()
N_ = At * A; r_ = At * b
N_ = arb_mat(n, n, [N_[i, j].mid() for i in range(n) for j in range(n)])
r_ = arb_mat(n, 1, [r_[i, 0].mid() for i in range(n)])
x = N_.solve(r_, algorithm="approx")
sol = {u: x[i, 0] / sc[i] for u, i in idx.items()}
res = [float(abs(sum((eqs[i][0][j] * sol[unk[j]] for j in range(n)), arb(0)) - eqs[i][1])) for i in range(m)]
print("max |residual| train %.2e   holdout %.2e   (rhs scale %.2e)" % (max(res[:ntr]), max(res[ntr:]), max(abs(float(e[1])) for e in eqs)))
print("solution ball radius (max rel) %.1e" % max(float(v.rad()) / max(abs(float(v.mid())), 1e-300) for v in sol.values()))
pickle.dump({u: zfit.enc(v) for u, v in sol.items()}, open("_cache/zsol_%s.pkl" % tag, "wb"))
def zfl(J, n):
    z = k2.zdata(J, 1); m0 = 32; S = z["S"]
    return z["zhalf"] if n == 0 else z["T"][m0][n] / m0 ** (2 * n) + sum(S[mm] * float(mm) ** (-(2 * n + 1)) for mm in range(1, m0 + 1))
for J in [1, -1, 2, -2, 3, 5, -5, 8, -8, 12, -12, 14, -14]:
    if J in Js:
        print("J=%3d " % J, "  ".join("n=%d: %.1e" % (nn, abs(float(sol[(J, nn)]) - zfl(J, nn))) for nn in range(min(NS, 4) + 1)), "| Z(1/2) =", sol[(J, 0)].mid().str(30, radius=False))
