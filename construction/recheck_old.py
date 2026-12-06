"""Re-evaluate solutions found with the old kernel (sol_*.pkl) using kernel2."""
import sys, pickle, numpy as np
import verify2 as V

f, Jmax = sys.argv[1], int(sys.argv[2])
r = pickle.load(open(f, "rb"))
keep = r["d"] > 0
oJ, oE, ratio, rho, thr = V.check(float(r["a"]), float(r["g"]), r["aJ"][keep], r["aE"][keep], r["d"][keep], Jmax)
print(f, "atoms", keep.sum(), "threshold residual %.3e" % thr)
for J in range(Jmax + 1):
    s = oJ == J; i = np.argmin(ratio[s])
    print("  J=%2d  min rho/scale %+.3e at E=%.6f   (negative points %d of %d)" % (J, ratio[s][i], oE[s][i], (ratio[s] < 0).sum(), s.sum()), flush=True)
