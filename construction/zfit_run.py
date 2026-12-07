"""Run the modular-invariance fit for Z_{J,1}(n+1/2).  python3 zfit_run.py <tag> <Jc> <NS> <N> <bits> <ymin> <seed>"""
import sys, pickle, random, time, os
import numpy as np
from multiprocessing import Pool
from fractions import Fraction
import zfit, kloost
from flint import arb, arb_mat, ctx, fmpq

tag, Jc, NS, N, bits, ymin, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
M1, M2 = 1024, 20000
zfit.setprec(bits)
Js = [J for J in range(-Jc, Jc + 1) if J != 0]
t0 = time.time()
fn = "_cache/klmp_%d_%d_%d.pkl" % (Jc, M1, bits)
if os.path.exists(fn):
    Smp = {J: [zfit.dec(t) for t in v] for J, v in pickle.load(open(fn, "rb")).items()}
else:
    Smp = zfit.kl_mp(Js, M1)
    pickle.dump({J: [zfit.enc(v) for v in L] for J, L in Smp.items()}, open(fn, "wb"))
print("mp Kloosterman", time.time() - t0, flush=True)
spf = kloost._spf(M2)
zk = {}
for J in Js:
    Sfl = kloost._kl(J, 1, M2, spf)
    zz = zfit.z_known(Smp[J], Sfl, NS + 1, N)
    zk[J] = {n: zfit.enc(v) for n, v in zz.items()}
    # check float vs mp Kloosterman
    if abs(J) == 3:
        print("  kl check", J, max(abs(float(Smp[J][m]) - Sfl[m]) for m in range(1, M1 + 1)))
print("known Z", time.time() - t0, flush=True)

nunk = len(Js) * (NS + 1)
rng = random.Random(seed)
taus = []
seen = set()
neq = 0
while neq < int(1.35 * nunk) + 40:
    if rng.random() < 0.02:
        tx = Fraction(0); ty = Fraction(rng.randint(int(ymin * 1000), 985), 1000)
        if (tx, ty) in seen:
            continue
        neq += 2
    else:
        r = rng.uniform(0.75, 0.995); th = rng.uniform(np.radians(50), np.radians(130))
        tx = Fraction(round(r * np.cos(th) * 1000), 1000); ty = Fraction(round(r * np.sin(th) * 1000), 1000)
        r2 = float(tx * tx + ty * ty)
        if float(ty) < ymin or float(ty) / r2 < ymin or abs(tx) < Fraction(1, 50) or (tx, ty) in seen:
            continue
        neq += 4
    seen.add((tx, ty))
    taus.append(((tx.numerator, tx.denominator), (ty.numerator, ty.denominator)))
print("taus", len(taus), "equations", neq, "unknowns", nunk, flush=True)
with Pool(4) as pool:
    rows = pool.map(zfit.row, [(bits, tx, ty, Jc, NS, N, zk) for tx, ty in taus], chunksize=2)
print("rows", time.time() - t0, flush=True)
pickle.dump({"taus": taus, "rows": rows, "zk": zk, "Js": Js, "NS": NS, "N": N, "bits": bits}, open("_cache/zfit_%s.pkl" % tag, "wb"))
