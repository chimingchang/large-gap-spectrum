"""Scan B at fixed a: where is the continuum of F_B^clear negative?"""
import sys, json, time
import numpy as np
from clear import Clear

def scan(a, B, Jmax=8, npts=70, span=14.0, n=16):
    c = Clear(a, B, n=n)
    rec = {"a": a, "B": B, "cond": float(c.cond), "T": float(c.T), "t_theta": float(c.t_theta),
           "band_resid_rel": float(np.abs(c.band_resid).max() / np.abs(c.m_band).max()), "rows": {}}
    for J in range(0, Jmax + 1):
        lo = max(B, J)
        E = lo + np.concatenate([[1e-4], np.geomspace(1e-3, span, npts)])
        mwk, rep = c.density(J, E, parts=True)
        tot = mwk + rep
        neg = tot < 0
        # cumulative mass  int rho d omega_J  (trapezoid in s = sqrt(E - lo))
        s = np.sqrt(E - lo)
        jac = 2 * s / np.sqrt(E * E - J * J) if lo > J or J > 0 else 2 / s
        if J > 0 and lo == J:
            jac = 2 / np.sqrt(E + J)
        cum = np.concatenate([[0], np.cumsum(0.5 * (tot[1:] * jac[1:] + tot[:-1] * jac[:-1]) * np.diff(s))])
        rec["rows"][J] = {"E": E.tolist(), "mwk": mwk.tolist(), "rep": rep.tolist(),
                          "neg_frac": float(neg.mean()),
                          "E_last_neg": float(E[neg].max()) if neg.any() else None,
                          "min_ratio": float((tot / np.abs(mwk)).min()),
                          "rep_amp": float(np.abs(rep).max()),
                          "cum_min": float(cum.min()), "cum_neg_last": float(E[cum < 0].max()) if (cum < 0).any() else None}
    return rec

if __name__ == "__main__":
    a = float(sys.argv[1]); Bs = [float(x) for x in sys.argv[2:]]
    for B in Bs:
        t = time.time()
        r = scan(a, B)
        with open("scan_a%g.jsonl" % a, "a") as f:
            f.write(json.dumps(r) + "\n")
        print("a=%g B=%.3f cond=%.2e T=%.3g resid=%.1e t_theta-1=%.1e  (%.0fs)" % (a, B, r["cond"], r["T"], r["band_resid_rel"], r["t_theta"] - 1, time.time() - t))
        for J, row in r["rows"].items():
            print("   J=%d rep_amp=%.2e last_neg_E=%s min(tot/|mwk|)=%.3g cum_neg_until=%s" % (J, row["rep_amp"], row["E_last_neg"], row["min_ratio"], row["cum_neg_last"]))
        sys.stdout.flush()
