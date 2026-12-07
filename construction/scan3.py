import sys, time, inserted3 as I3
K = I3.Tables()
for tok in sys.argv[1:]:
    a, g = map(float, tok.split(":"))
    t = time.time(); r = I3.solve(a, g, K)
    print(a, g, r["status"], r["sigma"], "cond %.1e" % r["cond"], "%.0fs" % (time.time() - t), flush=True)
