import sys, pickle, numpy as np, inserted as I, verify_ins as V
a=float(sys.argv[1]); g=float(sys.argv[2]); tag=sys.argv[3]
K = I.Kernels() if tag == "A" else I.Kernels(Jout=10, Jatom=8, Emax_out=16.0, Emax_atom=10.0, datom=0.05, dout=0.05, tag="B")
r,worst=V.refine(a,g,K)
print("a",a,"g",g,"status",r["status"],"sigma",r["sigma"],"verified" if worst else "NOT verified", worst and ["%.1e"%w for w in worst])
if worst:
    nz=r["d"]>0
    pickle.dump({k_:r[k_] for k_ in ["a","g","d","aJ","aE","w","band","thr","cond","kerr"]}, open("sol_a%g_g%g.pkl"%(a,g),"wb"))
    if "--mod" in sys.argv:
        for tau in [1.25j, 0.3+1.1j]:
            f1,f2=V.F(r,tau),V.F(r,-1/tau); print("  tau",tau,f1,f2,"rel",abs(f1-f2)/abs(f1))
