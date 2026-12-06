import sys, time, numpy as np, inserted as I
t=time.time(); K=I.Kernels(Jout=10, Jatom=8, Emax_out=16.0, Emax_atom=10.0, datom=0.05, dout=0.05, tag="B"); print("kern",time.time()-t, K.OA.shape); sys.stdout.flush()
for a,gs in [(1,[0.7,0.75,0.8,0.85,0.9,0.95,0.99])]:
    for g in gs:
        r=I.solve(a,g,K); s="a=%g g=%.3f status=%d sigma=%s"%(a,g,r["status"],r["sigma"])
        if r["status"]==0:
            nz=r["d"]>1e-9*r["d"].max(); s+=" atoms=%d maxE=%.2f"%(nz.sum(), r["aE"][nz].max())
        print(s); sys.stdout.flush()
