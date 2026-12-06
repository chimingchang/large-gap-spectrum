import sys, numpy as np
from scan import scan
def status(a,B):
    r=scan(a,B,Jmax=6,npts=50)
    neg=[int(J) for J,v in r["rows"].items() if v["E_last_neg"]]
    return neg
for a,grid in [(1,[0.02,0.04,0.06,0.08,0.32,0.34,0.36,0.38]),(2,[0.12,0.14,0.16,0.18,0.52,0.54,0.56,0.58]),(3,[0.22,0.24,0.26,0.28,0.82,0.84,0.86,0.88]),(4,[0.32,0.34,0.36,0.38])]:
    for B in grid:
        print(a,B,"rows with negative density:",status(a,B)); sys.stdout.flush()
