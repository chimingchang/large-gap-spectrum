import time, numpy as np
import kernel as k
t=time.time()
for J,Jp in [(1,1),(1,-1),(1,2),(2,2),(2,-2),(3,1),(5,-2)]:
    k.zeta_half(J,Jp)
    key=(min(J,Jp),max(J,Jp)); print(J,Jp,k._ZH[key])
print(time.time()-t)
# M-dependence
for J,Jp in [(0,0),(0,1),(1,1),(3,-1)]:
    E=np.array([abs(J)+0.3, abs(J)+5.0, 25.0]); Ep=[abs(Jp)+0.2, 2.5]
    print(J,Jp); print(k.Q(J,E,Jp,Ep,M=3000)); print(k.Q(J,E,Jp,Ep,M=6000))
