import numpy as np, time, sys
import kernel as k
from numpy.polynomial import hermite_e as He, polynomial as Pl
from scipy.special import ndtr

def phi(x, sigma, K):
    """Smooth cutoff with Mellin transform exp(sigma^2 z^2/2)/z * prod_{i<=K}(1+z/i)."""
    t = np.log(x); u = t / sigma
    p = np.array([1.0])
    for i in range(1, K + 1):
        p = Pl.polymul(p, [1.0, -1.0 / i])
    out = ndtr(-u)
    pdf = np.exp(-u * u / 2) / np.sqrt(2 * np.pi)
    for j in range(1, K + 1):
        c = np.zeros(j); c[j - 1] = 1.0
        out = out + p[j] * sigma ** (-j) * (-(-1) ** (j - 1)) * He.hermeval(u, c) * pdf
    return out

if __name__ == "__main__":
    J, Jp = int(sys.argv[1]), int(sys.argv[2]); M = 70000
    t = time.time(); S = k.kloosterman(J, Jp, M); print("S time", time.time() - t)
    m = np.arange(1, M + 1.0)
    for n in [0, 1, 2]:
        for sigma, K, X in [(0.6, 6, 1000), (0.6, 6, 700), (0.5, 6, 1000), (0.6, 8, 1000), (0.6, 4, 1000), (0.7, 6, 500), (0.5, 8, 1500)]:
            f = phi(m / X, sigma, K)
            print(n, sigma, K, X, "%.17f" % np.sum((S[1:] / m ** (2 * n + 1) * f)[::-1]), "sup|phi| %.1e" % np.abs(f).max(), "phi(M) %.1e" % abs(f[-1]))
