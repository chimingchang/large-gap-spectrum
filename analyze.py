"""Summarise results/*.jsonl into markdown tables (stdout)."""
import glob
import json
import math
import sys
from fractions import Fraction

LAMBDA_V = 12 * math.pi ** 2 / (math.pi ** 2 + 4 * math.asinh(1) ** 2)
K0 = 0.142355955194669


def load():
    tab = {}
    for f in sorted(glob.glob("results/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("status") == "ok":
                tab[(r["kind"], Fraction(r["a"]), r["N"])] = r
    return tab


def aitken(seq):
    """Geometric-tail extrapolation from the last three terms of an equally spaced sequence."""
    x0, x1, x2 = seq[-3:]
    d1, d2 = x0 - x1, x1 - x2
    r = d2 / d1
    return x2 - d2 * r / (1 - r), r


def main():
    tab = load()
    As = sorted({k[1] for k in tab})
    print(f"Lambda_V = {LAMBDA_V:.6f}, 1/Lambda_V = {1/LAMBDA_V:.6f}, 12/Lambda_V - 1 = {12/LAMBDA_V-1:.6f}, K0 = {K0:.6f}\n")
    print("## E_gap(a, N): spinning U_c^R vs spinless\n")
    for a in As:
        Ns = sorted({k[2] for k in tab if k[1] == a})
        if not any(("spin", a, N) in tab for N in Ns):
            continue
        print(f"### a = {a} (c = {12*a+1})\n")
        print("| N | spinless E_gap | spinning E_gap | difference | spinning Delta_gap/c | states | functional >= 0 & D > 0 | unique |")
        print("|---|---|---|---|---|---|---|---|")
        for N in Ns:
            s, t = tab.get(("spinless", a, N)), tab.get(("spin", a, N))
            if t is None:
                continue
            sg = float(s["E_gap"]) if s else None
            tg = float(t["E_gap"])
            sg_s = f"{sg:.8f}" if sg is not None else "-"
            df_s = f"{sg - tg:.3e}" if sg is not None else "-"
            if t.get("tail_clear") is False:
                df_s += " (tail binding!)"
            print(f"| {N} | {sg_s} | {tg:.8f} | {df_s} | "
                  f"{t['Delta_gap_over_c']:.5f} | {len(t['states'])} | {t['cert']['ok']} | {t['cert']['independent']} |")
        print()
    print("## Spinless minus spinning E_gap, by a (rows) and N (columns)\n")
    spinA = [a for a in As if any(k[0] == "spin" and k[1] == a for k in tab)]
    allN = sorted({k[2] for k in tab if k[0] == "spin"})
    print("| a | " + " | ".join(f"N={N}" for N in allN) + " |")
    print("|---|" + "---|" * len(allN))
    for a in spinA:
        cells = []
        for N in allN:
            s, t = tab.get(("spinless", a, N)), tab.get(("spin", a, N))
            cells.append(f"{float(s['E_gap']) - float(t['E_gap']):.2e}" if s and t else "-")
        print(f"| {a} | " + " | ".join(cells) + " |")
    print()
    print("Same, relative to E_gap:\n")
    print("| a | " + " | ".join(f"N={N}" for N in allN) + " |")
    print("|---|" + "---|" * len(allN))
    for a in spinA:
        cells = []
        for N in allN:
            s, t = tab.get(("spinless", a, N)), tab.get(("spin", a, N))
            cells.append(f"{(float(s['E_gap']) - float(t['E_gap'])) / float(t['E_gap']):.2e}" if s and t else "-")
        print(f"| {a} | " + " | ".join(cells) + " |")
    print()
    print("## Extrapolation in N\n")
    print("Caution: the Aitken column overshoots for c >~ 24 (by >= 0.003, 0.027, 0.062, 0.35 at c = 24, 48, 64, 128,\n"
          "judged against the spinless ceilings of Zenodo 10.5281/zenodo.24628268). See RESULTS.md section 4.\n")
    print("| a | c | spinless: last N | spinless E_gap(N) | spinless N->inf (Aitken) | ratio | c/Lambda_V + 0.27666 c^(1/3) - a | spinning: last N | spinning E_gap(N) | diff at last common N |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a in As:
        sl = sorted((N, float(r["E_gap"])) for (k, aa, N), r in tab.items() if k == "spinless" and aa == a and N <= 63 and N % 4 == 3)
        sp = sorted((N, float(r["E_gap"])) for (k, aa, N), r in tab.items() if k == "spin" and aa == a)
        if len(sl) < 3:
            continue
        ext, r = aitken([g for _, g in sl])
        c = float(12 * a + 1)
        formula = c / LAMBDA_V + 0.27666 * c ** (1 / 3) - float(a)
        if sp:
            Nl, gl = sp[-1]
            d = dict(sl).get(Nl)
            dstr = f"{d - gl:.3e}" if d else "-"
            print(f"| {a} | {12*a+1} | {sl[-1][0]} | {sl[-1][1]:.6f} | {ext:.4f} | {r:.3f} | {formula:.4f} | {Nl} | {gl:.6f} | {dstr} |")
        else:
            print(f"| {a} | {12*a+1} | {sl[-1][0]} | {sl[-1][1]:.6f} | {ext:.4f} | {r:.3f} | {formula:.4f} | - | - | - |")
    print()
    print("## Extremal spectrum at the largest N (spinning)\n")
    for a in As:
        sp = sorted((N, r) for (k, aa, N), r in tab.items() if k == "spin" and aa == a)
        if not sp:
            continue
        N, r = sp[-1]
        print(f"### a = {a}, N = {N}: E_gap = {float(r['E_gap']):.8f}\n")
        print("| J | E = Delta - a | multiplicity d (spins +J and -J together) | kind |")
        print("|---|---|---|---|")
        for s in r["states"]:
            if not isinstance(s["J"], int) or s["J"] > 6:
                continue
            E = float(s["E"])
            if E > float(r["E_gap"]) + 3.2:
                continue
            print(f"| {s['J']} | {E:.6f} | {float(s['d']):.6g} | {s['kind']} |")
        print()
    print("## Stability of the lowest levels with N (spinning)\n")
    for a in As:
        sp = sorted((N, r) for (k, aa, N), r in tab.items() if k == "spin" and aa == a)
        if not sp:
            continue
        print(f"### a = {a}\n")
        print("| N | E_gap | d(gap, J=0) | d(gap, J=1) | 2nd level J=0 | 2nd level J=1 | 1st level J=2 |")
        print("|---|---|---|---|---|---|---|")
        for N, r in sp:
            st = r["states"]

            def lev(J, i):
                l = sorted((float(s["E"]), float(s["d"])) for s in st if s["J"] == J)
                return l[i] if len(l) > i else (float("nan"), float("nan"))
            g = float(r["E_gap"])
            j0, j1 = lev(0, 0), lev(1, 0)
            d0 = j0[1] if abs(j0[0] - g) < 1e-9 else float("nan")
            d1 = j1[1] if abs(j1[0] - g) < 1e-9 else float("nan")
            print(f"| {N} | {g:.6f} | {d0:.6g} | {d1:.6g} | {lev(0,1)[0]:.4f} | {lev(1,1)[0]:.4f} | {lev(2,0)[0]:.4f} |")
        print()


if __name__ == "__main__":
    main()
