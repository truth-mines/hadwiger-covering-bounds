#!/usr/bin/env python3
"""Exact verifier for H_6 <= 1319, H_7 <= 3329, H_8 <= 8073 (see AUDIT.md).

Float-free: integers and Fractions only. pi, square roots and logarithms enter
through rigorous rational brackets computed here. Runs in well under a second.
"""
from fractions import Fraction as Fr
from math import isqrt, factorial
import sys

FAIL = []


def check(ok, msg):
    print(("  ok   " if ok else "  FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def ceil_fr(q):
    return -((-q.numerator) // q.denominator)


def floor_fr(q):
    return q.numerator // q.denominator


def dec(q, k=4):
    q = Fr(q)
    return f"{floor_fr(q)}.{floor_fr((q - floor_fr(q)) * 10 ** k):0{k}d}"


# ------------------------------------------------------------ rigorous reals

def sqrt_bracket(q, digits=30):
    a, b = Fr(q).numerator, Fr(q).denominator
    m = isqrt(a * b * 10 ** (2 * digits))
    return Fr(m, b * 10 ** digits), Fr(m + 1, b * 10 ** digits)


def arctan_inv(n, terms=30):
    s = sum(Fr((-1) ** k, (2 * k + 1) * n ** (2 * k + 1)) for k in range(terms))
    t = Fr(1, (2 * terms + 1) * n ** (2 * terms + 1))
    return (s, s + t) if terms % 2 == 0 else (s - t, s)


def pi_bracket():  # Machin: pi = 16 atan(1/5) - 4 atan(1/239)
    a, b = arctan_inv(5), arctan_inv(239)
    return 16 * a[0] - 4 * b[1], 16 * a[1] - 4 * b[0]


def ln_bracket(x, terms=40):
    """ln x for rational x >= 1: halve to [1,2], then 2 artanh((x-1)/(x+1))."""
    def near1(y):
        y = (y - 1) / (y + 1)
        s = sum(Fr(2, 2 * k + 1) * y ** (2 * k + 1) for k in range(terms))
        return s, s + Fr(2, 2 * terms + 1) * y ** (2 * terms + 1) / (1 - y * y)
    x, m = Fr(x), 0
    while x > 2:
        x, m = x / 2, m + 1
    l2, (lo, hi) = near1(Fr(2)), near1(x)
    return lo + m * l2[0], hi + m * l2[1]


PI_LO, PI_HI = pi_bracket()

# ------------------------------------------------------------ exact linear algebra

def det(M):
    M, D = [[Fr(x) for x in r] for r in M], Fr(1)
    n = len(M)
    for i in range(n):
        p = next((r for r in range(i, n) if M[r][i]), None)
        if p is None:
            return Fr(0)
        if p != i:
            M[i], M[p], D = M[p], M[i], -D
        D *= M[i][i]
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    return D


def solve(M, b):
    A = [[Fr(x) for x in r] + [Fr(y)] for r, y in zip(M, b)]
    n = len(A)
    for i in range(n):
        p = next(r for r in range(i, n) if A[r][i])
        A[i], A[p] = A[p], A[i]
        for r in range(n):
            if r != i and A[r][i]:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * c for a, c in zip(A[r], A[i])]
    return [A[i][n] / A[i][i] for i in range(n)]


# ------------------------------------------------------------ geometry

def john_volume_sq(d):
    """V_d^2 for the regular simplex of inradius 1, from conv(e_0..e_d) in R^{d+1}."""
    E = [[(i == k) - (i == 0) for i in range(d + 1)] for k in range(1, d + 1)]
    vol2 = det([[sum(a * b for a, b in zip(u, v)) for v in E] for u in E]) / factorial(d) ** 2
    inr2 = Fr(1, (d + 1) ** 2) / (1 - Fr(1, d + 1))  # centroid to facet {x_0=0}
    return vol2 / inr2 ** d


def kappa(d):
    """Unit-ball volume as (c, k): c * pi^k."""
    if d < 2:
        return (Fr(1), 0) if d == 0 else (Fr(2), 0)
    c, k = kappa(d - 2)
    return c * Fr(2, d), k + 1


def adstar_gram(d, sign=-1):
    return [[(i == j) + sign * Fr(1, d + 1) for j in range(d)] for i in range(d)]


def freudenthal_R2(G):
    """Circumradius^2 of simplex 0, b1, b1+b2, ..., b1+..+bd (basis Gram G)."""
    d = len(G)
    P = [[sum(G[i][j] for i in range(m) for j in range(n)) for n in range(1, d + 1)] for m in range(1, d + 1)]
    a = solve(P, [P[i][i] / 2 for i in range(d)])
    return sum(a[i] * P[i][j] * a[j] for i in range(d) for j in range(d))


def perm_invariant(G):
    d = len(G)
    return len({G[i][i] for i in range(d)}) == 1 and len({G[i][j] for i in range(d) for j in range(d) if i != j}) <= 1


# ------------------------------------------------------------ the argument

def shell(d, u):
    return ((1 + u) ** d - (1 - u) ** d) / u ** d


def greedy_steps(N, rho, update="ceil", cap=10 ** 5):
    """Steps of z -> z - ceil(z rho) until 0; None if it stalls or exceeds cap."""
    P, Q, z, k = rho.numerator, rho.denominator, N, 0
    while z > 0:
        c = -((-z * P) // Q) if update == "ceil" else (z * P) // Q
        if c <= 0 or k >= cap:
            return None
        z, k = z - c, k + 1
    return k


def to_body(d, u, r, s, asym):
    """Boundary cover by w+(r+u)K -> body cover by sw+lam K. asym bounds p(-a) on K.

    q >= s: x - s w in (s(r+u) + q - s) K, needs q - s >= 0 and r + u < 1.
    q <  s: p(x - s w) < s + s (asym + r), needs <= lam = 1 - s (1 - r - u).
    """
    lam = 1 - s * (1 - r - u)
    return lam, (r + u < 1 and 0 < s <= 1 and r > 0) and s * (1 + asym + r) <= lam


SV = {6: Fr("2.464801"), 7: Fr("2.900024"), 8: Fr("3.142202")}  # ABP Table 3 (Schurmann-Vallentin)
MARGIN = Fr("0.000005")                                         # ABP closing remark of Sec. 4
CASES = {6: (245, 1319), 7: (202, 3329), 8: (170, 8073)}
ADSTAR = {6: (245, 1322), 7: (202, 3338), 8: (168, 8126)}
GOR_DELTA = {6: Fr(1, 32), 7: Fr(1, 39), 8: Fr(1, 45)}
ABP = {6: 6137, 7: 41377, 8: 284096}


def params(d, j):
    u = Fr(j, 2500)
    r = 1 - u - Fr(1, 10 ** 7)
    return u, r, (r / (1 + r)) ** d


def N_sv(d, j, pi_lo, theta):
    """floor of an upper bound on V_d theta / kappa_d * shell(u); pi_lo must be a lower bound of pi."""
    u = Fr(j, 2500)
    c, k = kappa(d)
    return floor_fr(sqrt_bracket(john_volume_sq(d))[1] * theta / (c * pi_lo ** k) * shell(d, u))


def N_adstar(d, j, G=None):
    G = G or adstar_gram(d)
    X = john_volume_sq(d) * freudenthal_R2(G) ** d / det(G)  # (V_d R^d / sqrt det G)^2
    return floor_fr(sqrt_bracket(X)[1] * shell(d, Fr(j, 2500)))


def mean_coverage(points, r, dim):
    """K=[0,1]^dim: E over a in Z, t ~ U(rK) of #(Z cap (a - t + rK)), exactly."""
    tot = Fr(0)
    for a in points:
        for b in points:
            ov = Fr(1)
            for i in range(dim):
                ov *= max(Fr(0), r - abs(a[i] - b[i]))
            tot += ov
    return tot / (len(points) * r ** dim)


def main():
    print("== inputs")
    check(PI_LO > Fr("3.14159") and PI_HI < Fr("3.1415927"), f"Machin: 3.14159 < pi < 3.1415927")
    for d in CASES:
        check(john_volume_sq(d) == Fr(d ** d * (d + 1) ** (d + 1), factorial(d) ** 2),
              f"d={d}: V_d = d^(d/2)(d+1)^((d+1)/2)/d! from explicit simplex")
    check([kappa(d) for d in (6, 7, 8)] == [(Fr(1, 6), 3), (Fr(16, 105), 3), (Fr(1, 24), 4)],
          "kappa_6, kappa_7, kappa_8 = pi^3/6, 16pi^3/105, pi^4/24")

    print("== main results (Schurmann-Vallentin theta + 5e-6, pi > 3.14159)")
    for d, (j, target) in CASES.items():
        u, r, rho = params(d, j)
        N = N_sv(d, j, Fr("3.14159"), SV[d] + MARGIN)
        M = greedy_steps(N, rho)
        print(f"  d={d} u={j}/2500 N={N} 1/rho={dec(1 / rho, 3)} steps={M}")
        check(M == target, f"d={d}: H_{d} <= {target}")
        # N moves with the input precision; the step count must not.
        alts = {"pi Machin": N_sv(d, j, PI_LO, SV[d] + MARGIN),
                "raw SV, pi Machin": N_sv(d, j, PI_LO, SV[d])}
        check(all(greedy_steps(n, rho) == target for n in alts.values()),
              f"d={d}: step count unchanged for N in {sorted(set(alts.values()) | {N})}")
        lam, ok = to_body(d, u, r, Fr(1, d + 3), asym=d)
        check(ok and lam < 1, f"d={d}: body covered by homothets of ratio 1 - {1 - lam}")

    print("== self-contained A_d* fallback")
    for d, (j, target) in ADSTAR.items():
        G = adstar_gram(d)
        check(perm_invariant(G) and det(G) == Fr(1, d + 1)
              and freudenthal_R2(G) == Fr(d * (d + 2), 12 * (d + 1)),
              f"d={d}: det = 1/(d+1), Freudenthal circumradius^2 = d(d+2)/(12(d+1))")
        u, r, rho = params(d, j)
        check(greedy_steps(N_adstar(d, j), rho) == target and to_body(d, u, r, Fr(1, d + 3), d)[1],
              f"d={d}: A_d* fallback gives {target}")

    print("== comparison with Gorodzha (8) at delta = 1/32, 1/39, 1/45 and ABP")
    for d, delta in GOR_DELTA.items():
        f = d * ((2 - 2 * delta) / (1 - 2 * delta)) ** d
        lo, hi = ln_bracket(4 / delta + 2)
        val = 1 + ceil_fr(f * hi)
        check(ceil_fr(f * lo) == ceil_fr(f * hi), f"d={d}: (8) at delta={delta} equals {val} exactly")
        print(f"  d={d}: new {CASES[d][1]}  |  Gorodzha (8) {val}  |  ABP {ABP[d]}")
        check(CASES[d][1] < val < ABP[d], f"d={d}: new < (8) < ABP")

    print("== negative controls (each must be rejected)")
    d, (j, target) = 6, CASES[6]
    u, r, rho = params(d, j)
    N = N_sv(d, j, Fr("3.14159"), SV[d] + MARGIN)
    check(greedy_steps(N, rho, update="floor") is None,
          "greedy: floor update z - floor(z rho) stalls, so the ceiling is load-bearing")
    check(greedy_steps(N, (r / (1 + r)) ** (d - 1)) != target,
          "greedy: wrong exponent d-1 in rho gives a different count")
    check(not to_body(d, u, 1 - u, Fr(1, d + 3), d)[1],
          "homothety: r = 1 - u (no shrink) rejected, ratio would be 1")
    check(not to_body(d, u, r, 1 / (d + 2 - u) + Fr(1, 10 ** 9), d)[1],
          "homothety: s just above 1/(d+2-u) rejected in the gauge < s case")
    check(not to_body(d, u, r, Fr(1, d + 3), asym=d + 2)[1],
          "asymmetry: s = 1/(d+3) fails if -K were only inside (d+2)K (John centring is load-bearing)")
    check(freudenthal_R2([[Fr(i == k) for k in range(d)] for i in range(d)]) == Fr(d, 4),
          "A*: same pipeline on Z^d gives the known covering radius^2 d/4")
    Gs = adstar_gram(d, sign=+1)
    check(freudenthal_R2(Gs) != Fr(d * (d + 2), 12 * (d + 1)) and greedy_steps(N_adstar(d, j, Gs), rho) != ADSTAR[d][1],
          "A*: sign-flipped Gram gives a different radius and count")
    R2_short = Fr(d * (d + 2), 12 * (d + 1)) * Fr(99, 100)
    N_short = floor_fr(sqrt_bracket(john_volume_sq(d) * R2_short ** d / det(adstar_gram(d)))[1] * shell(d, u))
    check(greedy_steps(N_short, rho) < ADSTAR[d][1] and R2_short != freudenthal_R2(adstar_gram(d)),
          "A*: a 1% understated radius^2 would shrink the count but fails the exact circumradius test")
    half = Fr(1, 2)
    inside = [(Fr(k, 6),) for k in range(7)]
    grid2 = [(Fr(a, 3), Fr(b, 3)) for a in range(4) for b in range(4)]
    check(mean_coverage(inside, half, 1) >= len(inside) * half / (1 + half)
          and mean_coverage(grid2, half, 2) >= len(grid2) * (half / (1 + half)) ** 2,
          "projection: Cauchy-Schwarz mean coverage holds for points in K (exact, d=1,2)")
    outside = [(Fr(3 * k),) for k in range(10)]
    check(mean_coverage(outside, half, 1) < len(outside) * half / (1 + half),
          "projection: points left outside K violate it (projection onto K is load-bearing)")

    print("\n" + (f"{len(FAIL)} FAILURE(S)" if FAIL else "ALL CHECKS PASSED"))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
