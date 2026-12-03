#!/usr/bin/env python3
"""Exact-rational controls for the ADFM-anchor route to Hadwiger's covering bound.

Claim under audit (d >= 2, K a convex body with centroid at the origin):
  * (2, eps)-covering {Q_i}: Q_i centrally symmetric about a_i, 2Q_i - a_i in (1+eps)K.
  * anchors b_i = a_i / (1+eps) lie in K.
  * if b_i in w + rK then every x in Q_i satisfies x - (1+eps)w/2 in lam*K,
    lam = (1+eps)(1+r)/2, and lam < 1 for r = 1-h, eps = h/4.
  * any finite P in K has a translate of rK containing >= ceil(|P|/F) points,
    F = (1 + 1/r)^d, via the reflection identity int f_T^2 = int f_{-T}^2.
  * greedy covers N anchors with <= ceil(F ln N) + 1 translates.

Every geometric statement is checked in exact rational arithmetic (fractions)
on asymmetric bodies: a pentagon in R^2 and a tetrahedron in R^3, each
translated so that its centroid is the origin. Wrong variants of the argument
are run on the same data and each prints a concrete counterexample.
Geometric tests and integer updates use exact arithmetic. Diagnostic decimals,
logarithmic stopping-time comparisons and the asymptotic table use floating point.

Usage: python3 verify_adfm_hadwiger.py   (exit code 0 iff every check passes)
"""
from fractions import Fraction as Fr
import itertools
import math
import random
import sys

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("  FAIL:", msg)
    return cond


# ----------------------------------------------------------------------------
# Linear algebra and polytopes (exact)
# ----------------------------------------------------------------------------

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def add(u, v):
    return tuple(a + b for a, b in zip(u, v))


def sub(u, v):
    return tuple(a - b for a, b in zip(u, v))


def scale(s, u):
    return tuple(s * a for a in u)


def solve(A, y):
    """Solve A w = y exactly; return None if A is singular."""
    n = len(A)
    M = [list(A[i]) + [y[i]] for i in range(n)]
    for c in range(n):
        piv = next((i for i in range(c, n) if M[i][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return tuple(M[i][n] / M[i][i] for i in range(n))


def cross3(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


class Body:
    """Convex polytope with the origin in its interior; facets n.x <= b, b > 0."""

    def __init__(self, name, verts):
        self.name = name
        self.d = len(verts[0])
        self.verts = [tuple(Fr(c) for c in v) for v in verts]
        self.facets = self._facets()
        assert all(b > 0 for _, b in self.facets), "origin must be interior"

    def _facets(self):
        V, d = self.verts, self.d
        out = []
        for tri in itertools.combinations(range(len(V)), d):
            pts = [V[i] for i in tri]
            if d == 2:
                e = sub(pts[1], pts[0])
                n = (e[1], -e[0])
            else:
                n = cross3(sub(pts[1], pts[0]), sub(pts[2], pts[0]))
            if all(c == 0 for c in n):
                continue
            b = dot(n, pts[0])
            sides = [dot(n, v) - b for v in V]
            if all(s <= 0 for s in sides):
                pass
            elif all(s >= 0 for s in sides):
                n, b = scale(-1, n), -b
            else:
                continue
            g = max(abs(c) for c in n)
            n, b = scale(1 / g, n), b / g
            if (n, b) not in out:
                out.append((n, b))
        return out

    def gauge(self, x):
        """Minkowski functional ||x||_K (exact, polytope with 0 interior)."""
        return max(Fr(0), max(dot(n, x) / b for n, b in self.facets))

    def contains(self, x, s=Fr(1)):
        return all(dot(n, x) <= s * b for n, b in self.facets)

    def random_point(self, rng, den=97):
        w = [Fr(rng.randint(0, den)) for _ in self.verts]
        t = sum(w) or Fr(1)
        return tuple(sum(wi * v[k] for wi, v in zip(w, self.verts)) / t for k in range(self.d))


def polygon_area(P):
    return sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1]
               for i in range(len(P))) / 2


def polygon_centroid(P):
    A = polygon_area(P)
    cx = cy = Fr(0)
    for i in range(len(P)):
        (x0, y0), (x1, y1) = P[i], P[(i + 1) % len(P)]
        c = x0 * y1 - x1 * y0
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    return (cx / (6 * A), cy / (6 * A))


def clip(subject, clipper):
    """Sutherland-Hodgman: intersection of two CCW convex polygons (exact)."""
    out = list(subject)
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        inp, out = out, []
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        if not out:
            return []
    return out


def hull2(points):
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


# ----------------------------------------------------------------------------
# Bodies (asymmetric, centroid at origin)
# ----------------------------------------------------------------------------

def make_bodies():
    pent = [(0, 0), (9, 0), (10, 3), (4, 7), (-2, 4)]
    pent = [tuple(Fr(c) for c in v) for v in pent]
    c = polygon_centroid(pent)
    K2 = Body("pentagon (R^2)", [sub(v, c) for v in pent])
    tet = [(0, 0, 0), (3, 0, 0), (0, 2, 0), (1, 1, 5)]
    tet = [tuple(Fr(x) for x in v) for v in tet]
    c3 = tuple(sum(v[k] for v in tet) / 4 for k in range(3))
    K3 = Body("tetrahedron (R^3)", [sub(v, c3) for v in tet])
    # the bodies are not centrally symmetric about the centroid
    for K in (K2, K3):
        assert any(not K.contains(scale(-1, v)) for v in K.verts)
    return K2, K3


def cube_verts(d):
    return [tuple(Fr(s) for s in signs) for signs in itertools.product((-1, 1), repeat=d)]


def support_cube(n):
    return sum(abs(c) for c in n)


# ----------------------------------------------------------------------------
# Section 1: the covering step (anchor scaling, offset, strict shrink)
# ----------------------------------------------------------------------------

def make_cover_element(K, a, eps, shrink, gens=None):
    """Q = a + t*conv(+-g : g in gens), t maximal (times `shrink`) with 2Q - a in (1+eps)K.

    Default gens give the cube [-1,1]^d. Returns the vertices of Q.
    """
    if gens is None:
        gens = [v for v in cube_verts(K.d) if v[0] > 0]
    sup = lambda n: max(abs(dot(n, g)) for g in gens)
    t = min(((1 + eps) * b - dot(n, a)) / (2 * sup(n)) for n, b in K.facets)
    if t <= 0:
        return None
    t *= shrink
    return [add(a, scale(s * t, g)) for g in gens for s in (1, -1)]


def thin_diamonds(K, a):
    """Full-dimensional symmetric elements stretched from a toward each vertex."""
    out = []
    for v in K.verts:
        u = sub(v, a)
        if any(c != 0 for c in u):
            out.append([u] + [tuple(Fr(1, 50) if i == j else Fr(0) for i in range(K.d))
                              for j in range(K.d)])
    return out


def section1(K, rng, hs):
    print(f"[1] covering step on {K.name}")
    n_checks = 0
    for h in hs:
        r, eps = 1 - h, h / 4
        lam = (1 + eps) * (1 + r) / 2
        check(lam == 1 - h / 4 - h * h / 8, f"lam identity h={h}")
        check(lam < 1, f"lam<1 h={h}")
        anchors = [K.random_point(rng) for _ in range(6)] + list(K.verts)
        # general (2,eps)-coverings only give a in (1+eps)K: include such centers
        anchors += [scale(1 + eps, K.random_point(rng)) for _ in range(4)]
        anchors += [scale(1 + eps, v) for v in K.verts[:2]]
        for a in anchors:
            shapes = [(Fr(1), None), (Fr(1, 3), None)] + [(Fr(1), g) for g in thin_diamonds(K, a)]
            for shrink, gens in shapes:
                Q = make_cover_element(K, a, eps, shrink, gens)
                if Q is None:
                    continue
                check(all(K.contains(sub(scale(2, x), a), 1 + eps) for x in Q), "2Q-a in (1+eps)K")
                b = scale(1 / (1 + eps), a)
                check(K.contains(b), "anchor b=a/(1+eps) in K")
                ks = list(K.verts) + [K.random_point(rng) for _ in range(3)]
                for k in ks:
                    w = sub(b, scale(r, k))            # b in w + rK exactly
                    check(K.contains(sub(b, w), r), "b in w+rK")
                    c = scale((1 + eps) / 2, w)
                    for x in Q:
                        z = scale(1 / (1 + eps), sub(scale(2, x), a))
                        check(K.contains(z), "z=(2x-a)/(1+eps) in K")
                        lhs = sub(x, c)
                        rhs = scale((1 + eps) / 2, add(sub(b, w), z))
                        check(lhs == rhs, "offset identity")
                        check(K.gauge(lhs) <= lam, f"x-(1+eps)w/2 in lam K (h={h})")
                        n_checks += 1
    print(f"    {n_checks} vertex checks passed" if not FAILURES else "    failures above")


def find_violation(K, rng, h, eps, anchor_fn, center_fn, lam_fn):
    """Search the same family as section 1 for a vertex x with gauge(x - c) > lam."""
    r = 1 - h
    lam = lam_fn(r, eps)
    best = None
    anchors = list(K.verts) + [K.random_point(rng) for _ in range(8)]
    # centers of a general (2,eps)-covering may lie in (1+eps)K outside K
    anchors += [scale(1 + eps / 2, v) for v in K.verts]
    # centers opposite a vertex: -s*v inside K
    for v in K.verts:
        s = min(b / dot(n, scale(-1, v)) for n, b in K.facets if dot(n, scale(-1, v)) > 0)
        anchors += [scale(-s * Fr(9, 10), v), scale(-s / 2, v)]
    for a in anchors:
        for gens in [None] + thin_diamonds(K, a):
            Q = make_cover_element(K, a, eps, Fr(1), gens)
            if Q is None:
                continue
            check(all(K.contains(sub(scale(2, x), a), 1 + eps) for x in Q), "variant element valid")
            b = anchor_fn(a, eps)
            for k in list(K.verts) + [K.random_point(rng) for _ in range(2)]:
                w = sub(b, scale(r, k))
                c = center_fn(w, eps)
                for x in Q:
                    g = K.gauge(sub(x, c))
                    if g > lam and (best is None or g > best[0]):
                        best = (g, a, k, w, x)
    return lam, best


def section2(K, rng):
    print(f"[2] wrong variants of the covering step on {K.name} (h = 1/5)")
    h = Fr(1, 5)
    r, eps = 1 - h, h / 4
    good_lam = lambda r, e: (1 + e) * (1 + r) / 2

    variants = [
        ("anchor a_i unscaled (b = a), center (1+eps)w/2",
         lambda a, e: a, lambda w, e: scale((1 + e) / 2, w), good_lam, eps),
        ("anchor b = a/(1+eps), center w/2 (offset drops 1+eps)",
         lambda a, e: scale(1 / (1 + e), a), lambda w, e: scale(Fr(1, 2), w), good_lam, eps),
        ("anchor b = a/(1+eps), center w (offset not halved)",
         lambda a, e: scale(1 / (1 + e), a), lambda w, e: w, good_lam, eps),
        ("eps = h (too large): ask for a homothet of ratio 1",
         lambda a, e: scale(1 / (1 + e), a), lambda w, e: scale((1 + e) / 2, w),
         lambda r, e: Fr(1), h),
    ]
    for name, af, cf, lf, e in variants:
        lam, best = find_violation(K, rng, h, e, af, cf, lf)
        if check(best is not None, f"no counterexample found for variant: {name}"):
            g, a, k, w, x = best
            print(f"    WRONG: {name}\n      a={fmt(a)} k={fmt(k)} w={fmt(w)} x={fmt(x)}\n"
                  f"      gauge(x - center) = {g} > required {lam}")
    # strictness threshold: lam < 1 iff eps < h/(2-h)
    e_star = h / (2 - h)
    check(good_lam(r, e_star) == 1, "threshold eps*=h/(2-h) gives lam=1")
    print(f"    threshold: lam(eps) < 1 iff eps < h/(2-h) = {e_star}; eps=h/4={eps} gives lam={good_lam(r, eps)}")
    # forgetting the 1/(1+eps) in z: 2x - a is not in K
    worst = None
    for a in K.verts + [K.random_point(rng) for _ in range(4)]:
        Q = make_cover_element(K, a, eps, Fr(1))
        for x in Q or []:
            g = K.gauge(sub(scale(2, x), a))
            if g > 1 and (worst is None or g > worst[0]):
                worst = (g, a, x)
    if check(worst is not None, "expected 2x-a outside K"):
        print(f"    WRONG: z = 2x - a in K. a={fmt(worst[1])} x={fmt(worst[2])} gauge={worst[0]} > 1")


def fmt(v):
    return "(" + ", ".join(str(c) for c in v) + ")"


# ----------------------------------------------------------------------------
# Section 3: the threshold max_w |P cap (w + rK)| >= ceil(|P|/F)
# ----------------------------------------------------------------------------

def max_depth(K, P, r):
    """Exact max over w of #{p in P : p in w + rK}, with a maximizing w.

    The superlevel sets are unions of polytopes cap_i (p_i - rK); each has a
    vertex where d constraints n_k.(p - w) = r b_k with independent normals
    are tight, so enumerating those vertices finds the maximum.
    """
    best, best_w = 0, None
    d = K.d
    for fs in itertools.combinations(range(len(K.facets)), d):
        A = [K.facets[f][0] for f in fs]
        for pts in itertools.product(range(len(P)), repeat=d):
            y = [dot(K.facets[f][0], P[i]) - r * K.facets[f][1] for f, i in zip(fs, pts)]
            w = solve(A, y)
            if w is None:
                break
            cnt = sum(1 for p in P if K.contains(sub(p, w), r))
            if cnt > best:
                best, best_w = cnt, w
    return best, best_w


def ceil_frac(x):
    return -((-x.numerator) // x.denominator)


def section3(K, rng, rs, sizes):
    print(f"[3] threshold ceil(z/F), F=(1+1/r)^d, on {K.name}")
    for r in rs:
        F = (1 + 1 / r) ** K.d
        for z in sizes:
            P = [K.random_point(rng) for _ in range(z)]
            if z > len(K.verts):
                P[:len(K.verts)] = K.verts
            m, _ = max_depth(K, P, r)
            need = ceil_frac(Fr(z) / F)
            check(m >= need, f"max depth {m} < ceil(z/F) {need} (r={r}, z={z})")
            print(f"    r={r} z={z}: max={m} >= ceil(z/F)={need}")


def section3_wrong(K):
    print(f"[3w] wrong thresholds on {K.name}")
    r = Fr(9, 10)
    P = list(K.verts)
    m, _ = max_depth(K, P, r)
    wrong = ceil_frac(len(P) * r ** K.d)
    if check(m < wrong, "expected F'=r^-d to fail"):
        print(f"    WRONG F'=r^-d: anchors = {len(P)} vertices, r={r}: claimed >= {wrong}, true max = {m}")
    # the naive average over w needs P - rK inside (1+r)K; it is not
    for p in K.verts:
        for q in K.verts:
            y = sub(p, scale(r, q))
            if not K.contains(y, 1 + r):
                print(f"    WRONG supp f_T in (1+r)K: p={fmt(p)}, w=p-r*q={fmt(y)}, "
                      f"gauge={K.gauge(y)} > 1+r={1 + r}")
                return
    check(False, "expected P - rK to leave (1+r)K")


def section3_identity(K, rng):
    """2-D: integral of f_T^2 equals integral of f_{-T}^2 (exact clipping)."""
    print(f"[3i] reflection identity and Cauchy-Schwarz chain on {K.name}")
    r = Fr(3, 5)
    T = [scale(r, v) for v in K.verts]
    mT = [scale(-1, v) for v in T]          # point reflection keeps CCW in R^2
    areaT = polygon_area(T)
    area_big = polygon_area(K.verts) * (1 + r) ** 2
    diff = hull2([sub(v, scale(r, u)) for v in K.verts for u in K.verts])
    print(f"    vol(K - rK)/vol((1+r)K) = {polygon_area(diff) / area_big} (> 1: the naive support is larger)")
    check(polygon_area(diff) > area_big, "K - rK larger than (1+r)K")
    for z in (5, 9, 12):
        P = list(K.verts) + [K.random_point(rng) for _ in range(z - len(K.verts))]
        I_minus = sum(polygon_area(clip([add(p, v) for v in mT], [add(q, v) for v in mT]) or [(0, 0)] * 3)
                      for p in P for q in P)   # int f_T^2,  f_T = sum 1[w in p - T]
        I_plus = sum(polygon_area(clip([add(p, v) for v in T], [add(q, v) for v in T]) or [(0, 0)] * 3)
                     for p in P for q in P)    # int f_{-T}^2
        check(I_minus == I_plus, "reflection identity")
        L1 = z * areaT
        cs = L1 * L1 / area_big
        m, _ = max_depth(K, P, r)
        check(I_plus >= cs, "Cauchy-Schwarz on f_{-T}")
        check(m * L1 >= I_minus, "max f_T * int f_T >= int f_T^2")
        print(f"    z={z}: int f_T^2 = int f_-T^2 = {float(I_plus):.4f}; "
              f"max={m} >= {float(I_minus / L1):.4f} >= z(r/(1+r))^2 = {float(z * (r / (1 + r)) ** 2):.4f}")


# ----------------------------------------------------------------------------
# Section 4: greedy iteration count
# ----------------------------------------------------------------------------

def section4(K, rng, r, N):
    print(f"[4] greedy on {N} anchors in {K.name}, r={r}")
    F = (1 + 1 / r) ** K.d
    P = list(K.verts) + [K.random_point(rng, den=3) for _ in range(N - len(K.verts))]
    steps = 0
    while P:
        z = len(P)
        m, w = max_depth(K, P, r)
        check(m >= ceil_frac(Fr(z) / F), "greedy step threshold")
        P = [p for p in P if not K.contains(sub(p, w), r)]
        check(len(P) == z - m, "removed count")
        steps += 1
    bound = math.ceil(float(F) * math.log(N)) + 1
    check(steps <= bound, "greedy iteration bound")
    print(f"    greedy used {steps} translates <= ceil(F ln N)+1 = {bound}")


def section4_recurrence():
    """Worst case z -> z - ceil(z/F) never exceeds ceil(F ln N) + 1 steps."""
    print("[4r] worst-case recurrence z -> z - ceil(z/F)")
    worst = 0.0
    for F in [Fr(n, 7) for n in range(8, 400, 13)]:
        for N in (2, 3, 10, 57, 1000, 4096):
            z, k = N, 0
            while z > 0:
                z -= ceil_frac(Fr(z) / F)
                k += 1
            b = math.ceil(float(F) * math.log(N)) + 1
            check(k <= b, f"recurrence F={F} N={N}: {k} > {b}")
            worst = max(worst, k / b)
    print(f"    max steps/bound = {worst:.3f} <= 1")


# ----------------------------------------------------------------------------
# Section 6: asymptotics (floating point, analytic bookkeeping only)
# ----------------------------------------------------------------------------

def section6():
    print("[6] asymptotics with h = 1/(d ln d), r = 1-h, eps = h/4 (ADFM constant C set to 1)")
    print("     d   ln(F/2^d)  bound 1/(2(1-h)ln d)   ADFM: F lnN/(2^(d-1) d) - (ln d + ln ln d)   net: F lnN/(2^(d-1) d)/(ln d+ln ln d)")
    for d in (3, 10, 100, 1000, 10 ** 4, 10 ** 6):
        h = 1 / (d * math.log(d))
        lnF2 = d * math.log1p(h / (2 * (1 - h)))
        bnd = 1 / (2 * (1 - h) * math.log(d))
        check(lnF2 <= bnd + 1e-15, f"ln(F/2^d) bound d={d}")
        lnN = (d - 1) / 2 * math.log(4 / h)
        adfm = math.exp(lnF2) * lnN * 2 / d - (math.log(d) + math.log(math.log(d)))
        # plain net: anchors K-net at scale delta = h/2, |P| ~ (1/delta)^d, r = 1 - h/2
        h2 = h / 2
        lnF2n = d * math.log1p(h2 / (2 * (1 - h2)))
        net = math.exp(lnF2n) * d * math.log(2 / h) * 2 / d / (math.log(d) + math.log(math.log(d)))
        print(f"  {d:>7}  {lnF2:.6f}   {bnd:.6f}              {adfm:+.4f}"
              f"                                     {net:.4f}")


def main():
    rng = random.Random(20261202)
    K2, K3 = make_bodies()
    hs = [Fr(1, 2), Fr(1, 5), Fr(1, 17)]
    section1(K2, rng, hs)
    section1(K3, rng, [Fr(1, 3), Fr(1, 11)])
    section2(K2, rng)
    section2(K3, rng)
    section3(K2, rng, [Fr(1, 2), Fr(4, 5), Fr(19, 20)], [5, 9, 14])
    section3(K3, rng, [Fr(1, 2), Fr(9, 10)], [4, 7, 10])
    section3_wrong(K2)
    section3_wrong(K3)
    section3_identity(K2, rng)
    section4(K2, rng, Fr(1, 2), 30)
    section4(K3, rng, Fr(2, 3), 12)
    section4_recurrence()
    section6()
    print()
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} check(s) FAILED")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
