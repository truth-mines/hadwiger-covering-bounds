#!/usr/bin/env python3
"""Stand-alone verifier for the claimed bound H_5 <= 496.

Proof chain being checked (d = 5):
  1. K in John position: B subset K, |K| <= |Delta^5| (Ball).
  2. A5* scaled to covering radius 1 has covolume D.
  3. A shifted delta-lattice keeps at most N centers whose delta-ball meets bd K.
  4. Projecting them onto K gives A subset K, a delta-net of bd K.
  5. Greedy cover of A by translates of rK, each step covering >= ceil(z/F) points.
  6. Translates of (r+delta)K, r+delta < 1, cover bd K; this gives illumination.

Exact quantities use Fraction and integer square roots. Geometric lemmas are
checked by Monte Carlo and by an end-to-end run in dimension 2.
Each negative control feeds a deliberate error and must be rejected.

Usage: python3 audit_independent.py [--quick] [--json PATH]
"""
import argparse
import itertools
import json
import math
import sys
from fractions import Fraction as Fr

import numpy as np

RESULTS = []


def record(name, ok, detail):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------- exact core

def ceil_fr(q):
    return -((-q.numerator) // q.denominator)


def floor_c_sqrt(c, X):
    """floor(c*sqrt(X)) exactly, for rationals c >= 0, X >= 0."""
    y = c * c * X
    return math.isqrt(y.numerator // y.denominator)


def simplex_volume_ratio_sq(d):
    """|Delta^d|^2 where Delta^d is the regular simplex with inradius 1.
    |Delta^d| = d^(d/2) (d+1)^((d+1)/2) / d!  (ABP eq. est vol)."""
    return Fr(d**d * (d + 1) ** (d + 1), math.factorial(d) ** 2)


def an_star_covol_sq_cov_radius_one(d):
    """D^2 for A_d^* scaled to covering radius 1.
    det(A_d^*) = 1/sqrt(d+1); covering radius^2 = d(d+2)/(12(d+1))."""
    rho2 = Fr(d * (d + 2), 12 * (d + 1))
    return Fr(1, d + 1) / rho2**d


def shell_factor(delta, d):
    return ((1 + delta) ** d - (1 - delta) ** d) / delta**d


def net_size(delta, d):
    """N = floor(|Delta^d| * shell(delta) / (delta^d D)) via exact isqrt."""
    c = shell_factor(delta, d)
    X = simplex_volume_ratio_sq(d) / an_star_covol_sq_cov_radius_one(d)
    return floor_c_sqrt(c, X), float(c) * math.sqrt(float(X))


def greedy_steps(N, F, rounding="ceil", cap=10**7):
    """Worst-case number of translates: z -> z - ceil(z/F) until 0."""
    z, k = N, 0
    while z > 0:
        q = Fr(z) / F
        take = ceil_fr(q) if rounding == "ceil" else q.numerator // q.denominator
        if take <= 0:
            return None  # stuck: no progress guaranteed
        z -= take
        k += 1
        if k > cap:
            return None
    return k


def claimed_bound(delta, eps, d=5):
    r = 1 - delta - eps
    F = ((1 + r) / r) ** d
    N, N_real = net_size(delta, d)
    return {"r": r, "F": F, "N": N, "N_real": N_real, "M": greedy_steps(N, F)}


# ------------------------------------------------------- lattice A_d^* checks

def an_star_basis(d):
    """Basis of A_d^* = projection of Z^(d+1) onto sum-zero hyperplane,
    expressed in an orthonormal basis of that hyperplane."""
    n1 = d + 1
    P = np.eye(n1) - np.ones((n1, n1)) / n1
    # orthonormal basis of hyperplane
    Q, _ = np.linalg.qr(P[:, :d])
    B = (P[:, :d].T @ Q)  # rows: projected e_1..e_d in hyperplane coords
    return B


def check_an_star(d, quick):
    # Exact Gram determinant of projected e_1..e_d: G = I - J/(d+1).
    G = [[Fr(int(i == j)) - Fr(1, d + 1) for j in range(d)] for i in range(d)]
    det = exact_det(G)
    record(f"A{d}* Gram det exact", det == Fr(1, d + 1), f"det = {det}")

    # Covering radius via sorted coordinates: dist^2(y) = min over cyclic
    # cuts of (d+1)*Var of the lifted residues. Deep hole: equal spacing.
    rho2 = Fr(d * (d + 2), 12 * (d + 1))
    f = [Fr(i, d + 1) for i in range(d + 1)]
    hole = min_cut_sq(f)
    record(f"A{d}* deep hole (sorted coords) exact", hole == rho2,
           f"equal-spacing residue gives dist^2 = {hole}, formula {rho2}")

    # Independent brute force: nearest lattice point by enumeration.
    B = an_star_basis(d)
    rng = np.random.default_rng(1)
    n = 3000 if quick else 20000
    pts = rng.normal(size=(n, d)) * 3
    dist2 = brute_dist2(pts, B)
    # hill-climb the farthest few points to approach the covering radius
    best = float(dist2.max())
    for p in pts[np.argsort(dist2)[-20:]]:
        cur, cd = p.copy(), brute_dist2(p[None], B)[0]
        step = 0.2
        for _ in range(300 if quick else 1500):
            cand = cur + rng.normal(size=d) * step
            cd2 = brute_dist2(cand[None], B)[0]
            if cd2 > cd:
                cur, cd = cand, cd2
            else:
                step *= 0.995
        best = max(best, cd)
    record(f"A{d}* covering radius brute force: no point farther than claim",
           best <= float(rho2) + 1e-9,
           f"max found dist^2 = {best:.9f} <= claimed {float(rho2):.9f}")
    n1 = d + 1
    Qfull, _ = np.linalg.qr((np.eye(n1) - np.ones((n1, n1)) / n1)[:, :d])
    hole_pt = (np.arange(n1) / n1 - (n1 - 1) / (2 * n1)) @ Qfull
    hb = brute_dist2(hole_pt[None], B)[0]
    record(f"A{d}* deep hole brute force", abs(hb - float(rho2)) < 1e-12,
           f"brute dist^2 at equal-spacing hole = {hb:.12f}")
    # Max of the sorted-coordinate formula over random residue vectors.
    worst = max(float(min_cut_sq(list(rng.random(n1)))) for _ in range(20000 if not quick else 3000))
    record(f"A{d}* sorted-coordinate random search stays below claim",
           worst <= float(rho2) + 1e-12, f"max {worst:.9f}")

    # Sorted-coordinate formula agrees with brute force on random points.
    lifted = pts[:200] @ Qfull.T  # back into R^(d+1), sum zero
    sc = np.array([float(min_cut_sq([Fr(x).limit_denominator(10**12) % 1 for x in row]))
                   for row in lifted])
    err = float(np.max(np.abs(sc - dist2[:200])))
    record(f"A{d}* sorted-coordinate formula vs brute force", err < 1e-8,
           f"max |difference| = {err:.2e} on 200 points")
    return best


def min_cut_sq(f):
    """min over integer z of sum (w - mean)^2 with w = f - z; f in [0,1)."""
    f = sorted(f)
    m = len(f)
    best = None
    for j in range(m):
        # wrap the j smallest residues up by one (cyclic window cut)
        w = [x + 1 if i < j else x for i, x in enumerate(f)]
        mu = sum(w) / m
        s = sum((x - mu) ** 2 for x in w)
        best = s if best is None or s < best else best
    return best


def brute_dist2(pts, B):
    """Squared distance to lattice B (rows) for each point, by enumeration
    of a +-2 box around the Babai rounding (ample for these lattices)."""
    Binv = np.linalg.inv(B)
    coords = pts @ Binv
    base = np.floor(coords)
    d = B.shape[0]
    offs = np.array(list(itertools.product(range(-1, 3), repeat=d)))
    best = np.full(len(pts), np.inf)
    for chunk in np.array_split(offs, max(1, len(offs) // 256)):
        lat = (base[:, None, :] + chunk[None, :, :]) @ B
        dd = ((lat - pts[:, None, :]) ** 2).sum(-1).min(1)
        best = np.minimum(best, dd)
    return best


def exact_det(M):
    M = [row[:] for row in M]
    n = len(M)
    det = Fr(1)
    for i in range(n):
        p = next((k for k in range(i, n) if M[k][i] != 0), None)
        if p is None:
            return Fr(0)
        if p != i:
            M[i], M[p] = M[p], M[i]
            det = -det
        det *= M[i][i]
        for k in range(i + 1, n):
            fac = M[k][i] / M[i][i]
            M[k] = [a - fac * b for a, b in zip(M[k], M[i])]
    return det


def check_simplex_volume(d):
    """Regular simplex with inradius 1: build it and measure."""
    E = np.eye(d + 1)
    c = E.mean(0)
    V = E - c
    Q, _ = np.linalg.qr((np.eye(d + 1) - 1 / (d + 1))[:, :d])
    V = V @ Q  # d+1 vertices in R^d, centroid 0
    # inradius = distance from 0 to facet opposite vertex 0 = |v0|/d
    inr = np.linalg.norm(V[0]) / d
    V = V / inr
    vol = abs(np.linalg.det(V[1:] - V[0])) / math.factorial(d)
    exact = math.sqrt(float(simplex_volume_ratio_sq(d)))
    ok = abs(vol - exact) < 1e-9 * exact
    record(f"|Delta^{d}| (inradius 1) measured vs formula", ok,
           f"measured {vol:.9f}, formula {exact:.9f}")
    return V


# ------------------------------------------------- polytope helpers (H-rep)

def simplex_hrep(V):
    """Halfspaces a.x <= b for simplex with vertices V (centroid 0)."""
    d = V.shape[1]
    A, b = [], []
    for i in range(d + 1):
        others = np.delete(V, i, 0)
        n = np.linalg.svd(np.c_[others, np.ones(d)])[2][-1]
        a, c0 = n[:d], -n[d]
        if a @ V[i] > c0:
            a, c0 = -a, -c0
        s = np.linalg.norm(a)
        A.append(a / s)
        b.append(c0 / s)
    return np.array(A), np.array(b)


def in_body(P, A, b, scale=1.0, shift=None, strict=False, tol=0.0):
    """Points P in shift + scale*K, K = {a.x <= b}."""
    Q = P if shift is None else P - shift
    v = Q @ A.T - scale * b
    return (v < -tol).all(-1) if strict else (v <= tol).all(-1)


# -------------------------------------------- core averaging lemma (5D, MC)

def check_averaging_lemma(V, quick):
    """For R subset K (5-simplex, John position): E_{x in R, t in rK}
    #{y in R : y in x - t + rK} >= |R|/F.  Also the reflected variant."""
    d = V.shape[1]
    A, b = simplex_hrep(V)
    rng = np.random.default_rng(2)
    delta, eps = 77 / 625, 1e-7
    r = 1 - delta - eps
    F = ((1 + r) / r) ** d

    def sample_K(n, scale=1.0):
        w = rng.dirichlet(np.ones(d + 1), size=n)
        return scale * (w @ V)

    cases = {
        "uniform in K": sample_K(400),
        "clustered near a vertex": V[0] * 0.9 + sample_K(400, 0.05),
        "on boundary facets": boundary_points(V, rng, 400),
    }
    T = 2000 if quick else 20000
    for name, R in cases.items():
        z = len(R)
        xs = R[rng.integers(0, z, T)]
        ts = sample_K(T, r)
        hits = 0
        for i in range(0, T, 500):
            ctr = xs[i:i + 500] - ts[i:i + 500]
            D = R[None, :, :] - ctr[:, None, :]
            hits += in_body(D.reshape(-1, d), A, b, r).reshape(len(ctr), z).sum()
        mean = hits / T
        record(f"5D averaging lemma ({name})", mean >= z / F,
               f"mean covered {mean:.2f} >= z/F = {z / F:.2f}")


def boundary_points(V, rng, n):
    d = V.shape[1]
    w = rng.dirichlet(np.ones(d + 1), size=n)
    w[np.arange(n), rng.integers(0, d + 1, n)] = 0
    w /= w.sum(1, keepdims=True)
    return w @ V


# ---------------------------------------------------------- 2D polygon tools

def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip(P, Q):
    """Sutherland-Hodgman: convex P intersect convex Q (both CCW)."""
    out = list(P)
    for i in range(len(Q)):
        a, b2 = Q[i], Q[(i + 1) % len(Q)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (b2[0] - a[0]) * (p[1] - a[1]) - (b2[1] - a[1]) * (p[0] - a[0])
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append(p + t * (q - p))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def covariogram(P, h):
    I = clip(P, P + h)
    return poly_area(I) if len(I) else 0.0


def poly_hrep(P):
    """CCW polygon -> a.x <= b (outward unit normals)."""
    A, b = [], []
    for i in range(len(P)):
        e = P[(i + 1) % len(P)] - P[i]
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        A.append(n)
        b.append(n @ P[i])
    return np.array(A), np.array(b)


def dist_to_boundary(X, P):
    best = np.full(len(X), np.inf)
    for i in range(len(P)):
        a, c = P[i], P[(i + 1) % len(P)]
        e = c - a
        t = np.clip(((X - a) @ e) / (e @ e), 0, 1)
        q = a + t[:, None] * e
        best = np.minimum(best, np.linalg.norm(X - q, axis=1))
    return best


def project_onto(X, P, A, b):
    inside = in_body(X, A, b)
    out = X.copy()
    for k in np.where(~inside)[0]:
        bestd, bestq = np.inf, None
        for i in range(len(P)):
            a, c = P[i], P[(i + 1) % len(P)]
            e = c - a
            t = np.clip(((X[k] - a) @ e) / (e @ e), 0, 1)
            q = a + t * e
            dd = np.linalg.norm(X[k] - q)
            if dd < bestd:
                bestd, bestq = dd, q
        out[k] = bestq
    return out


def hex_lattice_cov1():
    """A2* with covering radius 1: hexagonal, basis lengths sqrt(3)."""
    s = math.sqrt(3)
    return np.array([[s, 0.0], [s / 2, 1.5]])


def lattice_points(B, shift, lo, hi):
    Binv = np.linalg.inv(B)
    corners = np.array([[lo, lo], [lo, hi], [hi, lo], [hi, hi]]) @ Binv
    m = int(np.ceil(np.abs(corners).max())) + 2
    ij = np.array(list(itertools.product(range(-m, m + 1), repeat=2)))
    X = ij @ B + shift
    keep = ((X >= lo) & (X <= hi)).all(1)
    return X[keep]


# ------------------------------------------------- 2D end-to-end pipeline

def pipeline_2d(P, delta, eps, rng, n_shift=40, use_projection=True,
                boundary_scale_extra=True, candidates=400):
    """Run the whole construction on polygon P (B subset P, centroid-free).
    Returns dict of measured quantities."""
    d = 2
    A, b = poly_hrep(P)
    r = 1 - delta - eps
    F = ((1 + r) / r) ** d
    B = hex_lattice_cov1() * delta
    D_scaled = abs(np.linalg.det(B))
    areaK = poly_area(P)
    bound_mean = areaK * ((1 + delta) ** 2 - (1 - delta) ** 2) / D_scaled
    R_big = np.abs(P).max() + 2
    counts, best = [], None
    for _ in range(n_shift):
        s = rng.random(2) @ B
        X = lattice_points(B, s, -R_big, R_big)
        keep = X[dist_to_boundary(X, P) <= delta]
        # every retained center must be inside the shell (1+d)K \ int (1-d)K
        counts.append(len(keep))
        if best is None or len(keep) < len(best):
            best = keep
    mean = float(np.mean(counts))
    centers = best
    shell_ok = bool(in_body(centers, A, b, 1 + delta, tol=1e-9).all()
                    and not in_body(centers, A, b, 1 - delta, strict=True, tol=1e-9).any())
    Apts = project_onto(centers, P, A, b) if use_projection else centers
    Apts = np.unique(np.round(Apts, 12), axis=0)

    # greedy cover of Apts by translates of rK
    Rem = Apts.copy()
    trans, step_ok = [], True
    while len(Rem):
        z = len(Rem)
        xs = Rem[rng.integers(0, z, candidates)]
        ts = sample_poly(P, rng, candidates) * r
        ctr = xs - ts
        D = Rem[None, :, :] - ctr[:, None, :]
        hit = in_body(D.reshape(-1, d), A, b, r, tol=1e-12).reshape(candidates, z)
        k = int(hit.sum(1).argmax())
        if hit[k].sum() < math.ceil(z / F - 1e-12):
            step_ok = False
        trans.append(ctr[k])
        Rem = Rem[~hit[k]]
    trans = np.array(trans)

    # boundary coverage by translates of (r+delta)K, and illumination
    bp = sample_boundary_poly(P, rng, 4000)
    scale = r + delta if boundary_scale_extra else r
    cov = np.zeros(len(bp), bool)
    illum = np.zeros(len(bp), bool)
    for y in trans:
        cov |= in_body(bp, A, b, scale, shift=y, tol=1e-12)
        illum |= in_body(bp - y, A, b, 1.0, strict=True)  # bp + (-y) in int K
    return {
        "retained_mean": mean, "retained_mean_bound": bound_mean,
        "retained_min": len(centers), "shell_ok": shell_ok,
        "net_points": len(Apts), "translates": len(trans),
        "worst_case_M": greedy_steps(len(Apts), Fr(F).limit_denominator(10**15)),
        "step_ok": step_ok, "boundary_covered": float(cov.mean()),
        "illuminated": float(illum.mean()),
    }


def sample_poly(P, rng, n):
    """Uniform points in convex polygon P via triangle fan."""
    tris = [(P[0], P[i], P[i + 1]) for i in range(1, len(P) - 1)]
    w = np.array([poly_area(np.array(t)) for t in tris])
    idx = rng.choice(len(tris), n, p=w / w.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    T = np.array(tris)[idx]
    return T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])


def sample_boundary_poly(P, rng, n):
    i = rng.integers(0, len(P), n)
    t = rng.random(n)[:, None]
    return P[i] + t * (P[(i + 1) % len(P)] - P[i])


def triangle_john():
    """Equilateral triangle with inradius 1 (John position), CCW."""
    ang = np.pi / 2 + 2 * np.pi * np.arange(3) / 3
    return 2 * np.c_[np.cos(ang), np.sin(ang)]


def random_polygon_containing_ball(rng, m=9):
    ang = np.sort(rng.random(m) * 2 * np.pi)
    rad = 1.0 + rng.random(m) * 2.5
    pts = np.c_[np.cos(ang), np.sin(ang)] * rad[:, None]
    pts = np.vstack([pts, 1.05 * np.c_[np.cos(np.arange(8) * np.pi / 4),
                                         np.sin(np.arange(8) * np.pi / 4)] / np.cos(np.pi / 8)])
    return convex_hull(pts)


def convex_hull(pts):
    pts = sorted(map(tuple, pts))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (
                (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])
            ) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


# ------------------------------------------------------- prior-bound table

def prior_bounds():
    d = 5
    out = {}
    # Lassak (n+1) n^(n-1) - (n-1)(n-2)^(n-1)
    out["Lassak"] = (d + 1) * d ** (d - 1) - (d - 1) * (d - 2) ** (d - 1)
    # Rogers-Zong with Rogers' optimized r_5 (ABP Prop. 'cor:hn and hns')
    xs = np.linspace(1e-6, 1 / d - 1e-9, 200001)
    r5 = float(np.min((1 + xs) ** d * (1 - d * np.log(xs))))
    out["Rogers-Zong binom(10,5)*r_5"] = math.floor(math.comb(2 * d, d) * r5)
    # ABP eq. (est with wj) with their quermassintegral estimates.
    out["ABP recomputed"] = abp_h5()
    # Gorodzha Prop. 3, eq. (8), minimized over delta in (0, 1/2).
    best = None
    for k in range(1, 50000):
        dl = k / 100000
        val = 1 + math.ceil(d * ((2 - 2 * dl) / (1 - 2 * dl)) ** d * math.log(4 / dl + 2))
        if best is None or val < best[0]:
            best = (val, dl)
    out["Gorodzha (8) optimized"] = best
    # Elementary: John ball + A5* lattice, illuminate bd K directly by -c,
    # delta -> 1^-:  floor(|Delta| * 2(5/d^4+10/d^2+1) / D) at d=1.
    X = simplex_volume_ratio_sq(d) / an_star_covol_sq_cov_radius_one(d)
    vals = [floor_c_sqrt(shell_factor(Fr(10**6 - k, 10**6), d), X) for k in (1, 10, 100)]
    out["John ball + lattice, direct illumination (delta->1)"] = min(vals)
    # Elementary separated-set packing in Euclidean norm (John), lambda -> 1
    volB5 = math.pi ** 2.5 / math.gamma(3.5)
    out["John ball separated-set packing (lambda->1)"] = math.floor(
        math.sqrt(float(simplex_volume_ratio_sq(d))) / volB5 * (3**d - 1))
    # Gorodzha argument but with the exact greedy recursion (not prior; a
    # sensitivity check isolating the gain of the John/lattice net).
    best2 = None
    for k in range(1, 500):
        dl = Fr(k, 1000)
        n_net = math.floor((4 / float(dl) + 2) ** d)
        F = ((2 - 2 * dl) / (1 - 2 * dl)) ** d
        m = greedy_steps(n_net, F)
        if best2 is None or m < best2[0]:
            best2 = (m, float(dl))
    out["Gorodzha net + exact greedy recursion (not prior)"] = best2
    return out


def abp_h5():
    d, R = 5, 5
    volB = math.pi ** 2.5 / math.gamma(3.5)
    V0 = math.sqrt(float(simplex_volume_ratio_sq(d)))
    w_T5 = 0.4215  # ABP Cor. mw upper bound
    W4 = volB * math.sqrt(2 * d * (d + 1)) * w_T5
    i, j, k = 2, 3, 4
    W3 = ((k - j) * (i + 1) * R**i * V0 + (j - i) * (k + 1) * R**k * W4) / ((k - i) * (j + 1) * R**j)
    W = [V0, V0, V0, W3, W4, volB]
    theta_over_volB = math.sqrt(6) * (35 / 72) ** 2.5
    return math.floor(theta_over_volB * sum(math.comb(d, t) * W[t] for t in range(d + 1)))


def check_symmetric_3d_minus_1():
    """Elementary bound for o-symmetric K: maximal lambda-separated set of bd K
    in the K-norm, packing (lambda/2)K translates in the shell
    (1+lambda/2)K minus int (1-lambda/2)K, gives I(K) <= floor(((2+l)^d-(2-l)^d)/l^d)."""
    rows = {}
    for d in (4, 5, 6, 7):
        l = Fr(10**9 - 1, 10**9)
        val = ((2 + l) ** d - (2 - l) ** d) / l**d
        rows[d] = (math.floor(val), 3**d - 1)
    return rows


# --------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    q = args.quick
    d = 5
    delta, eps = Fr(77, 625), Fr(1, 10**7)

    print("== 1. constants ==")
    V = check_simplex_volume(d)
    vol_delta = math.sqrt(float(simplex_volume_ratio_sq(d)))
    record("|Delta^5| equals 5^(5/2) 6^3/120",
           simplex_volume_ratio_sq(5) == Fr(5**5 * 6**6, 120**2), f"{vol_delta:.9f}")
    D2 = an_star_covol_sq_cov_radius_one(5)
    spec_D2 = 1 / (Fr(6) * Fr(35, 72) ** 5)
    record("D^2 matches spec 1/(sqrt6 (35/72)^(5/2))", D2 == spec_D2,
           f"D = {math.sqrt(float(D2)):.9f}")
    volB = math.pi ** 2.5 / math.gamma(3.5)
    theta = volB / math.sqrt(float(D2))
    record("A5* covering density vs ABP table (2.124286)",
           abs(theta - 2.124286) < 5e-7, f"theta = {theta:.7f}")
    for dd in (1, 2, 3, 4):
        Dd = math.sqrt(float(an_star_covol_sq_cov_radius_one(dd)))
        vb = math.pi ** (dd / 2) / math.gamma(dd / 2 + 1)
        print(f"   d={dd}: D={Dd:.6f}, density={vb / Dd:.6f}")
    record("A2* cell area = 3 sqrt3 / 2 (hexagon, circumradius 1)",
           abs(math.sqrt(float(an_star_covol_sq_cov_radius_one(2))) - 1.5 * math.sqrt(3)) < 1e-12, "")
    check_an_star(5, q)

    print("== 2. N and M exact ==")
    res = claimed_bound(delta, eps)
    record("N = 1816252", res["N"] == 1816252,
           f"N = {res['N']} (unfloored {res['N_real']:.7f})")
    record("r + delta < 1 and r > 0", res["r"] + delta < 1 and res["r"] > 0,
           f"r = {res['r']}, r+delta = 1 - 1e-7")
    record("M = 496", res["M"] == 496, f"F = {float(res['F']):.9f}, M = {res['M']}")
    mono = all((z + 1) - ceil_fr(Fr(z + 1) / res["F"]) >= z - ceil_fr(Fr(z) / res["F"])
               for z in range(0, 200000))
    record("z -> z - ceil(z/F) nondecreasing (worst case is valid), z < 2e5", mono,
           "checked; general proof: ceil grows by at most 1 per unit step")
    lem2 = 1 + math.ceil(float(res["F"]) * math.log(res["N"]))
    print(f"   (Lovasz-type 1+ceil(F ln N) would give {lem2})")
    # margin: how far is the claim from flipping
    for e2 in (Fr(1, 10**6), Fr(1, 10**5)):
        print(f"   eps={float(e2)}: M = {claimed_bound(delta, e2)['M']}")

    print("== 3. delta scan ==")
    scan = []
    for k in range(60, 200):
        dl = Fr(k, 1000)
        scan.append((claimed_bound(dl, eps)["M"], float(dl)))
    scan.sort()
    print("   best on grid 0.060..0.199:", scan[:5])
    fine = []
    for k in range(11800, 12800, 5):
        dl = Fr(k, 100000)
        fine.append((claimed_bound(dl, eps)["M"], float(dl)))
    fine.sort()
    print("   best on fine grid 0.118..0.128:", fine[:5])
    record("496 is attained by delta=77/625 and no grid point beats it",
           min(fine)[0] >= 496 and min(scan)[0] >= 496,
           f"min over scans = {min(min(fine), min(scan))}")

    print("== 4. geometric lemmas ==")
    check_averaging_lemma(V, q)
    rng = np.random.default_rng(3)
    tri = triangle_john()
    # covariogram identity for center x - t (and the reflected variant)
    U = tri * 0.7
    hs = [np.array([0.3, -0.2]), np.array([-0.5, 0.4]), np.array([0.8, 0.1])]
    T = 100000 if q else 400000
    for h in hs:
        g = covariogram(U, h)
        t = sample_poly(U, rng, T)
        AU, bU = poly_hrep(U)
        # x - y = h ; y in x - t + U  <=>  -h + t in U
        p_minus = in_body(t - h, AU, bU).mean()
        se = math.sqrt(max(p_minus * (1 - p_minus), 1e-12) / T)
        record(f"P[y in x-t+U] = g(x-y)/|U| at h={h.tolist()}",
               abs(p_minus - g / poly_area(U)) < 5 * se,
               f"MC {p_minus:.5f} vs {g / poly_area(U):.5f}")

    print("== 5. end-to-end in d=2 ==")
    bodies = {"John triangle": triangle_john()}
    for i in range(2 if q else 4):
        bodies[f"random polygon {i}"] = random_polygon_containing_ball(rng)
    for name, P in bodies.items():
        dl = 0.3
        out = pipeline_2d(P, dl, 1e-7, rng, n_shift=20 if q else 60)
        ok = (out["shell_ok"] and out["step_ok"] and out["boundary_covered"] == 1.0
              and out["illuminated"] == 1.0
              and out["translates"] <= out["worst_case_M"]
              and out["retained_mean"] <= out["retained_mean_bound"] * 1.05)
        record(f"2D pipeline on {name}", ok, json.dumps(out))

    print("== 6. negative controls (each must be rejected) ==")
    neg = []
    # NC1: drop the 1e-7: r + delta = 1, copies are not smaller homothets.
    r0 = 1 - delta
    neg.append(("eps = 0 makes r+delta = 1 (not a smaller homothet)", not (r0 + delta < 1)))
    # NC2: floor instead of ceil -> no guaranteed progress below F.
    neg.append(("floor(z/F) recursion stalls", greedy_steps(1816252, res["F"], "floor") is None))
    # NC3: wrong claims are rejected by the exact checks.
    neg.append(("claim M=495 rejected", res["M"] != 495))
    neg.append(("claim N=1816251 rejected", res["N"] != 1816251))
    # NC4: wrong lattice constant (Z^5 scaled to covering radius 1:
    # covolume (2/sqrt5)^5) changes N and M.
    X_z5 = simplex_volume_ratio_sq(5) / (Fr(4, 5) ** 5)
    N_z5 = floor_c_sqrt(shell_factor(delta, 5), X_z5)
    M_z5 = greedy_steps(N_z5, res["F"])
    neg.append((f"Z^5 lattice instead of A5* gives N={N_z5}, M={M_z5} != 496", M_z5 != 496))
    # NC5: wrong covering radius claim (5/12 instead of 35/72) contradicted
    # by an explicit point at distance^2 35/72 from the lattice.
    neg.append(("covering radius^2 = 5/12 contradicted by deep hole 35/72",
                min_cut_sq([Fr(i, 6) for i in range(6)]) > Fr(5, 12)))
    # NC6: reflected centre x + t breaks the covariogram identity for a triangle.
    h = np.array([0.8, 0.1])
    g = covariogram(U, h) / poly_area(U)
    t = sample_poly(U, rng, 400000)
    AU, bU = poly_hrep(U)
    # y in x + t + U  <=>  -h - t in U
    p_plus = in_body(-h - t, AU, bU).mean()
    se = math.sqrt(p_plus * (1 - p_plus) / 400000)
    neg.append((f"centre x+t: P={p_plus:.4f} vs g/|U|={g:.4f} differs",
                abs(p_plus - g) > 10 * se))
    # NC7: B not inside K -> a retained centre can sit in int (1-delta)K.
    Pthin = np.array([[-3, -0.3], [3, -0.3], [3, 0.3], [-3, 0.3]], float)
    At, bt = poly_hrep(Pthin)
    c = np.array([[0.0, 0.0]])
    in_inner = in_body(c, At, bt, 1 - 0.5, strict=True).all()
    neg.append(("without B subset K a retained centre lies in int (1-delta)K",
                bool(in_inner and dist_to_boundary(c, Pthin)[0] <= 0.5)))
    # NC8: skip projection -> R + rK leaves (1+r)K, so Cauchy-Schwarz support fails.
    A_, b_ = poly_hrep(tri)
    delta2 = 0.3
    c_out = tri[0] + (delta2 / 2) * tri[0] / np.linalg.norm(tri[0])
    r_ = 1 - 0.3 - 1e-7
    test = c_out + r_ * tri
    neg.append(("unprojected centre: c + rK not inside (1+r)K",
                np.linalg.norm(c_out - tri[0]) < delta2 and
                not in_body(test, A_, b_, 1 + r_, tol=1e-12).all()))
    # NC9: covering the net A by rK does not cover bd K at scale r; +delta is
    # needed. Deterministic: a = midpoint of edge v0v1, translate y + rK with
    # a at its vertex r*v2, boundary point x = a + delta*e on the same edge.
    v0, v1, v2 = tri
    a = (v0 + v1) / 2
    e = (v1 - v0) / np.linalg.norm(v1 - v0)
    dl = 0.3
    r_ = 1 - dl - 1e-7
    y = a - r_ * v2
    x = a + dl * e
    on_bd = dist_to_boundary(x[None], tri)[0] < 1e-12
    in_r = in_body(x[None], A_, b_, r_, shift=y, tol=1e-12)[0]
    in_rd = in_body(x[None], A_, b_, r_ + dl, shift=y, tol=1e-12)[0]
    neg.append(("scale r (not r+delta): bd point within delta of the net is missed",
                bool(on_bd and in_body(a[None], A_, b_, r_, shift=y, tol=1e-12)[0]
                     and not in_r)))
    record("same configuration is covered at scale r+delta", bool(in_rd), "")
    for name, rejected in neg:
        record(f"NEG {name}", rejected, "rejected" if rejected else "NOT rejected")

    print("== 7. prior bounds for d=5 ==")
    pb = prior_bounds()
    for k, v in pb.items():
        print(f"   {k}: {v}")
    record("ABP recomputation gives 933", pb["ABP recomputed"] == 933, str(pb["ABP recomputed"]))
    prior_vals = [pb["Lassak"], pb["Rogers-Zong binom(10,5)*r_5"], pb["ABP recomputed"],
                  pb["Gorodzha (8) optimized"][0],
                  pb["John ball + lattice, direct illumination (delta->1)"],
                  pb["John ball separated-set packing (lambda->1)"]]
    record("no checked prior bound is <= 496", min(prior_vals) > 496, f"min = {min(prior_vals)}")
    sym = check_symmetric_3d_minus_1()
    print("   symmetric elementary bound floor(((2+l)^d-(2-l)^d)/l^d), l->1:", sym)
    record("symmetric elementary bound equals 3^d-1 and 242 < 262 for d=5",
           sym[5][0] == 242 and 242 < 262, str(sym))

    nfail = sum(not r["ok"] for r in RESULTS)
    print(f"== {len(RESULTS) - nfail}/{len(RESULTS)} checks passed ==")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"claim": "H_5 <= 496", "N": res["N"], "M": res["M"],
                       "F": float(res["F"]), "prior_bounds": {k: v for k, v in pb.items()},
                       "results": RESULTS}, fh, indent=1, default=str)
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
