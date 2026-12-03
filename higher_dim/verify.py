"""Certify the three lattice bounds and the numerical comparisons in the proof."""

from fractions import Fraction as Q
from math import factorial, isqrt


# dimension, density bound in millionths, 2500 * radius, translates,
# denominator of the comparison parameter, comparison bound
CASES = [
    (6, 2464806, 245, 1319, 32, 2277),
    (7, 2900029, 202, 3329, 39, 5469),
    (8, 3142207, 170, 8073, 45, 12811),
]


def arctan_sum(reciprocal, terms):
    return sum(Q((-1) ** k, (2*k + 1) * reciprocal ** (2*k + 1))
               for k in range(terms))


def unit_ball_volume_lower(d):
    # Alternating series and Machin's identity give a strict lower bound.
    machin_lower = 16 * arctan_sum(5, 10) - 4 * arctan_sum(239, 3)
    pi_lower = Q(3141592653589, 10**12)
    assert pi_lower < machin_lower
    volume = Q(2 if d % 2 else 1)
    for k in range(2 + d % 2, d + 1, 2):
        volume *= 2 * pi_lower / k
    return volume


def shell_bound(d, u, density):
    volume_squared = Q(d**d * (d+1)**(d+1), factorial(d)**2)
    shell = ((1+u)**d - (1-u)**d) / u**d
    squared = volume_squared * (density * shell / unit_ball_volume_lower(d))**2
    return isqrt(squared.numerator // squared.denominator)


def greedy_count(d, r, points):
    proportion = (r / (1+r))**d
    a, b = proportion.as_integer_ratio()
    steps = 0
    while points:
        points -= (points*a + b-1) // b
        steps += 1
    return steps


def check_comparison(d, denominator, prior):
    # Bracket the logarithm between the two consecutive ceiling thresholds.
    u = Q(1, denominator)
    factor = d * ((2-2*u)/(1-2*u))**d
    lower, upper = (prior-2) / factor, (prior-1) / factor
    assert 0 < lower < 42
    exp_lower_partial = sum(lower**k / factorial(k) for k in range(41))
    remainder_bound = lower**41 / factorial(41) / (1-lower/42)
    assert exp_lower_partial + remainder_bound < 4/u+2
    assert 4/u+2 < sum(upper**k / factorial(k) for k in range(41))


if __name__ == "__main__":
    for d, density, radius, count, denominator, prior in CASES:
        u = Q(radius, 2500)
        eta = Q(1, 10**7)
        r = 1-u-eta
        n = shell_bound(d, u, Q(density, 10**6))
        assert 0 < r < 1-u
        assert greedy_count(d, r, n) == count
        check_comparison(d, denominator, prior)
        print(f"d={d}  representatives<={n}  translates<={count}  comparison<={prior}")
