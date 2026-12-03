"""Exact arithmetic for the projected boundary net in dimension five."""
from fractions import Fraction
from math import ceil, factorial, isqrt

DIMENSION = 5
DELTA = Fraction(77, 625)
RADIUS = 1 - DELTA - Fraction(1, 10**7)


def squared_volume_ratio():
    """Square of Ball's volume bound divided by the squared cell volume."""
    n = DIMENSION
    m = n + 1
    volume_squared = Fraction(n**n * m**m, factorial(n)**2)
    lattice_radius_squared = Fraction(m**2 - 1, 12 * m)
    return volume_squared * m * lattice_radius_squared**n


def shell_count(delta):
    n = DIMENSION
    shell = ((1 + delta)**n - (1 - delta)**n) / delta**n
    squared = squared_volume_ratio() * shell**2
    count = isqrt(squared.numerator // squared.denominator)
    assert count**2 <= squared < (count + 1)**2
    return count


def remaining_counts(size, radius):
    fraction_covered = (radius / (1 + radius))**DIMENSION
    counts = [size]
    while counts[-1]:
        previous = counts[-1]
        counts.append(previous - ceil(previous * fraction_covered))
    return counts


def main():
    assert 0 < RADIUS < 1 - DELTA
    assert squared_volume_ratio() == Fraction(6565234375, 3981312)
    scale_centers = Fraction(1, 8)
    full_body_scale = 1 - scale_centers * (1 - RADIUS - DELTA)
    assert full_body_scale == 1 - Fraction(1, 80_000_000)
    assert scale_centers * (1 + DIMENSION + RADIUS) < full_body_scale < 1
    size = shell_count(DELTA)
    assert size == 1816252
    counts = remaining_counts(size, RADIUS)
    assert len(counts) - 1 == 496
    assert [counts[i] for i in (100, 200, 300, 400, 495, 496)] == [
        191305, 20130, 2100, 201, 1, 0
    ]
    # Evaluate the earlier published formula (8) at delta = 1/27.
    # exp(4.7005) > 110 by a positive partial sum of its Taylor series.
    parameter = Fraction(1, 27)
    ratio = (2 - 2 * parameter) / (1 - 2 * parameter)
    argument = 4 / parameter + 2
    assert (ratio, argument) == (Fraction(52, 25), 110)
    log_upper = Fraction(47005, 10000)
    assert sum(log_upper**i / factorial(i) for i in range(21)) > argument
    assert 1 + ceil(5 * ratio**5 * log_upper) == 917
    print(f"Boundary net <= {size}; greedy steps = {len(counts) - 1}; H_5 <= 496")


if __name__ == "__main__":
    main()
