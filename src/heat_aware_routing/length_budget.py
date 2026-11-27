"""Integer relaxation and original-length checks for walking budgets."""

from fractions import Fraction
import math


def floor_scaled_length(length_m: float, scale: int) -> int:
    numerator, denominator = length_m.as_integer_ratio()
    return numerator * scale // denominator


def fits_budget(lengths_m: list[float], maximum_length_m: float) -> bool:
    total = math.fsum(lengths_m)
    if total != maximum_length_m:
        return total < maximum_length_m
    # A floating-point tie can hide an excess smaller than one unit in the last place.
    return sum(Fraction(length) for length in lengths_m) <= Fraction(maximum_length_m)
