"""Closed-form results for a thick cylinder under internal pressure p (inner radius a, outer radius b).

Elastic: Lame. Elastic-plastic: the classical solution for an elastic-perfectly plastic cylinder in which the
yield condition in the plastic zone a < r < c is sigma_t - sigma_r = 2k, with k = sy/sqrt(3) (von Mises, with the
axial stress equal to the mean of the other two, exact for an incompressible material and very close otherwise;
Hill, The Mathematical Theory of Plasticity, 1950, ch. V).
"""
import numpy as np


def lame(r, p, a, b, closed=True):
    A = p * a ** 2 / (b ** 2 - a ** 2)
    B = A * b ** 2
    sr, st = A - B / r ** 2, A + B / r ** 2
    sz = A * np.ones_like(r) if closed else None
    return sr, st, sz


def first_yield_closed(sy, a, b):
    """Pressure at which the bore reaches von Mises yield, closed-ended cylinder (sz = mean, so q = sqrt(3) B / a^2)."""
    return sy * (1 - a ** 2 / b ** 2) / np.sqrt(3)


def limit_pressure(sy, a, b):
    return 2 * sy / np.sqrt(3) * np.log(b / a)


def pressure_for_plastic_radius(c, sy, a, b):
    k = sy / np.sqrt(3)
    return k * (1 - c ** 2 / b ** 2) + 2 * k * np.log(c / a)


def plastic_radius(p, sy, a, b):
    if p <= pressure_for_plastic_radius(a, sy, a, b):
        return a
    lo, hi = a, b
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if pressure_for_plastic_radius(m, sy, a, b) < p else (lo, m)
    return (lo + hi) / 2


def elastic_plastic_stress(r, p, sy, a, b):
    """sigma_r, sigma_t, sigma_z for the partly plastic cylinder (closed ends)."""
    k = sy / np.sqrt(3)
    c = plastic_radius(p, sy, a, b)
    r = np.asarray(r, float)
    pc = k * (1 - c ** 2 / b ** 2)
    sr_e, st_e, sz_e = lame(r, pc, c, b)
    sr_p = -pc + 2 * k * np.log(r / c)
    st_p = sr_p + 2 * k
    plastic = r < c
    sr = np.where(plastic, sr_p, sr_e)
    st = np.where(plastic, st_p, st_e)
    return sr, st, (sr + st) / 2, c


def outer_displacement(p, E, nu, sy, a, b, plane_strain=False):
    """Radial displacement of the outer surface. Closed ends, or plane strain (ez = 0)."""
    k = sy / np.sqrt(3)
    c = plastic_radius(p, sy, a, b)
    pc = p if c == a else k * (1 - c ** 2 / b ** 2)
    A = pc * c ** 2 / (b ** 2 - c ** 2)            # Lame constant of the elastic outer ring c < r < b
    if plane_strain:
        return 2 * (1 - nu ** 2) * A * b / E
    return (2 - nu) * A * b / E
