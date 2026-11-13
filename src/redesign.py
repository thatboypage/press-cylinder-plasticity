"""Corrected design of the press cylinder for 70 MPa, sized against yield (the usual basis for ductile steel) and
confirmed with the finite element model.

Criteria: (1) the bore does not yield below 1.5 x 70 MPa; (2) the cylinder does not collapse below 2 x 70 MPa.
Options: A) keep St-42 (yield 255 MPa) and thicken the wall; B) keep the 7.57 mm wall and use a stronger steel;
C) keep both and autofrettage (shown for comparison: it stops yielding in service but does not raise collapse).
"""
import sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from press_cylinder import build, a, b, SY, P_WORK
import analytical as an

N_Y, N_C = 1.5, 2.0


def outer_for_first_yield(p, sy):      # first_yield_closed = sy (1 - a^2/b^2)/sqrt(3)
    return a / np.sqrt(1 - p * np.sqrt(3) / sy)


def outer_for_collapse(p, sy):          # limit = 2 sy/sqrt(3) ln(b/a)
    return a * np.exp(p * np.sqrt(3) / (2 * sy))


def fe_check(sy, bo, pA=None):
    """First yield and collapse pressure from the finite element model (optionally after autofrettage to pA)."""
    m, f, fx, _ = build(sy, bo=bo)
    u = np.zeros(m.ndof)
    if pA is not None:
        for p in np.r_[np.linspace(5, pA, 16), np.linspace(pA, 0, 16)[1:]]:
            u, _ = m.solve_increment(u, p * f, fx)
    al0 = m.alpha.copy()
    plim = an.limit_pressure(sy, a, bo)
    first = last = None
    for p in np.linspace(1, 0.999 * plim, 300):
        try:
            u, _ = m.solve_increment(u, p * f, fx)
        except RuntimeError:
            break
        if first is None and (m.alpha > al0 + 1e-12).any():
            first = p
        last = p
    return first, last


def main():
    sy_B = max(N_Y * P_WORK * np.sqrt(3) / (1 - a ** 2 / b ** 2), N_C * P_WORK * np.sqrt(3) / (2 * np.log(b / a)))
    options = [('As built (St-42, 7.57 mm wall)', SY, b, None),
               ('A: St-42, thicker wall (meets both)', SY, max(outer_for_first_yield(N_Y * P_WORK, SY), outer_for_collapse(N_C * P_WORK, SY)), None),
               ('(A sized for collapse only: fails the yield margin)', SY, outer_for_collapse(N_C * P_WORK, SY), None),
               (f'B: 7.57 mm wall, steel yield {np.ceil(sy_B / 5) * 5:.0f} MPa', np.ceil(sy_B / 5) * 5, b, None),
               ('C: St-42, 7.57 mm wall, autofrettage at 80 MPa', SY, b, 80.0)]
    rows = []
    for name, sy, bo, pA in options:
        fy, fc = fe_check(sy, bo, pA)
        rows.append(dict(option=name, yield_MPa=sy, wall_mm=bo - a, outer_diameter_mm=2 * bo,
                         first_yield_fe=fy, collapse_fe=fc, collapse_exact=an.limit_pressure(sy, a, bo),
                         yield_margin=fy / P_WORK if fy else np.nan, collapse_margin=fc / P_WORK))
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(T.round(2).to_string(index=False))
    T.to_csv('results/redesign.csv', index=False)


if __name__ == '__main__':
    main()
