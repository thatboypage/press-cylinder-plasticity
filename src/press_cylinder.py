"""The hydraulic cylinder of my final-year 10-tonne press, re-checked with the elastoplastic solver.

Design data from the project report (Olanite, B.Eng. project, University of Ilorin, 2024, section 3.6):
  bore 42.23 mm, outer diameter 57.37 mm (wall 7.57 mm), working pressure 70 MPa, closed-ended cylinder,
  tube material St-42 structural steel (E = 210 GPa, nu = 0.3, tensile strength 415 MPa).
The report gives no yield strength; St-42 sits between S235 and S275, so 255 MPa is used and 235-275 MPa is swept.
Perfectly plastic (no hardening), which is conservative.

Model: axisymmetric strip of the wall (r from a to b, small height), Q8 elements with reduced integration; bottom
fixed axially; the top kept plane (all its axial displacements tied to one unknown) and loaded by the end-cap force
p * a^2 / 2 per radian, so the cylinder is closed-ended (generalised plane strain).
"""
import sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from fem import Model, VonMises, quad_mesh, edge_pressure, von_mises
import analytical as an

DI, DO, P_WORK = 42.23, 57.37, 70.0
a, b = DI / 2, DO / 2
E, NU, SY = 210e3, 0.3, 255.0


def build(sy, nr=32, H=0.0):
    h = (b - a) / 4
    X, el, S, T = quad_mesh(nr, 1, lambda s, t: (a + (b - a) * s, h * t), 'Q8')
    dm = np.arange(2 * len(X)).reshape(-1, 2)
    top = np.isclose(T, 1)
    dm[top, 1] = dm[top, 1][0]                                   # plane top: one shared axial unknown
    _, inv = np.unique(dm, return_inverse=True); dm = inv.reshape(dm.shape)
    m = Model(X, el, VonMises(E, NU, sy, H), 'axisym', 'Q8', dofmap=dm)
    f = edge_pressure(m, [[el[0][0], el[0][7], el[0][3]]], 1.0)  # bore = edge s = 0 of the first element
    f[dm[top, 1][0]] += a ** 2 / 2                              # end-cap thrust per unit pressure, per radian
    fixed = np.unique(dm[np.isclose(T, 0), 1])
    outer = np.where(np.isclose(S, 1) & np.isclose(T, 0))[0][0]
    return m, f, fixed, outer


def load_path(m, f, fixed, levels, u=None):
    u = np.zeros(m.ndof) if u is None else u
    for p in levels:
        u, _ = m.solve_increment(u, p * f, fixed)
    return u


def bore_stress(m):
    """Stresses at the Gauss points nearest the bore, averaged: [sr, sz, st, trz]."""
    r = m.gx[..., 0]
    sel = np.isclose(r, r.min())
    return m.sig[sel].mean(0)


def profile(m):
    r = m.gx[..., 0].ravel(); s = m.sig.reshape(-1, 4)
    o = np.argsort(r)
    return r[o], s[o]


def main():
    out = {}
    # 1) elastic check against Lame at the working pressure
    m, f, fx, _ = build(sy=1e9)
    load_path(m, f, fx, [P_WORK])
    sr, sz, st, _ = bore_stress(m)
    r_g = m.gx[..., 0]; rb = r_g.min()
    ar, at, az = an.lame(np.array([rb]), P_WORK, a, b)
    out['elastic_at_70MPa'] = dict(fe_hoop_near_bore=st, lame_hoop_near_bore=float(at[0]), fe_axial=sz, lame_axial=float(az[0]),
                                   lame_hoop_at_bore=float(an.lame(np.array([a]), P_WORK, a, b)[1][0]),
                                   lame_von_mises_at_bore=float(np.sqrt(3) * P_WORK * b ** 2 / (b ** 2 - a ** 2)),
                                   report_hoop_value=128.4)
    r_el, s_el = profile(m)

    # 2) elastic-plastic response for the assumed yield strength: first yield, plastic zone at 70 MPa, collapse
    rows = []
    for sy in (235.0, 255.0, 275.0):
        m, f, fx, outer = build(sy)
        u = np.zeros(m.ndof); first, curve = None, []
        for p in np.linspace(1, 0.999 * an.limit_pressure(sy, a, b), 200):
            try:
                u, _ = m.solve_increment(u, p * f, fx)
            except RuntimeError:
                break
            if first is None and m.yielded.any():
                first = p
            curve.append((p, u[m.dofmap[outer, 0]]))
        m70, f70, fx70, _ = build(sy)
        load_path(m70, f70, fx70, np.linspace(5, P_WORK, 14))
        rp = m70.gx[..., 0][m70.yielded]
        rows.append(dict(yield_MPa=sy, first_yield_fe=first, first_yield_exact=an.first_yield_closed(sy, a, b),
                         plastic_depth_at_70_fe_mm=float(rp.max() - a) if rp.size else 0.0,
                         plastic_depth_at_70_analytical_mm=an.plastic_radius(P_WORK, sy, a, b) - a,
                         collapse_fe_last_converged=curve[-1][0], collapse_analytical=an.limit_pressure(sy, a, b),
                         margin_against_collapse=an.limit_pressure(sy, a, b) / P_WORK))
        if sy == SY:
            out['pressure_displacement'] = curve
            r_70, s_70 = profile(m70)
    Y = pd.DataFrame(rows)
    print(Y.round(2).to_string(index=False))
    Y.to_csv('results/press_yield_sweep.csv', index=False)

    # 3) autofrettage: pressurise to pA, release, then return to the working pressure
    py = an.first_yield_closed(SY, a, b)
    rows, prof = [], {}
    for pA in np.r_[np.arange(75, 90, 2.5), 88.0]:
        m, f, fx, _ = build(SY)
        u = load_path(m, f, fx, np.linspace(5, pA, 16))
        al_load = m.alpha.copy()
        u = load_path(m, f, fx, np.linspace(pA, 0, 16)[1:], u)
        reverse = bool((m.alpha > al_load + 1e-12).any())
        res = bore_stress(m).copy(); rr, sres = profile(m)
        al0 = m.alpha.copy()
        u = load_path(m, f, fx, np.linspace(0, P_WORK, 15)[1:], u)
        new_plastic = bool((m.alpha > al0 + 1e-12).any())
        vm70 = float(von_mises(m.sig).max())
        rows.append(dict(autofrettage_MPa=pA, residual_hoop_bore=res[2], reverse_yield_on_release=reverse,
                         yields_again_at_70=new_plastic, max_von_mises_at_70=vm70,
                         plastic_depth_mm=float(m.gx[..., 0][al_load > 0].max() - a) if (al_load > 0).any() else 0.0))
        prof[float(pA)] = dict(r=rr.tolist(), residual=sres.tolist(), at70=profile(m)[1].tolist())
    A = pd.DataFrame(rows)
    print(A.round(2).to_string(index=False))
    A.to_csv('results/press_autofrettage.csv', index=False)
    out.update(first_yield_exact=py, profiles=dict(elastic=dict(r=r_el.tolist(), s=s_el.tolist()),
                                                     at70=dict(r=r_70.tolist(), s=s_70.tolist())),
               autofrettage_profiles=prof, yield_sweep=rows and Y.to_dict('records'))
    print(json.dumps(out['elastic_at_70MPa'], indent=1, default=float))
    json.dump(out, open('results/press_cylinder.json', 'w'), default=float)


if __name__ == '__main__':
    main()
