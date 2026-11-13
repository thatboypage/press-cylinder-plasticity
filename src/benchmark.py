"""Verification: the standard thick-cylinder benchmark for elastoplastic finite element codes
(plane strain, a = 100 mm, b = 200 mm, E = 210 GPa, nu = 0.3, sy = 240 MPa, perfectly plastic; as in de Souza Neto,
Peric & Owen, Computational Methods for Plasticity, 2008, section 7.5).
Checks: pressure vs outer displacement against the analytical solution, the limit pressure 2 sy/sqrt(3) ln(b/a),
mesh convergence, Q8 reduced vs Q4 full integration (volumetric locking), and the Newton convergence rate."""
import sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from fem import Model, VonMises, quad_mesh, edge_pressure
import analytical as an

a, b, E, nu, sy = 100.0, 200.0, 210e3, 0.3, 240.0
P_LIM = an.limit_pressure(sy, a, b)


def build(nr, nt, etype):
    mapping = lambda s, t: ((a + (b - a) * s) * np.cos(np.pi / 2 * t), (a + (b - a) * s) * np.sin(np.pi / 2 * t))
    X, el, S, T = quad_mesh(nr, nt, mapping, etype)
    m = Model(X, el, VonMises(E, nu, sy), 'plane_strain', etype)
    ne = nt
    inner = [[e[0], e[7], e[3]] if etype == 'Q8' else [e[0], e[3]] for e in el[:ne]]   # elements i = 0 (s = 0)
    fixed = np.r_[m.dofmap[np.isclose(T, 0), 1], m.dofmap[np.isclose(T, 1), 0]]
    tip = np.where(np.isclose(S, 1) & np.isclose(T, 0))[0][0]
    return m, edge_pressure(m, inner, 1.0), fixed, tip


def run(nr, nt, etype, loads):
    m, f1, fixed, tip = build(nr, nt, etype)
    u = np.zeros(m.ndof); out, conv = [], []
    for p in loads:
        try:
            u, hist = m.solve_increment(u, p * f1, fixed)
        except RuntimeError:
            break
        out.append((p, u[m.dofmap[tip, 0]], m.yielded.mean())); conv.append(hist)
    return np.array(out), conv


def main():
    loads = np.r_[np.linspace(0, 0.85, 18)[1:], np.linspace(0.86, 0.99, 14), 0.995, 0.999, 1.0, 1.02, 1.05, 1.1, 1.15, 1.2] * P_LIM
    rows, curves = [], {}
    for etype, nr, nt in [('Q8', 4, 2), ('Q8', 8, 4), ('Q8', 16, 8), ('Q4', 16, 8)]:
        res, conv = run(nr, nt, etype, loads)
        curves[f'{etype}_{nr}x{nt}'] = res.tolist()
        ref = np.array([an.outer_displacement(p, E, nu, sy, a, b, plane_strain=True) for p in res[:, 0]])
        sel = res[:, 0] <= 0.95 * P_LIM
        rows.append(dict(element=etype, mesh=f'{nr}x{nt}', max_pressure_carried_pct_of_limit=100 * res[-1, 0] / P_LIM,
                         max_err_u_pct_up_to_95pct=float(np.max(np.abs(res[sel, 1] / ref[sel] - 1)) * 100)))
        if etype == 'Q8' and nr == 8:
            # Newton convergence history at one load level well into the plastic range
            k = int(np.argmin(np.abs(res[:, 0] - 0.9 * P_LIM)))
            newton = dict(load_pct=100 * res[k, 0] / P_LIM, residuals=conv[k])
    T = pd.DataFrame(rows)
    print(T.round(3).to_string(index=False))
    print('limit pressure (analytical) %.2f MPa' % P_LIM)
    print('Newton residuals at %.0f%% of limit:' % newton['load_pct'], ['%.1e' % r for r in newton['residuals']])
    T.to_csv('results/benchmark.csv', index=False)
    json.dump(dict(limit_pressure_MPa=P_LIM, curves=curves, newton=newton), open('results/benchmark.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
