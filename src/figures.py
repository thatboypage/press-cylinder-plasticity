import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, 'src')
import analytical as an
from fem import von_mises
from press_cylinder import a, b, E, NU, SY, P_WORK

BLUE, LBLUE, ORANGE, GRAY, LGRAY, INK, INK2, RED = '#2a78d6', '#9cc3ee', '#eb6834', '#8a8984', '#c9c8c2', '#0b0b0b', '#52514e', '#c43c3c'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': LGRAY, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#ecebe7', 'grid.linewidth': 0.8, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})

# ---------------- Fig 1: verification benchmark
B = json.load(open('results/benchmark.json'))
ab, bb, Eb, nub, syb = 100.0, 200.0, 210e3, 0.3, 240.0
PL = B['limit_pressure_MPa']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
pp = np.linspace(1, 0.9999 * PL, 400)
a1.plot([an.outer_displacement(p, Eb, nub, syb, ab, bb, True) for p in pp], pp, color=INK, lw=2.2, label='analytical (Hill)')
for key, col, lab in [('Q8_4x2', LBLUE, 'Q8, 4x2 mesh'), ('Q8_16x8', BLUE, 'Q8, 16x8 mesh'), ('Q4_16x8', ORANGE, 'Q4 full integration, 16x8')]:
    c = np.array(B['curves'][key])
    a1.plot(c[:, 1], c[:, 0], 'o' if key != 'Q4_16x8' else 's', ms=3.5, color=col, label=lab)
a1.axhline(PL, color=GRAY, ls='--', lw=1); a1.text(0.012, PL + 4, f'exact limit pressure {PL:.1f} MPa', color=INK2, fontsize=8.5)
a1.set_xscale('log'); a1.set_xlim(0.01, 60); a1.set_ylim(0, 1.3 * PL)
a1.set_xlabel('Radial displacement of outer surface (mm, log scale)'); a1.set_ylabel('Internal pressure (MPa)')
a1.legend(fontsize=8.5, frameon=False, loc='lower right')
a1.set_title('Benchmark: plane-strain cylinder, b/a = 2. Q8 stops at the exact limit;\nQ4 with full integration locks and carries 20% more',
             loc='left', fontsize=10, color=INK)
r = B['newton']['residuals']
a2.semilogy(range(len(r)), r, 'o-', color=BLUE)
a2.set_xlabel('Newton iteration'); a2.set_ylabel('Relative residual')
a2.set_xticks(range(len(r)))
a2.set_title(f"Quadratic convergence at {B['newton']['load_pct']:.0f}% of the limit load\n(consistent elastoplastic tangent)",
             loc='left', fontsize=10, color=INK)
plt.tight_layout(); plt.savefig('figures/fig1_benchmark.png', dpi=160); plt.close()

# ---------------- Fig 2: the press cylinder
R = json.load(open('results/press_cylinder.json'))
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.6))
c = np.array(R['pressure_displacement'])
a1.plot(c[:, 1] * 1e3, c[:, 0], color=BLUE, lw=2)
py, pl = an.first_yield_closed(SY, a, b), an.limit_pressure(SY, a, b)
for y, lab, col in [(P_WORK, 'working pressure 70 MPa', INK), (py, f'first yield at bore {py:.1f} MPa', ORANGE), (pl, f'collapse {pl:.1f} MPa', RED)]:
    a1.axhline(y, color=col, ls='--', lw=1)
    a1.text(c[-1, 1] * 1e3 * 0.98, y + (-3.6 if col == ORANGE else 1.2), lab, ha='right', fontsize=8.5, color=col)
a1.set_xlabel('Radial displacement of outer surface (µm)'); a1.set_ylabel('Internal pressure (MPa)')
a1.set_ylim(0, 100)
a1.set_title('Pressure-expansion curve (yield 255 MPa)', loc='left', fontsize=10, color=INK)

rr = np.linspace(a, b, 200)
sr, st, sz = an.lame(rr, P_WORK, a, b)
vm_l = np.sqrt(3) * P_WORK * a ** 2 * b ** 2 / (b ** 2 - a ** 2) / rr ** 2
a2.plot(rr, vm_l, color=GRAY, lw=2, label='elastic (Lamé)')
pr = R['profiles']['at70']; s70 = np.array(pr['s'])
a2.plot(pr['r'], von_mises(s70), 'o', ms=3, color=BLUE, label='finite element, elastoplastic')
a2.plot(rr, st, color=LGRAY, lw=1.2, ls=':', label='hoop stress (Lamé)')
a2.axhline(SY, color=ORANGE, ls='--', lw=1); a2.text(b, SY + 4, 'yield 255 MPa', ha='right', fontsize=8.5, color=ORANGE)
a2.axhline(128.4, color=RED, ls='-.', lw=1); a2.text(b, 128.4 + 4, 'hoop stress in the report: 128.4 MPa', ha='right', fontsize=8.5, color=RED)
a2.set_xlabel('Radius (mm)'); a2.set_ylabel('Stress (MPa)'); a2.set_ylim(0, 300)
a2.legend(fontsize=8, frameon=False, loc='lower left')
a2.set_title('At 70 MPa the bore reaches yield', loc='left', fontsize=10, color=INK)

P80 = R['autofrettage_profiles']['80.0']
rr_, res, at70 = np.array(P80['r']), np.array(P80['residual']), np.array(P80['at70'])
a3.plot(rr_, res[:, 2], color=ORANGE, lw=2, label='residual hoop stress after 80 MPa')
a3.plot(rr_, von_mises(at70), color=BLUE, lw=2, label='von Mises at 70 MPa, after autofrettage')
a3.plot(rr, vm_l, color=GRAY, lw=1.5, ls='--', label='von Mises at 70 MPa, without (elastic calculation)')
a3.axhline(SY, color=ORANGE, ls='--', lw=1); a3.axhline(0, color=LGRAY, lw=1)
a3.set_xlabel('Radius (mm)'); a3.set_ylabel('Stress (MPa)'); a3.set_ylim(-80, 300)
a3.legend(fontsize=8, frameon=False, loc='center right')
a3.set_title('Autofrettage at 80 MPa: operation becomes fully elastic', loc='left', fontsize=10, color=INK)
fig.text(0.01, 0.01, 'Closed-ended cylinder, bore 42.23 mm, outer diameter 57.37 mm, St-42 assumed (yield 255 MPa, perfectly plastic). '
         'Axisymmetric Q8 model written from scratch.', fontsize=7.5, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig('figures/fig2_press_cylinder.png', dpi=160); plt.close()
print('saved')
