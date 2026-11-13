# Re-checking my hydraulic press cylinder with an elastoplastic finite element solver

For my final-year project I designed and built a 10-tonne hydraulic press. Its cylinder was sized by hand. Here I wrote a nonlinear finite element solver from scratch, verified it against the standard plasticity benchmark, and used it to re-check that cylinder: where it starts to yield, how far it is from bursting, and how autofrettage (deliberate pre-yielding) would make it safer.

**Result.** The bore of the cylinder, if made of St-42 steel as the report assumed, reaches yield at 67.5 MPa, just below the 70 MPa working pressure; it would collapse at about 90 MPa, a margin of 1.3 rather than the intended 4. The report's hand calculation gave a hoop stress of 128.4 MPa; the Lamé formula it uses, with its own numbers, gives 236 MPa, which the finite element model confirms. Pressurising the cylinder once to 80 MPa (autofrettage) leaves compressive residual stress at the bore, and afterwards the cylinder works at 70 MPa fully elastically, with the peak stress 12% below yield.

## The solver (`src/fem.py`)

Written in NumPy and SciPy, about 250 lines, no finite element library:

- **Small-strain von Mises plasticity** with linear isotropic hardening; **radial return mapping** (implicit backward Euler) and the **consistent elastoplastic tangent**.
- **Global Newton–Raphson** with load stepping, which converges quadratically because the tangent is consistent.
- **Plane strain and axisymmetric** formulations.
- **8-node quadrilaterals (Q8) with reduced integration**, which avoid volumetric locking under nearly incompressible plastic flow, and 4-node quadrilaterals for comparison.
- **Consistent nodal forces** for pressure on curved edges.
- **Tied degrees of freedom**, which keep the end of the cylinder plane so it can be closed-ended.

## Verification (`src/benchmark.py`)

This is the standard thick-cylinder problem used to test plasticity codes: plane strain, inner radius 100 mm, outer radius 200 mm, yield stress 240 MPa, perfectly plastic (de Souza Neto, Perić & Owen, *Computational Methods for Plasticity*, 2008).

![Benchmark](figures/fig1_benchmark.png)

| Element | Mesh | Highest pressure carried (% of exact limit) | Max. displacement error vs analytical, up to 95% of limit |
|---|---|---|---|
| Q8, reduced integration | 4 × 2 | 100.0 | 1.0% |
| Q8, reduced integration | 8 × 4 | 100.0 | 0.5% |
| Q8, reduced integration | 16 × 8 | 100.0 | 0.6% |
| Q4, full integration | 16 × 8 | **120.0** | 0.7% |

- **Q8 reproduces the analytical pressure–expansion curve and stops exactly at the limit pressure**, 2σy/√3 · ln(b/a) = 192.1 MPa: beyond it the stiffness matrix becomes singular, as it should for a collapse mechanism.
- **The Q4 element with full integration locks.** It keeps carrying load up to 20% above the true limit, because it cannot represent the incompressible plastic flow. This is why element choice matters in plasticity.
- **Newton converges quadratically**: relative residuals of 10⁻², 10⁻⁴, 10⁻⁸ and 10⁻¹⁴ at 90% of the limit load, which confirms the consistent tangent.
- The small remaining differences (≤1%) come from the analytical solution, which assumes plastic incompressibility.

## The press cylinder (`src/press_cylinder.py`)

**Data from the project report:**
- bore 42.23 mm, outer diameter 57.37 mm (wall 7.57 mm);
- working pressure 70 MPa, closed-ended;
- tube material St-42 (E = 210 GPa, ν = 0.3, tensile strength 415 MPa).

The report does not give a yield strength. St-42 lies between S235 and S275, so I use 255 MPa and sweep 235–275 MPa. The steel is treated as perfectly plastic, which is conservative.

**Model:** an axisymmetric strip through the wall, 32 Q8 elements across it, with the end-cap thrust applied and the top tied plane, so the cylinder is closed-ended.

![Press cylinder](figures/fig2_press_cylinder.png)

**Elastic check at 70 MPa.** The finite element hoop and axial stresses match Lamé's solution to eight significant figures. At the bore:
- hoop stress 235.6 MPa, axial 82.8 MPa, radial −70 MPa;
- von Mises stress 264.6 MPa, which is above a 255 MPa yield.

**Elastic-plastic response** (`results/press_yield_sweep.csv`):

| Yield strength (MPa) | First yield, FE (exact) | Plastic zone at 70 MPa, FE (exact) | Collapse pressure, FE (exact) | Margin against collapse |
|---|---|---|---|---|
| 235 | 62.9 (62.2) MPa | 1.5 (1.5) mm | 83.1 (83.1) MPa | 1.19 |
| 255 | 68.2 (67.5) MPa | 0.3 (0.4) mm | 90.1 (90.2) MPa | 1.29 |
| 275 | 73.5 (72.7) MPa | none | 97.2 (97.3) MPa | 1.39 |

The finite element first-yield pressure is slightly high because yielding is detected at the Gauss point nearest the bore, not at the bore itself.

**Autofrettage** (`results/press_autofrettage.csv`): pressurise once to p_A, release, then operate at 70 MPa.

| p_A (MPa) | Residual hoop stress at bore (MPa) | Yields again at 70 MPa? | Peak von Mises at 70 MPa (MPa) | Plastic depth during p_A (mm) |
|---|---|---|---|---|
| 75 | −32 | no | 238 | 1.2 |
| 80 | −53 | no | 224 | 2.3 |
| 85 | −75 | no | 214 | 3.8 |

Autofrettage at about 80 MPa is a sensible choice: it stays well below the 90 MPa collapse pressure, and operation at 70 MPa then stays elastic with a peak stress 12% below yield. The wall is too thin (b/a = 1.36) for reverse yielding when the pressure is released, and the model confirms none occurs.

### Re-checking the hand calculations in the report

| Quantity | Report | Recomputed from the report's own formula and inputs |
|---|---|---|
| Bore for 98 kN at 70 MPa | 42.23 mm | 42.23 mm ✔ |
| Maximum hoop stress, Lamé | 128.4 MPa | **235.6 MPa** |
| Wall thickness, Clavarino (allowable 103.75 MPa) | 11.64 mm | **46.8 mm** |
| Wall thickness used (from the purchased jack) | 7.57 mm | n/a |

The press itself uses a commercial 10-tonne jack rated at 70 MPa, whose tube steel is almost certainly stronger than St-42. So this is a check of the design calculation, not a claim that the press is unsafe. The lesson: a factor of safety of 4 on tensile strength cannot be met at 70 MPa with this wall. Either the wall must be several times thicker, or the cylinder needs a higher-strength steel, ideally with autofrettage.

## Reproduce

```bash
pip install -r requirements.txt
python src/benchmark.py        # verification, about 10 s
python src/press_cylinder.py   # press cylinder, about 10 s
python src/figures.py
```

| File | What it does |
|---|---|
| `src/fem.py` | Elastoplastic finite element solver: elements, return mapping, consistent tangent, Newton–Raphson |
| `src/analytical.py` | Lamé, first yield, elastic-plastic and collapse solutions for the thick cylinder |
| `src/benchmark.py` | Verification against the standard benchmark, locking comparison, Newton convergence |
| `src/press_cylinder.py` | The press cylinder: elastic check, yield-strength sweep, autofrettage |
| `src/figures.py` | Figures 1–2 |

## Limitations

- Small strains, monotonic and proportional loading, no strain hardening, no fatigue.
- The yield strength of the tube is assumed, because the report gives only the tensile strength.
- The end closures, threads and seal grooves of the real cylinder are not modelled; they add local stress concentrations.
