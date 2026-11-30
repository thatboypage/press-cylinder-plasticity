# Revisiting the cylinder of my hydraulic press with an elastoplastic finite element solver

For my final-year project I designed and built a 10-tonne hydraulic press. Its hydraulic cylinder (the steel tube that holds the oil at up to 70 MPa and drives the piston) was sized with hand formulas that assume the steel stays elastic. Here I came back to it with better tools: I wrote a nonlinear finite element solver from scratch, verified it against the standard plasticity benchmark, used it to find where the cylinder starts to yield and where it would give way, and then redesigned it against yield.

**Result.** The original hand calculation underestimated the stress at the bore. For a tube of St-42, the steel specified in the design, the bore would start to yield at 67.5 MPa, just below the 70 MPa rating, and the tube would collapse at about 90 MPa, a margin of 1.3. A redesign that keeps the bore elastic up to 1.5 × 70 MPa and resists collapse up to 2 × 70 MPa needs either an 18.3 mm St-42 wall or a 400 MPa steel at the original 7.57 mm wall. Autofrettage (pressurising once to 80 MPa) keeps the existing tube elastic in service, but does not raise its collapse pressure. The press itself was tested only up to 8 MPa and uses a commercial jack, so it was never close to these limits.

## The solver (`src/fem.py`)

Written in NumPy and SciPy, about 200 lines, no finite element library:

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
- **The Q4 element with full integration locks.** It was still carrying load at 120% of the true limit, where the test stopped, because it cannot represent the incompressible plastic flow. This is why element choice matters in plasticity.
- **Newton converges quadratically**: at 90% of the limit load the relative residuals are 1×10⁻², 2×10⁻², 3×10⁻⁴, 8×10⁻⁹ and 4×10⁻¹⁴. Once close to the solution, the number of correct digits roughly doubles each step, which confirms the consistent tangent.
- The small remaining differences (≤1%) come from the analytical solution, which assumes plastic incompressibility.

## The press cylinder (`src/press_cylinder.py`)

**Data from the project report:**
- bore 42.23 mm, outer diameter 57.37 mm (wall 7.57 mm);
- working pressure 70 MPa, closed-ended;
- tube material St-42 (E = 210 GPa, ν = 0.3, tensile strength 415 MPa).

The report does not give a yield strength. St-42 lies between S235 and S275, so I use 255 MPa and sweep 235–275 MPa. The steel is treated as perfectly plastic, which is conservative.

**Model:** an axisymmetric strip through the wall, 32 Q8 elements across it, with the end-cap thrust applied and the top tied plane, so the cylinder is closed-ended.

![Press cylinder](figures/fig2_press_cylinder.png)

**Elastic check at 70 MPa.** The finite element hoop and axial stresses match Lamé's solution to at least seven significant figures. At the bore:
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

## Redesign (`src/redesign.py`)

The redesign sizes the cylinder against **yield**, the usual basis for ductile steel. The criteria are:
- the bore must not yield below 1.5 × 70 MPa;
- the tube must not collapse below 2 × 70 MPa.

Each option was sized with the closed-form solutions and confirmed with the finite element model (`results/redesign.csv`):

| Option | Steel yield (MPa) | Wall (mm) | Outer diameter (mm) | First yield, FE (MPa) | Collapse, FE (MPa) | Yield margin | Collapse margin |
|---|---|---|---|---|---|---|---|
| As built | 255 | 7.57 | 57.4 | 68.1 | 90.1 | 0.97 | 1.29 |
| **A: thicker St-42 wall** | 255 | **18.3** | 78.9 | 106.7 | 183.7 | 1.52 | 2.62 |
| A sized for collapse only | 255 | 12.9 | 67.9 | 91.1 | 139.9 | 1.30 ✗ | 2.00 |
| **B: stronger steel, same wall** | **400** | 7.57 | 57.4 | 106.6 | 141.4 | 1.52 | 2.02 |
| C: St-42, same wall, autofrettage at 80 MPa | 255 | 7.57 | 57.4 | 80.3 | 90.1 | 1.15 | 1.29 |

- **Option B is how commercial jacks are built:** a thin wall of a strong steel, which keeps the cylinder light and compact.
- **Option A works with the original material,** but more than doubles the wall.
- **Autofrettage (C)** stops the tube yielding at its working pressure. It does not make the tube harder to burst, so it complements a stronger steel rather than replacing it.

## Reproduce

```bash
pip install -r requirements.txt
python src/benchmark.py        # verification, about 10 s
python src/press_cylinder.py   # press cylinder, about 10 s
python src/redesign.py         # redesign, about 20 s
python src/figures.py
```

| File | What it does |
|---|---|
| `src/fem.py` | Elastoplastic finite element solver: elements, return mapping, consistent tangent, Newton–Raphson |
| `src/analytical.py` | Lamé, first yield, elastic-plastic and collapse solutions for the thick cylinder |
| `src/benchmark.py` | Verification against the standard benchmark, locking comparison, Newton convergence |
| `src/press_cylinder.py` | The press cylinder: elastic check, yield-strength sweep, autofrettage |
| `src/redesign.py` | Redesign options, sized analytically and confirmed by finite elements |
| `src/figures.py` | Figures 1–2 |

## Limitations of this model

- Small strains, monotonic and proportional loading, no strain hardening, no fatigue.
- The yield strength of St-42 is taken as 255 MPa and varied from 235 to 275 MPa; a mill certificate for the actual tube would fix it.
- Only the cylinder wall is modelled: end closures, threads and seal grooves add local stress concentrations.
