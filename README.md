# openmm_vbc — the valency-bounding correction for OpenMM

Minimal OpenMM implementation of the valency-bounding correction (VBC) of
*Valency-bounding correction potential for coarse-grained molecular dynamics simulations* (Dmitriev, Gupta, Goloborodko,
Soft Matter 2026). The reference implementation is the HOOMD-blue plugin at https://github.com/glab-vbc/vbc_plugin.

## What it does

The VBC caps the number of attractive neighbours of a particle without angular terms. For every pair

    V(r_ij) = V_r(r_ij) + Psi(n_i, n_j) V_a(r_ij),   n_i = sum_j omega(r_ij, r_l, r_h),
    Psi = omega(n_i, f_i, f_i + 1) omega(n_j, f_j, f_j + 1),
    omega(x, x1, x2) = 1 for x <= x1, (1 - ((x - x1)/(x2 - x1))^2)^2 in between, 0 for x >= x2,

with the polynomial soft core V_r = E_r (1 - (r/r_r)^2)^2 (r < r_r) and the well
V_a = -E_a (1 - ((r - (r_a + r_r)/2)/((r_a - r_r)/2))^2)^2 (r_r < r < r_a). Standard VBC: r_r = 1, r_a = r_l = 1.5, r_h = 2.

The force is one `openmm.CustomGBForce`: the smoothed count n is its computed value (a pair sum without exclusions) and the
corrected pair potential its energy term. OpenMM differentiates through n analytically, which is the two-pass scheme of the
paper (counts, then forces with the chain-rule terms). It runs on the Reference, CPU, CUDA and OpenCL platforms.

## Install

    conda create -n openmm-vbc -c conda-forge python=3.12 "openmm>=8" numpy pytest    # add cuda-version=<your driver's CUDA> for the CUDA platform
    conda activate openmm-vbc
    pip install -e . --no-deps --no-build-isolation

Pure Python on top of OpenMM >= 8; no compilation.

## Use

```python
import openmm, numpy as np
from openmm import unit
from openmm_vbc import add_vbc, kT1_temperature

N, rho, f, beta = 10000, 0.05, 3, 2.0
L = (N / rho) ** (1 / 3)
system = openmm.System()
for _ in range(N):
    system.addParticle(1.0)
system.setDefaultPeriodicBoxVectors(openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L))
add_vbc(system, [f] * N, E_r=20 * beta, E_a=2 * beta)          # beta in the force field, thermostat at kT = 1
integrator = openmm.LangevinMiddleIntegrator(kT1_temperature, 0.1 / unit.picosecond, 0.01 * unit.picosecond)
context = openmm.Context(system, integrator)
context.setPositions(np.random.default_rng(1).uniform(0, L, (N, 3)) * unit.nanometer)
integrator.step(100000)
```

Units: with masses of 1 amu, OpenMM's nm, kJ/mol and ps are the reduced units of the paper; kT = 1 is T = 120.272 K
(`kT1_temperature`). `valencies` is one value per particle, so mixed valencies (f = 1 and f = 2 in one system) work directly.

## Validation (minimal)

* `pytest -q tests`: 13 tests pass (OpenMM 8.6.1 and 8.2.0, Reference/CPU platforms): dimer energies at nine distances equal
  V_r + V_a; the cap removes the attraction of a particle with f + 1 partners and gives the analytic intermediate value for a partner
  in the decaying part of the counting window; energies of random periodic configurations match an independent numpy evaluation of
  the equations to 1e-8; analytic forces match central finite differences of the energy; a 300-particle Langevin run is stable.
* Six valency tests, N = 100 at number density 0.05, standard VBC, E_a = 2, beta = 3 (E_r = 60, E_a = 6), kT = 1, 2e5 steps, CPU
  platform, one core per valency (`tests/run_valency_fluid_cpu.sh`): no particle ever exceeds its cap, and the mean number of
  bonded neighbours (within r_a = 1.5, last 15 % of the run) follows the N = 10000 HOOMD values of Fig. 2 of the paper:

  | f | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|
  | OpenMM, N = 100 | 0.895 | 1.840 | 2.839 | 3.620 | 4.607 | 5.771 |
  | paper, N = 10000 | 0.893 | 1.811 | 2.806 | 3.615 | 4.602 | 5.967 (annealed) |

  (f = 6 at beta = 3 is the kinetically trapped state of the paper; its annealed value is not reached in a 2e5-step run.)
* GPU (`tests/run_gpu_validation.sh`, OpenMM 8.2.0 CUDA on a Tesla P100): CUDA and Reference agree to 3e-8 in energy and 5e-6 in
  forces on N = 2000; N = 10000 runs of 2e5 steps give <z> = 2.144 at (f, beta) = (3, 2) and 1.867 at (6, 1) against 2.135 and
  1.871 in Fig. 2 of the paper; about 6000 steps/s. OpenMM 8.6.1 on OpenCL gives 2.139 and 1.869 at about 4900 steps/s.
  Details in `tests/VALIDATION.md`.

## Limits of this minimal version

* one set of E_r, E_a, r_r, r_a, r_l, r_h for all pairs; the per-type-pair caps f_ab and per-type counts of the paper's ESI S1.1
  are not implemented (they need per-pair parameters in the computed value, possible with tabulated functions);
* the cutoff is r_h and is fixed when the force is built; the global parameters Er, Ea, rr, ra, rl, rh can be changed in the
  Context but rh must stay below the cutoff;
* CustomGBForce is slower than a dedicated kernel; see the timing in `tests/gpu_validation_*.out`.

## Tests

    pytest -q tests                       # Reference/CPU platform: dimer energies, cap logic, numpy reference, finite differences, short run
    sbatch tests/run_gpu_validation.sh    # CUDA vs Reference, N = 10000 runs against Fig 2 values, timing
