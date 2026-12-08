# Validation log

## Six-valency CPU test (job 4452133, 2026-12-09): N = 100, rho = 0.05, beta = 3, 2e5 steps, one core per valency, OpenMM 8.6.1 CPU platform

| f | <z> OpenMM, N=100, last 15 % | sd over frames | max count | fraction above f | U/N | Fig 2 (N=10000) at beta=3 |
|---|---|---|---|---|---|---|
| 1 | 0.895 | 0.036 | 1 | 0.0000 | -2.391 | 0.893 (quench) |
| 2 | 1.840 | 0.035 | 2 | 0.0000 | -5.019 | 1.811 (quench) |
| 3 | 2.839 | 0.040 | 3 | 0.0000 | -7.699 | 2.806 (quench) |
| 4 | 3.620 | 0.045 | 4 | 0.0000 | -9.778 | 3.615 (quench) |
| 5 | 4.607 | 0.072 | 5 | 0.0000 | -12.545 | 4.602 (annealed) |
| 6 | 5.771 | 0.032 | 6 | 0.0000 | -15.822 | 5.967 (annealed) |

About 1300 steps/s per core for N = 100 (CustomGBForce, cutoff 2.0). K/N = 1.46 to 1.56 (equipartition 1.5).

## GPU validation, CUDA platform (job 4452120, 2026-12-09): OpenMM 8.2.0 (conda-forge cuda-version 12.2), Tesla P100, driver 535.183

1. N = 2000 random configuration, mixed valencies 1-6: CUDA vs Reference energy differs by 2.6e-8 (relative), forces by at most
   6.0e-4 kJ/mol/nm (5e-6 of the largest force).
2. N = 10000, rho = 0.05, standard VBC, E_a = 2, kT = 1, Langevin gamma = 0.1, dt = 0.01, 2e5 steps from a random start,
   <z> (neighbours within 1.5) over the last 15 % of frames:

   | state point | OpenMM CUDA, 2e5 steps | paper Fig 2 (HOOMD, 1e7 steps) |
   |---|---|---|
   | f = 3, beta = 2.0 | 2.144 | 2.135 |
   | f = 6, beta = 1.0 | 1.867 | 1.871 |

3. Speed: about 6000 steps/s for N = 10000 on the P100 (CustomGBForce, cutoff 2.0).

OpenMM 8.6.1 (conda-forge cuda-version 12.9) fails on this driver with CUDA_ERROR_UNSUPPORTED_PTX_VERSION; its OpenCL platform passes
`python -m openmm.testInstallation` (Reference vs OpenCL median force difference 6.7e-6). 

## GPU validation, OpenCL platform (job 4452134, 2026-12-09): OpenMM 8.6.1, same Tesla P100

1. N = 2000: OpenCL vs Reference energy 3.0e-8 (relative), forces at most 6.5e-4 kJ/mol/nm (5e-6 of the largest force).
2. N = 10000, same protocol: <z> = 2.139 at (f, beta) = (3, 2.0) and 1.869 at (6, 1.0) (paper: 2.135 and 1.871).
3. Speed: about 4900 steps/s for N = 10000 on OpenCL (CUDA with 8.2.0: about 6000).
