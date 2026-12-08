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

## GPU validation: pending (CUDA with OpenMM 8.2.0, OpenCL with OpenMM 8.6.1)
