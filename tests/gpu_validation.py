"""GPU validation of openmm_vbc (run through run_gpu_validation.sh on a GPU node; argv: n_steps, platform CUDA|OpenCL):
 1. GPU platform vs Reference energies and forces on a random N = 2000 configuration,
 2. N = 10000, rho = 0.05, standard VBC, E_a = 2, kT = 1: short Langevin runs at (f, beta) = (3, 2.0) and (6, 1.0),
    <z> over the last 15 % of frames against the Fig 2 values of the paper (2.135 and 1.871 from 1e7-step HOOMD runs),
 3. timing (steps per second) of the N = 10000 system."""
import sys
import time

import numpy as np
import openmm
from openmm import unit

from openmm_vbc import VBCForce, kT1_temperature, neighbour_count_z

N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
PLAT = openmm.Platform.getPlatformByName(sys.argv[2] if len(sys.argv) > 2 else "CUDA")       # CUDA or OpenCL
print("OpenMM", openmm.__version__, "| GPU platform:", PLAT.getName())


def system_for(N, L, f, beta):
    s = openmm.System()
    for _ in range(N):
        s.addParticle(1.0)
    s.setDefaultPeriodicBoxVectors(openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L))
    s.addForce(VBCForce([f] * N, E_r=20 * beta, E_a=2 * beta))
    return s


# 1. CUDA against Reference
rng = np.random.default_rng(0); N, L = 2000, (2000 / 0.2) ** (1 / 3); pos = rng.uniform(0, L, (N, 3)); val = rng.integers(1, 7, N)
out = {}
for name in ("Reference", PLAT.getName()):
    s = system_for(N, L, 3, 2.0); s.removeForce(0); s.addForce(VBCForce(val, E_r=40, E_a=4))
    ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(name))
    ctx.setPositions(pos * unit.nanometer); st = ctx.getState(getEnergy=True, getForces=True)
    out[name] = (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), np.array(st.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))
G = out[PLAT.getName()]; dE = abs(G[0] - out["Reference"][0]); dF = np.abs(G[1] - out["Reference"][1]).max(); Fmax = np.abs(out["Reference"][1]).max()
print(f"1. N={N}: E_ref={out['Reference'][0]:.6f} E_gpu={G[0]:.6f} |dE|/|E|={dE / abs(out['Reference'][0]):.2e}  max|dF|={dF:.2e} (max|F|={Fmax:.1f}, rel {dF / Fmax:.2e})")

# 2. + 3. physics and timing at N = 10000
for f, beta, paper in ((3, 2.0, 2.135), (6, 1.0, 1.871)):
    N, rho = 10000, 0.05; L = (N / rho) ** (1 / 3); pos = np.random.default_rng(1).uniform(0, L, (N, 3))
    s = system_for(N, L, f, beta)
    integ = openmm.LangevinMiddleIntegrator(kT1_temperature, 0.1 / unit.picosecond, 0.01 * unit.picosecond)
    ctx = openmm.Context(s, integ, PLAT); ctx.setPositions(pos * unit.nanometer); ctx.setVelocitiesToTemperature(kT1_temperature)
    t0 = time.time(); integ.step(2000); dt = time.time() - t0
    zs, n_frames = [], 20
    for k in range(n_frames):
        integ.step(N_STEPS // n_frames)
        p = np.array(ctx.getState(getPositions=True, enforcePeriodicBox=True).getPositions().value_in_unit(unit.nanometer))
        zs.append(neighbour_count_z(p, [L, L, L]))
    last = zs[int(0.85 * n_frames):]
    print(f"2. f={f} beta={beta}: <z> over last 15 % of {N_STEPS} steps = {np.mean(last):.3f} (frames: {' '.join(f'{z:.2f}' for z in zs)}) | paper Fig 2: {paper}")
    print(f"3. f={f}: {2000 / dt:.0f} steps/s for N={N} on {PLAT.getName()}")
