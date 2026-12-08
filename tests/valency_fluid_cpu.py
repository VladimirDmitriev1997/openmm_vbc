"""One valency test on the CPU platform: a standard-VBC fluid of N particles at density rho, valency f, beta in the force field
(E_r = 20 beta, E_a = 2 beta), Langevin kT = 1, gamma = 0.1, dt = 0.01. Records <z> (neighbours within r_a = 1.5), the largest
neighbour count in the frame and how often any particle exceeds f, writes <out>/valency_f{f}.csv and a one-line summary.
Usage: python valency_fluid_cpu.py --f 3 [--N 100 --rho 0.05 --beta 3 --steps 200000 --frames 100 --threads 1 --out tests/out]"""
import argparse
import os
import sys
import time

import numpy as np
import openmm
from openmm import unit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openmm_vbc import add_vbc, kT1_temperature, _pair_distances

ap = argparse.ArgumentParser()
ap.add_argument("--f", type=int, required=True); ap.add_argument("--N", type=int, default=100); ap.add_argument("--rho", type=float, default=0.05)
ap.add_argument("--beta", type=float, default=3.0); ap.add_argument("--steps", type=int, default=200_000); ap.add_argument("--frames", type=int, default=100)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="tests/out")
a = ap.parse_args()

L = (a.N / a.rho) ** (1 / 3); rng = np.random.default_rng(a.seed); box = [L, L, L]
system = openmm.System()
for _ in range(a.N):
    system.addParticle(1.0)
system.setDefaultPeriodicBoxVectors(openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L))
add_vbc(system, [a.f] * a.N, E_r=20 * a.beta, E_a=2 * a.beta)
integ = openmm.LangevinMiddleIntegrator(kT1_temperature, 0.1 / unit.picosecond, 0.01 * unit.picosecond); integ.setRandomNumberSeed(a.seed)
ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("CPU"), {"Threads": str(a.threads)})
ctx.setPositions(rng.uniform(0, L, (a.N, 3)) * unit.nanometer); ctx.setVelocitiesToTemperature(kT1_temperature, a.seed)
rows, t0, nstep = [], time.time(), 0
for k in range(a.frames):
    integ.step(a.steps // a.frames); nstep += a.steps // a.frames
    st = ctx.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
    p = np.array(st.getPositions().value_in_unit(unit.nanometer)); r = _pair_distances(p, box); np.fill_diagonal(r, np.inf)
    cnt = (r < 1.5).sum(1)
    rows.append((nstep, nstep * 0.01, cnt.mean(), cnt.max(), (cnt > a.f).mean(), st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / a.N,
                 st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole) / a.N))
R = np.array(rows); w = R[int(0.85 * len(R)):]
os.makedirs(a.out, exist_ok=True)
np.savetxt(f"{a.out}/valency_f{a.f}.csv", R, delimiter=",", header="step,time,z_mean,z_max,frac_over_f,U_per_N,K_per_N", comments="")
print(f"f={a.f} N={a.N} rho={a.rho} beta={a.beta}: <z>_last15% = {w[:, 2].mean():.3f} (sd over frames {w[:, 2].std():.3f}), max count {int(w[:, 3].max())}, "
      f"fraction of particles above f {w[:, 4].mean():.4f}, U/N = {w[:, 5].mean():.3f}, K/N = {w[:, 6].mean():.3f} (1.5 expected), {a.steps / (time.time() - t0):.0f} steps/s, {time.time() - t0:.0f} s")
