"""Standard VBC fluid in OpenMM: N particles at number density rho, valency f, inverse temperature beta in the force field
(E_r = 20 beta, E_a = E beta) and a Langevin thermostat at kT = 1 (gamma = 0.1), dt = 0.01, as in the paper.
Usage: python langevin_demo.py --N 10000 --f 3 --beta 2.0 --steps 200000 [--platform CUDA|CPU]"""
import argparse
import sys
import time

import numpy as np
import openmm
from openmm import unit

from openmm_vbc import add_vbc, kT1_temperature, neighbour_count_z

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=10000); ap.add_argument("--rho", type=float, default=0.05)
ap.add_argument("--f", type=float, default=3); ap.add_argument("--beta", type=float, default=2.0); ap.add_argument("--E", type=float, default=2.0)
ap.add_argument("--steps", type=int, default=200_000); ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--platform", default=None); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="")
a = ap.parse_args()

L = (a.N / a.rho) ** (1 / 3)
rng = np.random.default_rng(a.seed); pos = rng.uniform(0, L, (a.N, 3))
system = openmm.System()
for _ in range(a.N):
    system.addParticle(1.0)
system.setDefaultPeriodicBoxVectors(openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L))
add_vbc(system, [a.f] * a.N, E_r=20 * a.beta, E_a=a.E * a.beta)
integ = openmm.LangevinMiddleIntegrator(kT1_temperature, 0.1 / unit.picosecond, 0.01 * unit.picosecond); integ.setRandomNumberSeed(a.seed)
plat = openmm.Platform.getPlatformByName(a.platform) if a.platform else None
ctx = openmm.Context(system, integ, plat) if plat else openmm.Context(system, integ)
ctx.setPositions(pos * unit.nanometer); ctx.setVelocitiesToTemperature(kT1_temperature, a.seed)
print(f"N={a.N} rho={a.rho} L={L:.2f} f={a.f} beta={a.beta} E={a.E} | platform {ctx.getPlatform().getName()}", flush=True)
t0 = time.time(); rows = []; nstep = 0
for k in range(a.frames):
    integ.step(a.steps // a.frames); nstep += a.steps // a.frames
    st = ctx.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
    p = np.array(st.getPositions().value_in_unit(unit.nanometer)); z = neighbour_count_z(p, [L, L, L])
    rows.append((nstep, z, st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / a.N))
    print(f"step {rows[-1][0]:>9d}  <z> = {z:.3f}  U/N = {rows[-1][2]:.4f}", flush=True)
print(f"{a.steps / (time.time() - t0):.0f} steps/s; <z> over the last 15 % of frames: {np.mean([r[1] for r in rows[int(0.85 * a.frames):]]):.3f}")
if a.out:
    np.savetxt(a.out, np.array(rows), header="step z U_per_N")
