"""Minimal tests of openmm_vbc on the Reference platform (double precision). Run: pytest -q tests"""
import numpy as np
import openmm
from openmm import unit
import pytest

from openmm_vbc import VBCForce, reference_energy, omega

REF = openmm.Platform.getPlatformByName("Reference")


def make_context(pos, valencies, box=None, **kw):
    system = openmm.System()
    for _ in pos:
        system.addParticle(1.0)
    if box is not None:
        system.setDefaultPeriodicBoxVectors(openmm.Vec3(box[0], 0, 0), openmm.Vec3(0, box[1], 0), openmm.Vec3(0, 0, box[2]))
    system.addForce(VBCForce(valencies, periodic=box is not None, **kw))
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), REF)
    ctx.setPositions(np.asarray(pos, float) * unit.nanometer)
    return ctx


def energy_forces(ctx):
    st = ctx.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), np.array(st.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def Va(r, E_a=2.0, r_r=1.0, r_a=1.5):
    mid, half = 0.5 * (r_a + r_r), 0.5 * (r_a - r_r)
    return -E_a * (1 - ((r - mid) / half) ** 2) ** 2 if r_r < r < r_a else 0.0


def Vr(r, E_r=20.0, r_r=1.0):
    return E_r * (1 - (r / r_r) ** 2) ** 2 if r < r_r else 0.0


@pytest.mark.parametrize("r", [0.5, 0.9, 1.0, 1.1, 1.25, 1.45, 1.5, 1.8, 2.5])
def test_dimer_energy_is_the_pair_potential(r):
    """Two particles count n = 1 <= f each, so the energy is V_r + V_a exactly."""
    ctx = make_context([[0, 0, 0], [r, 0, 0]], [1, 1], box=[20, 20, 20])
    E, _ = energy_forces(ctx)
    assert E == pytest.approx(Vr(r) + Va(r), abs=1e-9)


def test_cap_removes_attraction_beyond_f():
    """f = 1: one partner in the well gives -E_a; a second partner on the far side (n_centre = 2 = f + 1) switches the
    attraction of BOTH pairs off; a partner in the decaying part of the counting window gives the intermediate value."""
    d = 1.25                                                   # bottom of the well
    one = make_context([[0, 0, 0], [d, 0, 0]], [1, 1], box=[20, 20, 20])
    assert energy_forces(one)[0] == pytest.approx(-2.0, abs=1e-9)
    two = make_context([[0, 0, 0], [d, 0, 0], [-d, 0, 0]], [1, 1, 1], box=[20, 20, 20])
    assert energy_forces(two)[0] == pytest.approx(0.0, abs=1e-9)
    r2 = 1.75                                                   # omega(1.75, 1.5, 2.0) = 0.5625 -> n_centre = 1.5625
    part = make_context([[0, 0, 0], [d, 0, 0], [-r2, 0, 0]], [1, 1, 1], box=[20, 20, 20])
    psi = omega(1.0 + omega(r2, 1.5, 2.0), 1.0, 2.0)
    assert energy_forces(part)[0] == pytest.approx(psi * Va(d), abs=1e-9)
    # a higher cap at the centre restores the attraction of both pairs
    f2 = make_context([[0, 0, 0], [d, 0, 0], [-d, 0, 0]], [2, 1, 1], box=[20, 20, 20])
    assert energy_forces(f2)[0] == pytest.approx(2 * Va(d), abs=1e-9)


def random_config(N=40, L=6.0, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, L, size=(N, 3))
    val = rng.integers(1, 5, size=N)
    return pos, val, [L, L, L]


def test_energy_matches_numpy_reference_periodic():
    for seed in range(3):
        pos, val, box = random_config(seed=seed)
        E, _ = energy_forces(make_context(pos, val, box=box))
        assert E == pytest.approx(reference_energy(pos, val, box=box), rel=1e-8, abs=1e-8)


def test_forces_match_finite_differences():
    """Analytic forces (with the chain-rule terms through n) against central differences of the energy."""
    pos, val, box = random_config(N=30, L=5.0, seed=7)
    ctx = make_context(pos, val, box=box)
    E0, F = energy_forces(ctx)
    h = 1e-5
    rng = np.random.default_rng(1)
    for i in rng.choice(len(pos), 8, replace=False):
        for k in range(3):
            p = pos.copy(); p[i, k] += h; ctx.setPositions(p * unit.nanometer); Ep = energy_forces(ctx)[0]
            p[i, k] -= 2 * h; ctx.setPositions(p * unit.nanometer); Em = energy_forces(ctx)[0]
            assert F[i, k] == pytest.approx(-(Ep - Em) / (2 * h), abs=1e-5 * max(1.0, abs(F[i, k])))


def test_short_langevin_run_is_stable_and_capped():
    """N = 300 at rho = 0.05, f = 2, beta = 3, kT = 1: no blow-up and the bonded count stays near or below the cap."""
    from openmm_vbc import kT1_temperature, neighbour_count_z
    N, rho, f, beta = 300, 0.05, 2, 3.0
    L = (N / rho) ** (1 / 3); rng = np.random.default_rng(3)
    pos = rng.uniform(0, L, size=(N, 3))
    system = openmm.System()
    for _ in range(N):
        system.addParticle(1.0)
    system.setDefaultPeriodicBoxVectors(openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L))
    system.addForce(VBCForce([f] * N, E_r=20 * beta, E_a=2 * beta))
    integ = openmm.LangevinMiddleIntegrator(kT1_temperature, 0.1 / unit.picosecond, 0.01 * unit.picosecond)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("CPU"))
    ctx.setPositions(pos * unit.nanometer); ctx.setVelocitiesToTemperature(kT1_temperature)
    integ.step(20000)
    st = ctx.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
    assert np.isfinite(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    p = np.array(st.getPositions().value_in_unit(unit.nanometer))
    z = neighbour_count_z(p, [L, L, L])
    assert 0.3 < z <= f + 0.5
