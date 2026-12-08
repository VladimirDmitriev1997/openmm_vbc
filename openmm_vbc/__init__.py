"""openmm_vbc: the valency-bounding correction (VBC) for OpenMM.

The VBC (Dmitriev, Gupta, Goloborodko, Soft Matter 2026) multiplies the attractive part of a short-range pair potential by a
switching function of the smoothed neighbour counts of the two particles,

    V^(r_ij) = V_r(r_ij) + Psi(n_i, n_j) V_a(r_ij),      n_i = sum_j omega(r_ij, r_l, r_h),
    Psi(n_i, n_j) = omega(n_i, f_i, f_i + 1) * omega(n_j, f_j, f_j + 1),
    omega(x, x1, x2) = 1 (x <= x1),  (1 - ((x - x1)/(x2 - x1))^2)^2 (x1 < x < x2),  0 (x >= x2),

so that the attraction of a pair is suppressed once either particle counts more than f neighbours and vanishes at f + 1.
Applied here to the polynomial soft core of the paper,

    V_r(r) = E_r (1 - (r/r_r)^2)^2            for r < r_r,
    V_a(r) = -E_a (1 - ((r - (r_a + r_r)/2) / ((r_a - r_r)/2))^2)^2   for r_r < r < r_a.

Implementation: a single openmm.CustomGBForce. Its "computed value" n is the smoothed count (a pair sum without exclusions),
its energy term is the corrected pair potential; OpenMM differentiates the energy through n analytically, which is exactly the
two-pass neighbour-list scheme of the paper (counts first, then forces with the chain-rule terms dPsi/dn). Runs on every OpenMM
platform (Reference, CPU, CUDA, OpenCL). Minimal version: one particle type, per-particle valency f, one set of E_r, E_a, r_r,
r_a, r_l, r_h for all pairs (the multi-type caps f_ab of the paper's ESI S1.1 are not implemented).

Units: OpenMM works in nm, kJ/mol, ps, amu. With masses of 1 amu the reduced units of the paper map one to one
(1 length = 1 nm, 1 energy = 1 kJ/mol, 1 time = 1 ps); kT = 1 reduced unit is T = 1/R = 120.272 K.
"""
import numpy as np
import openmm
from openmm import unit

__all__ = ["VBCForce", "add_vbc", "kT1_temperature", "reference_energy", "neighbour_count_z", "omega"]

KT1_K = 1.0 / (unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin))     # 120.272 K: kT = 1 kJ/mol
kT1_temperature = KT1_K * unit.kelvin

OMEGA_R = "select(step(rl - r), 1, select(step(rh - r), (1 - ((r - rl)/(rh - rl))^2)^2, 0))"
ENERGY = ("Vr + Psi*Va;"
          " Psi = w1*w2;"
          " w1 = select(step(f1 - n1), 1, select(step(f1 + 1 - n1), (1 - (n1 - f1)^2)^2, 0));"
          " w2 = select(step(f2 - n2), 1, select(step(f2 + 1 - n2), (1 - (n2 - f2)^2)^2, 0));"
          " Vr = Er*(1 - (r/rr)^2)^2*step(rr - r);"
          " Va = -Ea*(1 - ((r - 0.5*(ra + rr))/(0.5*(ra - rr)))^2)^2*step(r - rr)*step(ra - r)")


def VBCForce(valencies, E_r=20.0, E_a=2.0, r_r=1.0, r_a=1.5, r_l=None, r_h=None, periodic=True):
    """Build the VBC force.

    valencies : sequence of f_i, one per particle (int or float; the cap acts between f and f + 1)
    E_r, E_a  : repulsion height and attraction depth (kJ/mol = reduced energy units); put beta here (E_r = 20 beta, E_a = E beta)
                and run the thermostat at kT = 1 (kT1_temperature), as in the paper
    r_r, r_a  : repulsion and attraction ranges (nm = reduced length); r_l, r_h : counting window, default r_l = r_a, r_h = 2 r_r
    periodic  : CutoffPeriodic (default) or CutoffNonPeriodic; the cutoff is r_h (>= r_a required)
    """
    r_l = r_a if r_l is None else r_l
    r_h = 2.0 * r_r if r_h is None else r_h
    if not (r_r < r_a <= r_l < r_h):
        raise ValueError("need r_r < r_a <= r_l < r_h")
    f = openmm.CustomGBForce()
    for name, val in (("Er", E_r), ("Ea", E_a), ("rr", r_r), ("ra", r_a), ("rl", r_l), ("rh", r_h)):
        f.addGlobalParameter(name, val)
    f.addPerParticleParameter("f")
    f.addComputedValue("n", OMEGA_R, openmm.CustomGBForce.ParticlePairNoExclusions)
    f.addEnergyTerm(ENERGY, openmm.CustomGBForce.ParticlePair)
    for fi in valencies:
        f.addParticle([float(fi)])
    f.setNonbondedMethod(openmm.CustomGBForce.CutoffPeriodic if periodic else openmm.CustomGBForce.CutoffNonPeriodic)
    f.setCutoffDistance(r_h)
    return f


def add_vbc(system, valencies, **kw):
    """Create the force for `system` (one entry of `valencies` per particle), add it and return it."""
    if len(valencies) != system.getNumParticles():
        raise ValueError("one valency per particle")
    f = VBCForce(valencies, **kw)
    system.addForce(f)
    return f


# ---------------------------------------------------------------- reference implementation (numpy, O(N^2)) for tests
def omega(x, x1, x2):
    x = np.asarray(x, float)
    t = (x - x1) / (x2 - x1)
    return np.where(x <= x1, 1.0, np.where(x >= x2, 0.0, (1.0 - t ** 2) ** 2))


def _pair_distances(pos, box):
    d = pos[:, None, :] - pos[None, :, :]
    if box is not None:
        box = np.asarray(box, float)
        d -= box * np.round(d / box)
    return np.sqrt((d ** 2).sum(-1))


def reference_energy(pos, valencies, box=None, E_r=20.0, E_a=2.0, r_r=1.0, r_a=1.5, r_l=None, r_h=None):
    """Total VBC energy of a configuration, straight from the equations (minimum image in an orthorhombic box)."""
    r_l = r_a if r_l is None else r_l
    r_h = 2.0 * r_r if r_h is None else r_h
    pos = np.asarray(pos, float); fval = np.asarray(valencies, float); N = len(pos)
    r = _pair_distances(pos, box); np.fill_diagonal(r, np.inf)
    n = omega(r, r_l, r_h).sum(1)
    w = omega(n, fval, fval + 1.0)
    Vr = np.where(r < r_r, E_r * (1 - (r / r_r) ** 2) ** 2, 0.0)
    mid, half = 0.5 * (r_a + r_r), 0.5 * (r_a - r_r)
    Va = np.where((r > r_r) & (r < r_a), -E_a * (1 - ((r - mid) / half) ** 2) ** 2, 0.0)
    E = Vr + w[:, None] * w[None, :] * Va
    iu = np.triu_indices(N, 1)
    return float(E[iu].sum())


def neighbour_count_z(pos, box, r_bond=1.5):
    """Mean number of neighbours within r_bond per particle (the <z> of the paper), minimum image."""
    r = _pair_distances(np.asarray(pos, float), box); np.fill_diagonal(r, np.inf)
    return float((r < r_bond).sum(1).mean())
