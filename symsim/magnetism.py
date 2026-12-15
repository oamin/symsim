"""Magnetic order put in by hand.

At this stage we do not ask *whether* a magnetic order is stable (that needs a
self-consistent mean-field Hubbard calculation, a later stage). We simply assume
local moments and ask what they do to the itinerant electrons.

Each magnetic site i carries a local moment m_i (a 3-vector, |m_i| <= 1). An
electron sitting on that site feels an exchange field

    H_ex = -J  m_i . sigma

so its spin prefers to align with the local moment (J > 0). For a collinear
antiferromagnet m_i = s_i n, with s_i = +1 or -1 on the two magnetic
sublattices and n the Néel vector. Without spin-orbit coupling the direction of
n is irrelevant to the band energies (spin space is decoupled from real space).
With SOC it matters, and that dependence is the seed of anisotropic
magnetoresistance, the subject of stage 4.
"""
from __future__ import annotations

import numpy as np

from .model import TightBindingModel, spin_matrix


def unit_vector(theta: float = 0.0, phi: float = 0.0) -> np.ndarray:
    """Unit vector from polar angle theta (from +z) and azimuth phi, in radians."""
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def add_exchange(model: TightBindingModel, J: float, moments: dict) -> TightBindingModel:
    """Add -J m_i . sigma on each site.

    ``moments`` maps a site name *or* a sublattice label to a 3-vector.
    """
    if not model.spinful:
        raise ValueError("magnetism needs a spinful model")
    lat = model.lattice
    for i, s in enumerate(lat.sites):
        m = moments.get(s.name, moments.get(s.sublattice))
        if m is None:
            continue
        model.add_onsite(-J * spin_matrix(m), i)
    return model


def add_collinear_order(
    model: TightBindingModel, J: float, signs: dict, neel=(0.0, 0.0, 1.0)
) -> TightBindingModel:
    """Collinear order: moment s_i * n on each site, with s_i from ``signs``.

    Example: ``signs={"A": +1, "B": -1}`` is a two-sublattice antiferromagnet,
    ``{"A": +1, "B": +1}`` a ferromagnet. Sites not listed are non-magnetic.
    """
    n = np.asarray(neel, dtype=float)
    n = n / np.linalg.norm(n)
    model.params.update(J=J, neel=tuple(np.round(n, 6)), order=dict(signs))
    return add_exchange(model, J, {k: s * n for k, s in signs.items()})


def net_moment(model: TightBindingModel) -> np.ndarray:
    """J times the sum of the local moments in one cell, as a 3-vector.

    Zero for an antiferromagnet or altermagnet, non-zero for a ferromagnet.
    Reads the moments back out of the onsite matrices: onsite = eps*1 - J m.sigma.
    """
    from .model import PAULI

    m = np.einsum("xab,iba->ix", PAULI, model.onsite).real / 2  # = -J m_i
    return -m.sum(axis=0)
