"""A small library of toy lattices with tunable knobs.

Every builder returns a fresh :class:`TightBindingModel`, so a parameter sweep
is just a loop that calls the builder with new numbers. Hopping signs follow
the convention H = -t c_i^dag c_j, so positive t means ordinary hopping.

Naming of knobs (used consistently across the library)
-------------------------------------------------------
t      hopping *within* a sublattice, or the main hopping of the lattice
tp     t-prime: hopping *between* the two sublattices we care about
delta  anisotropy of hopping (makes two sublattices inequivalent by rotation)
J      exchange splitting from the local moments
lam    spin-orbit coupling strength
"""
from __future__ import annotations

import numpy as np

from .lattice import Lattice
from .magnetism import add_collinear_order
from .model import TightBindingModel
from .soc import add_intrinsic_soc, add_rashba


# --------------------------------------------------------------- lattices
def checkerboard_lattice() -> Lattice:
    """Two interpenetrating square sublattices: A at the corner, B at the centre."""
    lat = Lattice([[1, 0], [0, 1]], name="checkerboard")
    lat.add_site("A", (0, 0), "A")
    lat.add_site("B", (0.5, 0.5), "B")
    return lat


def lieb_lattice() -> Lattice:
    """The Lieb lattice (CuO2 plane): a corner site C and two edge sites.

    A sits on the x-edge (1/2, 0) and B on the y-edge (0, 1/2). A and B are
    related by a 90 degree rotation about C, *not* by a translation or
    inversion. That is the geometric ingredient for altermagnetism.
    """
    lat = Lattice([[1, 0], [0, 1]], name="Lieb")
    lat.add_site("C", (0, 0), "C")
    lat.add_site("A", (0.5, 0), "A")
    lat.add_site("B", (0, 0.5), "B")
    return lat


def honeycomb_lattice() -> Lattice:
    """Graphene-like honeycomb, nearest-neighbour distance 1/sqrt(3)."""
    lat = Lattice([[1, 0], [0.5, np.sqrt(3) / 2]], name="honeycomb")
    lat.add_site("A", (1 / 3, 1 / 3), "A")
    lat.add_site("B", (2 / 3, 2 / 3), "B")
    return lat


# ----------------------------------------------------------------- models
def checkerboard(
    t: float = 1.0,
    tp: float = 0.5,
    delta: float = 0.0,
    eps_A: float = 0.0,
    eps_B: float = 0.0,
    J: float = 0.0,
    neel=(0, 0, 1),
    lam_R: float = 0.0,
    spinful: bool = True,
) -> TightBindingModel:
    """Checkerboard model: two square sublattices coupled by t'.

    * Within each sublattice, hopping along x and y is t +/- delta, with the
      roles of x and y swapped between A and B. delta = 0 keeps the two
      sublattices identical up to a translation; delta != 0 makes them related
      only by a 90 degree rotation.
    * Between sublattices, the four diagonal neighbours hop with tp.
    * J != 0 adds Néel order (+ on A, - on B) along the Néel vector ``neel``.
    * lam_R adds Rashba SOC on the A-B bonds.

    With delta = 0 and J > 0 this is the ordinary square-lattice Néel
    antiferromagnet; with delta != 0 it becomes a d-wave altermagnet.
    """
    lat = checkerboard_lattice()
    m = TightBindingModel(lat, spinful=spinful, name="checkerboard")
    A, B = lat.index("A"), lat.index("B")
    m.add_onsite(eps_A, A).add_onsite(eps_B, B)
    # intra-sublattice: A has t+delta along x, t-delta along y; B the opposite
    m.add_hopping(-(t + delta), A, A, (1, 0), "t").add_hopping(-(t - delta), A, A, (0, 1), "t")
    m.add_hopping(-(t - delta), B, B, (1, 0), "t").add_hopping(-(t + delta), B, B, (0, 1), "t")
    ab = lat.bonds(np.sqrt(2) / 2, ("A", "B"))
    m.add_bonds(-tp, ab, "t'")
    m.params.update(t=t, tp=tp, delta=delta, eps_A=eps_A, eps_B=eps_B)
    if J:
        add_collinear_order(m, J, {"A": +1, "B": -1}, neel)
    if lam_R:
        add_rashba(m, lam_R, ab)
    return m


def lieb(
    t: float = 1.0,
    tp: float = 0.0,
    eps_C: float = 0.0,
    eps_AB: float = 0.0,
    J: float = 0.0,
    neel=(0, 0, 1),
    lam: float = 0.0,
    lam_R: float = 0.0,
    spinful: bool = True,
) -> TightBindingModel:
    """Lieb-lattice model, the minimal *structural* altermagnet.

    * t: corner C <-> edge (A or B) hopping.
    * tp: direct hopping between the two edge sublattices A <-> B (the knob
      that couples the magnetic sublattices directly instead of via C).
    * J: Néel order on the edge sites, + on A and - on B. C is non-magnetic.
    * lam: intrinsic (Kane-Mele-type) SOC on the A-C-B paths.
    * lam_R: Rashba SOC on the C-A and C-B bonds.
    """
    lat = lieb_lattice()
    m = TightBindingModel(lat, spinful=spinful, name="Lieb")
    C, A, B = lat.index("C"), lat.index("A"), lat.index("B")
    m.add_onsite(eps_C, C).add_onsite(eps_AB, A).add_onsite(eps_AB, B)
    nn = lat.bonds(0.5)  # C-A and C-B
    m.add_bonds(-t, nn, "t")
    if tp:
        m.add_bonds(-tp, lat.bonds(np.sqrt(2) / 2, ("A", "B")), "t'")
    m.params.update(t=t, tp=tp, eps_C=eps_C, eps_AB=eps_AB)
    if J:
        add_collinear_order(m, J, {"A": +1, "B": -1}, neel)
    if lam:
        add_intrinsic_soc(m, lam, nn)
    if lam_R:
        add_rashba(m, lam_R, nn)
    return m


def honeycomb(
    t: float = 1.0,
    t2: float = 0.0,
    eps_A: float = 0.0,
    eps_B: float = 0.0,
    J: float = 0.0,
    neel=(0, 0, 1),
    lam: float = 0.0,
    spinful: bool = True,
) -> TightBindingModel:
    """Honeycomb (graphene) model.

    t couples the two sublattices (it is the inter-sublattice hopping here),
    t2 is second-neighbour hopping within each sublattice. eps_A != eps_B
    breaks inversion (hexagonal BN), J adds Néel order, lam is Kane-Mele SOC.
    """
    lat = honeycomb_lattice()
    m = TightBindingModel(lat, spinful=spinful, name="honeycomb")
    A, B = lat.index("A"), lat.index("B")
    m.add_onsite(eps_A, A).add_onsite(eps_B, B)
    nn = lat.bonds(1 / np.sqrt(3))
    m.add_bonds(-t, nn, "t")
    if t2:
        m.add_bonds(-t2, lat.bonds(1.0), "t2")
    m.params.update(t=t, t2=t2, eps_A=eps_A, eps_B=eps_B)
    if J:
        add_collinear_order(m, J, {"A": +1, "B": -1}, neel)
    if lam:
        add_intrinsic_soc(m, lam, nn)
    return m
