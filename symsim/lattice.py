"""Crystal lattices: Bravais vectors plus a basis of sites.

A *lattice* here is the purely geometric part of a model: where the atoms sit.
It knows nothing about hopping or magnetism. Keeping geometry separate means the
same lattice can later be handed to a symmetry finder (spglib, stage 3) without
dragging the Hamiltonian along.

Conventions
-----------
* 2D only for now (lattice vectors are 2-vectors). Spin lives in 3D, so a 2D
  lattice can still carry a Néel vector pointing out of plane.
* Site positions are stored in *fractional* (reduced) coordinates, i.e. in units
  of the lattice vectors, the same convention spglib uses.
* Every site has a ``sublattice`` label. Sites with the same label are meant to
  be crystallographically equivalent in the non-magnetic parent structure; the
  label is what the "inter-sublattice hopping" knobs refer to.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Site:
    """One atom in the unit cell."""

    name: str
    frac: tuple[float, float]  # fractional coordinates in units of a1, a2
    sublattice: str = ""

    def __post_init__(self):
        if not self.sublattice:
            object.__setattr__(self, "sublattice", self.name)


@dataclass
class Lattice:
    """A 2D Bravais lattice with a basis.

    Parameters
    ----------
    vectors : (2, 2) array_like
        Rows are the primitive lattice vectors a1 and a2 in Cartesian units.
    sites : list of Site
        The basis (atoms in one unit cell).
    name : str
        Optional label used in plot titles.
    """

    vectors: np.ndarray
    sites: list[Site] = field(default_factory=list)
    name: str = ""

    def __post_init__(self):
        self.vectors = np.asarray(self.vectors, dtype=float)
        if self.vectors.shape != (2, 2):
            raise ValueError("lattice vectors must be a 2x2 array (rows = a1, a2)")
        if abs(np.linalg.det(self.vectors)) < 1e-12:
            raise ValueError("lattice vectors are linearly dependent")

    # ------------------------------------------------------------------ basics
    @property
    def n_sites(self) -> int:
        return len(self.sites)

    def add_site(self, name: str, frac, sublattice: str = "") -> int:
        """Add a site and return its index."""
        self.sites.append(Site(name, (float(frac[0]), float(frac[1])), sublattice))
        return self.n_sites - 1

    def index(self, name: str) -> int:
        for i, s in enumerate(self.sites):
            if s.name == name:
                return i
        raise KeyError(name)

    @property
    def frac_positions(self) -> np.ndarray:
        return np.array([s.frac for s in self.sites], dtype=float).reshape(-1, 2)

    @property
    def cart_positions(self) -> np.ndarray:
        return self.frac_positions @ self.vectors

    @property
    def sublattices(self) -> list[str]:
        """Sublattice labels in order of first appearance."""
        out: list[str] = []
        for s in self.sites:
            if s.sublattice not in out:
                out.append(s.sublattice)
        return out

    def to_cart(self, frac) -> np.ndarray:
        return np.asarray(frac, dtype=float) @ self.vectors

    # --------------------------------------------------------- reciprocal space
    @property
    def reciprocal_vectors(self) -> np.ndarray:
        """Rows b1, b2 with a_i . b_j = 2 pi delta_ij."""
        return 2 * np.pi * np.linalg.inv(self.vectors).T

    def k_to_cart(self, k_frac) -> np.ndarray:
        """Convert k from reduced units (of b1, b2) to Cartesian."""
        return np.asarray(k_frac, dtype=float) @ self.reciprocal_vectors

    # ------------------------------------------------------------- neighbours
    def bond_vector(self, i: int, j: int, R=(0, 0)) -> np.ndarray:
        """Cartesian vector from site i in cell 0 to site j in cell R."""
        f = np.asarray(self.sites[j].frac) + np.asarray(R) - np.asarray(self.sites[i].frac)
        return f @ self.vectors

    def neighbours(self, i: int, max_cells: int = 2):
        """All (j, R, distance) seen from site i, sorted by distance.

        Searches the cells R in [-max_cells, max_cells]^2, which is plenty for the
        short-ranged hopping we use.
        """
        out = []
        rng = range(-max_cells, max_cells + 1)
        for j in range(self.n_sites):
            for r1 in rng:
                for r2 in rng:
                    if j == i and r1 == 0 and r2 == 0:
                        continue
                    d = np.linalg.norm(self.bond_vector(i, j, (r1, r2)))
                    out.append((j, (r1, r2), d))
        out.sort(key=lambda x: (round(x[2], 8), x[0], x[1]))
        return out

    def shells(self, tol: float = 1e-6, max_cells: int = 2) -> list[float]:
        """Distinct neighbour distances (1st, 2nd, 3rd ... shell) over all sites."""
        ds = sorted(
            {round(d / tol) * tol for i in range(self.n_sites) for _, _, d in self.neighbours(i, max_cells)}
        )
        merged: list[float] = []
        for d in ds:
            if not merged or d - merged[-1] > 10 * tol:
                merged.append(d)
        return merged

    def bonds(self, distance: float, sublattices=None, tol: float = 1e-6, max_cells: int = 2):
        """Unique bonds (i, j, R) of a given length.

        Each undirected bond is listed once. ``sublattices`` optionally restricts
        to bonds joining the given pair of sublattice labels, e.g. ("A", "B").
        """
        found = []
        seen = set()
        for i in range(self.n_sites):
            for j, R, d in self.neighbours(i, max_cells):
                if abs(d - distance) > tol:
                    continue
                if sublattices is not None:
                    pair = {self.sites[i].sublattice, self.sites[j].sublattice}
                    if pair != set(sublattices):
                        continue
                key = (i, j, R)
                rev = (j, i, (-R[0], -R[1]))
                if rev in seen:
                    continue
                seen.add(key)
                found.append(key)
        return found

    def __repr__(self) -> str:
        sites = ", ".join(f"{s.name}[{s.sublattice}]@{s.frac}" for s in self.sites)
        return f"Lattice({self.name!r}, a1={self.vectors[0].tolist()}, a2={self.vectors[1].tolist()}, sites: {sites})"
