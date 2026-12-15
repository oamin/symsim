"""Tight-binding Hamiltonians built on a :class:`~symsim.lattice.Lattice`.

The physics in one line
-----------------------
An electron hops between atomic orbitals. In real space

    H = sum_i eps_i c_i^dag c_i  +  sum_<ij> t_ij c_i^dag c_j  (+ h.c.)

and Bloch's theorem turns that infinite matrix into a small N x N matrix H(k)
for every crystal momentum k, where N = (sites per cell) x (2 if spinful).
Its eigenvalues are the bands E_n(k).

We use the "orbital-position" Bloch convention

    H_ij(k) = sum_R t_ij(R) exp[i k . (R + r_j - r_i)]

which makes the phases depend on the actual bond vector. Eigenvalues do not
depend on the convention, but this one makes symmetry operations (stage 3) and
velocities (stage 4, transport) come out cleaner.

Spin
----
When ``spinful=True`` every site carries a spin-1/2 doublet and the basis is
ordered (site0 up, site0 down, site1 up, ...). Every amplitude is then a 2x2
matrix in spin space. A plain number t means t * identity (spin-independent
hopping). Magnetism and spin-orbit coupling enter as the non-identity parts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lattice import Lattice

# Pauli matrices: sigma0 (identity), sigma_x, sigma_y, sigma_z
S0 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = np.array([SX, SY, SZ])


def spin_matrix(vec) -> np.ndarray:
    """Return v . sigma for a 3-vector v."""
    v = np.asarray(vec, dtype=float)
    return np.tensordot(v, PAULI, axes=1)


@dataclass
class Hopping:
    """<i, cell 0 | H | j, cell R> = amp. The Hermitian conjugate is implied."""

    i: int
    j: int
    R: tuple[int, int]
    amp: np.ndarray  # (d, d) with d = 1 (spinless) or 2 (spinful)
    tag: str = ""


class TightBindingModel:
    """A tight-binding model: a lattice plus onsite energies and hoppings.

    Parameters
    ----------
    lattice : Lattice
    spinful : bool
        Include the spin degree of freedom (needed for magnetism and SOC).
    name : str
        Label for plots.
    """

    def __init__(self, lattice: Lattice, spinful: bool = True, name: str = ""):
        self.lattice = lattice
        self.spinful = spinful
        self.name = name or lattice.name
        self.d = 2 if spinful else 1
        self.onsite = np.zeros((lattice.n_sites, self.d, self.d), dtype=complex)
        self.hoppings: list[Hopping] = []
        self.params: dict = {}  # free-form record of the knobs used to build it

    # ----------------------------------------------------------------- sizes
    @property
    def n_sites(self) -> int:
        return self.lattice.n_sites

    @property
    def n_orb(self) -> int:
        """Dimension of H(k)."""
        return self.n_sites * self.d

    # ----------------------------------------------------------- build terms
    def _as_matrix(self, amp) -> np.ndarray:
        a = np.asarray(amp, dtype=complex)
        if a.ndim == 0:
            return a * np.eye(self.d, dtype=complex)
        if a.shape != (self.d, self.d):
            raise ValueError(f"amplitude must be a scalar or a {self.d}x{self.d} matrix")
        return a

    def add_onsite(self, value, i: int):
        """Add an onsite term (scalar energy, or 2x2 spin matrix) on site i."""
        m = self._as_matrix(value)
        if not np.allclose(m, m.conj().T):
            raise ValueError("onsite term must be Hermitian")
        self.onsite[i] += m
        return self

    def add_hopping(self, amp, i: int, j: int, R=(0, 0), tag: str = ""):
        """Add hopping from site j in cell R to site i in cell 0 (plus h.c.).

        Following the usual convention, a negative scalar ``amp`` lowers the
        energy of bonding states. Library models write ``-t`` so that a positive
        t is the familiar "hopping strength".
        """
        R = (int(R[0]), int(R[1]))
        if i == j and R == (0, 0):
            raise ValueError("use add_onsite for i == j in the same cell")
        self.hoppings.append(Hopping(i, j, R, self._as_matrix(amp), tag))
        return self

    def add_bonds(self, amp, bonds, tag: str = ""):
        """Add the same amplitude on a list of (i, j, R) bonds."""
        for i, j, R in bonds:
            self.add_hopping(amp, i, j, R, tag)
        return self

    def copy(self) -> "TightBindingModel":
        new = TightBindingModel(self.lattice, self.spinful, self.name)
        new.onsite = self.onsite.copy()
        new.hoppings = [Hopping(h.i, h.j, h.R, h.amp.copy(), h.tag) for h in self.hoppings]
        new.params = dict(self.params)
        return new

    # ------------------------------------------------------------ H(k) etc.
    def hamiltonian(self, k) -> np.ndarray:
        """Bloch Hamiltonian H(k).

        ``k`` is in reduced units of the reciprocal vectors (k = k1 b1 + k2 b2),
        shape (2,) or (..., 2). Returns shape (..., n_orb, n_orb).
        """
        k = np.asarray(k, dtype=float)
        batch = k.shape[:-1]
        kf = k.reshape(-1, 2)
        nk, d, n = kf.shape[0], self.d, self.n_sites
        H = np.zeros((nk, n, d, n, d), dtype=complex)
        frac = self.lattice.frac_positions
        for i in range(n):
            H[:, i, :, i, :] += self.onsite[i]
        for h in self.hoppings:
            dr = np.asarray(h.R) + frac[h.j] - frac[h.i]  # bond in fractional units
            phase = np.exp(2j * np.pi * kf @ dr)  # (nk,)
            term = phase[:, None, None] * h.amp
            H[:, h.i, :, h.j, :] += term
            H[:, h.j, :, h.i, :] += np.conj(np.swapaxes(term, -1, -2))
        return H.reshape(*batch, self.n_orb, self.n_orb)

    def solve(self, k):
        """Eigenvalues (ascending) and eigenvectors of H(k).

        Returns E with shape (..., n_orb) and V with shape (..., n_orb, n_orb)
        where V[..., :, n] is the n-th eigenvector.
        """
        return np.linalg.eigh(self.hamiltonian(k))

    def energies(self, k) -> np.ndarray:
        return np.linalg.eigvalsh(self.hamiltonian(k))

    # ----------------------------------------------------- band observables
    def spin_expectation(self, V) -> np.ndarray:
        """<sigma_x, sigma_y, sigma_z> of each eigenvector.

        V as returned by :meth:`solve`. Output shape (..., n_bands, 3).
        """
        if not self.spinful:
            raise ValueError("spinless model has no spin")
        psi = np.swapaxes(V, -1, -2)  # (..., band, orb)
        psi = psi.reshape(*psi.shape[:-1], self.n_sites, 2)
        return np.einsum("...sa,xab,...sb->...x", psi.conj(), PAULI, psi).real

    def sublattice_weight(self, V) -> dict:
        """Probability of each band living on each sublattice label."""
        psi = np.swapaxes(V, -1, -2)
        psi = psi.reshape(*psi.shape[:-1], self.n_sites, self.d)
        w_site = (np.abs(psi) ** 2).sum(-1)  # (..., band, site)
        out = {}
        for idx, s in enumerate(self.lattice.sites):
            out[s.sublattice] = out.get(s.sublattice, 0) + w_site[..., idx]
        return out

    def is_hermitian(self, k=(0.123, 0.456)) -> bool:
        H = self.hamiltonian(k)
        return np.allclose(H, H.conj().T)

    def __repr__(self) -> str:
        tags = sorted({h.tag for h in self.hoppings})
        return (
            f"TightBindingModel({self.name!r}, sites={self.n_sites}, spinful={self.spinful}, "
            f"hoppings={len(self.hoppings)} tags={tags}, params={self.params})"
        )
