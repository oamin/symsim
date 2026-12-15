"""Band structures along k-paths and on k-grids.

A band structure plot is E_n(k) along a path joining *high-symmetry points* of
the Brillouin zone (BZ), e.g. Gamma (the zone centre), X (edge centre), M
(corner). Those points matter because the symmetries of the crystal act on k as
well: at special points and lines several symmetry operations leave k unchanged,
which is where symmetry-enforced degeneracies (band touchings) live.
For altermagnets we also want full 2D maps over the BZ, because the spin
splitting has a characteristic angular (d-wave, g-wave ...) pattern.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import TightBindingModel

# Standard points in reduced coordinates (units of b1, b2)
SQUARE_POINTS = {"G": (0.0, 0.0), "X": (0.5, 0.0), "Y": (0.0, 0.5), "M": (0.5, 0.5)}
# For a triangular/hexagonal lattice with a1=(1,0), a2=(1/2, sqrt3/2)
HEX_POINTS = {"G": (0.0, 0.0), "K": (2 / 3, 1 / 3), "K'": (1 / 3, 2 / 3), "M": (0.5, 0.0)}

PRETTY = {"G": r"$\Gamma$", "K'": r"$K'$"}


@dataclass
class KPath:
    """A piecewise-straight path through the BZ.

    ``labels`` is a sequence of point names (keys of ``points``). A ``|`` entry
    makes a discontinuous jump, e.g. ["G", "X", "M", "|", "Y", "G"].
    """

    labels: list
    points: dict = field(default_factory=lambda: dict(SQUARE_POINTS))
    n_per_segment: int = 120

    def sample(self, lattice):
        """Return (k_reduced (N,2), distance along path (N,), tick positions, tick labels)."""
        ks, dist, ticks, ticklabels = [], [], [], []
        s = 0.0
        prev = None
        jump = False
        for lab in self.labels:
            if lab == "|":
                jump = True
                continue
            p = np.asarray(self.points[lab], dtype=float)
            if prev is None:
                ticks.append(s)
                ticklabels.append(PRETTY.get(lab, lab))
            elif jump:
                ticklabels[-1] = ticklabels[-1] + "|" + PRETTY.get(lab, lab)
                jump = False
            else:
                t = np.linspace(0, 1, self.n_per_segment)
                pts = prev[None, :] + t[:, None] * (p - prev)[None, :]
                L = np.linalg.norm(lattice.k_to_cart(p - prev))
                ks.append(pts)
                dist.append(s + t * L)
                s += L
                ticks.append(s)
                ticklabels.append(PRETTY.get(lab, lab))
            prev = p
        return np.concatenate(ks), np.concatenate(dist), np.array(ticks), ticklabels


@dataclass
class BandStructure:
    k: np.ndarray  # reduced k-points (N, 2)
    x: np.ndarray  # distance along path (N,)
    E: np.ndarray  # energies (N, n_bands)
    spin: np.ndarray | None  # <sigma> (N, n_bands, 3) or None
    ticks: np.ndarray
    ticklabels: list
    model: TightBindingModel
    weights: dict | None = None  # sublattice weights {label: (N, n_bands)}

    def spin_along(self, axis) -> np.ndarray:
        """Spin projection <sigma . axis> of every state, shape (N, n_bands)."""
        a = np.asarray(axis, dtype=float)
        return self.spin @ (a / np.linalg.norm(a))


def band_structure(model: TightBindingModel, path: KPath | list, n_per_segment: int | None = None) -> BandStructure:
    if not isinstance(path, KPath):
        path = KPath(list(path))
    if n_per_segment:
        path.n_per_segment = n_per_segment
    k, x, ticks, labels = path.sample(model.lattice)
    E, V = model.solve(k)
    spin = None
    if model.spinful:
        n = model.params.get("neel")
        V = resolve_degeneracies(model, E, V, n if n is not None else (0, 0, 1))
        spin = model.spin_expectation(V)
    return BandStructure(k, x, E, spin, ticks, labels, model, model.sublattice_weight(V))


def resolve_degeneracies(model: TightBindingModel, E, V, axis, tol: float = 1e-7):
    """Inside each degenerate set of bands, pick states with definite spin along ``axis``.

    When two bands are exactly degenerate (e.g. spin up and spin down in an
    ordinary antiferromagnet), the eigensolver may return any mixture of them,
    which would show up as meaningless grey in a spin-coloured plot. Rotating
    within the degenerate subspace to diagonalise sigma . axis fixes that
    without changing any energy.
    """
    from .model import spin_matrix

    S = np.kron(np.eye(model.n_sites), spin_matrix(np.asarray(axis, float) / np.linalg.norm(axis)))
    V = V.copy()
    flatE = E.reshape(-1, E.shape[-1])
    flatV = V.reshape(-1, *V.shape[-2:])
    for q in range(flatE.shape[0]):
        e = flatE[q]
        start = 0
        while start < len(e):
            stop = start + 1
            while stop < len(e) and e[stop] - e[start] < tol:
                stop += 1
            if stop - start > 1:
                sub = flatV[q][:, start:stop]
                _, U = np.linalg.eigh(sub.conj().T @ S @ sub)
                flatV[q][:, start:stop] = sub @ U
            start = stop
    return flatV.reshape(V.shape)


def k_grid(n: int = 101, centered: bool = True) -> np.ndarray:
    """Uniform n x n grid of reduced k-points, shape (n, n, 2).

    With ``centered`` the grid runs over [-1/2, 1/2] (BZ centred on Gamma),
    including both edges so plots look symmetric.
    """
    t = np.linspace(-0.5, 0.5, n) if centered else np.linspace(0, 1, n, endpoint=False)
    k1, k2 = np.meshgrid(t, t, indexing="ij")
    return np.stack([k1, k2], axis=-1)


def spin_split_bands(model: TightBindingModel, k, axis=(0, 0, 1)):
    """For a collinear magnet *without SOC*: bands of each spin species separately.

    Without SOC, spin along the Néel axis is a good quantum number, so H(k)
    splits into a spin-up and a spin-down block. Returns (E_up, E_down), each
    of shape (..., n_sites). Works with SOC too, but then the result is only
    the spin-diagonal part and is not the true band structure.
    """
    from .model import spin_matrix

    n = np.asarray(axis, dtype=float)
    n = n / np.linalg.norm(n)
    # rotate spin quantisation axis onto n: projectors (1 +- n.sigma)/2
    _, U = np.linalg.eigh(spin_matrix(n))  # columns: spin down, spin up along n
    H = model.hamiltonian(k)
    ns = model.n_sites
    H = H.reshape(*H.shape[:-2], ns, 2, ns, 2)
    Hr = np.einsum("ab,...ibjc,cd->...iajd", U.conj().T, H, U)
    E_dn = np.linalg.eigvalsh(Hr[..., :, 0, :, 0])
    E_up = np.linalg.eigvalsh(Hr[..., :, 1, :, 1])
    return E_up, E_dn


def spin_splitting_map(model: TightBindingModel, n: int = 101, band: int = 0, axis=(0, 0, 1)):
    """Delta E(k) = E_up(k) - E_down(k) of a given band index over the BZ.

    Returns (k grid (n, n, 2), Delta E (n, n)). Band index counts within each
    spin species (0 = lowest spin-up band vs lowest spin-down band).
    """
    k = k_grid(n)
    up, dn = spin_split_bands(model, k, axis)
    return k, up[..., band] - dn[..., band]
