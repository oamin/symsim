"""Physics sanity checks. Each test is a statement you could check on paper."""
import numpy as np
import pytest

import symsim as s
from symsim import models

rng = np.random.default_rng(0)
K_RANDOM = rng.uniform(-0.5, 0.5, size=(50, 2))


def swap(k):
    return k[..., ::-1]


# ------------------------------------------------------------------ geometry
def test_bond_counts():
    assert len(models.lieb_lattice().bonds(0.5)) == 4  # C-A x2, C-B x2
    assert len(models.checkerboard_lattice().bonds(np.sqrt(2) / 2, ("A", "B"))) == 4
    assert len(models.honeycomb_lattice().bonds(1 / np.sqrt(3))) == 3


def test_reciprocal_vectors():
    lat = models.honeycomb_lattice()
    assert np.allclose(lat.vectors @ lat.reciprocal_vectors.T, 2 * np.pi * np.eye(2))


@pytest.mark.parametrize(
    "m",
    [
        models.checkerboard(tp=0.3, delta=0.2, J=0.7, neel=(1, 1, 0), lam_R=0.1),
        models.lieb(tp=0.2, J=0.5, neel=(1, 0, 1), lam=0.1, lam_R=0.05),
        models.honeycomb(t2=0.1, J=0.3, lam=0.05),
    ],
)
def test_hermitian(m):
    H = m.hamiltonian(K_RANDOM)
    assert np.allclose(H, np.conj(np.swapaxes(H, -1, -2)))


# ------------------------------------------------------------------ stage 1
def test_decoupled_sublattices_are_two_square_lattices():
    """t' = 0: each sublattice is its own square lattice, E = -2t(cos kx + cos ky)."""
    m = models.checkerboard(t=1, tp=0, spinful=False)
    E = m.energies(K_RANDOM)
    kx, ky = 2 * np.pi * K_RANDOM.T
    expected = -2 * (np.cos(kx) + np.cos(ky))
    assert np.allclose(E, np.stack([expected, expected], -1))


def test_tprime_splits_bands_except_on_zone_boundary():
    """t' hybridises A and B with strength 4t' cos(kx/2) cos(ky/2): zero on the X-M edge."""
    m = models.checkerboard(t=1, tp=0.5, spinful=False)
    E_edge = m.energies([0.5, 0.2])
    E_in = m.energies([0.2, 0.1])
    assert abs(E_edge[1] - E_edge[0]) < 1e-12
    kx, ky = 2 * np.pi * 0.2, 2 * np.pi * 0.1
    assert np.isclose(E_in[1] - E_in[0], 2 * 4 * 0.5 * abs(np.cos(kx / 2) * np.cos(ky / 2)))


def test_inequivalent_sublattices_open_gap_on_zone_boundary():
    m = models.checkerboard(t=1, tp=0.5, eps_A=0.4, eps_B=-0.4, spinful=False)
    E = m.energies([0.5, 0.2])
    assert np.isclose(E[1] - E[0], 0.8)


def test_graphene_dirac_point_and_kane_mele_gap():
    K = s.bands.HEX_POINTS["K"]
    E0 = models.honeycomb().energies(K)
    assert np.allclose(E0, 0, atol=1e-12)
    lam = 0.05
    E = models.honeycomb(lam=lam).energies(K)
    assert np.isclose(E[2] - E[1], 6 * np.sqrt(3) * lam)


# ------------------------------------------------------------------ stage 2
def test_conventional_afm_is_spin_degenerate_everywhere():
    m = models.checkerboard(tp=0.6, delta=0.0, J=0.8)
    up, dn = s.spin_split_bands(m, K_RANDOM)
    assert np.allclose(up, dn)
    E = m.energies(K_RANDOM)
    assert np.allclose(E[:, 0::2], E[:, 1::2])  # Kramers-like pairs


@pytest.mark.parametrize("m", [models.checkerboard(tp=0.6, delta=0.3, J=0.8), models.lieb(tp=0.2, J=0.5)])
def test_altermagnet_d_wave(m):
    up, dn = s.spin_split_bands(m, K_RANDOM)
    up_sw, dn_sw = s.spin_split_bands(m, swap(K_RANDOM))
    # rotating k by 90 degrees exchanges spin up and spin down: E_up(kx,ky) = E_dn(ky,kx)
    assert np.allclose(up, dn_sw) and np.allclose(dn, up_sw)
    # zero splitting on the diagonals kx = +-ky ...
    diag = np.array([[0.1, 0.1], [0.3, -0.3], [0.45, 0.45]])
    u, d = s.spin_split_bands(m, diag)
    assert np.allclose(u, d)
    # ... but finite splitting along the axes, with opposite sign on kx and ky
    u, d = s.spin_split_bands(m, np.array([[0.25, 0.0], [0.0, 0.25]]))
    assert np.abs(u[0] - d[0]).max() > 1e-2
    assert np.allclose(u[0] - d[0], -(u[1] - d[1]))
    # and no net magnetisation
    assert np.allclose(s.net_moment(m), 0)


def test_lieb_splitting_needs_magnetism():
    up, dn = s.spin_split_bands(models.lieb(tp=0.2, J=0.0), K_RANDOM)
    assert np.allclose(up, dn)


def test_neel_direction_irrelevant_without_soc():
    Ez = models.lieb(tp=0.2, J=0.5, neel=(0, 0, 1)).energies(K_RANDOM)
    Ex = models.lieb(tp=0.2, J=0.5, neel=(1, 0, 0)).energies(K_RANDOM)
    assert np.allclose(Ez, Ex)


def test_neel_direction_matters_with_soc():
    Ez = models.lieb(tp=0.2, J=0.5, neel=(0, 0, 1), lam=0.1).energies(K_RANDOM)
    Ex = models.lieb(tp=0.2, J=0.5, neel=(1, 0, 0), lam=0.1).energies(K_RANDOM)
    assert not np.allclose(Ez, Ex)


def test_ferromagnet_has_net_moment():
    m = models.checkerboard(spinful=True)
    s.add_collinear_order(m, 0.5, {"A": 1, "B": 1})
    assert np.allclose(s.net_moment(m), [0, 0, 1.0])


def test_band_structure_resolves_degenerate_spins():
    m = models.checkerboard(tp=0.6, J=0.8)
    bs = s.band_structure(m, ["G", "X", "M", "G"], n_per_segment=20)
    sz = bs.spin_along((0, 0, 1))
    assert np.allclose(np.abs(sz), 1, atol=1e-6)
