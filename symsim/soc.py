"""Spin-orbit coupling (SOC) as tunable hopping terms.

SOC ties the electron's spin to its motion. In a tight-binding model it appears
as *spin-dependent, imaginary* hopping: an electron going from j to i picks up a
small rotation of its spin, i * lambda * (some vector) . sigma. The vector is
fixed by the crystal geometry (which way the bond points, which way the
electric field points). Every function here takes a strength ``lam`` so SOC can
be switched off (lam = 0) or scaled.

Two standard forms are provided:

* **Intrinsic (Kane-Mele type)**, i lam nu_ij sigma_z on second-neighbour bonds
  i -> k -> j, with nu_ij = sign of (d_ik x d_kj)_z, i.e. +1 for a left turn and
  -1 for a right turn. It respects inversion, so it exists in a centrosymmetric
  crystal. For graphene it opens the famous quantum spin Hall gap 6 sqrt(3) lam.
* **Rashba**, i lam (d_hat x sigma)_z on nearest-neighbour bonds. It needs
  broken up/down (z -> -z) symmetry, e.g. a substrate or a gate field.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .model import SX, SY, SZ, TightBindingModel


def add_rashba(model: TightBindingModel, lam: float, bonds, tag: str = "rashba") -> TightBindingModel:
    """Rashba SOC i lam (sigma_x d_y - sigma_y d_x) on the given (i, j, R) bonds."""
    if lam == 0:
        return model
    lat = model.lattice
    for i, j, R in bonds:
        d = lat.bond_vector(i, j, R)
        d = d / np.linalg.norm(d)
        model.add_hopping(1j * lam * (SX * d[1] - SY * d[0]), i, j, R, tag)
    model.params["lambda_R"] = lam
    return model


def kane_mele_paths(model: TightBindingModel, nn_bonds):
    """Second-neighbour paths i -> k -> j built from a list of first-neighbour bonds.

    Returns {(i, j, R): nu} where nu sums sign((d_ik x d_kj)_z) over all
    intermediate sites k. Straight paths contribute 0 automatically.
    """
    lat = model.lattice
    # adjacency: from site a (cell 0) to (b, R) with bond vector
    adj = defaultdict(list)
    for i, j, R in nn_bonds:
        adj[i].append((j, tuple(R)))
        adj[j].append((i, (-R[0], -R[1])))
    nu: dict = defaultdict(float)
    for i in range(lat.n_sites):
        for k, Rk in adj[i]:
            d1 = lat.bond_vector(i, k, Rk)
            for j, Rkj in adj[k]:
                R = (Rk[0] + Rkj[0], Rk[1] + Rkj[1])
                if j == i and R == (0, 0):
                    continue
                d2 = lat.bond_vector(k, j, Rkj)
                cross = d1[0] * d2[1] - d1[1] * d2[0]
                if abs(cross) > 1e-9:
                    nu[(i, j, R)] += np.sign(cross)
    # keep one direction of each undirected pair (the reverse is the h.c.)
    out = {}
    for (i, j, R), v in nu.items():
        if v == 0:
            continue
        rev = (j, i, (-R[0], -R[1]))
        if rev in out:
            continue
        out[(i, j, R)] = v
    return out


def add_intrinsic_soc(
    model: TightBindingModel, lam: float, nn_bonds, tag: str = "soc", only_sublattices=None
) -> TightBindingModel:
    """Kane-Mele-type intrinsic SOC i lam nu_ij sigma_z on second-neighbour paths.

    ``only_sublattices`` (optional set of labels) keeps only paths whose two
    ends both belong to those sublattices, e.g. the magnetic ones.
    """
    if lam == 0:
        return model
    lat = model.lattice
    for (i, j, R), nu in kane_mele_paths(model, nn_bonds).items():
        if only_sublattices is not None and not (
            lat.sites[i].sublattice in only_sublattices and lat.sites[j].sublattice in only_sublattices
        ):
            continue
        model.add_hopping(1j * lam * nu * SZ, i, j, R, tag)
    model.params["lambda_SO"] = lam
    return model
