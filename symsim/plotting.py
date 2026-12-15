"""Plots you can check by eye: the lattice, the bands, and BZ maps.

Colour conventions used everywhere in the notebooks
---------------------------------------------------
* spin up (along the Néel vector) = red, spin down = blue, unpolarised = grey,
  on a diverging scale so a half-polarised state looks half-tinted.
* sublattices keep a fixed colour: A yellow, B aqua, C (non-magnetic) grey.
* bonds are coloured by the knob they belong to: t dark grey, t' violet,
  SOC magenta (SOC bonds are not drawn by default, they are long-range clutter).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.collections import LineCollection

from .bands import BandStructure, k_grid
from .model import TightBindingModel

SPIN_UP = "#ec4647"
SPIN_DN = "#257de0"
NEUTRAL = "#c8c8c8"
INK = "#191919"
INK2 = "#666666"
SUBLATTICE_COLORS = {"A": "#f2a600", "B": "#00b894", "C": "#9c9c9c"}
BOND_COLORS = {"t": "#3d3d3d", "t'": "#6a4ce2", "t2": "#8a8a8a", "soc": "#ee7fac", "rashba": "#ee7fac"}
SPIN_CMAP = LinearSegmentedColormap.from_list("spin", [SPIN_DN, NEUTRAL, SPIN_UP])
DIVERGING = LinearSegmentedColormap.from_list("updown", [SPIN_DN, "#efefef", SPIN_UP])


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def plot_lattice(model: TightBindingModel, ncells: int = 3, ax=None, show_moments: bool = True,
                 skip_tags=("soc", "rashba"), title: str | None = None):
    """Draw a few unit cells: sites coloured by sublattice, bonds by knob, moments as arrows."""
    lat = model.lattice
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2))
    a = lat.vectors
    pos = lat.cart_positions
    cells = [(i, j) for i in range(ncells) for j in range(ncells)]
    # bonds
    seen_tags = {}
    for h in model.hoppings:
        if h.tag in skip_tags:
            continue
        segs = []
        for c in cells:
            r0 = pos[h.i] + np.asarray(c) @ a
            r1 = pos[h.j] + (np.asarray(c) + h.R) @ a
            segs.append([r0, r1])
        strength = np.abs(h.amp).max()
        col = BOND_COLORS.get(h.tag, "#ee7fac")
        lc = LineCollection(segs, colors=col, linewidths=0.8 + 2.2 * min(strength, 1.5) / 1.5, zorder=1)
        ax.add_collection(lc)
        seen_tags[h.tag] = col
    # moments (read back from the onsite exchange: onsite = eps - J m.sigma)
    from .model import PAULI
    mz = np.einsum("xab,iba->ix", PAULI, model.onsite).real / 2  # = -J m
    # sites
    for idx, s in enumerate(lat.sites):
        col = SUBLATTICE_COLORS.get(s.sublattice, "#6a4ce2")
        pts = np.array([pos[idx] + np.asarray(c) @ a for c in cells])
        ax.scatter(pts[:, 0], pts[:, 1], s=140, color=col, edgecolor="white", linewidth=2, zorder=3,
                   label=f"{s.name} (sublattice {s.sublattice})")
        m = -mz[idx]
        if show_moments and model.spinful and np.linalg.norm(m) > 1e-9:
            # ring colour = spin along the Néel vector; arrow = in-plane part of the moment
            spin_col = SPIN_UP if (m @ _neel_axis(model)) > 0 else SPIN_DN
            ax.scatter(pts[:, 0], pts[:, 1], s=330, facecolor="none", edgecolor=spin_col, linewidth=2.5, zorder=4)
            if np.linalg.norm(m[:2]) > 1e-6 * np.linalg.norm(m):
                L = 0.35 * min(np.linalg.norm(a[0]), np.linalg.norm(a[1]))
                proj = L * m[:2] / np.linalg.norm(m)
                for p in pts:
                    ax.annotate("", xy=p + proj / 2, xytext=p - proj / 2,
                                arrowprops=dict(arrowstyle="-|>", color=spin_col, lw=2), zorder=5)
            else:
                sym = "+" if m[2] > 0 else "\u2212"
                for p in pts:
                    ax.text(p[0], p[1], sym, ha="center", va="center", fontsize=10, color="white",
                            fontweight="bold", zorder=5)
    # unit cell outline
    o = np.zeros(2)
    cell = np.array([o, a[0], a[0] + a[1], a[1], o])
    ax.plot(cell[:, 0], cell[:, 1], ls="--", color=INK2, lw=1, zorder=0)
    for tag, col in seen_tags.items():
        ax.plot([], [], color=col, lw=2.5, label=f"bond {tag}")
    if model.spinful and np.abs(mz).max() > 1e-9:
        ax.scatter([], [], s=120, facecolor="none", edgecolor=SPIN_UP, linewidth=2, label="moment up (+)")
        ax.scatter([], [], s=120, facecolor="none", edgecolor=SPIN_DN, linewidth=2, label="moment down (\u2212)")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    ax.set_title(title or model.name, color=INK)
    return ax


def _neel_axis(model):
    n = model.params.get("neel")
    return np.asarray(n if n is not None else (0, 0, 1), dtype=float)


def plot_bands(bs: BandStructure, ax=None, color_by: str | None = "spin", axis=None, title: str | None = None,
               ylim=None, lw: float = 2.0, colorbar: bool = True):
    """Band structure along the k-path.

    color_by = "spin"        colour by <sigma . axis> (axis defaults to the Néel vector)
             = "<sublattice>" colour by weight on that sublattice, e.g. "A"
             = None          plain lines
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.6))
    x, E = bs.x, bs.E
    sc = None
    for n in range(E.shape[1]):
        if color_by is None or (color_by == "spin" and bs.spin is None):
            ax.plot(x, E[:, n], color=INK, lw=lw)
            continue
        if color_by == "spin":
            c = bs.spin_along(axis if axis is not None else _neel_axis(bs.model))[:, n]
            cmap, norm = SPIN_CMAP, plt.Normalize(-1, 1)
        else:
            c = bs.weights[color_by][:, n]
            cmap, norm = LinearSegmentedColormap.from_list("w", [NEUTRAL, SUBLATTICE_COLORS.get(color_by, INK)]), plt.Normalize(0, 1)
        pts = np.stack([x, E[:, n]], axis=1)
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=lw)
        lc.set_array(0.5 * (c[:-1] + c[1:]))
        ax.add_collection(lc)
        sc = lc
    for t in bs.ticks:
        ax.axvline(t, color="#e0e0e0", lw=0.8, zorder=0)
    ax.set_xticks(bs.ticks, bs.ticklabels)
    ax.set_xlim(x[0], x[-1])
    pad = 0.05 * (E.max() - E.min() + 1e-9)
    ax.set_ylim(ylim or (E.min() - pad, E.max() + pad))
    ax.set_ylabel("Energy (units of t)", color=INK2)
    _style(ax)
    if title:
        ax.set_title(title, color=INK)
    if sc is not None and colorbar:
        cb = plt.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
        if color_by == "spin":
            cb.set_ticks([-1, 0, 1], labels=["down", "0", "up"])
            cb.set_label("spin along Néel vector", color=INK2)
        else:
            cb.set_label(f"weight on sublattice {color_by}", color=INK2)
        cb.outline.set_visible(False)
    return ax


def plot_kmap(model: TightBindingModel, values: np.ndarray, k: np.ndarray, ax=None, title: str = "",
              label: str = "", diverging: bool = True, path=None):
    """Colour map of a quantity over the BZ (k from :func:`symsim.bands.k_grid`)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.6))
    kc = model.lattice.k_to_cart(k)
    if diverging:
        vmax = np.abs(values).max() or 1.0
        norm, cmap = TwoSlopeNorm(0, -vmax, vmax), DIVERGING
    else:
        norm, cmap = None, "Greys"
    im = ax.pcolormesh(kc[..., 0], kc[..., 1], values, cmap=cmap, norm=norm, shading="gouraud")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$k_x$", color=INK2)
    ax.set_ylabel(r"$k_y$", color=INK2)
    _style(ax)
    cb = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)
    if title:
        ax.set_title(title, color=INK)
    return ax


def plot_fermi_surface(model: TightBindingModel, mu: float = 0.0, n: int = 201, ax=None, title: str = ""):
    """Fermi contours E_n(k) = mu, coloured by spin along the Néel vector (no-SOC case: exact)."""
    from .bands import spin_split_bands

    if ax is None:
        _, ax = plt.subplots(figsize=(3.8, 3.8))
    k = k_grid(n)
    kc = model.lattice.k_to_cart(k)
    up, dn = spin_split_bands(model, k, _neel_axis(model))
    for E, col, lab in ((up, SPIN_UP, "spin up"), (dn, SPIN_DN, "spin down")):
        for b in range(E.shape[-1]):
            cs = ax.contour(kc[..., 0], kc[..., 1], E[..., b], levels=[mu], colors=col, linewidths=2, linestyles="solid")
        ax.plot([], [], color=col, lw=2, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$k_x$", color=INK2)
    ax.set_ylabel(r"$k_y$", color=INK2)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title(title or f"Fermi surface, $\\mu$ = {mu:g}", color=INK)
    return ax
