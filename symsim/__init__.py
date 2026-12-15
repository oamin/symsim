"""symsim: toy crystal lattices, their symmetries, and what those symmetries allow.

Stage 1  tight-binding core       (lattice, model, bands, plotting)
Stage 2  magnetism and SOC        (magnetism, soc)
Stage 3+ symmetry finding, transport, sweeps (not yet)
"""
from . import bands, magnetism, models, plotting, soc
from .bands import BandStructure, KPath, band_structure, k_grid, spin_split_bands, spin_splitting_map
from .lattice import Lattice, Site
from .magnetism import add_collinear_order, add_exchange, net_moment, unit_vector
from .model import PAULI, S0, SX, SY, SZ, TightBindingModel, spin_matrix

__version__ = "0.1.0"
