# symsim

An engine for hunting symmetry-enforced effects in toy crystal lattices.

The idea: generate simple 2D lattice models, put magnetic order on them by hand,
find their (spin-group) symmetries, and tune the coupling between sublattices to
see which effects survive. It was inspired by altermagnetism, where reconsidering
the symmetry of well-known crystals revealed spin-split bands in compensated
magnets. The first target is an intrinsic antiferromagnetic magnetoresistance
comparable to GMR or TMR.

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1 | Tight-binding core: lattices with sublattices, tunable inter-sublattice hopping t′, band plots | done |
| 2 | Magnetism (Néel vector, exchange field), SOC as a knob, conventional AFM vs altermagnet | done |
| 3 | Automated symmetry finding (spglib + spin groups), group–subgroup tree as t′ and SOC change | next |
| 4 | Boltzmann transport versus Néel-vector angle: an MR figure of merit | |
| 5 | Exploration: generate many lattices, sweep t′ and SOC, rank by MR | |

## Quick start

```bash
pip install -e ".[notebooks,dev]"
pytest                     # physics sanity checks
jupyter lab notebooks/     # start with 01, then 02
```

```python
import symsim as s
from symsim import models

m = models.lieb(t=1, tp=0.2, J=0.5)                 # Lieb-lattice altermagnet
bs = s.band_structure(m, ["M", "Y", "G", "X", "M", "G"])
s.plotting.plot_bands(bs)                            # red = spin up, blue = spin down
```

## Notebooks

The notebooks are the main deliverable of each stage: short theory notes next to
the code, intuition first, and plots you can check by eye. They are committed with
their outputs, so they render directly on GitHub.

* `01_tight_binding_basics.ipynb`: tight binding, sublattices, the t′ knob, band
  folding, symmetry-protected degeneracies (checkerboard, honeycomb).
* `02_magnetism_and_altermagnets.ipynb`: Néel order, the first spin-group argument,
  conventional AFM vs d-wave altermagnet (checkerboard and Lieb), what t′ does to
  the spin splitting, SOC and the Néel-angle dependence it creates.

## Code layout

```
symsim/
  lattice.py    geometry only: Bravais vectors, sites, sublattice labels, neighbour shells
  model.py      TightBindingModel: onsite terms + hoppings -> Bloch Hamiltonian H(k)
  magnetism.py  exchange field -J m.sigma, collinear orders, Néel vector
  soc.py        spin-orbit coupling terms (Kane-Mele intrinsic, Rashba), strength = knob
  bands.py      k-paths, band structures, spin-resolved bands, BZ maps of spin splitting
  models.py     library of toy models with named knobs (checkerboard, Lieb, honeycomb)
  plotting.py   lattice, band, BZ-map and Fermi-surface plots
tests/          physics checks (degeneracies, d-wave symmetry, Kane-Mele gap ...)
notebooks/      teaching notebooks, one per stage
```

### Design choices

* **Small numpy core instead of PythTB/Kwant.** H(k) is built vectorised over
  many k-points at once (fast sweeps), every term carries a tag naming its knob,
  and geometry is kept separate from the Hamiltonian so stage 3 can hand the
  lattice plus moments straight to `spglib`. Export to PythTB or Kwant can be
  added if we need their extra features (Berry phases, finite-size transport).
* **Fractional coordinates** for sites and k-points, matching spglib.
* **Bloch convention** with orbital positions in the phases,
  H_ij(k) = Σ_R t_ij(R) exp[i k·(R + r_j − r_i)], which keeps symmetry
  operations and band velocities clean for stages 3 and 4.
* **Sign convention** H = −t c†c: positive t is ordinary hopping.
  Exchange is −J m·σ, so spins align with the local moment for J > 0.
