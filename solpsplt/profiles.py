"""Time-averaged 1D profiles of a run from the `2d_profiles/*.last10` files (written by the `2d_profiles` script).

    x, y = read_profile(run_dir, 'te', 'omp')          # x: distance from the separatrix [m], y: Te [eV]
    x, y = read_profile(run_dir, 'na', 'od', species=1)

Locations: 'omp' outer midplane (files ...3da...), 'od' outer divertor target ('...3dr...'), 'id' inner target
('...3dl...'). The file base names are the quantity name + '3d' + location letter (+ species index): te3da.last10,
na3dr1.last10, ... Temperatures are in eV, densities in m^-3. At the targets the abscissa is the distance along the
target from the separatrix (its range is several times that at the midplane because of the flux expansion).
Same file format for structured and unstructured runs.
"""
from pathlib import Path

import numpy as np

# quantity -> (file base, species-resolved?)
FILES = {
    'ne': ('ne3d', False), 'te': ('te3d', False), 'ti': ('ti3d', False), 'po': ('po3d', False),
    'na': ('na3d', True), 'vs': ('vs3d', True), 'dn': ('dn3d', True), 'dp': ('dp3d', True),
    'mn': ('mn3d', False), 'ke': ('ke3d', False), 'ki': ('ki3d', False),
}
LOCATIONS = {'omp': 'a', 'od': 'r', 'id': 'l'}


def profile_file(run, quantity, loc='omp', species=None):
    """Path of the profile file of a run directory (2d_profiles/ if it exists, else the run directory itself)."""
    if quantity not in FILES:
        raise KeyError(f"no profile files for '{quantity}' (known: {', '.join(FILES)})")
    if loc not in LOCATIONS:
        raise KeyError(f"unknown location '{loc}' (known: {', '.join(LOCATIONS)})")
    base, resolved = FILES[quantity]
    if resolved and species is None:
        raise ValueError(f"'{quantity}' is species-resolved: give species=<index>")
    run = Path(run)
    d = run / '2d_profiles' if (run / '2d_profiles').is_dir() else run
    return d / f"{base}{LOCATIONS[loc]}{species if resolved else ''}.last10"


def read_profile(run, quantity, loc='omp', species=None):
    """(x, y) of a time-averaged profile: distance from the separatrix [m] and the value, sorted by x."""
    f = profile_file(run, quantity, loc, species)
    if not f.is_file():
        raise FileNotFoundError(f'{f} not found (has the 2d_profiles script been run for this run?)')
    x, y = np.loadtxt(f, unpack=True)
    o = np.argsort(x)
    return x[o], y[o]
