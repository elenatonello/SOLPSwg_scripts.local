#!/usr/bin/env python
# coding: utf-8
"""
watch_omp_profiles.py

Live monitor for radial profiles at a chosen poloidal cut (OMP, IMP, outer
or inner divertor target), reading directly from a run's b2time.nc while
the run is still going (unlike 2d_profiles/.last10 files, which are only
written once the run finishes, b2time.nc is appended to continuously, so
this is what lets you watch profiles evolve live).

Each run is identified by its top-level directory, which must contain
b2time.nc (or b2mn.exe.dir/b2time.nc). The plot re-reads the file and
redraws on a fixed interval until the window is closed or you hit Ctrl+C.

Works with b2time.nc from both SOLPS-ITER 3.2.1 and 3.0.9. Differences handled:
  * 3.2.1 stores the radial coordinate as ds{a,i,l,r} variables inside b2time.nc;
    3.0.9 only writes it as text files ds{a,i,l,r} in the run directory, which are
    read instead.
  * 3.2.1 stores na/dn/vs/vx/vy/dp with a species axis (time, ns, ny); 3.0.9 stores
    dn/dp/vs/vx/vy without one (time, ny) and has no na3d* at all. Species-less
    variables are drawn as a single line (and ignore --species); quantities missing
    from the file are reported once on stderr and skipped.

Thomson scattering (--ts): overlays, on the OMP plot, the profile along the
vertical line R = --ts-r (default 0.9 m) where it crosses the separatrix below
the magnetic axis, remapped to r - r_sep at the OMP through the poloidal flux.
It goes from the inner edge of the grid downwards to the outermost flux surface
the line reaches. b2time.nc has no data there, so these values come from the most
recent 2D state (plasmastate.NNNN while the job runs, b2fstate once it is
written): a single snapshot, not the --window average, refreshed only when a new
file appears. Available for ne, te, ti, po and na; needs the solpsplt package of
solps-iter_3.2.1/scripts.local.

Particle flux at the targets (-q fn fncs, with --location od / id): the ion flux density
onto the target [m^-2 s^-1], positive towards the target on both sides.
  fn    the b2time.nc flux fn3d{r,l} [s^-1] divided by the face area of the target
        (gs of b2fgmtry): the same quantity as the fn3d{r,l}.last10 files. Structured
        grids (3.0.9) only; 3.2.1 stores it per species and the unstructured target
        face areas are not read.
  fncs  estimate n_i c_s with c_s = sqrt((Te + Ti) / m_i) at the target face, n_i the D+
        density na3d (species 1), or ne3d where the file has no na3d (3.0.9). This is the
        flux density ALONG B, larger than fn by the incidence factor of the field line on
        the target (about 0.01 - 0.02 at the TCV outer target), so compare shapes, not values.

Ion current onto the targets (-q jsat, with --location od / id): j = e * sum_is Z(is) * fna(is) / gs
[kA m^-2] on the target faces, positive towards the target on both sides (like fn), summed over all
species with a charge Z = zamin (neutrals drop out). The species-resolved fna is not in b2time.nc (it only
has the total fn3d and the total current fc3d), so, like --ts, it comes from the most recent 2D state
(plasmastate.NNNN while the job runs, b2fstate once it is written): a single snapshot, not the --window
average, refreshed only when a new file appears; --steps and --delta do not apply. Structured grids
(3.0.9) only. This is the particle-flux part of the current only: the total current of b2time.nc (fc3d{r,l})
also holds the other terms of fch (viscous, diamagnetic, ...).

Heat flux at the targets (-q fhe fhi fht, with --location od / id): the energy flux density
onto the target [MW/m^2], positive towards the target on both sides, from the b2time.nc
variables fe3d{r,l} (electrons), fi3d{r,l} (ions) and ft3d{r,l} (total, which also holds the
kinetic, potential and other energy channels, so it is larger than fhe + fhi) [W] divided by the
face area of the target, like fn. The legend shows the power integrated over the target
(guard rings excluded), in kW. Structured grids (3.0.9) only. The values agree with the
fe3d / fi3d / ft3d{r,l}.last10 files.

Radial electric field (-q er): E_r = -d(phi)/dr [kV/m] from po3d{a,i,r,l}, differentiated
along the radial coordinate ds{a,i,r,l} of the chosen cut (np.gradient on the non-uniform
grid, positive outwards). It is the component along that grid line, so at the OMP / IMP it is
the radial field; the two end points (guard cells) use one-sided differences, so ignore them.
The --window average, --steps and --delta work as for the other quantities.

Usage:
    python watch_omp_profiles.py run_dir1 [run_dir2 ...] [options]

Examples:
    python watch_omp_profiles.py runs/A
    python watch_omp_profiles.py runs/A runs/B --labels "case A" "case B"
    python watch_omp_profiles.py runs/A_long_name_1 runs/A_long_name_2    # legend: only the part that differs
    python watch_omp_profiles.py runs/A runs/B --label-width 0            # full directory names
    python watch_omp_profiles.py runs/A -q ne te ti na --species 0 1 --interval 5
    python watch_omp_profiles.py runs/A --location od -q ne te ti
    python watch_omp_profiles.py runs/A --steps 100 500 -1    # specific time indices
    python watch_omp_profiles.py runs/A --ts                  # add the Thomson scattering profile
    python watch_omp_profiles.py runs/A --location od -q te ne fn fncs   # target flux
    python watch_omp_profiles.py runs/A --location od -q fhe fhi fht   # target heat flux
    python watch_omp_profiles.py runs/A -q po er                # potential and radial E field
    python watch_omp_profiles.py runs/A --location od -q fn jsat   # ion current onto the outer target
"""

import argparse
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import matplotlib
import netCDF4 as nc
import numpy as np

PALETTE = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
    "#e87ba4", "#008300", "#4a3aa7", "#e34948",
]
LINESTYLES = ["-", "--", "-.", ":"]

# quantity key -> (netcdf variable base, y-axis label, species-resolved?, log scale?, convert J->eV?)
# b2time.nc stores raw solver units (temperatures in Joules); the eV conversion normally
# happens in the `2d_profiles` shell script's postprocessing, which this script bypasses
# by reading b2time.nc directly, so it has to do that conversion itself.
QUANTITIES = {
    "ne": ("ne3d", "$n_e$ [m$^{-3}$]", False, False, False),
    "te": ("te3d", "$T_e$ [eV]", False, False, True),
    "ti": ("ti3d", "$T_i$ [eV]", False, False, True),
    "po": ("po3d", "potential [V]", False, False, False),
    "na": ("na3d", "$n_s$ [m$^{-3}$]", True, False, False),
    "vs": ("vs3d", r"$v_\parallel$ [m/s]", True, False, False),
    "vx": ("vx3d", "$v_x$ [m/s]", True, False, False),
    "vy": ("vy3d", "$v_y$ [m/s]", True, False, False),
    "dn": ("dn3d", "$D_n$ [m$^2$/s]", True, False, False),
    "dp": ("dp3d", "$D_p$ [m$^2$/s]", True, False, False),
    "an": ("an3d", "anomalous coeff.", False, False, False),
    "ke": ("ke3d", r"$\kappa_e$", False, False, False),
    "ki": ("ki3d", r"$\kappa_i$", False, False, False),
    "mn": ("mn3d", "Mach number", False, False, False),
    # target particle flux density, positive towards the target (location od / id only; see read_target_flux)
    "fn": (None, r"ion flux onto target $\Gamma$ [m$^{-2}$ s$^{-1}$]", False, False, False),
    "fncs": (None, r"$n_i c_s$ (along B) [m$^{-2}$ s$^{-1}$]", False, False, False),
}
TARGET_FLUX = ("fn", "fncs")
QUANTITIES["jsat"] = (None, r"ion current onto target $j_{sat}=e\sum_s Z_s\Gamma_s$ [kA/m$^2$]", False, False, False)
QUANTITIES["er"] = (None, r"$E_r = -\partial\phi/\partial r$ [kV/m]", False, False, False)
# target heat flux density [MW/m^2], positive towards the target: quantity -> b2time.nc variable base
TARGET_HEAT = {"fhe": "fe3d", "fhi": "fi3d", "fht": "ft3d"}
QUANTITIES["fhe"] = (None, r"$q_e$ to target [MW/m$^2$]", False, False, False)
QUANTITIES["fhi"] = (None, r"$q_i$ to target [MW/m$^2$]", False, False, False)
QUANTITIES["fht"] = (None, r"$q_{tot}$ to target [MW/m$^2$]", False, False, False)
DERIVED = TARGET_FLUX + tuple(TARGET_HEAT) + ("er",)     # computed from several b2time.nc variables
AMU = 1.66053906660e-27
DEFAULT_QUANTITIES = ["ne", "te", "ti", "po"]

# location key -> (netcdf variable/ds suffix, display name for axis labels)
LOCATIONS = {
    "omp": ("a", "OMP"),
    "imp": ("i", "IMP"),
    "od": ("r", "outer divertor target"),
    "id": ("l", "inner divertor target"),
}
DEFAULT_LOCATION = "omp"

TIME_VAR_CANDIDATES = ["timesa", "times"]
EV = 1.602176634e-19

# location suffix -> name of the spatial dimension in b2time.nc
SPATIAL_DIMS = {"a": "nya", "i": "nyi", "l": "nybl", "r": "nybr"}

TS_R = 0.9                                      # major radius of the Thomson scattering line [m]
TS_QUANTITIES = ("ne", "te", "ti", "po", "na")  # fields present in plasmastate / b2fstate
CELL_FIELDS = ("ne", "te", "ti", "po")          # one value per cell in a 2D state; na, fna have a species axis

LABEL_WIDTH = 30     # run names longer than this are shortened (--label-width; 0 = never)
LEGEND_WRAP = 40     # legend entries longer than this are wrapped onto several lines

_WARNED = set()
_TARGET_AREA = {}   # (run_dir, suffix) -> face areas of the target [m^2]
_TS_GEOMETRY = {}   # (run_dir, R) -> (mesh, cell indices along the line, r - r_sep at the OMP)
_TS_STATE = {}      # (run_dir, fields) -> (file, mtime, blocks)


def warn_once(msg):
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"warning: {msg}", file=sys.stderr)


def shorten(text, width):
    """text cut to `width` characters with an ellipsis in the middle (so both its start and end stay readable)."""
    if width <= 0 or len(text) <= width:
        return text
    keep = max(width - 1, 2)
    head = (keep + 1) // 2
    return text[:head] + "…" + text[len(text) - (keep - head):]


def short_labels(names, width):
    """Legend labels for run directory names: the leading and trailing '_'-separated parts that all the runs
    share are dropped (when there are several), and what remains is cut to `width` characters."""
    parts = [n.split("_") for n in names]
    if len(names) > 1:
        lead = 0
        while all(len(p) > lead + 1 and p[lead] == parts[0][lead] for p in parts):
            lead += 1
        trail = 0
        while all(len(p) > lead + trail + 1 and p[-1 - trail] == parts[0][-1 - trail] for p in parts):
            trail += 1
        parts = [p[lead:len(p) - trail] for p in parts]
    labels = ["_".join(p) for p in parts]
    if len(set(labels)) != len(labels):            # stripping made two runs look alike: keep the full names
        labels = list(names)
    return [shorten(label, width) for label in labels]


def legend_wrapped(ax):
    """ax.legend with the long entries wrapped onto several lines instead of widening the legend."""
    handles, texts = ax.get_legend_handles_labels()
    if LEGEND_WRAP > 0:
        texts = [textwrap.fill(t, LEGEND_WRAP, break_long_words=True, break_on_hyphens=False) for t in texts]
    ax.legend(handles, texts, fontsize=8)


def find_b2time(run_dir):
    for candidate in (run_dir / "b2mn.exe.dir" / "b2time.nc", run_dir / "b2time.nc"):
        if candidate.is_file():
            return candidate
    return None


def read_ds(ds_nc, b2time_path, run_dir, suffix):
    """Radial coordinate for the chosen cut: the ds{suffix} variable in b2time.nc
    (3.2.1) or, failing that, the ds{suffix} text file next to it / in the run
    directory (3.0.9). Returns None if neither is usable."""
    var = f"ds{suffix}"
    if var in ds_nc.variables:
        return np.asarray(ds_nc.variables[var][:])
    n_expected = None
    dim = SPATIAL_DIMS.get(suffix)
    if dim in ds_nc.dimensions:
        n_expected = len(ds_nc.dimensions[dim])
    for folder in (b2time_path.parent, run_dir, run_dir / "b2mn.exe.dir"):
        path = folder / var
        if not path.is_file():
            continue
        try:
            ds = np.atleast_1d(np.loadtxt(path))
        except ValueError:
            continue
        if n_expected is not None and ds.shape[0] != n_expected:
            warn_once(f"{path} has {ds.shape[0]} points but b2time.nc has {n_expected} "
                      f"along {dim}; ignoring it")
            continue
        return ds
    warn_once(f"no radial coordinate '{var}' in {b2time_path} or as a file under {run_dir}")
    return None


def import_solpsplt():
    """The mesh and state readers, shared with the other tools of 3.2.1 scripts.local."""
    try:
        import solpsplt.sample
    except ImportError:
        root = Path(__file__).resolve().parents[2]
        sys.path.append(str(root / "solps-iter_3.2.1" / "scripts.local"))
        import solpsplt.sample
    return solpsplt


def run_file(run_dir, name):
    # b2mn.exe.dir is emptied when a run finishes, and the geometry then lives in ../baserun
    for folder in (run_dir / "b2mn.exe.dir", run_dir, run_dir.parent / "baserun", run_dir / "baserun"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"no {name} in {run_dir} (also looked in b2mn.exe.dir and ../baserun)")


def cells_along(sp, mesh, p0, p1, n=4000):
    """Cells crossed by the straight line p0 -> p1 (R, Z), in order, each once."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    found = sp.sample.find_cells(mesh, np.asarray(p0) + t * (np.asarray(p1) - np.asarray(p0)))
    return np.array(list(dict.fromkeys(found[found >= 0])), dtype=int)


def omp_cells_and_psi(sp, mesh, run_dir):
    """(OMP cells from the core outwards, poloidal flux of every cell), interior cells only."""
    if mesh.kind == "structured":
        nx, ny = mesh.nx, mesh.ny
        fpsi = sp.read_cf(mesh.geom_file, {"fpsi"})["fpsi"].reshape(nx + 2, ny + 2, 4, order="F")
        psi = fpsi[1:nx + 1, 1:ny + 1].mean(axis=2).T.ravel()
        match = re.search(r"^\s*'b2mwti_jxa'\s+'\s*(\d+)", run_file(run_dir, "b2mn.dat").read_text(), re.M)
        if match:
            jxa = int(match.group(1))
        else:                                    # B2.5 default for a lower single null
            left, right = mesh.cuts[:2]
            jxa = right - (right - left) // 4
        return np.arange(ny) * nx + jxa, psi

    geo = sp.read_cf(mesh.geom_file, {"vxFpsi", "cvVxP", "cvVx"})
    start, count = geo["cvVxP"][:mesh.nCv] - 1, geo["cvVxP"][mesh.nCv:]
    psi = np.array([geo["vxFpsi"][geo["cvVx"][start[c]:start[c] + count[c]] - 1].mean()
                    for c in np.flatnonzero(mesh.ok)])
    text = run_file(run_dir, "b2.user.parameters").read_text()
    points = {}
    for idx, r, z in re.findall(r"rzomp\(1,\s*([12])\)\s*=\s*([^\s,]+)\s*,\s*([^\s,]+)", text):
        points[idx] = (float(r.replace("D", "E")), float(z.replace("D", "E")))
    if len(points) != 2:
        raise ValueError("rzomp not found in b2.user.parameters")
    return cells_along(sp, mesh, points["1"], points["2"]), psi


def ts_geometry(sp, run_dir, dsa, r_ts):
    """(mesh, cells, x): cells crossed by the line R = r_ts below the magnetic axis and
    their r - r_sep at the OMP, mapped through the poloidal flux."""
    key = (str(run_dir), r_ts)
    if key in _TS_GEOMETRY:
        return _TS_GEOMETRY[key]
    mesh = sp.open_mesh(sp.find_geometry(run_dir))
    omp, psi = omp_cells_and_psi(sp, mesh, run_dir)
    if len(omp) != len(dsa) - 2:                 # dsa includes one guard cell at each end
        raise ValueError(f"found {len(omp)} OMP cells but dsa has {len(dsa)} points")
    x_omp = dsa[1:-1]
    spacing = np.hypot(*np.diff(mesh.centres[omp], axis=0).T)
    if not np.allclose(np.abs(np.diff(x_omp)), spacing, rtol=0.05, atol=2e-4):
        raise ValueError("the OMP cells of the grid do not match the spacing of dsa")
    order = np.argsort(psi[omp])
    z_omp = np.interp(0.0, x_omp, mesh.centres[omp, 1])     # midplane height at the separatrix

    cells = cells_along(sp, mesh, (r_ts, z_omp), (r_ts, mesh.cell_extent[2]))
    if cells.size == 0:
        raise ValueError(f"the line R = {r_ts} m does not cross the grid below the midplane")
    x = np.interp(psi[cells], psi[omp][order], x_omp[order], left=np.nan, right=np.nan)
    cells, x = cells[np.isfinite(x)], x[np.isfinite(x)]
    if x.size == 0 or not x.min() < 0.0 < x.max():
        raise ValueError(f"the line R = {r_ts} m does not cross the separatrix below the midplane")
    # stop at the outermost flux surface reached: further down the line turns back
    # towards the separatrix along the outer divertor leg
    end = int(np.argmax(x)) + 1
    _TS_GEOMETRY[key] = (mesh, cells[:end], x[:end])
    return _TS_GEOMETRY[key]


def latest_state(sp, run_dir, mesh, fields=("ne", "te", "ti", "po", "na")):
    """(file, mtime, blocks) of the most recently written complete 2D state of a run, with the blocks `fields`."""
    files = []
    for folder in (run_dir / "b2mn.exe.dir", run_dir):
        files += list(folder.glob("plasmastate.[0-9]*")) + list(folder.glob("b2fstate"))
    key = (str(run_dir), fields)
    for mtime, path in sorted(((f.stat().st_mtime, f) for f in files), reverse=True):
        cached = _TS_STATE.get(key)
        if cached and cached[:2] == (path, mtime):
            return cached
        if path.name == "b2fstate" and path.stat().st_size < 8 * mesh.ncell_all:
            continue                             # stub written at the start of a job
        try:
            if path.name == "b2fstate":
                blocks = sp.read_cf(path, set(fields))
            else:
                blocks = sp.read_plasmastate(path)
            complete = all(blocks[k].size > 0 and blocks[k].size % mesh.ncell_all == 0
                           and (blocks[k].size == mesh.ncell_all or k not in CELL_FIELDS) for k in fields)
        except Exception:                        # file still being written
            continue
        if complete:
            _TS_STATE[key] = (path, mtime, {k: blocks[k] for k in fields})
            return _TS_STATE[key]
    raise FileNotFoundError(f"no complete plasmastate / b2fstate in {run_dir} yet")


def read_ts(run_dir, qty, dsa, r_ts, species_filter, convert_ev):
    """(x, [(species or None, values)], description of the state file) on the TS line."""
    sp = import_solpsplt()
    mesh, cells, x = ts_geometry(sp, run_dir, dsa, r_ts)
    path, mtime, blocks = latest_state(sp, run_dir, mesh)
    if qty == "na":
        nsp = blocks["na"].size // mesh.ncell_all
        series = [(i, mesh.cell_values(blocks["na"], nsp, i)[cells]) for i in range(nsp)
                  if species_filter is None or i in species_filter]
    else:
        values = mesh.cell_values(blocks[qty])[cells]
        series = [(None, values / EV if convert_ev else values)]
    return x, series, f"{path.name}, {time.strftime('%d/%m %H:%M', time.localtime(mtime))}"


def target_area(run_dir, suffix, n):
    """Face areas [m^2] of the rings at the outer ('r') or inner ('l') target, guard rings included,
    from gs of the (structured) b2fgmtry: the area of the low-ix face of a cell, so the outer
    target is gs[nx+1] and the inner one gs[1]."""
    key = (str(run_dir), suffix)
    if key not in _TARGET_AREA:
        sp = import_solpsplt()
        geo = sp.read_cf(sp.find_geometry(run_dir), {"nx,ny", "gs"})
        if "gs" not in geo:
            raise ValueError("no face areas (gs) in the b2fgmtry: unstructured grid, use fncs")
        nx, ny = (int(v) for v in geo["nx,ny"])
        gs = geo["gs"].reshape(nx + 2, ny + 2, 3, order="F")[:, :, 0]
        _TARGET_AREA[key] = gs[nx + 1] if suffix == "r" else gs[1]
    area = _TARGET_AREA[key]
    if area.shape[0] != n:
        raise ValueError(f"{n} target rings in b2time.nc but {area.shape[0]} in the b2fgmtry")
    return area


def read_target_current(run_dir, suffix, n):
    """(j, description of the state file): ion current density onto the outer ('r') / inner ('l') target
    [kA m^-2], e * sum_is Z(is) * fna(is) / gs on the n target rings (guard rings included), positive towards
    the target, from the latest 2D state (see the module docstring)."""
    sp = import_solpsplt()
    mesh = sp.open_mesh(sp.find_geometry(run_dir))
    if mesh.kind != "structured":
        raise ValueError("jsat needs the target faces of a structured grid (3.0.9); not available on unstructured grids")
    path, mtime, blocks = latest_state(sp, run_dir, mesh, ("fna",))
    nx, ny = mesh.nx, mesh.ny
    nsp = blocks["fna"].size // (2 * mesh.ncell_all)
    fna = blocks["fna"].reshape(nx + 2, ny + 2, 2, nsp, order="F")[:, :, 0, :]      # poloidal component
    species = sp.State.from_blocks(mesh, {"na": np.zeros(nsp * mesh.ncell_all)}, run=run_dir, file=path).species_arrays()
    if species is None:
        raise ValueError(f"no species charges (zamin): no b2fstate with a species header in {run_dir}")
    zamin = np.asarray(species[1], dtype=float)
    if zamin.size != nsp:
        raise ValueError(f"fna has {nsp} species but the b2fstate lists {zamin.size}")
    area = target_area(run_dir, suffix, ny + 2)
    gamma = fna[nx + 1] if suffix == "r" else fna[1]                                   # (ny+2, nsp), s^-1
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.where(area > 0, EV * 1e-3 * (gamma @ zamin) / area, np.nan)                    # guard rings have no face
    j = j if suffix == "r" else -j                                                    # the inner target counts negative
    if j.shape[0] != n:
        raise ValueError(f"{n} target rings in b2time.nc but {j.shape[0]} in the state")
    return j, f"{path.name}, {time.strftime('%d/%m %H:%M', time.localtime(mtime))}"


def read_er(ds_nc, suffix, dsa, b2time_path):
    """Time history (nt, n) of E_r = -dphi/dr in kV/m along the cut, or None if po3d is missing."""
    var = f"po3d{suffix}"
    if var not in ds_nc.variables:
        warn_once(f"{var} not in {b2time_path}; skipping 'er'")
        return None
    phi = np.asarray(ds_nc.variables[var][:])
    if phi.ndim != 2 or phi.shape[1] != len(dsa):
        raise ValueError(f"{var} has shape {phi.shape}, not (time, {len(dsa)})")
    order = np.argsort(dsa)
    er = np.empty_like(phi, dtype=float)
    er[:, order] = -np.gradient(phi[:, order], dsa[order], axis=1) * 1e-3
    return er


def read_target_flux(ds_nc, qty, suffix, run_dir, b2time_path, ion_mass):
    """Time history (nt, nrings) of the ion flux density onto the target, positive towards
    the target (see the module docstring for fn and fncs), or None if b2time.nc lacks the data."""
    def history(base):
        var = f"{base}{suffix}"
        return np.asarray(ds_nc.variables[var][:]) if var in ds_nc.variables else None

    if qty == "fn" or qty in TARGET_HEAT:
        base = "fn3d" if qty == "fn" else TARGET_HEAT[qty]
        raw = history(base)
        if raw is None:
            warn_once(f"{base}{suffix} not in {b2time_path}; skipping '{qty}'")
            return None
        if raw.ndim != 2:
            raise ValueError(f"{base}{suffix} has a species axis (3.2.1) and the target face areas of "
                             f"unstructured grids are not read" + ("" if qty != "fn" else ": use fncs"))
        area = target_area(run_dir, suffix, raw.shape[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            flux = np.where(area > 0, raw / area, np.nan)        # guard rings have no face
        if qty in TARGET_HEAT:
            flux = flux * 1e-6                                   # W/m^2 -> MW/m^2
        return flux if suffix == "r" else -flux                  # the inner target counts negative

    te, ti = history("te3d"), history("ti3d")
    dens = history("na3d")
    if dens is None:
        dens = history("ne3d")
        if dens is not None:
            warn_once(f"na3d{suffix} not in {b2time_path}: using ne for fncs (includes impurity electrons)")
    elif dens.ndim == 3:
        if dens.shape[1] < 2:
            raise ValueError(f"na3d{suffix} has no species 1")
        dens = dens[:, 1, :]                                     # D+ (species 0 is D0)
    if te is None or ti is None or dens is None:
        warn_once(f"te3d{suffix}, ti3d{suffix} or the density not in {b2time_path}; skipping 'fncs'")
        return None
    c_s = np.sqrt((te + ti) / (ion_mass * AMU))                  # te, ti in J
    return dens * c_s


def series_style(sp_idx, run_label):
    """Linestyle and legend text for one series; sp_idx None = no species axis."""
    if sp_idx is None:
        return "-", run_label
    return LINESTYLES[sp_idx % len(LINESTYLES)], f"{run_label} (species {sp_idx})"


def window_mean(values, window):
    n = values.shape[0]
    k = min(window, n)
    return values[n - k:, ...].mean(axis=0)


def pick_time(values, window, step):
    """Time reduction for one profile: the mean of the last `window` steps, or
    the single step `step` (Python indexing, negative counts from the end)."""
    if step is None:
        return window_mean(values, window)
    n = values.shape[0]
    if not -n <= step < n:
        raise IndexError(f"step {step} out of range for {n} time steps")
    return values[step, ...]


def last_and_prev_avg(values, window, step=None):
    """Split a time-history array into one step (default: the last) and the mean
    of the `window` steps immediately before it (excludes that step itself)."""
    n = values.shape[0]
    if step is None:
        step = n - 1
    elif not -n <= step < n:
        raise IndexError(f"step {step} out of range for {n} time steps")
    else:
        step %= n
    if step < 1:
        return values[step, ...], values[step, ...]
    k = min(window, step)
    return values[step, ...], values[step - k:step, ...].mean(axis=0)


def relative_delta_pct(last, prev_avg):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev_avg != 0, (last - prev_avg) / prev_avg * 100.0, np.nan)


def read_quantity(ds_nc, base, suffix, window, convert_ev, step=None):
    var = f"{base}{suffix}"
    if var not in ds_nc.variables:
        return None
    val = pick_time(np.asarray(ds_nc.variables[var][:]), window, step)
    if convert_ev:
        val = val / EV
    return val


def read_species_quantity(ds_nc, base, suffix, window, species_filter, n_spatial, step=None):
    prefix = f"{base}{suffix}"

    # Convention A: one variable per species, e.g. na3da0, na3da1, ...
    found = []
    for name in ds_nc.variables:
        if name.startswith(prefix):
            idx_str = name[len(prefix):]
            if idx_str.isdigit():
                found.append((int(idx_str), name))
    found.sort()
    if found:
        if species_filter is not None:
            found = [(i, name) for i, name in found if i in species_filter]
        return [(i, pick_time(np.asarray(ds_nc.variables[name][:]), window, step)) for i, name in found]

    # Convention B: one variable with an extra species axis, e.g. na3da(time, ns, nya)
    # (axis order not assumed -- matched by size against the spatial (dsa) dimension).
    if prefix not in ds_nc.variables:
        return []
    raw = np.asarray(ds_nc.variables[prefix][:])

    # Convention C: no species axis at all, e.g. 3.0.9 dn3da(time, nya)
    if raw.ndim == 2:
        return [(None, pick_time(raw, window, step))] if raw.shape[1] == n_spatial else []
    if raw.ndim != 3:
        return []
    avg = pick_time(raw, window, step)
    if avg.shape[0] == n_spatial:
        spatial_axis = 0
    elif avg.shape[1] == n_spatial:
        spatial_axis = 1
    else:
        return []
    nsp = avg.shape[1 - spatial_axis]
    result = []
    for sp in range(nsp):
        if species_filter is not None and sp not in species_filter:
            continue
        val = avg[:, sp] if spatial_axis == 0 else avg[sp, :]
        result.append((sp, val))
    return result


def read_quantity_delta(ds_nc, base, suffix, window, convert_ev, step=None):
    var = f"{base}{suffix}"
    if var not in ds_nc.variables:
        return None
    last, prev_avg = last_and_prev_avg(np.asarray(ds_nc.variables[var][:]), window, step)
    if convert_ev:
        last, prev_avg = last / EV, prev_avg / EV
    return relative_delta_pct(last, prev_avg)


def read_species_quantity_delta(ds_nc, base, suffix, window, species_filter, n_spatial, step=None):
    prefix = f"{base}{suffix}"

    found = []
    for name in ds_nc.variables:
        if name.startswith(prefix):
            idx_str = name[len(prefix):]
            if idx_str.isdigit():
                found.append((int(idx_str), name))
    found.sort()
    if found:
        if species_filter is not None:
            found = [(i, name) for i, name in found if i in species_filter]
        result = []
        for i, name in found:
            last, prev_avg = last_and_prev_avg(np.asarray(ds_nc.variables[name][:]), window, step)
            result.append((i, relative_delta_pct(last, prev_avg)))
        return result

    if prefix not in ds_nc.variables:
        return []
    raw = np.asarray(ds_nc.variables[prefix][:])
    if raw.ndim == 2:
        if raw.shape[1] != n_spatial:
            return []
        last, prev_avg = last_and_prev_avg(raw, window, step)
        return [(None, relative_delta_pct(last, prev_avg))]
    if raw.ndim != 3:
        return []
    last, prev_avg = last_and_prev_avg(raw, window, step)
    if last.shape[0] == n_spatial:
        spatial_axis = 0
    elif last.shape[1] == n_spatial:
        spatial_axis = 1
    else:
        return []
    nsp = last.shape[1 - spatial_axis]
    result = []
    for sp in range(nsp):
        if species_filter is not None and sp not in species_filter:
            continue
        if spatial_axis == 0:
            l, p = last[:, sp], prev_avg[:, sp]
        else:
            l, p = last[sp, :], prev_avg[sp, :]
        result.append((sp, relative_delta_pct(l, p)))
    return result


def draw(fig, axes, quantities, run_dirs, labels, species_filter, window, location, delta_axes=None,
         steps=None, ts_r=None, ion_mass=2.014):
    any_ok = False
    status_bits = []
    suffix, location_label = LOCATIONS[location]

    if delta_axes is None:
        delta_axes = [None] * len(axes)

    for ax, delta_ax, qty in zip(axes, delta_axes, quantities):
        ax.clear()
        if delta_ax is not None:
            delta_ax.clear()
        base, ylabel, species_resolved, log_scale, convert_ev = QUANTITIES[qty]
        plotted = False
        delta_plotted = False

        selections = list(steps) if steps else [None]
        if qty == "jsat":                 # a snapshot of the 2D state: no time history, so no --steps / --delta
            selections = []

        for run_idx, (run_dir, label) in enumerate(zip(run_dirs, labels)):
            b2time_path = find_b2time(run_dir)
            if b2time_path is None:
                if ax is axes[0]:
                    print(f"warning: no b2time.nc found under {run_dir}", file=sys.stderr)
                continue
            try:
                with nc.Dataset(b2time_path) as ds_nc:
                    dsa = read_ds(ds_nc, b2time_path, run_dir, suffix)
                    if dsa is None:
                        continue
                    order = np.argsort(dsa)
                    nt = None
                    for tvar in TIME_VAR_CANDIDATES:
                        if tvar in ds_nc.variables:
                            nt = ds_nc.variables[tvar].shape[0]
                            break
                    if ax is axes[0]:
                        status_bits.append(f"{label}: {nt if nt is not None else '?'} steps")

                    for sel_idx, step in enumerate(selections):
                        color = PALETTE[(run_idx * len(selections) + sel_idx) % len(PALETTE)]
                        if step is None:
                            run_label = label
                        else:
                            shown = step % nt if nt else step
                            run_label = f"{label} @ step {shown}"
                        try:
                            if qty in DERIVED:
                                if qty == "er":
                                    hist = read_er(ds_nc, suffix, dsa, b2time_path)
                                elif location not in ("od", "id"):
                                    warn_once(f"'{qty}' is a target quantity: use --location od or id")
                                    continue
                                else:
                                    hist = read_target_flux(ds_nc, qty, suffix, run_dir, b2time_path, ion_mass)
                                if hist is not None:
                                    shown_val = pick_time(hist, window, step)
                                    curve_label = run_label
                                    if qty in TARGET_HEAT:       # power on the target, guard rings excluded
                                        area = target_area(run_dir, suffix, hist.shape[1])
                                        power = np.nansum((shown_val * area)[1:-1]) * 1e3
                                        curve_label = f"{run_label} (P = {power:.0f} kW)"
                                    ax.plot(dsa[order], shown_val[order], color=color,
                                            linewidth=2, label=curve_label)
                                    plotted = True
                                    if delta_ax is not None:
                                        last, prev_avg = last_and_prev_avg(hist, window, step)
                                        delta_ax.plot(dsa[order], relative_delta_pct(last, prev_avg)[order],
                                                      color=color, linewidth=2, label=run_label)
                                        delta_plotted = True
                            elif species_resolved:
                                series = read_species_quantity(
                                    ds_nc, base, suffix, window, species_filter, len(dsa), step)
                                if not series and not any(n.startswith(f"{base}{suffix}")
                                                          for n in ds_nc.variables):
                                    warn_once(f"{base}{suffix} not in {b2time_path}; skipping '{qty}' for {label}")
                                for sp_idx, val in series:
                                    ls, lab = series_style(sp_idx, run_label)
                                    ax.plot(dsa[order], val[order], color=color, linestyle=ls,
                                            linewidth=2, label=lab)
                                    plotted = True
                                if delta_ax is not None:
                                    for sp_idx, dval in read_species_quantity_delta(
                                            ds_nc, base, suffix, window, species_filter, len(dsa), step):
                                        ls, lab = series_style(sp_idx, run_label)
                                        delta_ax.plot(dsa[order], dval[order], color=color, linestyle=ls,
                                                      linewidth=2, label=lab)
                                        delta_plotted = True
                            else:
                                val = read_quantity(ds_nc, base, suffix, window, convert_ev, step)
                                if val is None:
                                    warn_once(f"{base}{suffix} not in {b2time_path}; skipping '{qty}' for {label}")
                                else:
                                    ax.plot(dsa[order], val[order], color=color, linewidth=2, label=run_label)
                                    plotted = True
                                if delta_ax is not None:
                                    dval = read_quantity_delta(ds_nc, base, suffix, window, convert_ev, step)
                                    if dval is not None:
                                        delta_ax.plot(dsa[order], dval[order], color=color,
                                                      linewidth=2, label=run_label)
                                        delta_plotted = True
                        except (IndexError, ValueError, FileNotFoundError) as exc:
                            warn_once(f"{label}: {exc}; skipping")

                    if qty == "jsat":
                        try:
                            if location not in ("od", "id"):
                                raise ValueError("'jsat' is a target quantity: use --location od or id")
                            j, origin = read_target_current(run_dir, suffix, len(dsa))
                            ax.plot(dsa[order], j[order], color=PALETTE[run_idx % len(PALETTE)], linewidth=2,
                                    marker="o", markersize=3, label=f"{label} ({origin})")
                            plotted = True
                        except (ValueError, FileNotFoundError, KeyError) as exc:
                            warn_once(f"{label}: {exc}; skipping 'jsat'")

                    if ts_r is not None:
                        if qty not in TS_QUANTITIES:
                            warn_once(f"no Thomson scattering profile for '{qty}' "
                                      f"(only {', '.join(TS_QUANTITIES)})")
                        else:
                            try:
                                x, series, origin = read_ts(run_dir, qty, dsa, ts_r,
                                                            species_filter, convert_ev)
                                color = PALETTE[(run_idx * len(selections)) % len(PALETTE)]
                                for sp_idx, val in series:
                                    _, lab = series_style(sp_idx, f"{label} TS R={ts_r:g} m ({origin})")
                                    ls = "none" if sp_idx is None else LINESTYLES[sp_idx % len(LINESTYLES)]
                                    ax.plot(x, val, color=color, linestyle=ls, linewidth=1, marker="o",
                                            markersize=4, markerfacecolor="none", label=lab)
                                    plotted = True
                            except Exception as exc:     # keep the live OMP plot going
                                warn_once(f"{label}: no Thomson scattering profile ({exc})")
            except OSError as exc:
                print(f"warning: could not read {b2time_path} ({exc}), will retry", file=sys.stderr)
                continue

        ax.axvline(0.0, color="#c3c2b7", linewidth=1, zorder=0)
        ax.set_xlabel(f"distance from separatrix at {location_label} [m]")
        ax.set_ylabel(ylabel)
        ax.set_title(qty)
        ax.grid(True, color="#e1e0d9", linewidth=0.8)
        if log_scale:
            ax.set_yscale("log")
        if ax.get_legend_handles_labels()[0]:
            legend_wrapped(ax)
        if plotted:
            any_ok = True

        if delta_ax is not None:
            delta_ax.axhline(0.0, color="#c3c2b7", linewidth=1, zorder=0)
            delta_ax.axvline(0.0, color="#e1e0d9", linewidth=1, zorder=0)
            delta_ax.set_xlabel(f"distance from separatrix at {location_label} [m]")
            delta_ax.set_ylabel(f"{'step' if steps else 'last step'} vs prev-N avg [%]")
            delta_ax.set_title(f"{qty} — Δ {'step' if steps else 'last step'}")
            delta_ax.grid(True, color="#e1e0d9", linewidth=0.8)
            if delta_ax.get_legend_handles_labels()[0]:
                legend_wrapped(delta_ax)

    stamp = time.strftime("%H:%M:%S")
    status = "  |  ".join(status_bits)
    what = f"steps {', '.join(map(str, steps))}" if steps else f"last {window} steps averaged"
    fig.suptitle(f"{location_label} profiles (live, {what}) — {stamp}\n{status}")
    fig.canvas.draw_idle()
    return any_ok


def main():
    parser = argparse.ArgumentParser(
        description="Live-watch radial profiles (OMP, IMP or a divertor target) from a running SOLPS-ITER "
                    "case; reads b2time.nc directly and redraws every --interval seconds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("run_dirs", nargs="+", type=Path,
                         help="Run directories, each containing (or whose b2mn.exe.dir contains) b2time.nc")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend label per run (default: directory name)")
    parser.add_argument("-q", "--quantities", nargs="+", default=DEFAULT_QUANTITIES,
                         type=lambda q: "jsat" if q == "jast" else q,      # jast: alias of jsat
                         choices=sorted(QUANTITIES), metavar="QUANTITY",
                         help=f"Quantities to plot, any of: {sorted(QUANTITIES)}")
    parser.add_argument("--location", default=DEFAULT_LOCATION, choices=sorted(LOCATIONS),
                         help="Poloidal cut to watch: omp, imp (midplanes), "
                              "od (outer divertor target), id (inner divertor target). "
                              "Not every quantity is written at every location "
                              "(e.g. ke/ki only at omp/imp) -- missing ones are just skipped.")
    parser.add_argument("--species", nargs="+", type=int, default=None,
                         help="Species indices to plot for species-resolved quantities "
                              "(default: all found); variables without a species axis "
                              "(3.0.9) are always plotted")
    parser.add_argument("--window", type=int, default=10,
                         help="Number of most recent timesteps to average over")
    parser.add_argument("--steps", nargs="+", type=int, default=None,
                         help="Time indices to plot instead of the last --window average; one "
                              "line per index and run (Python indexing: negative counts from the "
                              "end, so -1 is the latest step and follows the run live). "
                              "--window then only sets the averaging span for --delta.")
    parser.add_argument("--interval", type=float, default=10.0,
                         help="Seconds between refreshes")
    parser.add_argument("--cycles", type=int, default=None,
                         help="Stop after this many refreshes (default: run until window closed / Ctrl+C)")
    parser.add_argument("--delta", action="store_true",
                         help="Also show, per quantity, the %% change of the last timestep "
                              "relative to the average of the previous --window steps")
    parser.add_argument("--ts", action="store_true",
                         help="Also plot the Thomson scattering profile (vertical line at --ts-r, "
                              "below the magnetic axis, remapped to r - r_sep at the OMP), from the "
                              "latest plasmastate / b2fstate; only with --location omp")
    parser.add_argument("--ion-mass", type=float, default=2.014,
                         help="Ion mass [amu] for the sound speed of fncs (D: 2.014)")
    parser.add_argument("--ts-r", type=float, default=TS_R,
                         help="Major radius of the Thomson scattering line [m]")
    parser.add_argument("--label-width", type=int, default=LABEL_WIDTH, metavar="N",
                         help="Shorten run names in the legend to N characters (the parts shared by all the runs "
                              f"are dropped first, long entries are wrapped); 0 keeps the full names (default {LABEL_WIDTH}). "
                              "Labels given with --labels are used as they are")
    args = parser.parse_args()
    if args.ts and args.location != "omp":
        parser.error("--ts is remapped to the OMP: use it with --location omp")

    if args.labels is not None and len(args.labels) != len(args.run_dirs):
        parser.error("--labels must list exactly one label per run directory")
    # absolute paths: a relative one such as "." has no usable parent for the ../baserun fallback
    # and no name for the label
    args.run_dirs = [Path(os.path.abspath(d)) for d in args.run_dirs]
    labels = args.labels or short_labels([d.name for d in args.run_dirs], args.label_width)
    if args.label_width <= 0:
        global LEGEND_WRAP
        LEGEND_WRAP = 0

    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    plt.ion()

    nq = len(args.quantities)
    if args.delta:
        fig, axes = plt.subplots(nq, 2, figsize=(13.0, 4.5 * nq), squeeze=False)
        plot_axes = [axes[i, 0] for i in range(nq)]
        delta_axes = [axes[i, 1] for i in range(nq)]
    else:
        ncols = 2 if nq > 1 else 1
        nrows = -(-nq // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows), squeeze=False)
        flat_axes = axes.flatten()
        for ax in flat_axes[nq:]:
            ax.axis("off")
        plot_axes = flat_axes[:nq]
        delta_axes = None

    species_filter = set(args.species) if args.species is not None else None

    fig.show()
    cycle = 0
    try:
        while plt.fignum_exists(fig.number):
            draw(fig, plot_axes, args.quantities, args.run_dirs, labels, species_filter, args.window,
                 args.location, delta_axes=delta_axes, steps=args.steps,
                 ts_r=args.ts_r if args.ts else None, ion_mass=args.ion_mass)
            fig.tight_layout(rect=(0, 0, 1, 0.92))
            cycle += 1
            if args.cycles is not None and cycle >= args.cycles:
                break
            plt.pause(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
