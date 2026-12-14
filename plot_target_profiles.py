#!/usr/bin/env python
# coding: utf-8
"""
plot_target_profiles.py

Radial profiles of the total heat flux density (fht) and the ion saturation current density (jsat)
at the divertor targets AND on the poloidal cell faces just upstream of them, from a 2D state of a
SOLPS-ITER 3.0.9 (structured grid) run. The last face is strongly affected by the boundary conditions
(sheath, sonic flow), so it is useful to see how the profiles look a few cells further up.

Faces (--ncells N, default 1 = target only): k = 0 is the target itself, k = 1, 2, ... N-1 the poloidal faces k cells upstream
(outer target: ix = nx+1-k, inner target: ix = 1+k; the face between cells ix-1 and ix). All fluxes are
positive towards the target and divided by the area gs of that face.

  jsat  = e * sum_s Z_s * fna_s / gs                                           [kA/m^2]
  fht   = (fhe + fhi + fhj + fnt + sum_s fhm_s + sum_s fhp_s) / gs             [MW/m^2]
          the energy-flux sum of b2xpen, rebuilt from the 2D state (b2fstate once the job has ended,
          the newest plasmastate.NNNN while it runs):
            fhe, fhi   electron and ion heat fluxes (conduction + 5/2 T Gamma)
            fhj        -fch * <phi>             work of the current in the potential
            fnt        fne <Te> + sum_s fna_s <Ti>   (extra convective term the driver adds, BoRiS = 0)
            fhm        kinetic energy:  1/2 fna_s (kinrgy_l + kinrgy)   (the viscous part
                       -1/2 cvsa (ua + ua_l)(ua - ua_l) is NOT rebuilt: cvsa is not in the state)
            fhp        potential (ionisation) energy: fna_s * cumulative ionisation energy of the species
          This is an estimate: on the outer target face of DRIFTS_750150_midC3_transp4 it gives the total
          power of ft3dr of b2time.nc within 5 %, but single rings differ by up to ~20 %. For k = 0 the
          exact b2time.nc value (ft3d{r,l} / area, mean of the last --window steps) is drawn as black dots
          so the size of the error is visible. Needs the file ft3d{r,l} only for that comparison.

Radial coordinate (--coord): "target" (default) the distance dsr / dsl along the target of b2time.nc,
negative in the private flux region (PFR); "omp" r - r_sep mapped to the outer midplane (ds{a}, the same
for every k, so profiles at different k are comparable ring by ring), SOL rings only: the rings on the
core side at the OMP are PFR rings at the targets, which have no midplane position, so they are dropped.

Usage:
    python plot_target_profiles.py run_dir [run_dir2 ...] [options]

Examples:
    python plot_target_profiles.py runs/A                 # target face only
    python plot_target_profiles.py runs/A --ncells 4      # target and 3 faces upstream
    python plot_target_profiles.py runs/A --ncells 4 --mean       # ... plus their mean (--mean-only: the mean alone)
    python plot_target_profiles.py runs/A runs/B --labels A B --ncells 5
    python plot_target_profiles.py runs/A --target outer --save profiles.png
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
import netCDF4 as nc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # watch_omp_profiles.py sits next to this file
import watch_omp_profiles as w                              # noqa: E402  (state reader, face areas, b2time helpers)

EV = w.EV
# cumulative ionisation energy [eV] of charge state Z, by nuclear charge
IONISATION = {1: [0.0, 13.598],
              6: [0.0, 11.260, 35.643, 83.531, 148.025, 540.116, 1030.109]}
LINESTYLES = ["-", "--", ":", "-."]
NEEDED = ("na", "ua", "te", "ti", "po", "fna", "fhe", "fhi", "fch", "kinrgy")


def read_fields(run_dir):
    """(state file description, mesh, species (zn, zamin), dict of 2D arrays with indices [ix, iy, ...])."""
    sp = w.import_solpsplt()
    mesh = sp.open_mesh(sp.find_geometry(run_dir))
    if mesh.kind != "structured":
        raise ValueError("structured grids (3.0.9) only")
    path, mtime, blocks = w.latest_state(sp, run_dir, mesh, NEEDED)
    species = sp.State.from_blocks(mesh, {"na": np.zeros(blocks["na"].size)}, run=run_dir,
                                   file=path).species_arrays()
    if species is None:
        raise ValueError(f"no species header (zn, zamin) found for {path}")
    zn, zamin = np.asarray(species[0], float), np.asarray(species[1], float)
    nx, ny, ns = mesh.nx, mesh.ny, zn.size
    shape = (nx + 2, ny + 2)

    def get(key, *extra):
        return blocks[key].reshape(*shape, *extra, order="F")

    f = {"na": get("na", ns), "ua": get("ua", ns), "kinrgy": get("kinrgy", ns),
         "te": get("te"), "ti": get("ti"), "po": get("po"),
         "fna": get("fna", 2, ns), "fhe": get("fhe", 2), "fhi": get("fhi", 2), "fch": get("fch", 2)}
    return path, mtime, mesh, zn, zamin, f


def potential_energy(zn, zamin):
    """Cumulative ionisation energy [eV] of every species (0 for elements that are not tabulated)."""
    pot = np.zeros(zn.size)
    for i, (z, q) in enumerate(zip(zn, zamin)):
        table = IONISATION.get(int(round(z)))
        if table is None:
            w.warn_once(f"no ionisation energies for Z = {int(z)}: potential-energy flux set to 0")
        elif 0 <= int(round(q)) < len(table):
            pot[i] = table[int(round(q))]
    return pot


def face_fluxes(f, zn, zamin, ix, pot):
    """(jsat [A], fht [W], fht without the b2xpen extras fhe+fhi [W]) through the poloidal face at ix on every ring."""
    l = ix - 1
    gam = f["fna"][ix, :, 0, :]                                    # (ny+2, ns), s^-1
    jsat = EV * (gam @ zamin)
    fhj = -f["fch"][ix, :, 0] * 0.5 * (f["po"][ix] + f["po"][l])
    fne = gam @ zamin                                              # electron particle flux
    fnt = fne * 0.5 * (f["te"][ix] + f["te"][l]) + gam.sum(1) * 0.5 * (f["ti"][ix] + f["ti"][l])
    fhm = (0.5 * gam * (f["kinrgy"][l] + f["kinrgy"][ix])).sum(1)
    fhp = (gam * pot[None, :] * EV).sum(1)
    fhei = f["fhe"][ix, :, 0] + f["fhi"][ix, :, 0]
    return jsat, fhei + fhj + fnt + fhm + fhp, fhei


def exact_fht(run_dir, suffix, window):
    """ft3d{suffix} of b2time.nc [MW/m^2] (mean of the last `window` steps) or None."""
    path = w.find_b2time(run_dir)
    if path is None:
        return None
    with nc.Dataset(path) as ds:
        var = f"ft3d{suffix}"
        if var not in ds.variables:
            return None
        raw = np.asarray(ds.variables[var][:])
    return raw[-window:].mean(axis=0)


def radial_coordinate(run_dir, suffix, coord, n):
    path = w.find_b2time(run_dir)
    if path is None:
        raise FileNotFoundError(f"no b2time.nc under {run_dir} (needed for the radial coordinate)")
    with nc.Dataset(path) as ds:
        x = w.read_ds(ds, path, run_dir, "a" if coord == "omp" else suffix)
    if x is None or x.shape[0] != n:
        raise ValueError(f"radial coordinate has {None if x is None else x.shape[0]} points, expected {n}")
    return np.asarray(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="run directories (3.0.9, structured grid)")
    parser.add_argument("--labels", nargs="+", default=None, help="legend labels, one per run")
    parser.add_argument("--ncells", type=int, default=1,
                        help="number of poloidal positions to plot, counted from the target: 1 (default) is the "
                             "target face only, 4 adds the three faces upstream of it")
    parser.add_argument("--target", choices=["both", "outer", "inner"], default="both")
    parser.add_argument("--coord", choices=["omp", "target"], default="target",
                        help="radial coordinate: distance along the target (default, includes the PFR) or "
                             "r - r_sep mapped to the OMP (SOL rings only)")
    parser.add_argument("--window", type=int, default=10,
                        help="b2time.nc steps averaged for the exact fht at k = 0 (default 10)")
    parser.add_argument("--mean", action="store_true",
                        help="also draw the mean over the --ncells poloidal faces (arithmetic mean of the flux "
                             "densities ring by ring; the legend gives the mean of their powers)")
    parser.add_argument("--mean-only", action="store_true",
                        help="draw only that mean, not the individual faces (implies --mean)")
    parser.add_argument("--no-exact", action="store_true", help="do not draw the exact b2time.nc fht at k = 0")
    parser.add_argument("--xlim", nargs=2, type=float, default=None, metavar=("XMIN", "XMAX"),
                        help="x range in m, e.g. --xlim -0.01 0.03")
    parser.add_argument("--save", type=Path, default=None, help="write the figure to this file and exit")
    args = parser.parse_args()
    if args.mean_only:
        args.mean = True
    if args.labels is not None and len(args.labels) != len(args.run_dirs):
        parser.error("--labels needs one label per run")
    run_dirs = [Path(os.path.abspath(d)) for d in args.run_dirs]       # abs: ../baserun lookup
    labels = args.labels or [d.name for d in run_dirs]
    if args.save:
        matplotlib.use("Agg")
    else:
        matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    targets = [t for t in (("outer", "r"), ("inner", "l")) if args.target in ("both", t[0])]
    fig, axes = plt.subplots(2, len(targets), figsize=(6.2 * len(targets), 7.5), squeeze=False, sharex="col")
    cmap = plt.get_cmap("viridis")
    colours = [cmap(v) for v in np.linspace(0.0, 0.85, args.ncells)]
    notes = []

    for r_idx, (run_dir, label) in enumerate(zip(run_dirs, labels)):
        ls = LINESTYLES[r_idx % len(LINESTYLES)]
        try:
            path, mtime, mesh, zn, zamin, f = read_fields(run_dir)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            print(f"warning: {label}: {exc}; skipping", file=sys.stderr)
            continue
        nx, ny = mesh.nx, mesh.ny
        pot = potential_energy(zn, zamin)
        sp = w.import_solpsplt()
        geo = sp.read_cf(sp.find_geometry(run_dir), {"nx,ny", "gs"})
        gs = geo["gs"].reshape(nx + 2, ny + 2, 3, order="F")[:, :, 0]     # poloidal face areas
        notes.append(f"{label}: {path.name}")
        for t_idx, (tname, suffix) in enumerate(targets):
            try:
                x = radial_coordinate(run_dir, suffix, args.coord, ny + 2)
                area_full = w.target_area(run_dir, suffix, ny + 2)
            except (ValueError, FileNotFoundError) as exc:
                print(f"warning: {label}: {exc}; skipping the {tname} target", file=sys.stderr)
                continue
            order = np.argsort(x)
            in_pfr = radial_coordinate(run_dir, suffix, "target", ny + 2) < 0       # PFR rings at the target
            keep_ring = ~in_pfr if args.coord == "omp" else np.ones(ny + 2, bool)
            sign = 1.0 if suffix == "r" else -1.0                      # positive towards the target
            j_faces, q_faces, p_faces = [], [], []
            for k in range(args.ncells):
                ix = nx + 1 - k if suffix == "r" else 1 + k
                jsat, fht, _ = face_fluxes(f, zn, zamin, ix, pot)
                area = gs[ix]
                with np.errstate(divide="ignore", invalid="ignore"):
                    j_k = sign * jsat / area * 1e-3                    # kA/m^2
                    q_k = sign * fht / area * 1e-6                     # MW/m^2
                power = np.nansum((sign * fht)[1:-1]) * 1e-3           # kW over the interior rings
                name = "target" if k == 0 else f"{k} cell{'s' if k > 1 else ''} up"
                lab = f"{name} ({power:.0f} kW)" if len(run_dirs) == 1 else f"{label}, {name}"
                valid = (area > 0) & keep_ring
                j_faces.append(np.where(valid, j_k, np.nan))
                q_faces.append(np.where(valid, q_k, np.nan))
                p_faces.append(power)
                if args.mean_only:
                    continue
                axes[1, t_idx].plot(x[order][valid[order]], j_k[order][valid[order]], color=colours[k],
                                    linestyle=ls, linewidth=1.8, marker="o", markersize=2.5,
                                    label=lab.split(" (")[0] if len(run_dirs) == 1 else lab)
                axes[0, t_idx].plot(x[order][valid[order]], q_k[order][valid[order]], color=colours[k],
                                    linestyle=ls, linewidth=1.8, marker="o", markersize=2.5, label=lab)
            if args.mean or args.mean_only:
                with np.errstate(invalid="ignore"):
                    j_mean, q_mean = np.nanmean(j_faces, axis=0), np.nanmean(q_faces, axis=0)
                ok = np.isfinite(j_mean) & np.isfinite(q_mean)
                what = "target" if args.ncells == 1 else f"mean of {args.ncells} faces"
                mlab = f"{what} ({np.mean(p_faces):.0f} kW)" if len(run_dirs) == 1 else f"{label}, {what}"
                axes[0, t_idx].plot(x[order][ok[order]], q_mean[order][ok[order]], color="k", linestyle=ls,
                                    linewidth=2.6, label=mlab)
                axes[1, t_idx].plot(x[order][ok[order]], j_mean[order][ok[order]], color="k", linestyle=ls,
                                    linewidth=2.6, label=mlab.split(" (")[0] if len(run_dirs) == 1 else mlab)
            if not args.no_exact:
                ft = exact_fht(run_dir, suffix, args.window)
                if ft is not None and ft.shape[0] == ny + 2:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        q_exact = sign * ft / area_full * 1e-6
                    ok = (area_full > 0) & keep_ring
                    p_exact = np.nansum((sign * ft)[1:-1]) * 1e-3
                    axes[0, t_idx].plot(x[ok], q_exact[ok], linestyle="none", marker=".", color="k",
                                        markersize=5, label=f"b2time ft3d{suffix}, target ({p_exact:.0f} kW)")

    if not notes:
        sys.exit("nothing to plot")
    for t_idx, (tname, _) in enumerate(targets):
        axes[0, t_idx].set_title(f"{tname} divertor")
        axes[0, t_idx].set_ylabel(r"$q_{tot}$ onto the surface [MW/m$^2$] (estimate)")
        axes[1, t_idx].set_ylabel(r"$j_{sat}=e\sum_s Z_s\Gamma_s/A$ [kA/m$^2$]")
        axes[1, t_idx].set_xlabel("r - r$_{sep}$ at the OMP [m]" if args.coord == "omp"
                                  else "distance from the separatrix along the target [m]")
        for row in (0, 1):
            axes[row, t_idx].grid(alpha=0.3)
            axes[row, t_idx].legend(fontsize=8)
            if args.xlim:
                axes[row, t_idx].set_xlim(args.xlim)
    fig.suptitle("fluxes through the poloidal faces at and upstream of the targets (" + "; ".join(notes) + ")",
                 fontsize=9)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f"wrote {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
