#!/usr/bin/env python3
"""2D maps of the emissivity of spectral lines [ph m^-3 s^-1] of one or several SOLPS-ITER runs, from the ADAS photon
emissivity coefficients (ADF15) and ne, Te, na of the b2fstate.

Works on structured (3.0.9) and unstructured (3.2.1) runs, also mixed in one figure (like plot_b2fstate.py: runs side by
side, lines one under the other, one colour scale per line shared by the runs). The computation is solpsplt/adas.py:

    eps = ne*PEC_exc(ne,Te)*n(q)  +  ne*PEC_rec(ne,Te)*n(q+1)  +  PEC_cx(ne,Te)*n(q+1)*n(H0)
          excitation                 recombination                charge exchange

for the line of the ion of charge q. Atom densities come from `dab2` of the fort.44 of the run (EIRENE), because the
neutral densities of b2fstate are not the kinetic ones in a coupled run; ions and electrons from b2fstate.

Line (-l)     SPECIES:WAVELENGTH_nm. SPECIES is the emitting ion, either with the ADAS number (charge: D0, C2, Ar1, C2+) or
              spectroscopic (DI, CIII, ArII). The line nearest to the wavelength within --tol is used and printed. The PEC file
              is the one of filelist.adas.adf15 (pec12#h, pec93#c, ...) unless --pec names a directory (pec96#c), a
              directory/class (pec96#c/vsu) or a file. --list-lines SPECIES shows what a file holds.
              Not every line is in every file: e.g. C II 426.8 nm is in pec96#c/vsu, not in the default pec93#c.
Components    --split adds the excitation, recombination and charge-exchange parts as rows below the total.

Examples:
    plot_emissivity.py RUN -l D0:656.3                          # D-alpha
    plot_emissivity.py RUN -l D0:656.3 D0:486.1 CIII:465.0      # one row per line
    plot_emissivity.py RUN_A RUN_B -l D0:656.3 --zoom 0.6 1.0 -1.2 -0.6 --wall
    plot_emissivity.py RUN -l C1:426.8 --pec pec96#c/vsu --split
    plot_emissivity.py RUN -l Ar1:44.0 --pec pec40#ar/ic        # a PEC file with other classes
    plot_emissivity.py RUN --list-lines C2                      # lines of the PEC file of C2+
    plot_emissivity.py RUN -l D0:656.3 --dump halpha.npz        # also write the data (cells, emissivity, ne, Te, volumes)
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

from solpsplt import State, adas, draw  # noqa: E402

COMPONENTS = {'total': 'total', 'exc': 'excitation', 'rec': 'recombination', 'cx': 'charge exchange'}
UNIT = 'ph m$^{-3}$ s$^{-1}$'


def parse_line(s):
    m = re.fullmatch(r'([A-Za-z0-9+]+):([0-9.]+)', s)
    if not m:
        raise argparse.ArgumentTypeError(f"line '{s}' is not SPECIES:WAVELENGTH_nm (e.g. D0:656.3, CIII:465.0)")
    try:
        adas.parse_label(m.group(1))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    return m.group(1), float(m.group(2))


def emissivity_norm(arrays, a):
    """Colour scale shared by `arrays`: logarithmic over --dyn decades below the clip percentile, or linear from 0."""
    from matplotlib.colors import LogNorm, Normalize
    allv = np.concatenate([x[np.isfinite(x)] for x in arrays])
    pos = allv[allv > 0]
    if not pos.size:
        return Normalize(0, 1), a.cmap or 'inferno'
    hi = a.vmax or np.percentile(pos, a.clip)
    if a.lin:
        return Normalize(a.vmin or 0, hi), a.cmap or 'inferno'
    return LogNorm(vmin=a.vmin or hi * 10.0 ** -a.dyn, vmax=hi), a.cmap or 'inferno'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run directories, or state files (b2fstate, b2fstati, plasmastate.NNNN)')
    ap.add_argument('-l', '--lines', nargs='*', type=parse_line, default=[], metavar='SPECIES:NM',
                    help='lines to map, e.g. D0:656.3 CIII:465.0 (see above)')
    ap.add_argument('--tol', type=float, default=0.5, help='tolerance of the wavelength in nm (default 0.5)')
    ap.add_argument('--pec', help='PEC directory (pec96#c), directory/class (pec96#c/vsu) or file, instead of filelist.adas.adf15')
    ap.add_argument('--adas', help='the adas directory (default $SOLPSTOP/modules/adas, else of this SOLPS tree)')
    ap.add_argument('--parent', type=int, default=1, help='metastable parent of excitation / recombination (default 1)')
    ap.add_argument('--no-cx', action='store_true', help='leave out the charge-exchange part')
    ap.add_argument('--neutrals', choices=['auto', 'eirene', 'b2fstate'], default='auto',
                    help='atom densities: fort.44 if the run has one (auto), fort.44 or error, b2fstate')
    ap.add_argument('--split', action='store_true', help='also map the excitation, recombination, charge-exchange parts')
    ap.add_argument('--list-lines', metavar='SPECIES', help='list the lines of the PEC file of the species and exit')
    ap.add_argument('-g', '--geometry', help='b2fgmtry to use (default: the one of the run)')
    ap.add_argument('--labels', nargs='*', help='titles of the runs')
    ap.add_argument('--source', choices=['auto', 'b2fstate', 'plasmastate', 'aver'], default='auto')
    ap.add_argument('--snap', help='plasmastate/aver suffix, e.g. 0015 (default: latest)')
    ap.add_argument('--wall', action='store_true', help='draw the wall: the structure.dat of each run')
    ap.add_argument('--wall-file', metavar='FILE', help='draw the wall from this structure.dat for all runs (implies --wall)')
    ap.add_argument('--zoom', nargs=4, type=float, metavar=('R0', 'R1', 'Z0', 'Z1'))
    ap.add_argument('--lin', action='store_true', help='linear colour scale (default logarithmic)')
    ap.add_argument('--dyn', type=float, default=3, help='log scale: decades below the maximum (default 3)')
    ap.add_argument('--vmin', type=float)
    ap.add_argument('--vmax', type=float, help='upper colour limit [ph m^-3 s^-1]')
    ap.add_argument('--clip', type=float, default=99.5, help='colour limit = this percentile of the line (default 99.5)')
    ap.add_argument('--cmap')
    ap.add_argument('--dump', metavar='FILE.npz', help='write the emissivities to this npz (one entry per run and line)')
    ap.add_argument('-o', '--output', help='save to this image (png/pdf) instead of showing it')
    a = ap.parse_args()

    if a.list_lines:
        adas.list_lines(a.list_lines, a.adas, a.pec)
        return
    if not a.lines:
        ap.error('give at least one line with -l (e.g. -l D0:656.3), or --list-lines SPECIES')

    tmpdir = None
    if a.output:
        matplotlib.use('Agg')
    else:
        tmpdir = draw.setup_display(False, None, prefix='plot_emissivity_')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                                'savefig.dpi': 200, 'savefig.bbox': 'tight'})

    # ------------------------------------------------------------------ runs and emissivities
    states, ems = [], {}
    for i, p in enumerate(a.runs):
        label = a.labels[i] if a.labels and i < len(a.labels) else Path(p).resolve().name
        try:
            st = State.from_run(p, a.source, a.snap, a.geometry)
            st.label = label
            st.load(['ne', 'te', 'na'])
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f'WARNING {label}: {e}')
            st = None
        states.append((label, st))
        if st is None:
            continue
        for spec, wl in a.lines:
            try:
                em = adas.line_emissivity(st, spec, wl, a.tol, a.adas, a.pec, a.neutrals, a.parent, not a.no_cx)
            except (FileNotFoundError, ValueError, KeyError) as e:
                print(f'WARNING {label}: {spec}:{wl:g}: {e}')
                continue
            ems[label, spec, wl] = em
            pw = em.power()
            tot = f'{pw["total"]:.3e} ph/s' if pw else 'no volumes in the geometry'
            share = '' if not pw or not pw['total'] else ('  exc/rec/cx = ' + '/'.join(
                f'{100 * pw[k] / pw["total"]:.1f}' for k in ('exc', 'rec', 'cx')) + ' %')
            print(f'{label}: {em.label} from {em.file.name}: max {em.total.max():.3e} ph m^-3 s^-1, total {tot}{share}')
            for n in em.notes:
                print(f'    {n}')
    live = [st for _, st in states if st is not None]
    if not live or not ems:
        sys.exit('nothing to plot: no emissivity could be computed')

    if a.dump:
        out = {}
        for (label, spec, wl), em in ems.items():
            st = dict(states)[label]
            key = f'{label}__{spec}_{wl:g}'
            out.update({f'{key}__R': st.mesh.centres[:, 0], f'{key}__Z': st.mesh.centres[:, 1], f'{key}__total': em.total,
                        f'{key}__exc': em.exc, f'{key}__rec': em.rec, f'{key}__cx': em.cx,
                        f'{key}__ne': st.scalar('ne'), f'{key}__te': st.scalar('te')})
            if em.vol is not None:
                out[f'{key}__vol'] = em.vol
        np.savez(a.dump, **out)
        print('wrote', a.dump)

    # ------------------------------------------------------------------ figure
    comps = list(COMPONENTS) if a.split else ['total']
    rows = [(spec, wl, c) for spec, wl in a.lines for c in comps
            if any((label, spec, wl) in ems for label, _ in states)]
    nr, nc = len(rows), len(states)
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc + 1.3, 4.5 * nr), squeeze=False, constrained_layout=True)

    walls = {}
    if a.wall or a.wall_file:
        from solpsplt.wall import extent as wall_extent
        for label, st in states:
            if st is None:
                continue
            w, wf = st.wall(a.wall_file)
            if w is None:
                print(f'WARNING {label}: no structure.dat found, no wall drawn')
            else:
                walls[label] = w
                print(f'wall of {label}: {wf}')
    ext = [st.mesh.cell_extent for st in live] + [wall_extent(w) for w in walls.values()]
    pad = 0.01 if walls else 0.0
    common = (min(e[0] for e in ext) - pad, max(e[1] for e in ext) + pad,
              min(e[2] for e in ext) - pad, max(e[3] for e in ext) + pad)

    norms = {}                                           # one scale per line, from its total, shared by the runs and parts
    for spec, wl in a.lines:
        tot = [ems[k].total for k in ems if k[1] == spec and k[2] == wl]
        if tot:
            norms[spec, wl] = emissivity_norm(tot, a)

    for i, (spec, wl, c) in enumerate(rows):
        norm, cmap = norms[spec, wl]
        mappable = None
        for j, (label, st) in enumerate(states):
            ax = axs[i][j]
            em = ems.get((label, spec, wl))
            if em is None:
                ax.set_title(f'{label}', fontsize=9)
                ax.text(0.5, 0.5, 'no valid data', ha='center', va='center', transform=ax.transAxes, color='firebrick')
                ax.set_axis_off()
                continue
            vals = getattr(em, c)
            if not a.lin:                                # zeros (no emission) drawn in the lowest colour, not left blank
                vals = np.maximum(vals, norm.vmin)
            mappable = draw.draw_cells(ax, st.mesh.polys, vals, norm, cmap)
            part = '' if c == 'total' else f' - {COMPONENTS[c]}'
            ax.set_title(f'{label} ({st.mesh.kind[:6]}.)\n{em.label}{part}', fontsize=9)
            if label in walls:
                draw.draw_wall(ax, walls[label])
            ax.set_aspect('equal')
            ax.set_xlabel('R [m]' if i == nr - 1 else '')
            ax.set_ylabel('Z [m]' if j == 0 else '')
            R0, R1, Z0, Z1 = a.zoom if a.zoom else common
            ax.set_xlim(R0, R1)
            ax.set_ylim(Z0, Z1)
        if mappable is not None:
            fig.colorbar(mappable, ax=[x for x in axs[i] if x.axison], shrink=0.8, pad=0.02,
                         label=f'emissivity [{UNIT}]')

    if a.output:
        fig.savefig(a.output)
        print('wrote', a.output)
    elif tmpdir:
        path = str(Path(tmpdir) / 'plot_emissivity.png')
        fig.savefig(path)
        draw.show_figures(False, tmpdir, [path])
    else:
        plt.show()


if __name__ == '__main__':
    main()
