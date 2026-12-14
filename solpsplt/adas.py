"""Line emissivity from ADAS photon emissivity coefficients (ADF15) and the plasma of a run.

    em = line_emissivity(st, 'D0', 656.28)        # D-alpha;  st = State.from_run(run)
    em = line_emissivity(st, 'CIII', 465.0)       # C2+ 465.0 nm   (also 'C2': the charge of the emitting ion)
    em.total, em.exc, em.rec, em.cx               # [ph m^-3 s^-1] on the interior cells (order of st.mesh.polys)
    list_lines('Ar1')                             # lines of a PEC file: wavelength [nm], types, parents

For the ion of charge q that emits the line (the ADAS file `...#<el><q>.dat`)

    eps = ne * PEC_exc(ne,Te) * n_q  +  ne * PEC_rec(ne,Te) * n_(q+1)  +  PEC_cx(ne,Te) * n_(q+1) * n_H0
          (excitation)                  (recombination)                  (charge exchange with neutral hydrogen)

ne, Te, n_q for the ions are the b2fstate blocks `ne`, `te`, `na`. The neutral densities of b2fstate are not the
EIRENE ones in a coupled run (D0 is ~1e12 instead of ~1e18 m^-3): the atoms are taken from `dab2` of the fort.44
of the run when there is one (neutrals='auto'). Only atoms are used: no emission from molecule dissociation.

PEC files: the class listed for the element in filelist.adas.adf15 (pec12#h pju, pec93#c pju, ...), else the first
that exists of pju, llu, ic, ls, ca, cl; `pec=` overrides ('pec96#c', 'pec96#c/pju', or the path of a file).
ADF15 data are tabulated in cm^-3, eV, cm^3/s with the wavelength in Angstrom; here nm and SI units.

Interpolation: bilinear in (log ne, log Te) of log PEC. ne outside the table is clamped to its edge (coronal limit
at low ne), so is Te above it; below the Te of the table excitation is set to 0 (the MATLAB
solps_get_emissivity_line sets all of these to 0) and recombination / charge exchange use the edge value. The parent
(metastable) of excitation / recombination is not resolved by SOLPS: the blocks of parent 1 (`parent`) are used.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cf import read_cf

SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr '
           'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb '
           'Lu Hf Ta W').split()                                  # Z = 1 ... 74
ZN = {s.upper(): i + 1 for i, s in enumerate(SYMBOLS)}
ZN.update({'D': 1, 'T': 1})
ISOTOPE = {'H': 1, 'D': 2, 'T': 3}                                # label letter -> atomic mass (hydrogen only)
CLASSES = ('pju', 'llu', 'ic', 'ls', 'ca', 'cl')                  # fallbacks when the configured class has no file
ROMAN = {'I': 0, 'II': 1, 'III': 2, 'IV': 3, 'V': 4, 'VI': 5, 'VII': 6, 'VIII': 7, 'IX': 8, 'X': 9, 'XI': 10,
         'XII': 11, 'XIII': 12, 'XIV': 13, 'XV': 14, 'XVI': 15, 'XVII': 16, 'XVIII': 17, 'XIX': 18}


# ---------------------------------------------------------------- where things are
def adas_root(path=None):
    """The adas directory: `path`, $SOLPSTOP/modules/adas, or modules/adas of the SOLPS tree holding this file."""
    import os
    cands = [path] if path else []
    if os.environ.get('SOLPSTOP'):
        cands.append(Path(os.environ['SOLPSTOP']) / 'modules' / 'adas')
    cands.append(Path(__file__).resolve().parents[2] / 'modules' / 'adas')
    for c in cands:
        if c and (Path(c) / 'adf15').is_dir():
            return Path(c)
    raise FileNotFoundError('no adas directory with adf15/ found (give one, or set SOLPSTOP): ' +
                            ', '.join(str(c) for c in cands))


def parse_label(label):
    """'D0', 'CIII', 'C2', 'C2+', 'Ar1', 'ArII' -> (symbol, zn, charge, hydrogen mass or None).

    The number is the charge of the emitting ion (the ADAS file number); Roman numerals are spectroscopic (I = neutral)."""
    m = re.fullmatch(r'([A-Z][a-z]?)(\d+\+?|\+|[IVX]+)?', label.strip())
    if not m or m.group(1).upper() not in ZN:
        raise ValueError(f"cannot read species '{label}' (use e.g. D0, C2, CIII, Ar1)")
    sym, tail = m.group(1), m.group(2) or '0'
    if tail[0].isdigit():
        q = int(tail.rstrip('+'))
    elif tail == '+':
        q = 1
    elif tail in ROMAN:
        q = ROMAN[tail]
    else:
        raise ValueError(f"cannot read the charge state of '{label}'")
    return sym, ZN[sym.upper()], q, ISOTOPE.get(sym)


def _default_classes(root):
    """{zn: (directory, class)} of filelist.adas.adf15 (row = Z); empty if the file is not there."""
    f = Path(root) / 'filelist.adas.adf15'
    out = {}
    if f.is_file():
        rows = [re.findall(r"'([^']*)'", l) for l in f.read_text().splitlines()[2:]]
        for z, r in enumerate(rows, 1):
            if len(r) >= 2 and r[0].strip().lower() != 'none':
                out[z] = (r[0].strip(), r[1].strip())
    return out


def pec_file(zn, q, root=None, pec=None):
    """(path, note) of the PEC file of the ion of nuclear charge zn and charge q. See the module docstring for `pec`."""
    root = adas_root(root)
    adf = root / 'adf15'
    el = SYMBOLS[zn - 1].lower()
    if pec and Path(pec).is_file():
        return Path(pec), 'given file'
    dirname, cls = None, None
    if pec:
        dirname, _, cls = pec.partition('/')
        if not (adf / dirname).is_dir():
            raise FileNotFoundError(f'no {adf / dirname}')
    else:
        dirname, cls = _default_classes(root).get(zn, (None, None))
    dirs = [dirname] if dirname else sorted(d.name for d in adf.glob(f'pec*#{el}') if d.is_dir())
    for d in dirs:
        order = ([cls] if cls else []) + [c for c in CLASSES if c != cls]
        for c in order:
            f = adf / d / f'{d}_{c}#{el}{q}.dat'
            if f.is_file():
                return f, (f'class {c} (no {cls} file)' if cls and c != cls else '')
    raise FileNotFoundError(f'no ADF15 file for {SYMBOLS[zn - 1]} charge {q} in {adf} (directories tried: {dirs})')


# ---------------------------------------------------------------- ADF15 files
_HDR = re.compile(r'^\s*([0-9]+\.?[0-9]*)\s*A?\s+(\d+)\s+(\d+)\s*/(.*)$')


def _floats(tokens):
    try:
        return np.array(tokens, dtype=float)
    except ValueError:                                           # Fortran: 1.23-100, 1.23D+10
        fix = lambda t: re.sub(r'(?<=\d)([+-]\d{3})$', r'E\1', t.replace('D', 'E').replace('d', 'e'))
        return np.array([float(fix(t)) for t in tokens])


@dataclass
class Block:
    wl: float          # wavelength [Angstrom]
    kind: str          # 'excit' | 'recom' | 'chexc'
    isel: int
    parent: int        # metastable parent index (pb / pp / INDM)
    nne: int
    nte: int
    line: int          # line of the header in the file


class Adf15:
    """One ADF15 file: `blocks` (header information), `table(block)` for the data (read when asked)."""

    def __init__(self, path):
        self.path = Path(path)
        self._lines = self.path.read_text().split('\n')
        self.blocks = []
        for i, l in enumerate(self._lines):
            m = _HDR.match(l)
            if not m:
                continue
            tail = m.group(4)
            kind = re.search(r'type\s*=\s*(\w+)', tail, re.I)
            isel = re.search(r'isel\s*=\s*(\d+)', tail, re.I)
            if not kind or not isel:
                continue
            par = re.search(r'\bp[bp]\s*=\s*(\d+)', tail, re.I) or re.search(r'indm\s*=\s*\+?\s*(\d+)', tail, re.I)
            self.blocks.append(Block(float(m.group(1)), kind.group(1).lower(), int(isel.group(1)),
                                     int(par.group(1)) if par else 1, int(m.group(2)), int(m.group(3)), i))

    def table(self, b):
        """(ne [cm^-3], Te [eV], PEC [cm^3/s] as (nne, nte)) of a block."""
        need, toks, j = b.nne + b.nte + b.nne * b.nte, [], b.line + 1
        while len(toks) < need and j < len(self._lines):
            toks += self._lines[j].split()
            j += 1
        if len(toks) < need:
            raise ValueError(f'{self.path.name}: block isel={b.isel} is truncated')
        v = _floats(toks[:need])
        return v[:b.nne], v[b.nne:b.nne + b.nte], v[b.nne + b.nte:].reshape(b.nne, b.nte)

    def lines(self):
        """[(wavelength [A], {kind: [blocks]})] sorted by wavelength; blocks within 0.02 A are the same line."""
        out = []
        for b in sorted(self.blocks, key=lambda b: b.wl):
            if out and abs(out[-1][0] - b.wl) < 0.02:
                out[-1][1].setdefault(b.kind, []).append(b)
            else:
                out.append((b.wl, {b.kind: [b]}))
        return out

    def find(self, wl_A, tol_A):
        """Line closest to wl_A: ((wavelength, {kind: [blocks]}), [other lines within tol_A]); None if there is none."""
        near = sorted((l for l in self.lines() if abs(l[0] - wl_A) <= tol_A), key=lambda l: abs(l[0] - wl_A))
        return (near[0], near[1:]) if near else None


def pick(blocks, parent=1):
    """Block of `parent` among those of one line and type (the lowest parent if there is none); (block, n_same)."""
    ok = [b for b in blocks if b.parent == parent] or [min(blocks, key=lambda b: b.parent)]
    return ok[0], len(ok)


def list_lines(label, root=None, pec=None, out=print):
    """Print the lines of the PEC file of a species: wavelength [nm], types, parents."""
    sym, zn, q, _ = parse_label(label)
    f, note = pec_file(zn, q, root, pec)
    a = Adf15(f)
    out(f'{f}  {note}'.rstrip())
    out('  nm        A   types (parent metastables)')
    for wl, kinds in a.lines():
        t = '  '.join(f"{k}({','.join(str(b.parent) for b in bs)})" for k, bs in kinds.items())
        out(f'{wl / 10:9.3f} {wl:9.2f}  {t}')


# ---------------------------------------------------------------- interpolation
class Pec:
    """PEC(ne, Te) of one block: __call__(ne [m^-3], te [eV]) -> [m^3/s].

    ne is clamped to the table. Te above the table is clamped as well; below it the value is 0 for excitation
    (`low_zero`: exponentially small there) and the edge value otherwise (recombination and charge exchange grow
    towards low Te, so 0 would be the worst estimate). n_out counts the cells below the table in the last call."""

    def __init__(self, ne_cm3, te, pec, low_zero=False):
        self.lx, self.ly = np.log10(ne_cm3), np.log10(te)
        self.lz = np.log10(np.maximum(pec, 1e-300))
        self.low_zero, self.n_out = low_zero, 0

    def __call__(self, ne, te):
        lx = np.clip(np.log10(np.maximum(ne, 1.0) * 1e-6), self.lx[0], self.lx[-1])
        with np.errstate(divide='ignore', invalid='ignore'):
            ly = np.log10(te)
        ly = np.where(np.isfinite(ly), ly, -np.inf)
        below = ly < self.ly[0]
        self.n_out = int(below.sum())
        ly = np.clip(ly, self.ly[0], self.ly[-1])
        i = np.clip(np.searchsorted(self.lx, lx) - 1, 0, len(self.lx) - 2)
        j = np.clip(np.searchsorted(self.ly, ly) - 1, 0, len(self.ly) - 2)
        s = (lx - self.lx[i]) / (self.lx[i + 1] - self.lx[i])
        t = (ly - self.ly[j]) / (self.ly[j + 1] - self.ly[j])
        z = self.lz
        v = (z[i, j] * (1 - s) * (1 - t) + z[i + 1, j] * s * (1 - t) + z[i, j + 1] * (1 - s) * t
             + z[i + 1, j + 1] * s * t)
        return np.where(below & self.low_zero, 0.0, 10.0 ** v) * 1e-6


# ---------------------------------------------------------------- densities
def find_species(st, zn, q, am=None):
    """Indices of the species of nuclear charge zn and charge q (am: hydrogen isotope mass; None = any)."""
    sp = st.species_arrays()
    if sp is None:
        raise ValueError('the species (zn, zamin) of this state are unknown')
    zn_, za_, am_ = sp
    return [s for s in range(len(zn_)) if int(round(zn_[s])) == zn and int(round(za_[s])) == q
            and (am is None or am_ is None or abs(am_[s] - am) < 0.5)]


class Neutrals:
    """Atom densities of the EIRENE fort.44 of a run (`dab2`), on the interior cells; atoms[k] is the k-th neutral species."""

    def __init__(self, st):
        self.st, self.file, self.dab2 = st, None, None
        run = Path(st.run) if st.run else None
        for f in ([run / 'fort.44', run / 'b2mn.exe.dir' / 'fort.44'] if run else []):
            if f.is_file() and f.stat().st_size > 0:
                self.file = f
                break
        if self.file is not None:
            self._read()

    def _read(self):
        text = self.file.read_text().split('\n')
        natm = int(text[1].split()[0])
        names = [t.strip().upper() for t in text[2:2 + natm]]
        i = next((k for k, l in enumerate(text) if l.startswith('*eirene data field dab2 ')), None)
        if i is None:
            raise ValueError(f'{self.file}: no dab2 block')
        n = int(text[i].split()[-1])
        j, toks = i + 1, []
        while len(toks) < n:
            toks += text[j].split()
            j += 1
        a, m = _floats(toks[:n]), self.st.mesh
        if m.kind == 'structured':
            if n != natm * m.nx * m.ny:
                raise ValueError(f'{self.file}: dab2 has {n} values, expected {natm}*{m.nx}*{m.ny}')
            a = a.reshape(natm, m.ny, m.nx).reshape(natm, -1)    # ix fastest, interior cells only
        else:
            if n != natm * m.ncell_all:
                raise ValueError(f'{self.file}: dab2 has {n} values, expected {natm}*{m.ncell_all}')
            a = a.reshape(natm, -1)[:, m.ok]
        sp = self.st.species_arrays()
        neutral = [s for s in range(len(sp[0])) if int(round(sp[1][s])) == 0]
        if len(neutral) != natm:
            raise ValueError(f'{self.file}: {natm} atom species, the state has {len(neutral)} neutral ones')
        for s, nm in zip(neutral, names):
            if ZN.get(nm) != int(round(sp[0][s])):
                raise ValueError(f"{self.file}: atom '{nm}' does not match species {self.st.species_name(s)}")
        self.dab2 = {s: a[k] for k, s in enumerate(neutral)}

    def get(self, s):
        """Density of the neutral species s [m^-3], or None (no fort.44)."""
        return None if self.dab2 is None else self.dab2[s]


def density(st, species, neutrals=None):
    """Summed density [m^-3] of the species indices: neutrals from `neutrals` (a Neutrals) if it has them, else na."""
    tot = 0.0
    for s in species:
        n = neutrals.get(s) if neutrals is not None and int(round(st.species_arrays()[1][s])) == 0 else None
        tot = tot + (n if n is not None else st.scalar('na', s))
    return tot


def cell_volumes(mesh):
    """Volumes [m^3] of the interior cells (vol of a structured, cvVol of an unstructured b2fgmtry), or None."""
    try:
        if mesh.kind == 'structured':
            return mesh.cell_values(read_cf(mesh.geom_file, {'vol'})['vol'])
        return mesh.cell_values(read_cf(mesh.geom_file, {'cvVol'})['cvVol'])
    except (KeyError, OSError):
        return None


# ---------------------------------------------------------------- the emissivity
@dataclass
class Emissivity:
    label: str                      # e.g. 'C2+ 464.9 nm'
    total: np.ndarray               # [ph m^-3 s^-1]
    exc: np.ndarray
    rec: np.ndarray
    cx: np.ndarray
    wl_nm: float                    # wavelength of the line used
    file: Path                      # PEC file
    vol: np.ndarray = None          # cell volumes [m^3] (None: not in the geometry)
    notes: list = field(default_factory=list)

    def power(self):
        """Photon rates [ph/s] integrated over the volume of the cells: {total, exc, rec, cx} (None without volumes)."""
        if self.vol is None:
            return None
        return {k: float((getattr(self, k) * self.vol).sum()) for k in ('total', 'exc', 'rec', 'cx')}


def line_emissivity(st, label, wl_nm, tol_nm=0.5, root=None, pec=None, neutrals='auto', parent=1, cx=True):
    """Emissivity [ph m^-3 s^-1] of the line of `label` (see parse_label) closest to wl_nm, on the interior cells of
    the state `st`. neutrals: 'auto' (EIRENE fort.44 if the run has one), 'eirene' (required), 'b2fstate'."""
    sym, zn, q, am = parse_label(label)
    f, note = pec_file(zn, q, root, pec)
    a = Adf15(f)
    hit = a.find(wl_nm * 10, tol_nm * 10)
    if hit is None:
        near = sorted(a.lines(), key=lambda l: abs(l[0] - wl_nm * 10))[:4]
        raise ValueError(f'no line within {tol_nm} nm of {wl_nm} nm in {f.name}; closest: ' +
                         ', '.join(f'{l[0] / 10:.3f}' for l in near) + f' nm (--list-lines {label})')
    (wl, kinds), others = hit
    notes = [note] if note else []
    if others:
        notes.append('other lines within the tolerance: ' + ', '.join(f'{l[0] / 10:.3f} nm' for l in others))

    s_ion, s_par = find_species(st, zn, q, am), find_species(st, zn, q + 1, am)
    s_h0 = find_species(st, 1, 0)                                 # charge-exchange donors
    if not s_ion and not s_par:
        raise ValueError(f'the state has neither {label} nor its recombination parent (charge {q + 1})')
    nt = Neutrals(st) if neutrals != 'b2fstate' else None
    if neutrals == 'eirene' and (nt is None or nt.file is None):
        raise FileNotFoundError(f'no fort.44 in {st.run}')
    if nt is not None and nt.file is None:
        nt = None

    ne, te = st.scalar('ne'), st.scalar('te')
    comp, atoms = {}, False
    for kind, ions in (('excit', s_ion), ('recom', s_par), ('chexc', s_par)):
        comp[kind] = np.zeros_like(ne)
        if kind not in kinds or (kind == 'chexc' and not cx):
            continue
        if not ions or (kind == 'chexc' and not s_h0):
            notes.append(f'{kind}: species not in the state')
            continue
        b, n_same = pick(kinds[kind], parent)
        if n_same > 1 or b.parent != parent:
            notes.append(f'{kind}: {len(kinds[kind])} blocks at this wavelength, using isel {b.isel} (parent {b.parent})')
        p = Pec(*a.table(b), low_zero=(kind == 'excit'))
        v = p(ne, te)
        if p.n_out:
            notes.append(f'{kind}: Te below the table ({10 ** p.ly[0]:.3g} eV) in {p.n_out} cells: '
                         + ('emission set to 0' if kind == 'excit' else 'coefficient of the table edge used'))
        if kind == 'chexc':
            comp[kind] = v * density(st, ions, nt) * density(st, s_h0, nt)
        else:
            comp[kind] = v * ne * density(st, ions, nt)
        atoms |= (kind == 'excit' and q == 0) or kind == 'chexc'
    if atoms:
        notes.append(f'neutrals from {nt.file}' if nt is not None else
                     'neutral densities from b2fstate (not the EIRENE ones in a coupled run)')
    exc, rec, cxe = comp['excit'], comp['recom'], comp['chexc']
    ion0 = st.species_name(s_ion[0]).split(' (')[0] if s_ion else label
    return Emissivity(f'{ion0} {wl / 10:.2f} nm', exc + rec + cxe, exc, rec, cxe, wl / 10, f,
                      cell_volumes(st.mesh), notes)
