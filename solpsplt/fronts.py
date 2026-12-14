"""CIII-type emission front along the divertor legs of a SOLPS run, defined as in the analysis of the experiment
(the MANTIS CIII front of pexdb.ciii_front), so that simulated and measured fronts can be compared.

    f = emission_front(st, eps)         # st: State of a structured run, eps: emissivity on the interior cells [ph m^-3 s^-1]
    f['outer'], f['inner']              front [m from the target]; > f['l'][leg] means above the X-point
    f['xmode'][leg]                     1: the reference peak is the overall maximum (the leg shoulder is gone), 0: shoulder maximum
    f['peak'][leg]                      position of the reference peak [m]
    f['l'][leg]                         leg length, target -> X-point [m]
    f['s'], f['I'][leg]                 bin centres [m from the target] and the profile along the branch (mean emissivity)

Method (for each leg, 'inner' and 'outer'), the same as the experiment's:
 1. Branch. The separatrix of the grid from the target to the X-point, continued above the X-point along the core
    separatrix on its OWN side (inner leg -> high-field side, outer leg -> low-field side) for UP = 15 cm. s is the distance
    from the target along the branch; the X-point is at s = l.
 2. Profile. Every cell whose centre lies within W = 3 cm of a branch goes to the NEAREST branch only (nothing is counted
    twice near the X-point) and is binned in s (bins of DS = 1 cm). A bin holds the volume-weighted mean emissivity of the
    cells in the band (weight = cell volume).
 3. Smoothing: gaussian, SIGMA = 1.5 bins (no median over time: the runs are steady state).
 4. Front. The reference is the maximum of the leg shoulder (s <= l - XZ, XZ = 3 cm: the zone around the X-point, where a
    narrow spike usually sits, is ignored). The front is the FRAC = 50 % point on the target side of the reference, linear
    interpolation between bins. If the shoulder is weaker than ALPHA = 0.25 times the overall maximum (emission gone from the
    leg, concentrated at the X-point or above it), the overall maximum is the reference (xmode = 1) and the front can be
    at the X-point (s ~ l) or above it (s > l).
The choices W, DS, SIGMA, XZ, ALPHA, UP are not set by the data (the experiment varies them in an ensemble for its
uncertainty); they can be given to emission_front. Distances are in the poloidal plane. Structured grids only
(the branches use the cuts of the b2fgmtry); needs the cell volumes of the geometry.
"""
import numpy as np

from .adas import cell_volumes

W = 0.03          # half-width of the band around the separatrix [m]
DS = 0.01         # bin size along the leg [m]
SIGMA = 1.5       # gaussian smoothing along s [bins]
FRAC = 0.5
UP = 0.15         # how far the branch continues above the X-point, along the core separatrix [m]
SMAX = 0.65       # length of the profile array [m]
XZ = 0.03         # zone below the X-point ignored when looking for the maximum of the leg shoulder [m]
ALPHA = 0.25      # shoulder maximum / overall maximum below which the overall maximum is the reference


def gaussian_filter1d(a, sigma, truncate=4.0):
    """Gaussian smoothing as scipy.ndimage.gaussian_filter1d (reflecting edges, kernel radius truncate*sigma), in numpy only."""
    r = int(truncate * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(a, r, mode='symmetric'), k, mode='valid')


def _nearest(P, X, chunk=2000):
    """Distance and index of the nearest point of P (n, 2) for every point of X (m, 2), in numpy only."""
    d, j = np.empty(len(X)), np.empty(len(X), int)
    for i in range(0, len(X), chunk):
        dd = np.hypot(X[i:i + chunk, None, 0] - P[None, :, 0], X[i:i + chunk, None, 1] - P[None, :, 1])
        j[i:i + chunk] = dd.argmin(axis=1)
        d[i:i + chunk] = dd[np.arange(dd.shape[0]), j[i:i + chunk]]
    return d, j


def branches(mesh, up=UP):
    """The two branches {'inner': (r, z, l), 'outer': (r, z, l)} of a structured mesh, ordered target -> X-point -> up along the
    core separatrix, with l the arc length from the target to the X-point (nodes of the cell edges along the separatrix)."""
    if mesh.kind != 'structured' or mesh.cuts is None:
        raise NotImplementedError('the emission front needs a structured mesh with the cuts of its b2fgmtry')
    lc, rc, tc = mesh.cuts
    nx = mesh.nx
    cr = mesh.corners                                   # (nx, ny, 4, 2): 0 LL, 1 LR, 2 UL, 3 UR; the separatrix is the bottom
    #                                                     edge (corners 0, 1) of the cells of ring iy = topcut
    outer = [cr[nx - 1, tc, 1]] + [cr[ix, tc, 0] for ix in range(nx - 1, -1, -1)]      # target, ..., X-point (ix = rc), core side
    inner = [cr[0, tc, 0]] + [cr[ix, tc, 1] for ix in range(0, nx)]
    out = {}
    for name, nodes, nleg in (('outer', outer, nx - rc), ('inner', inner, lc)):
        path = np.array(nodes)
        seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        l = float(seg[nleg])                            # nodes 0..nleg: the leg (the X-point end is node nleg)
        keep = seg <= l + up
        out[name] = (path[keep, 0], path[keep, 1], l)
    return out


def leg_profiles(mesh, eps, vol, w=W, ds=DS, br=None):
    """Profiles of the mean emissivity in the band along the two branches: (s, {leg: I(s)}, {leg: l}, {leg: extended length})."""
    br = br or branches(mesh)
    names = ('inner', 'outer')
    pts, lab, sco = [], [], []
    for j, name in enumerate(names):
        r, z, _ = br[name]
        a0 = np.r_[0.0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))]
        a = np.arange(0.0, a0[-1], 0.0005)                                  # dense, 0.5 mm
        pts.append(np.column_stack([np.interp(a, a0, r), np.interp(a, a0, z)]))
        lab.append(np.full(a.size, j))
        sco.append(a)
    P, lab, sco = np.vstack(pts), np.concatenate(lab), np.concatenate(sco)
    d, jn = _nearest(P, mesh.centres)
    sel = d < w
    nb = int(SMAX / ds + 1e-9)
    s = (np.arange(nb) + 0.5) * ds
    I, length, ext = {}, {}, {}
    for j, name in enumerate(names):
        m = sel & (lab[jn] == j)
        b = np.clip((sco[jn][m] / ds).astype(int), 0, nb - 1)
        num = np.bincount(b, weights=eps[m] * vol[m], minlength=nb)
        den = np.bincount(b, weights=vol[m], minlength=nb)
        with np.errstate(invalid='ignore', divide='ignore'):
            I[name] = num / den
        length[name] = br[name][2]
        r, z, _ = br[name]
        ext[name] = float(np.sum(np.hypot(np.diff(r), np.diff(z))))
    return s, I, length, ext


def estimate(sc, prof, smax, sigma=SIGMA, frac=FRAC, l=None, xz=XZ, alpha=ALPHA):
    """(peak, half_up, front, centroid, xmode) of one profile within [0, smax]: as pexdb.ciii_front.estimate. The front is the
    FRAC point on the target side of the reference peak; l=None always uses the overall maximum."""
    p = gaussian_filter1d(np.nan_to_num(prof), sigma)
    m = sc <= smax
    if not m.any() or p[m].max() <= 0:
        return (np.nan,) * 5
    ps, ss = p[m], sc[m]
    ip_all = int(np.argmax(ps))
    ip, xmode = ip_all, 1.0
    if l is not None:
        leg = ss <= l - xz
        if leg.any():
            ip_leg = int(np.argmax(np.where(leg, ps, -np.inf)))
            if ps[ip_leg] >= alpha * ps[ip_all]:
                ip, xmode = ip_leg, 0.0
    thr = frac * ps[ip]
    up = np.flatnonzero(ps[ip:] < thr)

    def cross(j_hi, j_lo):                      # linear interpolation of the threshold between two bins
        a, b = ps[j_hi], ps[j_lo]
        return ss[j_hi] + (a - thr) / (a - b) * (ss[j_lo] - ss[j_hi]) if a != b else ss[j_lo]
    half_up = cross(ip + up[0] - 1, ip + up[0]) if up.size else ss[-1]
    dn = np.flatnonzero(ps[:ip + 1][::-1] < thr)
    half_dn = cross(ip - dn[0] + 1, ip - dn[0]) if dn.size else 0.0
    return ss[ip], half_up, half_dn, np.sum(ps * ss) / np.sum(ps), xmode


def emission_front(st, eps, w=W, ds=DS, sigma=SIGMA, xz=XZ, alpha=ALPHA):
    """Front of the emissivity `eps` (interior cells of the structured run `st`) on both legs; see the module docstring."""
    vol = cell_volumes(st.mesh)
    if vol is None:
        raise ValueError('no cell volumes in the geometry')
    s, I, length, ext = leg_profiles(st.mesh, np.asarray(eps, float), vol, w, ds)
    out = {'s': s, 'I': I, 'l': length, 'ext': ext, 'peak': {}, 'xmode': {}}
    for leg in ('inner', 'outer'):
        pk, _, front, cog, xm = estimate(s, I[leg], ext[leg], sigma, FRAC, length[leg], xz, alpha)
        out[leg], out['peak'][leg], out['xmode'][leg] = front, pk, xm
    return out
