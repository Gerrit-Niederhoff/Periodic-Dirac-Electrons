"""
Standalone Fukui-Hatsugai-Suzuki Berry curvature for plane-wave Bloch vectors.

Convention: A = i<u|grad u>, Omega = curl A, C = (1/2pi) * integral of Omega over the BZ.
"""

import warnings
import numpy as np


def berry_fhs(kgrid, vecs, b1, b2, Gvecs):
    """
    Parameters
    ----------
    kgrid : (N, N, 2) or (N*N, 2) momenta of a regular N x N grid along b1, b2.
            Any origin and ordering; points may be shifted by reciprocal lattice vectors.
    vecs  : (N, N, 2*nG) or (N, N, 2*nG, nbands) Bloch vectors in the plane-wave basis,
            G_major (index 2*iG + s), same point ordering as kgrid.
            Several bands -> Berry curvature/Chern number of the band group (non-Abelian).
            Vectors need no particular gauge; only orthonormality within each k.
    b1, b2: reciprocal lattice basis vectors.
    Gvecs : (nG, 2) reciprocal lattice vectors in the plane-wave order of vecs.

    Returns
    -------
    dict with
      Omega      : (N, N) Berry curvature per plaquette, laid out as one contiguous
                   parallelogram starting at the smallest fractional coordinate of the
                   input grid; Omega[i1, i2] belongs to the plaquette spanned by
                   corners[i1:i1+2, i2:i2+2].
      corners    : (N+1, N+1, 2) plaquette corners (cartesian), monotone along both
                   axes -> plt.pcolormesh(corners[...,0], corners[...,1], Omega)
      centers    : (N, N, 2) plaquette centres (cartesian), for scatter/contour
      Omega_input: Omega of the plaquette starting at each input point, in the
                   input layout (shape of kgrid without the last axis)
      chern      : Chern number (integer up to rounding if the group is gapped)
      max_flux   : max |flux| per plaquette (should be well below pi)
      min_overlap: min |det| of link overlaps (small -> not gapped or grid too coarse)
    Use plot_berry(result) for a ready-made plot.
    """
    B = np.column_stack([b1, b2]).astype(float)
    Binv = np.linalg.inv(B)
    kgrid = np.asarray(kgrid, float)
    in_shape = kgrid.shape[:-1]
    k = kgrid.reshape(-1, 2)
    Nk = len(k)
    N = int(round(np.sqrt(Nk)))
    if N * N != Nk:
        raise ValueError("kgrid must contain N*N points")
    nG = len(Gvecs)
    v = np.asarray(vecs, complex)
    if v.size % (Nk * 2 * nG):
        raise ValueError(f"vecs must have 2*nG = {2 * nG} components per k-point")
    v = v.reshape(Nk, 2 * nG, -1)  # (Nk, 2nG, nb)

    # --- sort the grid by residues (i1, i2) mod N, keep actual fractional momenta
    x = N * (k @ Binv.T)
    c = x[0] - np.rint(x[0])
    n = np.rint(x - c)
    if np.abs(x - c - n).max() > 1e-6:
        raise ValueError("kgrid is not a regular N x N grid along b1, b2")
    n = n.astype(int)
    I = np.mod(n, N)
    flat = I[:, 0] * N + I[:, 1]
    if len(np.unique(flat)) != Nk:
        raise ValueError("kgrid does not contain every grid point exactly once")
    o = np.argsort(flat)
    k, v, kfrac = k[o], v[o], n[o] / N

    # --- plane-wave shifts: coefficients of the state at k + G_g
    gint = np.asarray(Gvecs, float) @ Binv.T
    Gint = np.rint(gint).astype(int)
    if np.abs(gint - Gint).max() > 1e-6:
        raise ValueError("Gvecs are not integer combinations of b1, b2")
    lookup = {tuple(m): i for i, m in enumerate(Gint)}

    def shifted(V, g):
        idx = np.array([lookup.get((a + g[0], b + g[1]), nG) for a, b in Gint])
        Vp = np.concatenate(
            [
                V.reshape(len(V), nG, 2, -1),
                np.zeros((len(V), 1, 2, V.shape[-1]), V.dtype),
            ],
            axis=1,
        )
        return Vp[:, idx].reshape(V.shape)

    # --- link variables U_mu(k) = det <u_k | u_{k+mu}>
    links, min_ov = [], np.inf
    for mu in (np.array([1, 0]), np.array([0, 1])):
        tgt = kfrac + mu / N
        r = np.mod(np.rint(tgt * N).astype(int), N)
        jj = r[:, 0] * N + r[:, 1]
        gsh = np.rint(tgt - kfrac[jj]).astype(int)
        vn = v[jj]
        for gv in np.unique(gsh, axis=0):
            if gv.any():
                sel = np.all(gsh == gv, axis=1)
                vn[sel] = shifted(v[jj[sel]], gv)
        d = np.linalg.det(np.einsum("kpm,kpn->kmn", v.conj(), vn))
        min_ov = min(min_ov, np.abs(d).min())
        links.append((d / np.abs(d)).reshape(N, N))
    U1, U2 = links

    # --- plaquette fluxes and curvature (residue order)
    F = np.angle(
        U1 * np.roll(U2, -1, axis=0) * np.roll(U1, -1, axis=1).conj() * U2.conj()
    )
    orient = np.sign(np.linalg.det(B))
    dA = abs(np.linalg.det(B)) / Nk
    Om_res = -orient * F
    chern = -orient * F.sum() / (2 * np.pi)
    if min_ov < 1e-6:
        warnings.warn("tiny link overlap: band group not gapped or grid too coarse")
    if np.abs(F).max() > 0.5 * np.pi:
        warnings.warn(
            "flux per plaquette above pi/2: grid likely too coarse near a hotspot"
        )

    # --- plotting layout: contiguous parallelogram from the smallest input coordinate
    nmin = n.min(axis=0)
    s1, s2 = np.mod(nmin, N)
    Omega = np.roll(Om_res, (-s1, -s2), axis=(0, 1))
    j = np.arange(N + 1)
    J1, J2 = np.meshgrid(nmin[0] + j, nmin[1] + j, indexing="ij")
    cfrac = (np.stack([J1, J2], -1) + c) / N
    corners = cfrac @ B.T
    centers = (cfrac[:-1, :-1] + 0.5 / N) @ B.T
    Omega_input = Om_res.reshape(-1)[flat].reshape(in_shape)  # flat = input residues

    return dict(
        Omega=Omega,
        corners=corners,
        centers=centers,
        Omega_input=Omega_input,
        chern=chern,
        max_flux=np.abs(F).max(),
        min_overlap=min_ov,
        b1=np.asarray(b1, float),
        b2=np.asarray(b2, float),
    )


def plot_berry(res, ax=None, tile=False, **kwargs):
    """
    Plot the Berry curvature from berry_fhs. tile=True draws the 3x3 periodic
    copies (useful to look at a hexagonal BZ; set axis limits as you like).
    kwargs go to pcolormesh (e.g. cmap="RdBu_r", vmin/vmax).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.gca()
    shifts = [(0, 0)] if not tile else [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    X, Y = res["corners"][..., 0], res["corners"][..., 1]
    kwargs.setdefault("cmap", "RdBu_r")
    lim = np.abs(res["Omega"]).max()
    kwargs.setdefault("vmin", -lim)
    kwargs.setdefault("vmax", lim)
    for a, b in shifts:
        G = a * res["b1"] + b * res["b2"]
        m = ax.pcolormesh(X + G[0], Y + G[1], res["Omega"], shading="flat", **kwargs)
    # ax.set_aspect("equal")
    ax.set_title(f"C = {res['chern']:.3f}")
    return m
