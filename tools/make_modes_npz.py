#!/usr/bin/env python3
"""Write <name>_modes.npz (structure, band path, frequencies, eigenvectors) for the Phonon Mode Viewer.

    python make_modes_npz.py PHONOPY_FOLDER [-o out_modes.npz] [--npoints 31] [--path "G 0 0 0, M 1/2 0 0, ..."]

PHONOPY_FOLDER contains phonopy_params.yaml, or phonopy_disp.yaml / phonopy.yaml with FORCE_SETS,
or phonopy.yaml with FORCE_CONSTANTS / force_constants.hdf5. The band path is the high-symmetry
path of the space group (seekpath) unless --path is given ('|' starts a new piece; q in the
reciprocal basis of the primitive cell).

Requirements: pip install phonopy seekpath numpy
"""
import argparse
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import phonopy
from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections


def load(folder):
    d = Path(folder)
    if (d / "phonopy_params.yaml").exists():
        ph = phonopy.load(d / "phonopy_params.yaml", log_level=0)
    else:
        yml = next((d / f for f in ("phonopy_disp.yaml", "phonopy.yaml") if (d / f).exists()), None)
        if yml is None:
            raise SystemExit(f"{d}: no phonopy_params.yaml / phonopy_disp.yaml / phonopy.yaml")
        if (d / "FORCE_SETS").exists():
            ph = phonopy.load(yml, force_sets_filename=d / "FORCE_SETS", log_level=0)
        else:
            fc = next((d / f for f in ("FORCE_CONSTANTS", "force_constants.hdf5") if (d / f).exists()), None)
            if fc is None:
                raise SystemExit(f"{d}: no FORCE_SETS / FORCE_CONSTANTS")
            ph = phonopy.load(yml, force_constants_filename=fc, log_level=0)
    ph.symmetrize_force_constants()
    return ph


def parse_path(text):
    pieces, labels = [], []
    for piece in text.split("|"):
        pts = []
        for item in re.split(r"[,\n;]", piece):
            tok = item.split()
            if tok:
                labels.append("Γ" if tok[0].upper() in ("G", "GAMMA") else tok[0])
                pts.append([float(Fraction(t)) for t in tok[1:4]])
        pieces.append(pts)
    return pieces, labels


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("-o", "--output")
    p.add_argument("--npoints", type=int, default=31)
    p.add_argument("--path")
    a = p.parse_args()
    ph = load(a.folder)
    if a.path:
        pieces, labels = parse_path(a.path)
        q, con = get_band_qpoints_and_path_connections(pieces, npoints=a.npoints)
    else:
        from phonopy.phonon.band_structure import get_band_qpoints_by_seekpath
        q, labels, con = get_band_qpoints_by_seekpath(ph.primitive, a.npoints)
        labels = [l.replace("$", "").replace("\\mathrm{", "").replace("}", "").replace("\\Gamma", "Γ") for l in labels]
    ph.run_band_structure(q, path_connections=con, labels=labels, with_eigenvectors=True, is_band_connection=True)
    bs = ph.band_structure
    w = np.array(bs.frequencies)                                   # (seg, nq, nb) THz
    nseg, nq, nb = w.shape
    ev = np.swapaxes(np.array(bs.eigenvectors), -1, -2)            # (seg, nq, nb, 3N)
    pairs, li = [], 0
    for s in range(nseg):
        pairs.append([labels[li], labels[li + 1]])
        li += 1 if con[s] else 2
    prim = ph.primitive
    out = a.output or f"{Path(a.folder).resolve().name}_modes.npz"
    np.savez_compressed(out, lattice=prim.cell, symbols=np.array(prim.symbols), frac=prim.scaled_positions,
                        masses=prim.masses, q=np.vstack(q), dist=np.concatenate(bs.distances),
                        freqs=w.reshape(-1, nb), eig=ev.reshape(nseg * nq, nb, -1, 3).astype(np.complex64),
                        seg_n=np.full(nseg, nq), labels=np.array(pairs, dtype=str))
    print(f"{out}: {len(prim)} atoms, {nb} branches, {nseg * nq} q-points, path "
          + " | ".join("–".join(x) for x in pairs))


if __name__ == "__main__":
    main()
