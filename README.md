# Phonon Mode Viewer

**[⬇ Download for Windows 10 / 11](https://github.com/bracerino/phonon-mode-viewer/releases/latest)** (choose the file ending in `-setup.exe`) · [Linux](#install)

Click a phonon dispersion and watch the atoms move. A fast desktop program for Windows and Linux, written in Rust.

> **Suitable for phonons with angular momentum (chiral / circularly polarized phonons):** see which modes carry
> angular momentum, how large it is and along which axis, and which atoms rotate in which direction.

![Dispersion, atomic trajectories and settings](docs/main.png)

| Trajectories coloured by polarization | Moving coordination octahedra |
|:---:|:---:|
| ![Animated trajectories](docs/trajectories.gif) | ![Animated octahedra](docs/octahedra.gif) |

## Features

- **Phonon angular momentum**: dispersion coloured by |J|, Jx, Jy or Jz, and the value of **J** (in ħ) for the chosen mode
- **Γ modes**: space group, irreducible representation of every mode, infrared, Raman and hyper-Raman activity, LO and TO modes
- **Brillouin zone** window: the path, the chosen q-point, the lattice directions, and how the wave travels: wavelength, phase and group velocity (with the force constants, in all directions)
- **Weyl points**: searches the whole Brillouin zone for touching points of the branches, with their topological charge and type; marks them in the dispersion and in the zone (needs the force constants, `phonopy_params.yaml`)
- **Trajectories** coloured by element or by polarization: circular, elliptical, linear, and the sense of rotation
- **Octahedra** found automatically, or with the centres and corners you choose
- **Export**: pictures (PNG, SVG for the dispersion), video (MP4), animation (XYZ)
- Light and dark theme, your own default settings, built-in CsCuCl₃ example

![Dispersion coloured by the angular momentum Jz, light theme](docs/light.png)

*Dispersion coloured by the phonon angular momentum Jz: red and blue modes rotate in opposite directions about z.*

## Install

**Windows 10 / 11:** download the installer or the portable `.exe` from [Releases](https://github.com/bracerino/phonon-mode-viewer/releases/latest).
The files are not signed; if SmartScreen warns, choose *More info → Run anyway*.
The installer looks on GitHub for a newer version first and offers to install that one.
To uninstall: *Windows Settings → Apps → Installed apps → Phonon Mode Viewer*.

**Linux:** with [Rust](https://rustup.rs) installed,

    cargo build --release
    ./target/release/phonon-mode-viewer [file]

## Input files

- phonopy `band.yaml` with eigenvectors (`EIGENVECTORS = .TRUE.`)
- `*_modes.npz`, made from a phonopy folder: `python tools/make_modes_npz.py FOLDER`
  (needs `pip install phonopy seekpath numpy`)

Use *Open file* or drop the file on the window.

## Controls

| | |
|---|---|
| Dispersion | click: choose a mode · drag: zoom into a box · wheel: zoom · double-click: show all |
| Structure | drag: rotate · right-drag: move · wheel: zoom · double-click: fit |
| Keys | ← → q-point · ↑ ↓ branch · 1 2 3 0 view direction · B Brillouin zone · Space play / pause · F side by side |

## Acknowledgements

This program was inspired by two web viewers, with thanks to their authors:

- [Phononwebsite](https://henriquemiranda.github.io/phononwebsite/) by Henrique Miranda and contributors
  ([source](https://github.com/henriquemiranda/phononwebsite)), the original online phonon viewer
- [Phonon Studio](https://tmm-group.github.io/Phonon-Studio/) by the TMM Group and contributors
  ([source](https://github.com/TMM-Group/Phonon-Studio))

Phonon Mode Viewer is an independent program and contains no code from them.
