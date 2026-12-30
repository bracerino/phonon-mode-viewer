# Phonon Mode Viewer

Click a phonon dispersion and watch the atoms move. A fast desktop program for Windows and Linux, written in Rust.

> **Suitable for phonons with angular momentum (chiral / circularly polarized phonons):** see which modes carry
> angular momentum, how large it is and along which axis, and which atoms rotate in which direction.

![Dispersion, atomic trajectories and settings](docs/main.png)

| Trajectories coloured by polarization | Moving coordination octahedra |
|:---:|:---:|
| ![Animated trajectories](docs/trajectories.gif) | ![Animated octahedra](docs/octahedra.gif) |

## Features

- **Phonon angular momentum**: dispersion coloured by |J|, Jx, Jy or Jz, and the value of **J** (in ħ) for the chosen mode
- **Trajectories** coloured by element or by polarization: circular, elliptical, linear, and the sense of rotation
- **Octahedra** found automatically, or with the centres and corners you choose
- **Export**: pictures (PNG, SVG for the dispersion), video (MP4), animation (XYZ)
- Light and dark theme, your own default settings, built-in CsCuCl₃ example

![Dispersion coloured by the angular momentum Jz, light theme](docs/light.png)

*Dispersion coloured by the phonon angular momentum Jz: red and blue modes rotate in opposite directions about z.*

## Install

**Windows 10 / 11:** download the installer or the portable `.exe` from [Releases](../../releases).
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
| Keys | ← → q-point · ↑ ↓ branch · 1 2 3 0 view direction · Space play / pause · F side by side |

<details>
<summary>For developers: Windows build, WSL, tests</summary>

    cargo test --release
    scripts/get-toolchain.sh     # once: Windows cross-compiler and NSIS
    scripts/build-windows.sh     # installer and portable .exe in dist/

New release: set the version in `Cargo.toml` and the date in `src/app.rs` (`VERSION`), commit, then push a tag such as `v0.2`.
GitHub builds the Windows files and attaches them to the release.

In WSL the Linux program opens the Windows build from `dist/` if there is one, because it runs more smoothly;
rebuild both after a change. `PMV_LINUX=1` in front of the command keeps the Linux window.

</details>

## Acknowledgements

This program was inspired by two web viewers, with thanks to their authors:

- [Phononwebsite](https://henriquemiranda.github.io/phononwebsite/) by Henrique Miranda and contributors
  ([source](https://github.com/henriquemiranda/phononwebsite)), the original online phonon viewer
- [Phonon Studio](https://tmm-group.github.io/Phonon-Studio/) by the TMM Group and contributors
  ([source](https://github.com/TMM-Group/Phonon-Studio))

Phonon Mode Viewer is an independent program and contains no code from them.

## License

[MIT](LICENSE). Third-party components: [THIRD-PARTY.txt](THIRD-PARTY.txt).
