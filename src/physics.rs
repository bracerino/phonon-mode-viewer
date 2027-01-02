//! Mode physics: phonon angular momentum, degenerate sets, displacement pattern, polarization.
use crate::data::Dataset;
use std::f64::consts::TAU;
use std::fmt::Write;

/// Two modes closer than this (THz; 0.05 cm⁻¹) count as degenerate.
pub const DEG_TOL: f64 = 0.05 / 33.35641;
/// Ellipticity limits: above CIRCULAR = circular, below LINEAR = linear.
pub const CIRCULAR: f64 = 0.9;
pub const LINEAR: f64 = 0.1;

pub fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// J (ħ) of one eigenvector (re, im per Cartesian component of every atom).
pub fn eig_j<T: Copy + Into<f64>>(e: &[T]) -> [f64; 3] {
    let mut j = [0.0; 3];
    for a in e.chunks_exact(6) {
        let [xr, xi, yr, yi, zr, zi] = [0, 1, 2, 3, 4, 5].map(|k| a[k].into());
        j[0] += 2.0 * (yr * zi - yi * zr);
        j[1] += 2.0 * (zr * xi - zi * xr);
        j[2] += 2.0 * (xr * yi - xi * yr);
    }
    j
}

fn row(d: &Dataset, iq: usize, ib: usize) -> &[f32] {
    let n = d.nat * 6;
    &d.eig[(iq * d.nb + ib) * n..][..n]
}

/// |<e_a|e_b>|² of two modes (q-point, branch).
pub fn overlap(d: &Dataset, a: (usize, usize), b: (usize, usize)) -> f64 {
    let (mut re, mut im) = (0f64, 0f64);
    for (x, y) in row(d, a.0, a.1).chunks_exact(2).zip(row(d, b.0, b.1).chunks_exact(2)) {
        re += (x[0] * y[0] + x[1] * y[1]) as f64;
        im += (x[0] * y[1] - x[1] * y[0]) as f64;
    }
    re * re + im * im
}

pub fn angular_momentum(d: &Dataset) -> Vec<[f64; 3]> {
    d.eig.chunks_exact(d.nat * 6).map(eig_j).collect()
}

/// Sets of degenerate branches at one q-point, in order of frequency.
pub fn degenerate_sets(d: &Dataset, iq: usize) -> Vec<Vec<usize>> {
    let f = &d.freqs[iq * d.nb..][..d.nb];
    let mut idx: Vec<usize> = (0..d.nb).collect();
    idx.sort_by(|a, b| f[*a].total_cmp(&f[*b]));
    let mut sets: Vec<Vec<usize>> = vec![];
    for b in idx {
        match sets.last_mut() {
            Some(s) if f[b] - f[s[0]] < DEG_TOL => s.push(b),
            _ => sets.push(vec![b]),
        }
    }
    sets
}

/// J averaged over degenerate modes: the value that does not depend on the choice of basis.
pub fn average_degenerate(d: &Dataset, j: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut out = j.to_vec();
    for i in 0..d.nq {
        for s in degenerate_sets(d, i) {
            let mean = [0, 1, 2].map(|c| s.iter().map(|b| j[i * d.nb + b][c]).sum::<f64>() / s.len() as f64);
            for b in s {
                out[i * d.nb + b] = mean;
            }
        }
    }
    out
}

/// Branches degenerate with (iq, ib), including ib itself.
pub fn degenerate(d: &Dataset, iq: usize, ib: usize) -> Vec<usize> {
    let mut s = degenerate_sets(d, iq).into_iter().find(|s| s.contains(&ib)).unwrap_or_default();
    s.sort();
    s
}

/// e = cos θ · e(b1) + exp(iφ) sin θ · e(b2)
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mix {
    pub b2: usize,
    pub theta: f64, // degrees
    pub phi: f64,
}

pub fn eigenvector(d: &Dataset, iq: usize, ib: usize, mix: Option<Mix>) -> Vec<f64> {
    let e1 = row(d, iq, ib);
    let Some(m) = mix else { return e1.iter().map(|v| *v as f64).collect() };
    let e2 = row(d, iq, m.b2);
    let (st, ct) = m.theta.to_radians().sin_cos();
    let (sp, cp) = m.phi.to_radians().sin_cos();
    let mut out = Vec::with_capacity(e1.len());
    for (a, b) in e1.chunks_exact(2).zip(e2.chunks_exact(2)) {
        let [ar, ai, br, bi] = [a[0], a[1], b[0], b[1]].map(f64::from);
        out.push(ct * ar + st * (cp * br - sp * bi));
        out.push(ct * ai + st * (cp * bi + sp * br));
    }
    out
}

/// Equilibrium positions and complex displacements in a block of cells.
/// u(t) = Re[U exp(-iωt)] = re·cos ωt + im·sin ωt, the largest |U| over the atoms = 1.
#[derive(Default)]
pub struct Pattern {
    pub pos: Vec<[f64; 3]>,
    pub re: Vec<[f64; 3]>,
    pub im: Vec<[f64; 3]>,
    pub sym: Vec<String>,
}

pub fn mode_pattern(d: &Dataset, iq: usize, e: &[f64], reps: [usize; 3], mass_weighted: bool) -> Pattern {
    let mut p = Pattern::default();
    let q = &d.q[3 * iq..][..3];
    for i in 0..reps[0] {
        for j in 0..reps[1] {
            for k in 0..reps[2] {
                for s in 0..d.nat {
                    let f = [d.frac[3 * s] + i as f64, d.frac[3 * s + 1] + j as f64, d.frac[3 * s + 2] + k as f64];
                    p.pos.push([0, 1, 2].map(|c| (0..3).map(|v| f[v] * d.lattice[v][c]).sum()));
                    let (ci, cr) = (TAU * (q[0] * f[0] + q[1] * f[1] + q[2] * f[2])).sin_cos();
                    let w = if mass_weighted { 1.0 } else { 1.0 / d.masses[s].max(1e-9).sqrt() };
                    let u = [0, 1, 2].map(|c| (e[6 * s + 2 * c] * w, e[6 * s + 2 * c + 1] * w));
                    p.re.push(u.map(|(r, i)| r * cr - i * ci));
                    p.im.push(u.map(|(r, i)| r * ci + i * cr));
                    p.sym.push(d.symbols[s].clone());
                }
            }
        }
    }
    // global phase: the largest component is real and positive at t = 0; then normalise
    let (mut best, mut big) = (0.0, (1.0, 0.0));
    let mut umax = 0f64;
    for (r, i) in p.re.iter().zip(&p.im) {
        for c in 0..3 {
            let m2 = r[c] * r[c] + i[c] * i[c];
            if m2 > best {
                (best, big) = (m2, (r[c], i[c]));
            }
        }
        umax = umax.max((norm(*r).powi(2) + norm(*i).powi(2)).sqrt());
    }
    let (sn, cs) = (-f64::atan2(big.1, big.0)).sin_cos();
    let sc = if umax > 0.0 { 1.0 / umax } else { 1.0 };
    for (r, i) in p.re.iter_mut().zip(&mut p.im) {
        for c in 0..3 {
            (r[c], i[c]) = ((r[c] * cs - i[c] * sn) * sc, (r[c] * sn + i[c] * cs) * sc);
        }
    }
    p
}

impl Pattern {
    pub fn at(&self, a: usize, amp: f64, t: f64) -> [f64; 3] {
        let (sn, cs) = t.sin_cos();
        [0, 1, 2].map(|c| self.pos[a][c] + amp * (self.re[a][c] * cs + self.im[a][c] * sn))
    }

    /// Ellipticity |l|/|U|² (1 circle, 0 line) and l/|U|² of the motion of one atom.
    pub fn polarization(&self, a: usize) -> (f64, [f64; 3]) {
        let (r, i) = (self.re[a], self.im[a]);
        let m2 = norm(r).powi(2) + norm(i).powi(2);
        if m2 < 1e-12 {
            return (0.0, [0.0; 3]);
        }
        let l = [0, 1, 2].map(|x| {
            let (b, c) = ((x + 1) % 3, (x + 2) % 3);
            2.0 * (r[b] * i[c] - i[b] * r[c]) / m2
        });
        (norm(l), l)
    }

    /// One period as an extended-XYZ trajectory (OVITO, VESTA, ASE).
    pub fn xyz(&self, lattice: &[[f64; 3]; 3], reps: [usize; 3], amp: f64, nframes: usize, comment: &str) -> String {
        let lat: Vec<String> =
            (0..9).map(|k| format!("{:.8}", lattice[k / 3][k % 3] * reps[k / 3] as f64)).collect();
        let mut s = String::new();
        for f in 0..nframes {
            let t = TAU * f as f64 / nframes as f64;
            let _ = writeln!(s, "{}", self.pos.len());
            let _ = writeln!(
                s,
                "Lattice=\"{}\" Properties=species:S:1:pos:R:3 pbc=\"T T T\" frame={f} mode=\"{comment}\"",
                lat.join(" ")
            );
            for a in 0..self.pos.len() {
                let r = self.at(a, amp, t);
                let _ = writeln!(s, "{} {:.6} {:.6} {:.6}", self.sym[a], r[0], r[1], r[2]);
            }
        }
        s
    }
}

/// How the trajectories are coloured.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum TrajColor {
    Element,
    Sense(usize),    // sense of rotation about x, y, z
    PolSense(usize), // circular / elliptical + sense
    Pol,             // circular / elliptical / linear
}

impl TrajColor {
    pub const ALL: [TrajColor; 8] = [
        TrajColor::Element,
        TrajColor::Sense(2),
        TrajColor::Sense(0),
        TrajColor::Sense(1),
        TrajColor::PolSense(2),
        TrajColor::PolSense(0),
        TrajColor::PolSense(1),
        TrajColor::Pol,
    ];

    pub fn label(self) -> String {
        match self {
            TrajColor::Element => "By element".into(),
            TrajColor::Sense(a) => format!("Rotation sense about {}", ["x", "y", "z"][a]),
            TrajColor::PolSense(a) => format!("Polarization + sense about {}", ["x", "y", "z"][a]),
            TrajColor::Pol => "Polarization only".into(),
        }
    }

    pub fn legend(self) -> &'static [(u32, &'static str)] {
        match self {
            TrajColor::Element => &[],
            TrajColor::Sense(_) => &[(0xd62728, "counter-clockwise"), (0x1f77b4, "clockwise"), (0x9e9e9e, "linear")],
            TrajColor::PolSense(_) => &[
                (0xb3001b, "circular ↺"),
                (0xff9933, "elliptical ↺"),
                (0x0b3d91, "circular ↻"),
                (0x4fc3f7, "elliptical ↻"),
                (0x9e9e9e, "linear"),
            ],
            TrajColor::Pol => &[(0x8e24aa, "circular"), (0x26a69a, "elliptical"), (0x9e9e9e, "linear")],
        }
    }

    /// Index of the legend entry an atom belongs to.
    pub fn class(self, p: &Pattern, a: usize) -> Option<usize> {
        let (ell, l) = p.polarization(a);
        Some(match self {
            TrajColor::Element => return None,
            TrajColor::Sense(ax) => match l[ax] {
                s if s > 0.05 => 0,
                s if s < -0.05 => 1,
                _ => 2,
            },
            TrajColor::Pol if ell < LINEAR => 2,
            TrajColor::Pol => (ell < CIRCULAR) as usize,
            TrajColor::PolSense(_) if ell < LINEAR => 4,
            TrajColor::PolSense(ax) => (ell < CIRCULAR) as usize + if l[ax] >= 0.0 { 0 } else { 2 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data;

    fn example() -> Dataset {
        data::parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap()
    }

    #[test]
    fn example_loads_and_is_consistent() {
        let d = example();
        assert_eq!((d.nat, d.nb, d.nq, d.seg_n.len()), (30, 90, 279, 9));
        // eigenvectors are normalised, also after the re-numbering of the branches
        for m in [0, 777, d.nq * d.nb - 1] {
            let n: f32 = d.eig[m * 180..][..180].iter().map(|v| v * v).sum();
            assert!((n - 1.0).abs() < 1e-3, "{n}");
        }
        // branches are continuous where the path is connected
        let mut a = 0;
        for s in 0..d.seg_n.len() - 1 {
            a += d.seg_n[s];
            if d.labels[s][1] == d.labels[s + 1][0] {
                for b in 0..d.nb {
                    assert!((d.freqs[(a - 1) * d.nb + b] - d.freqs[a * d.nb + b]).abs() < 0.01);
                }
            }
        }
    }

    /// The same numbers as the web version gives (js/modes.js).
    #[test]
    fn matches_the_web_version() {
        let d = example();
        let j = angular_momentum(&d);
        let jav = average_degenerate(&d, &j);
        let mut n = 0;
        for line in include_str!("../assets/test/reference.txt").lines() {
            let v: Vec<f64> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
            let (iq, ib) = (v[0] as usize, v[1] as usize);
            let m = iq * d.nb + ib;
            let p = mode_pattern(&d, iq, &eigenvector(&d, iq, ib, None), [2, 1, 1], false);
            let a = v[9] as usize;
            let mut mine = vec![d.freqs[m]];
            mine.extend(j[m]);
            mine.extend(jav[m]);
            mine.push(a as f64);
            mine.extend(p.pos[a]);
            // |U|² and l are independent of the global phase
            mine.push(norm(p.re[a]).powi(2) + norm(p.im[a]).powi(2));
            mine.extend(p.polarization(a).1);
            for (x, y) in mine.iter().zip(&v[2..]) {
                assert!((x - y).abs() < 2e-4, "mode {iq},{ib}: {x} != {y}\n{mine:?}\n{v:?}");
            }
            n += 1;
        }
        assert!(n > 50);
    }

    #[test]
    fn mixing_two_linear_modes_gives_circular_ones() {
        let mut d = example();
        (d.nat, d.nb, d.nq) = (1, 2, 1);
        d.eig = vec![1., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0.];
        for (phi, want) in [(90.0, 1.0), (-90.0, -1.0), (0.0, 0.0)] {
            let j = eig_j(&eigenvector(&d, 0, 0, Some(Mix { b2: 1, theta: 45.0, phi })));
            assert!((j[2] - want).abs() < 1e-12 && j[0] == 0.0 && j[1] == 0.0);
        }
    }

    #[test]
    fn yaml_round_trip() {
        let d = example();
        let (nq, nb) = (3, 4);
        let mut s = String::from("nqpoint: 3\nsegment_nqpoint:\n- 3\nlabels:\n- [ '$\\Gamma$', 'M' ]\nlattice:\n");
        for l in d.lattice {
            s += &format!("- [ {:.9}, {:.9}, {:.9} ] # a\n", l[0], l[1], l[2]);
        }
        s += "points:\n";
        for a in 0..d.nat {
            s += &format!("- symbol: {} # {a}\n  coordinates: [ {}, {}, {} ]\n  mass: {}\n",
                d.symbols[a], d.frac[3 * a], d.frac[3 * a + 1], d.frac[3 * a + 2], d.masses[a]);
        }
        s += "\nphonon:\n";
        for q in 0..nq {
            s += &format!("- q-position: [ {}, {}, {} ]\n  distance: {}\n  band:\n", d.q[3 * q], d.q[3 * q + 1], d.q[3 * q + 2], d.dist[q]);
            for b in 0..nb {
                s += &format!("  - # {}\n    frequency: {}\n    eigenvector:\n", b + 1, d.freqs[q * d.nb + b]);
                for a in 0..d.nat {
                    s += &format!("    - # atom {}\n", a + 1);
                    for c in 0..3 {
                        let e = &row(&d, q, b)[6 * a + 2 * c..];
                        s += &format!("      - [ {:.14}, {:.14} ]\n", e[0], e[1]);
                    }
                }
            }
        }
        let y = data::parse_yaml(&s, |_| ()).unwrap();
        assert_eq!((y.nat, y.nb, y.nq), (30, nb, nq));
        assert_eq!(y.labels, vec![["Γ".to_string(), "M".to_string()]]);
        for q in 0..nq {
            for b in 0..nb {
                assert!((y.freqs[q * nb + b] - d.freqs[q * d.nb + b]).abs() < 1e-9);
                assert!(row(&y, q, b).iter().zip(row(&d, q, b)).all(|(x, y)| (x - y).abs() < 1e-6));
            }
        }
        assert!(data::parse_yaml(&s.replace("      - [", "      # ["), |_| ()).is_err());
        assert!(data::parse_yaml("lattice:\n", |_| ()).is_err());
        assert!(data::parse_npz(b"garbage").is_err());
    }
}
