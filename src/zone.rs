//! The Brillouin zone and the speed of the waves: wave vector, wavelength, phase and group velocity.
use crate::{data::Dataset, force::ForceConstants, physics};
use glam::DVec3;

/// 1 THz·Å in km/s.
const KM_S: f64 = 0.1;

pub struct Zone {
    /// Reciprocal lattice vectors with a_i·b_j = δ_ij (without 2π), 1/Å.
    pub b: [DVec3; 3],
    pub faces: Vec<Vec<DVec3>>,
    pub radius: f64,
    /// Short reciprocal lattice vectors.
    near: Vec<DVec3>,
}

impl Zone {
    pub fn new(lattice: &[[f64; 3]; 3]) -> Self {
        let a = lattice.map(DVec3::from_array);
        let volume = a[0].dot(a[1].cross(a[2]));
        let b = [a[1].cross(a[2]), a[2].cross(a[0]), a[0].cross(a[1])].map(|v| v / volume);
        // the same lattice with short vectors, so that a few multiples are enough
        let mut s = b;
        for _ in 0..50 {
            let mut changed = false;
            for (i, j) in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)] {
                let n = (s[i].dot(s[j]) / s[j].length_squared()).round();
                // half a vector is not worth a step: it could go back and forth for ever
                if n != 0.0 && (s[i] - s[j] * n).length() < s[i].length() * (1.0 - 1e-9) {
                    s[i] -= s[j] * n;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut near = vec![];
        for i in -3..=3 {
            for j in -3..=3 {
                for k in -3..=3 {
                    if (i, j, k) != (0, 0, 0) {
                        near.push(s[0] * i as f64 + s[1] * j as f64 + s[2] * k as f64);
                    }
                }
            }
        }
        let faces = faces(&near);
        let radius = faces.iter().flatten().map(|v| v.length()).fold(1e-9, f64::max);
        Self { b, faces, radius, near }
    }

    /// The lattice vectors: k·a_i are the fractional coordinates of k.
    pub fn lattice(&self) -> [DVec3; 3] {
        let b = &self.b;
        let volume = b[0].dot(b[1].cross(b[2]));
        [b[1].cross(b[2]), b[2].cross(b[0]), b[0].cross(b[1])].map(|v| v / volume)
    }

    /// Cartesian wave vector (1/Å, without 2π) of fractional coordinates.
    pub fn cartesian(&self, q: &[f64]) -> DVec3 {
        self.b[0] * q[0] + self.b[1] * q[1] + self.b[2] * q[2]
    }

    /// The shortest equivalent wave vector, inside the first zone.
    pub fn fold(&self, mut k: DVec3) -> DVec3 {
        for _ in 0..50 {
            let best = self.near.iter().map(|g| k - *g).min_by(|a, b| a.length().total_cmp(&b.length()));
            match best {
                Some(b) if b.length() < k.length() - 1e-6 * self.radius => k = b,
                _ => break,
            }
        }
        k
    }
}

/// The region nearer to the origin than to any other lattice point: every face is a large square in
/// the plane half-way to a lattice point, cut by all the other planes.
fn faces(near: &[DVec3]) -> Vec<Vec<DVec3>> {
    let size = near.iter().map(|g| g.length()).fold(0.0, f64::max);
    let mut out = vec![];
    for g in near {
        let n = g.normalize();
        let (u, v) = n.any_orthonormal_pair();
        let mut face: Vec<DVec3> = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)].map(|(x, y)| *g * 0.5 + (u * x + v * y) * size).to_vec();
        for h in near.iter().filter(|h| *h != g) {
            let side = |p: DVec3| p.dot(*h) / h.length() - 0.5 * h.length();
            let mut cut = Vec::with_capacity(face.len() + 1);
            for i in 0..face.len() {
                let (p, q) = (face[i], face[(i + 1) % face.len()]);
                let (sp, sq) = (side(p), side(q));
                if sp <= 1e-10 {
                    cut.push(p);
                }
                if (sp < -1e-10 && sq > 1e-10) || (sp > 1e-10 && sq < -1e-10) {
                    cut.push(p + (q - p) * (sp / (sp - sq)));
                }
            }
            face = cut;
            if face.len() < 3 {
                break;
            }
        }
        face.dedup_by(|a, b| a.distance(*b) < 1e-7 * size);
        let area: DVec3 = (1..face.len().max(2) - 1).map(|i| (face[i] - face[0]).cross(face[i + 1] - face[0]) * 0.5).sum();
        if area.length() > 1e-6 * size * size {
            out.push(face);
        }
    }
    out
}

/// One mode as a travelling wave.
pub struct Wave {
    /// Shortest equivalent wave vector (1/Å, without 2π): the direction in which the crests move.
    pub k: DVec3,
    /// The wave vector in the file lies outside the first zone.
    pub folded: bool,
    /// Å; None at Γ.
    pub wavelength: Option<f64>,
    /// km/s; None at Γ and for imaginary modes.
    pub phase: Option<f64>,
    pub group: Option<Group>,
    /// The whole group velocity, from the force constants.
    pub flow: Option<Flow>,
    /// Force constants are loaded.
    pub forces: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Flow {
    /// km/s, in the Cartesian axes of the file.
    pub v: DVec3,
    /// Average of so many degenerate modes.
    pub modes: usize,
}

impl Wave {
    /// Adds what the force constants know.
    pub fn with_forces(mut self, d: &Dataset, fc: &ForceConstants, iq: usize, ib: usize) -> Self {
        self.forces = true;
        let Some(g) = self.group else { return self };
        let a = d.lattice.map(DVec3::from_array);
        let f = &d.freqs[iq * d.nb..][..d.nb];
        let mode = (0..d.nb).filter(|b| (f[*b], *b) < (f[ib], ib)).count();
        let q = [0, 1, 2].map(|i| d.q[3 * iq + i]);
        self.flow = fc.slopes(q, (mode, f[ib]), a.map(|a| g.along.dot(a)), g.speed / KM_S).map(|(s, modes)| Flow {
            v: (a[0] * s[0] + a[1] * s[1] + a[2] * s[2]) * KM_S,
            modes,
        });
        self
    }
}

/// Group velocity: the component along the path, the only one a dispersion curve contains.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    /// km/s, positive towards the end of the segment.
    pub speed: f64,
    /// Direction of the path, towards the end of the segment.
    pub along: DVec3,
    /// The mode hardly changes to the neighbouring q-points.
    pub sure: bool,
}

/// (segment, its first q-point, number of q-points)
pub fn segment(d: &Dataset, iq: usize) -> (usize, usize, usize) {
    let mut a = 0;
    for (s, n) in d.seg_n.iter().enumerate() {
        if iq < a + n {
            return (s, a, *n);
        }
        a += n;
    }
    (0, 0, d.nq)
}

pub fn wave(d: &Dataset, z: &Zone, iq: usize, ib: usize) -> Wave {
    let q = z.cartesian(&d.q[3 * iq..][..3]);
    let k = z.fold(q);
    let f = d.freqs[iq * d.nb + ib];
    let wavelength = (k.length() > 1e-6 * z.radius).then(|| 1.0 / k.length());
    let stable = f > -1.0 / 33.35641;
    Wave {
        k,
        folded: q.distance(k) > 1e-6 * z.radius,
        wavelength,
        phase: wavelength.filter(|_| stable).map(|l| f.max(0.0) * l * KM_S),
        group: if stable { group(d, z, iq, ib) } else { None },
        flow: None,
        forces: false,
    }
}

/// The slope df/dq of the mode. Where branches cross, the numbering in the file may change from one
/// mode to another, so the mode is followed by its eigenvector.
fn group(d: &Dataset, z: &Zone, iq: usize, ib: usize) -> Option<Group> {
    let (_, first, n) = segment(d, iq);
    let at = |i: usize| z.cartesian(&d.q[3 * i..][..3]);
    // the acoustic modes start from exactly zero; small errors of the calculation would spoil the speed of sound
    let f = |i: usize, b: usize| if acoustic(d, i).contains(&b) { 0.0 } else { d.freqs[i * d.nb + b] };
    let left = iq > first;
    let right = iq + 1 < first + n;
    let (i0, i1) = (if left { iq - 1 } else { iq }, if right { iq + 1 } else { iq });
    let along = (at(i1) - at(i0)).try_normalize()?;
    // f(q) = f(-q): where q and -q are equivalent, the slope of a single mode is zero
    if z.fold(at(iq) * 2.0).length() < 1e-6 * z.radius && same_mode(d, iq, ib).len() == 1 {
        return Some(Group { speed: 0.0, along, sure: true });
    }
    let step = |a: usize, b: usize| at(a).distance(at(b)).max(1e-12);
    let (slope, sure) = if left && right {
        let ((l, s0), (r, s1)) = (follow(d, iq, ib, i0), follow(d, iq, ib, i1));
        let (h0, h1) = (step(i0, iq), step(iq, i1));
        let (d0, d1) = ((f(iq, ib) - f(i0, l)) / h0, (f(i1, r) - f(iq, ib)) / h1);
        ((d0 * h1 + d1 * h0) / (h0 + h1), s0 && s1)
    } else {
        // end of a segment: a parabola through three points
        let sign = if right { 1.0 } else { -1.0 };
        let next = if right { i1 } else { i0 };
        let (m, s0) = follow(d, iq, ib, next);
        let h0 = step(iq, next);
        let d0 = (f(next, m) - f(iq, ib)) / h0;
        if n < 3 {
            (sign * d0, s0)
        } else {
            let third = if right { iq + 2 } else { iq - 2 };
            let (m2, s1) = follow(d, next, m, third);
            let h1 = step(next, third);
            let d1 = (f(third, m2) - f(next, m)) / h1;
            (sign * (d0 + (d0 - d1) * h0 / (h0 + h1)), s0 && s1)
        }
    };
    Some(Group { speed: slope * KM_S, along, sure })
}

/// The modes degenerate with (iq, ib). The acoustic modes at Γ belong together also if the calculation
/// has split them a little.
fn same_mode(d: &Dataset, iq: usize, ib: usize) -> Vec<usize> {
    let set = acoustic(d, iq);
    if set.contains(&ib) { set } else { physics::degenerate(d, iq, ib) }
}

/// The three acoustic modes, if the q-point is Γ.
fn acoustic(d: &Dataset, iq: usize) -> Vec<usize> {
    if d.q[3 * iq..][..3].iter().any(|x| x.abs() > 1e-6) {
        return vec![];
    }
    let set: Vec<usize> = (0..d.nb).filter(|b| d.freqs[iq * d.nb + b].abs() < 0.05).collect();
    if set.len() == 3 { set } else { vec![] }
}

/// The branch at the q-point `to` that continues the mode (iq, ib), by the overlap of the eigenvectors
/// with the whole degenerate set; and whether it is clear.
fn follow(d: &Dataset, iq: usize, ib: usize, to: usize) -> (usize, bool) {
    let set = same_mode(d, iq, ib);
    let mut w: Vec<(f64, usize)> = (0..d.nb).map(|b| (set.iter().map(|s| physics::overlap(d, (iq, *s), (to, b))).sum(), b)).collect();
    w.sort_by(|a, b| b.0.total_cmp(&a.0));
    w.truncate(set.len());
    let least = w.iter().map(|x| x.0).fold(1.0, f64::min);
    let sure = least > 0.8; // below: two branches that repel each other exchange their character
    let mut next: Vec<usize> = w.iter().map(|x| x.1).collect();
    if least < 0.5 || next.contains(&ib) {
        return (ib, sure);
    }
    next.sort_by(|a, b| d.freqs[to * d.nb + a].total_cmp(&d.freqs[to * d.nb + b]));
    (next[set.iter().position(|s| *s == ib).unwrap_or(0)], sure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn volume(z: &Zone) -> f64 {
        let part = |f: &Vec<DVec3>| (1..f.len() - 1).map(|i| f[0].dot(f[i].cross(f[i + 1])).abs() / 6.0).sum::<f64>();
        z.faces.iter().map(part).sum()
    }

    #[test]
    fn shapes_of_the_zone() {
        let s = 3f64.sqrt() / 2.0;
        let cases = [
            ("cubic", [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], 6, 8),
            ("fcc", [[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 0.0]], 14, 24),
            ("bcc", [[-2.0, 2.0, 2.0], [2.0, -2.0, 2.0], [2.0, 2.0, -2.0]], 12, 14),
            ("hexagonal", [[3.0, 0.0, 0.0], [-1.5, 3.0 * s, 0.0], [0.0, 0.0, 5.0]], 8, 12),
            ("orthorhombic", [[7.9, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 8.6]], 6, 8),
            ("cubic, skewed vectors", [[3.0, 0.0, 0.0], [9.0, 3.0, 0.0], [-6.0, 12.0, 3.0]], 6, 8),
            ("left-handed", [[0.0, 3.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 3.0]], 6, 8),
            ("triclinic", [[4.0, 0.0, 0.0], [1.1, 5.0, 0.0], [0.7, 1.3, 6.0]], 14, 24),
        ];
        for (name, l, faces, corners) in cases {
            let z = Zone::new(&l);
            let mut c: Vec<DVec3> = vec![];
            for v in z.faces.iter().flatten() {
                if c.iter().all(|w| w.distance(*v) > 1e-6) {
                    c.push(*v);
                }
            }
            assert_eq!((z.faces.len(), c.len()), (faces, corners), "{name}");
            // as large as the cell of the reciprocal lattice
            let cell = z.b[0].dot(z.b[1].cross(z.b[2])).abs();
            assert!((volume(&z) / cell - 1.0).abs() < 1e-9, "{name}");
            for (i, a) in l.iter().enumerate() {
                for (j, b) in z.b.iter().enumerate() {
                    assert!((DVec3::from_array(*a).dot(*b) - (i == j) as i32 as f64).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn folding_into_the_first_zone() {
        let z = Zone::new(&[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]);
        let close = |q: [f64; 3], r: [f64; 3]| assert!(z.fold(z.cartesian(&q)).distance(z.cartesian(&r)) < 1e-9, "{q:?}");
        close([0.9, 0.0, 0.0], [-0.1, 0.0, 0.0]);
        close([0.5, 0.5, 0.0], [0.5, 0.5, 0.0]); // on the surface: stays
        close([7.2, -3.1, 1.0], [0.2, -0.1, 0.0]);
    }

    /// Two modes along x, with the frequencies 5 sin(πq) and 3 - 2q, that cross; the
    /// branches are numbered by frequency, as in band.yaml.
    fn chains() -> (Dataset, impl Fn(f64) -> [(f64, f64); 2]) {
        let exact = |q: f64| [(5.0 * (PI * q).sin(), 5.0 * PI * (PI * q).cos()), (3.0 - 2.0 * q, -2.0)];
        let n = 51;
        let mut d = crate::data::parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap();
        d.lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        (d.nat, d.nb, d.nq) = (1, 2, n);
        (d.seg_n, d.labels) = (vec![n], vec![["Γ".into(), "X".into()]]);
        (d.q, d.freqs, d.eig) = (vec![], vec![], vec![]);
        for i in 0..n {
            let q = 0.5 * i as f64 / (n - 1) as f64;
            d.q.extend([q, 0.0, 0.0]);
            let [a, b] = exact(q).map(|e| e.0);
            d.freqs.extend([a.min(b), a.max(b)]);
            let (x, y) = ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
            d.eig.extend(if a < b { [x, y].concat() } else { [y, x].concat() });
        }
        (d, exact)
    }

    #[test]
    fn velocities_of_known_waves() {
        let (d, exact) = chains();
        let z = Zone::new(&d.lattice);
        for iq in 0..d.nq {
            let q = d.q[3 * iq];
            for ib in 0..2 {
                if iq == 0 || iq + 1 == d.nq {
                    // q and -q are equivalent: a single mode stands still
                    let w = wave(&d, &z, iq, ib);
                    assert!(w.group.unwrap().speed == 0.0 && w.phase.is_none() == (iq == 0));
                    continue;
                }
                let (f, df) = exact(q).into_iter().min_by(|a, b| (a.0 - d.freqs[2 * iq + ib]).abs().total_cmp(&(b.0 - d.freqs[2 * iq + ib]).abs())).unwrap();
                let w = wave(&d, &z, iq, ib);
                let g = w.group.unwrap();
                // df/dq over 1/Å: a = 4 Å; 1 THz·Å = 0.1 km/s
                assert!(g.sure && (g.speed - 0.4 * df).abs() < 0.02, "q {q} branch {ib}: {} {}", g.speed, 0.4 * df);
                assert!((g.along - DVec3::X).length() < 1e-9);
                assert!((w.phase.unwrap() - 0.1 * f * 4.0 / q).abs() < 1e-9 && (w.wavelength.unwrap() - 4.0 / q).abs() < 1e-9);
            }
        }
    }

    /// Three acoustic modes, slightly split at Γ as in real calculations: the speeds of sound.
    #[test]
    fn speed_of_sound_at_gamma() {
        let (mut d, _) = chains();
        (d.nb, d.freqs, d.eig) = (3, vec![], vec![]);
        for i in 0..d.nq {
            let q = d.q[3 * i];
            let noise = if i == 0 { [-0.01, 0.0, 0.008] } else { [0.0; 3] };
            for c in 0..3 {
                d.freqs.push([3.0, 4.0, 8.0][c] * (PI * q).sin() / PI + noise[c]);
                d.eig.extend((0..6).map(|k| (k == 2 * c) as i32 as f32));
            }
        }
        let z = Zone::new(&d.lattice);
        for (b, v) in [1.2, 1.6, 3.2].into_iter().enumerate() {
            let g = wave(&d, &z, 0, b).group.unwrap();
            assert!(g.sure && (g.speed - v).abs() < 0.01, "{} {v}", g.speed);
        }
    }

    #[test]
    fn imaginary_modes_do_not_travel() {
        let (mut d, _) = chains();
        d.freqs[20] = -2.0;
        let w = wave(&d, &Zone::new(&d.lattice), 10, 0);
        assert!(w.phase.is_none() && w.group.is_none() && w.wavelength.is_some());
    }
}
