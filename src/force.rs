//! Force constants of phonopy (phonopy_params.yaml) and the phonons calculated from them.
use crate::data::{nums, Dataset};
use crate::weyl::{Model, C};
use glam::DVec3;
use nalgebra::DMatrix;
use std::f64::consts::TAU;

/// sqrt(eV / Å² / u) in THz.
const THZ: f64 = 15.633302;

pub struct ForceConstants {
    pub lattice: [[f64; 3]; 3],
    pub symbols: Vec<String>,
    pub frac: Vec<f64>,
    pub masses: Vec<f64>,
    /// The file has Born charges; the LO-TO splitting is not included here.
    pub born: bool,
    factor: f64,
    /// Atoms i, j of the primitive cell, vector from i to (an image of) j, mass-weighted block.
    terms: Vec<(usize, usize, DVec3, [[f64; 3]; 3])>,
}

#[derive(Default)]
struct Cell {
    lattice: Vec<DVec3>,
    symbols: Vec<String>,
    frac: Vec<DVec3>,
    masses: Vec<f64>,
}

impl Cell {
    fn position(&self, f: DVec3) -> DVec3 {
        self.lattice[0] * f.x + self.lattice[1] * f.y + self.lattice[2] * f.z
    }
}

fn read_cell(text: &str) -> Option<Cell> {
    let mut c = Cell::default();
    for l in text.lines() {
        let t = l.split('#').next().unwrap_or("").trim();
        let v = || {
            let n: Vec<f64> = nums(t).take(3).collect();
            (n.len() == 3).then(|| DVec3::new(n[0], n[1], n[2]))
        };
        if t.starts_with("- [") && c.lattice.len() < 3 {
            c.lattice.push(v()?);
        } else if let Some(s) = t.strip_prefix("- symbol:") {
            c.symbols.push(s.trim().to_string());
        } else if t.starts_with("coordinates:") {
            c.frac.push(v()?);
        } else if t.starts_with("mass:") {
            c.masses.extend(nums(t).take(1));
        }
    }
    let n = c.symbols.len();
    (c.lattice.len() == 3 && n > 0 && c.frac.len() == n && c.masses.len() == n).then_some(c)
}

/// The text of a top-level section, without its name.
fn section<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let key = format!("\n{name}:");
    let start = text.find(&key)? + key.len();
    let rest = &text[start..];
    // the next line that starts with a letter begins another section
    let end = rest.match_indices('\n').map(|m| m.0).find(|i| rest.as_bytes().get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()));
    Some(&rest[..end.unwrap_or(rest.len())])
}

impl ForceConstants {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read the file: {e}"))?;
        Self::parse(&String::from_utf8_lossy(&bytes))
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.replace("\r\n", "\n");
        let cells = section(&text, "primitive_cell").and_then(read_cell).zip(section(&text, "supercell").and_then(read_cell));
        let (prim, sup) = cells.ok_or("this is not a phonopy_params.yaml (primitive cell or supercell is missing)")?;
        let fc = section(&text, "force_constants").ok_or("the file has no force constants. Save it in phonopy with:  phonopy-load --include-fc   or   phonon.save(settings={'force_constants': True})")?;
        let (np, ns) = (prim.symbols.len(), sup.symbols.len());
        let shape: Vec<usize> = fc.lines().find(|l| l.trim_start().starts_with("shape:")).map(|l| nums(l).map(|x| x as usize).collect()).unwrap_or_default();
        let compact = shape == [np, ns] && np != ns;
        if !compact && shape != [ns, ns] {
            return Err(format!("unexpected size of the force constants: {shape:?}, atoms: {np} and {ns}"));
        }
        let values: Vec<f64> = fc.lines().map(str::trim_start).filter(|l| l.starts_with("- [") || l.starts_with("- - [")).flat_map(nums).collect();
        if values.len() != 9 * shape[0] * ns {
            return Err(format!("the force constants are incomplete: {} numbers", values.len()));
        }

        let inverse = |c: &Cell| {
            let [a, b, d] = [c.lattice[0], c.lattice[1], c.lattice[2]];
            let v = a.dot(b.cross(d));
            [b.cross(d) / v, d.cross(a) / v, a.cross(b) / v]
        };
        let to_prim = inverse(&prim);
        let same_site = |r: DVec3| {
            let f = to_prim.map(|b| r.dot(b));
            let d = f.map(|x| x - x.round());
            (prim.lattice[0] * d[0] + prim.lattice[1] * d[1] + prim.lattice[2] * d[2]).length()
        };
        let pos_p: Vec<DVec3> = prim.frac.iter().map(|f| prim.position(*f)).collect();
        let pos_s: Vec<DVec3> = sup.frac.iter().map(|f| sup.position(*f)).collect();
        let site = |s: usize| {
            let far = |p: &usize| same_site(pos_s[s] - pos_p[*p]);
            let best = (0..np).filter(|p| prim.symbols[*p] == sup.symbols[s]).min_by(|a, b| far(a).total_cmp(&far(b)))?;
            (far(&best) < 0.05).then_some(best)
        };
        let sites = (0..ns).map(site).collect::<Option<Vec<_>>>().ok_or("the supercell does not fit the primitive cell")?;

        let images: Vec<DVec3> = (0..125).map(|k| sup.lattice[0] * (k / 25 - 2) as f64 + sup.lattice[1] * (k / 5 % 5 - 2) as f64 + sup.lattice[2] * (k % 5 - 2) as f64).collect();
        let to_sup = inverse(&sup);
        let mut terms = vec![];
        for i in 0..np {
            let home = sites.iter().position(|s| *s == i).ok_or("an atom of the primitive cell is missing in the supercell")?;
            let line = if compact { i } else { home };
            for s in 0..ns {
                let j = sites[s];
                let mut r = pos_s[s] - pos_s[home];
                let n = to_sup.map(|b| r.dot(b).round());
                r -= sup.lattice[0] * n[0] + sup.lattice[1] * n[1] + sup.lattice[2] * n[2];
                // the nearest image; several at the same distance share the force
                let shortest = images.iter().map(|t| (r + *t).length()).fold(f64::MAX, f64::min);
                let near: Vec<DVec3> = images.iter().map(|t| r + *t).filter(|v| v.length() < shortest + 1e-4).collect();
                let w = 1.0 / (near.len() as f64 * (prim.masses[i] * prim.masses[j]).sqrt());
                let v = &values[9 * (line * ns + s)..][..9];
                let block = [0, 1, 2].map(|a| [0, 1, 2].map(|b| v[3 * a + b] * w));
                terms.extend(near.into_iter().map(|r| (i, j, r, block)));
            }
        }
        let terms = upper(terms);
        let factor = text.lines().find_map(|l| l.trim().strip_prefix("frequency_unit_conversion_factor:")?.trim().parse().ok()).unwrap_or(THZ);
        Ok(Self {
            lattice: [0, 1, 2].map(|k| prim.lattice[k].to_array()),
            symbols: prim.symbols,
            frac: prim.frac.iter().flat_map(|f| f.to_array()).collect(),
            masses: prim.masses,
            born: text.contains("\nborn_effective_charge"),
            factor,
            terms,
        })
    }

    /// The phonons at the q-points of another dispersion (fractional coordinates of the same cell).
    pub fn dispersion(&self, like: &Dataset) -> Dataset {
        self.along(like.q.clone(), like.dist.clone(), like.seg_n.clone(), like.labels.clone())
    }

    pub fn along(&self, q: Vec<f64>, dist: Vec<f64>, seg_n: Vec<usize>, labels: Vec<[String; 2]>) -> Dataset {
        let zone = crate::zone::Zone::new(&self.lattice);
        let points: Vec<DVec3> = q.chunks_exact(3).map(|q| zone.cartesian(q)).collect();
        let modes = crate::weyl::parallel(&points, &Default::default(), |k| vec![self.modes(*k)]).unwrap_or_default();
        let (freqs, eig): (Vec<_>, Vec<_>) = modes.into_iter().unzip();
        Dataset {
            lattice: self.lattice,
            symbols: self.symbols.clone(),
            frac: self.frac.clone(),
            masses: self.masses.clone(),
            dist,
            freqs: freqs.concat(),
            eig: eig.concat(),
            nq: points.len(),
            nb: 3 * self.symbols.len(),
            nat: self.symbols.len(),
            q,
            seg_n,
            labels,
        }
    }

    /// Use other vectors of the same lattice. The atoms and the forces stay where they are.
    pub fn describe_by(&mut self, lattice: [[f64; 3]; 3]) {
        let old = self.lattice.map(DVec3::from_array);
        let b = crate::zone::Zone::new(&lattice).b;
        self.frac = self.frac.chunks_exact(3).flat_map(|f| {
            let r = old[0] * f[0] + old[1] * f[1] + old[2] * f[2];
            b.map(|b| r.dot(b))
        }).collect();
        self.lattice = lattice;
    }

    /// Frequencies (THz) and eigenvectors (re, im) at one wave vector, in order of frequency.
    pub fn modes(&self, k: DVec3) -> (Vec<f64>, Vec<f32>) {
        let (e, v) = crate::weyl::eigen(self.h(k));
        let phase = |z: &C| [z.re as f32, z.im as f32];
        (e.iter().map(|x| self.frequency(*x)).collect(), v.iter().flat_map(phase).collect())
    }

    /// Slope of a branch in all directions: df/dq along the three reciprocal lattice vectors (THz), which
    /// does not depend on the orientation of the crystal, and the number of modes it is the average of.
    /// `mode`: place in the order of frequency; `path`: direction in fractional coordinates; `slope`: df/dq along it
    /// for a step of that length. Of degenerate modes, the one that continues along the path with this slope.
    pub fn slopes(&self, q: [f64; 3], (mode, freq): (usize, f64), path: [f64; 3], slope: f64) -> Option<([f64; 3], usize)> {
        let b = crate::zone::Zone::new(&self.lattice).b;
        let place = |q: [f64; 3]| b[0] * q[0] + b[1] * q[1] + b[2] * q[2];
        let (h, dh) = self.both(place(q));
        let (e, v) = crate::weyl::eigen(h);
        let f = self.frequency(e[mode]);
        // too slow to divide by it, or another mode than in the file (LO-TO splitting)
        if f < 0.01 || (f - freq).abs() > 0.05 {
            return None;
        }
        let set: Vec<usize> = (0..e.len()).filter(|i| (self.frequency(e[*i]) - f).abs() < 1e-5).collect();
        let v = v.select_columns(set.iter());
        let part = dh.map(|m| v.adjoint() * m * &v * C::new(self.factor * self.factor / (2.0 * f), 0.0));
        let along = |u: DVec3| &part[0] * C::new(u.x, 0.0) + &part[1] * C::new(u.y, 0.0) + &part[2] * C::new(u.z, 0.0);
        let (s, w) = crate::weyl::eigen(along(place(path)));
        let best = s.iter().copied().min_by(|a, b| (a - slope).abs().total_cmp(&(b - slope).abs()))?;
        // those that stay together along the path cannot be told apart: the average does not depend on the choice
        let same: Vec<usize> = (0..s.len()).filter(|i| (s[*i] - best).abs() < 0.02 * place(path).length()).collect();
        let w = w.select_columns(same.iter());
        Some((b.map(|b| (w.adjoint() * along(b) * &w).trace().re / same.len() as f64), same.len()))
    }
}

/// Only the blocks with i <= j, made symmetric: the force of i on j equals that of j on i.
fn upper(terms: Vec<(usize, usize, DVec3, [[f64; 3]; 3])>) -> Vec<(usize, usize, DVec3, [[f64; 3]; 3])> {
    let mut sum: std::collections::BTreeMap<(usize, usize, [i64; 3]), (DVec3, [[f64; 3]; 3])> = Default::default();
    for (i, j, r, f) in terms {
        let turned = [0, 1, 2].map(|a| [0, 1, 2].map(|b| f[b][a]));
        for (i, j, r, f) in [(i, j, r, f), (j, i, -r, turned)] {
            if i <= j {
                let key = (i, j, r.to_array().map(|x| (x * 1e3).round() as i64));
                let (_, s) = sum.entry(key).or_insert((r, [[0.0; 3]; 3]));
                (0..9).for_each(|k| s[k / 3][k % 3] += 0.5 * f[k / 3][k % 3]);
            }
        }
    }
    sum.into_iter().map(|((i, j, _), (r, f))| (i, j, r, f)).collect()
}

/// Fill the lower half of a Hermitian matrix.
fn mirror(m: &mut DMatrix<C>) {
    for j in 0..m.ncols() {
        m[(j, j)].im = 0.0;
        for i in 0..j {
            m[(j, i)] = m[(i, j)].conj();
        }
    }
}

impl Model for ForceConstants {
    fn size(&self) -> usize {
        3 * self.symbols.len()
    }

    fn h(&self, k: DVec3) -> DMatrix<C> {
        let n = self.size();
        let mut m = DMatrix::<C>::zeros(n, n);
        let out = m.as_mut_slice();
        for (i, j, r, f) in &self.terms {
            let (s, c) = (TAU * k.dot(*r)).sin_cos();
            for b in 0..3 {
                let column = &mut out[n * (3 * j + b) + 3 * i..][..3];
                for a in 0..3 {
                    column[a] += C::new(c * f[a][b], s * f[a][b]);
                }
            }
        }
        mirror(&mut m);
        m
    }

    fn dh(&self, k: DVec3) -> [DMatrix<C>; 3] {
        self.both(k).1
    }

    fn both(&self, k: DVec3) -> (DMatrix<C>, [DMatrix<C>; 3]) {
        let n = self.size();
        let mut m = [0; 4].map(|_| DMatrix::<C>::zeros(n, n));
        let [h, x, y, z] = &mut m;
        let (h, x, y, z) = (h.as_mut_slice(), x.as_mut_slice(), y.as_mut_slice(), z.as_mut_slice());
        for (i, j, r, f) in &self.terms {
            let (s, c) = (TAU * k.dot(*r)).sin_cos();
            let g = *r * TAU;
            for b in 0..3 {
                let at = n * (3 * j + b) + 3 * i;
                for a in 0..3 {
                    let v = C::new(c * f[a][b], s * f[a][b]);
                    let turned = C::new(-v.im, v.re);
                    h[at + a] += v;
                    x[at + a] += turned * g.x;
                    y[at + a] += turned * g.y;
                    z[at + a] += turned * g.z;
                }
            }
        }
        m.iter_mut().for_each(mirror);
        let [h, x, y, z] = m;
        (h, [x, y, z])
    }

    fn frequency(&self, e: f64) -> f64 {
        e.signum() * e.abs().sqrt() * self.factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One atom in a cubic cell (a = 2 Å) with springs to its six neighbours:
    /// ω² = 2 K/m Σ (1 - cos 2πq), the same for all three directions of motion.
    #[test]
    fn springs_between_neighbours() {
        let (k, m, a) = (1.5, 4.0, 2.0);
        let cell = |n: usize| {
            let mut s = format!("  lattice:\n  - [ {0}, 0.0, 0.0 ] # a\n  - [ 0.0, {0}, 0.0 ] # b\n  - [ 0.0, 0.0, {0} ] # c\n  points:\n", a * n as f64);
            for i in 0..n * n * n {
                let f = [i % n, i / n % n, i / n / n].map(|x| x as f64 / n as f64);
                s += &format!("  - symbol: Cu # {}\n    coordinates: [ {}, {}, {} ]\n    mass: {m}\n", i + 1, f[0], f[1], f[2]);
            }
            s
        };
        let mut text = format!("phonopy:\n  frequency_unit_conversion_factor: 1.0\n\nprimitive_cell:\n{}\nsupercell:\n{}\nforce_constants:\n  format: \"compact\"\n  shape: [ 1, 27 ]\n  elements:\n", cell(1), cell(3));
        for i in 0..27 {
            let f = [i % 3, i / 3 % 3, i / 9];
            let steps = f.iter().filter(|x| **x != 0).count();
            let v = [6.0 * k, -k, 0.0, 0.0][steps];
            text += &format!("  - # (1, {})\n    - [ {v}, 0, 0 ]\n    - [ 0, {v}, 0 ]\n    - [ 0, 0, {v} ]\n", i + 1);
        }
        let fc = ForceConstants::parse(&text).unwrap();
        for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.13, 0.2, 0.31]] {
            let (f, _) = fc.modes(DVec3::from_array(q) / a);
            let w: f64 = (2.0 * k / m * q.iter().map(|q| 1.0 - (TAU * q).cos()).sum::<f64>()).sqrt();
            assert!(f.iter().all(|f| (f - w).abs() < 1e-6), "{q:?} {f:?} {w}");
        }
        // the slopes agree with differences
        let p = DVec3::new(0.06, 0.1, 0.15);
        for (x, u) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
            let d = (fc.h(p + u * 1e-5) - fc.h(p - u * 1e-5)) * C::new(5e4, 0.0);
            assert!((d - &fc.dh(p)[x]).norm() < 1e-6);
        }
        // the whole slope: f = sqrt(2 K/m Σ (1 - cos 2πq)), three modes that stay together
        let (q, path) = ([0.13, 0.2, 0.31], [0.3, -0.1, 0.2]);
        let f = (2.0 * k / m * q.iter().map(|q| 1.0 - (TAU * q).cos()).sum::<f64>()).sqrt();
        let want = q.map(|q| k / m * TAU * (TAU * q).sin() / f);
        let slope = (0..3).map(|i| want[i] * path[i]).sum();
        let (s, modes) = fc.slopes(q, (1, f), path, slope).unwrap();
        assert!(modes == 3 && (0..3).all(|i| (s[i] - want[i]).abs() < 1e-5), "{s:?} {want:?}");
        assert!(fc.slopes([0.0; 3], (0, 0.0), path, 0.0).is_none());
        assert!(ForceConstants::parse(&text[..text.find("force_constants").unwrap()]).is_err());
    }
}
