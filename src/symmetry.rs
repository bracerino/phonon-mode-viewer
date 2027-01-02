//! Γ-point modes: space group, irreducible representations, IR / Raman / hyper-Raman activity.
//! The irreps are derived from the operations of the crystal and then named by Mulliken's rules.
use crate::data::Dataset;
use crate::physics;
use moyo::base::{AngleTolerance, Cell, Lattice};
use moyo::data::Setting;
use moyo::MoyoDataset;
use nalgebra::{DMatrix, Matrix3, SymmetricEigen, Vector3};
use std::f64::consts::TAU;

type Int3 = [[i32; 3]; 3];

/// One irreducible representation (over the real numbers: E of a cyclic group is one irrep).
#[derive(Clone, Debug)]
pub struct Irrep {
    /// A1, B2g, E', T1u ...
    pub name: String,
    /// Character of every rotation of the group.
    chi: Vec<f64>,
    /// Directions of light polarization (Cartesian) that excite it; empty = not IR active.
    pub ir: Vec<&'static str>,
    /// Components of the Raman tensor that may differ from zero; empty = not Raman active.
    pub raman: Vec<&'static str>,
    pub hyper_raman: bool,
}

impl Irrep {
    pub fn silent(&self) -> bool {
        self.ir.is_empty() && self.raman.is_empty() && !self.hyper_raman
    }
}

/// Infrared active modes in a file with LO-TO splitting: polarized along the direction from which
/// q goes to zero (LO), across it (TO), both in one unsplit set, or neither.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Optical {
    Lo,
    To,
    Both,
    Mixed,
}

/// Does the file contain LO-TO splitting?
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Splitting {
    Yes,
    No,
    /// The path reaches Γ only from directions that do not tell.
    Unknown,
}

/// A set of degenerate modes at Γ.
#[derive(Debug)]
pub struct ModeSet {
    pub branches: Vec<usize>,
    pub freq: f64, // THz, mean
    /// (index of the irrep, how many times); more than one entry = accidental degeneracy.
    pub irreps: Vec<(usize, usize)>,
    pub acoustic: bool,
    /// Belongs to another q-point of the primitive cell: the file has a multiple cell.
    pub folded: bool,
    pub optical: Option<Optical>,
    /// LO modes: frequency of the TO mode with the same irrep and rank, THz.
    pub to_freq: Option<f64>,
}

pub struct GammaModes {
    pub iq: usize,
    /// Name of the point the path goes to from here.
    pub towards: String,
    /// For every irrep: the share of the direction of q inside its polarizations, 0 ... 1.
    along: Vec<f64>,
    pub number: i32,
    pub space_group: String,
    pub point_group: String,
    pub irreps: Vec<Irrep>,
    pub sets: Vec<ModeSet>,
    /// How many times every irrep occurs among all modes, and among the acoustic ones.
    pub total: Vec<usize>,
    pub acoustic: Vec<usize>,
}

/// First q-point that is Γ.
pub fn gamma(d: &Dataset) -> Option<usize> {
    (0..d.nq).find(|i| is_gamma(d, *i))
}

pub fn is_gamma(d: &Dataset, iq: usize) -> bool {
    d.q[3 * iq..][..3].iter().all(|q| (q - q.round()).abs() < 1e-6)
}

/// The Cartesian direction in which the path leaves (or reaches) the q-point, and the label there.
fn approach(d: &Dataset, iq: usize) -> Option<(Vector3<f64>, String)> {
    let mut start = 0;
    for (n, label) in d.seg_n.iter().zip(&d.labels) {
        if iq < start + n {
            let (next, name) = if iq + 1 < start + n { (iq + 1, &label[1]) } else if iq > start { (iq - 1, &label[0]) } else { return None };
            let dq = Vector3::from_fn(|k, _| d.q[3 * next + k] - d.q[3 * iq + k]);
            let lattice = Matrix3::from_fn(|i, j| d.lattice[i][j]);
            let v = lattice.try_inverse()? * dq; // rows of the lattice: q = B f with B = A^-1
            return (v.norm() > 1e-9).then(|| (v.normalize(), name.clone()));
        }
        start += n;
    }
    None
}

/// The modes at every Γ point of the path. With LO-TO splitting they differ.
pub fn analyse_all(d: &Dataset, tolerance: f64) -> Result<(Vec<GammaModes>, Splitting), String> {
    let points: Vec<usize> = (0..d.nq).filter(|i| is_gamma(d, *i)).collect();
    let sorted = |i: usize| {
        let mut f = d.freqs[i * d.nb..][..d.nb].to_vec();
        f.sort_by(f64::total_cmp);
        f
    };
    let first = points.first().map(|i| sorted(*i)).unwrap_or_default();
    let differ = points.iter().any(|i| sorted(*i).iter().zip(&first).any(|(a, b)| (a - b).abs() > physics::DEG_TOL));
    let all = |split| points.iter().map(|i| analyse(d, *i, tolerance, split)).collect::<Result<Vec<_>, _>>();
    let mut modes = all(true)?;
    pair(&mut modes);
    // a degenerate polar mode that is split at one Γ point (more than numerical errors do)
    let inside = modes.iter().any(|g| g.sets.iter().any(|s| {
        s.irreps.iter().any(|i| g.irreps[i.0].ir.len() > 1) && s.to_freq.is_some_and(|f| s.freq - f > 1.0 / 33.35641)
    }));
    if differ || inside {
        return Ok((modes, Splitting::Yes));
    }
    let n = modes.first().map_or(0, |g| g.irreps.len());
    let tells = (0..n).any(|i| {
        let any = |f: &dyn Fn(f64) -> bool| modes.iter().any(|g| f(g.along[i]));
        let polar = modes[0].irreps[i].ir.len();
        any(&|x| x > 0.999) && (polar > 1 || any(&|x| (0.0..1e-4).contains(&x)))
    });
    Ok((all(false)?, if tells { Splitting::No } else { Splitting::Unknown }))
}

/// Find the TO frequency of every LO mode. The n-th LO mode of an irrep belongs to the n-th TO mode:
/// every LO frequency lies between its TO frequency and the next one.
fn pair(modes: &mut [GammaModes]) {
    let list = |g: &GammaModes, irrep: usize, kind: Optical| -> Vec<(usize, f64)> {
        let fits = |s: &&(usize, &ModeSet)| {
            s.1.irreps.len() == 1 && s.1.irreps[0].0 == irrep && !s.1.acoustic && (s.1.optical == Some(kind) || s.1.optical == Some(Optical::Both))
        };
        g.sets.iter().enumerate().collect::<Vec<_>>().iter().filter(fits).map(|(k, s)| (*k, s.freq)).collect()
    };
    for m in 0..modes.len() {
        for irrep in 0..modes[m].irreps.len() {
            let lo = list(&modes[m], irrep, Optical::Lo);
            let to = std::iter::once(m).chain(0..modes.len()).map(|k| list(&modes[k], irrep, Optical::To)).find(|t| t.len() == lo.len());
            for ((k, _), (_, f)) in lo.iter().zip(to.iter().flatten()) {
                if modes[m].sets[*k].optical == Some(Optical::Lo) {
                    modes[m].sets[*k].to_freq = Some(*f);
                }
            }
        }
    }
}

fn int(m: &Matrix3<f64>) -> Int3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[(i, j)].round() as i32))
}

fn real(m: &Int3) -> Matrix3<f64> {
    Matrix3::from_fn(|i, j| m[i][j] as f64)
}

fn mul(a: &Int3, b: &Int3) -> Int3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// A rotation in the axes of the standardized cell.
struct Rot {
    det: i32,
    /// Order of the proper part (of R or −R): 1, 2, 3, 4, 6.
    n: i32,
    /// Its axis (for a mirror: the normal), shortest integer vector; zero for n = 1.
    axis: [i32; 3],
}

impl Rot {
    fn new(m: Int3) -> Self {
        let f = real(&m);
        let det = f.determinant().round() as i32;
        let p = f * det as f64;
        let n = [2, 3, 4, 6, 1][(p.trace().round() as i32 + 1).clamp(0, 4) as usize];
        // the axis is the image of the projector 1 + P + P² + ...
        let (mut sum, mut power) = (Matrix3::<f64>::zeros(), Matrix3::<f64>::identity());
        for _ in 0..n {
            sum += power;
            power *= p;
        }
        let mut axis = [0; 3];
        if n > 1 {
            let c = (0..3).map(|j| [0, 1, 2].map(|i| sum[(i, j)].round() as i32)).find(|c| *c != [0; 3]).unwrap_or_default();
            let gcd = c.iter().fold(0, |a, b| gcd(a, b.abs())).max(1);
            axis = c.map(|x| x / gcd);
        }
        Rot { det, n, axis }
    }
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Characters of all real irreps. A random symmetric matrix that commutes with the regular
/// representation has exactly the irreps as its eigenspaces.
fn characters(group: &[Int3]) -> Vec<Vec<f64>> {
    // by chance two irreps can fall together; then the sum of dim² / norm is too small
    let order = group.len() as f64;
    let complete = |chi: &Vec<Vec<f64>>| {
        let sum: f64 = chi.iter().map(|c| c.iter().fold(0f64, |a, b| a.max(*b)).powi(2) * order / c.iter().map(|x| x * x).sum::<f64>()).sum();
        (sum - order).abs() < 1e-3
    };
    (1..20).map(|seed| try_characters(group, seed)).find(complete).unwrap_or_default()
}

fn try_characters(group: &[Int3], mut seed: u64) -> Vec<Vec<f64>> {
    let n = group.len();
    let index = |m: &Int3| group.iter().position(|g| g == m);
    let table: Vec<Vec<usize>> = group.iter().map(|a| group.iter().map(|b| index(&mul(a, b)).unwrap_or(0)).collect()).collect();
    let one = index(&[[1, 0, 0], [0, 1, 0], [0, 0, 1]]).unwrap_or(0);
    let mut h = DMatrix::<f64>::zeros(n, n);
    for g in 0..n {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let c = (seed >> 33) as f64 / (1u64 << 31) as f64;
        for x in 0..n {
            // x -> x g, made symmetric by adding the inverse
            h[(table[x][g], x)] += c;
            h[(x, table[x][g])] += c;
        }
    }
    let eig = SymmetricEigen::new(h);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| eig.eigenvalues[*a].total_cmp(&eig.eigenvalues[*b]));
    let mut out: Vec<Vec<f64>> = vec![];
    let mut k = 0;
    while k < n {
        let mut e = k + 1;
        while e < n && eig.eigenvalues[order[e]] - eig.eigenvalues[order[e - 1]] < 1e-7 {
            e += 1;
        }
        let chi: Vec<f64> = (0..n)
            .map(|g| order[k..e].iter().map(|v| (0..n).map(|x| eig.eigenvectors[(table[g][x], *v)] * eig.eigenvectors[(x, *v)]).sum::<f64>()).sum())
            .collect();
        if !out.iter().any(|o| o.iter().zip(&chi).all(|(a, b)| (a - b).abs() < 1e-6)) {
            out.push(chi);
        }
        k = e;
    }
    out.sort_by(|a, b| a[one].total_cmp(&b[one]));
    out
}

/// Mulliken symbol. `rots` are given in the axes of the standardized cell.
fn mulliken(rots: &[Rot], chi: &[f64]) -> String {
    let at = |f: &dyn Fn(&Rot) -> bool| rots.iter().position(f).map(|i| chi[i]);
    let proper = |n: i32| at(&|r: &Rot| r.det == 1 && r.n == n);
    let improper = |n: i32| at(&|r: &Rot| r.det == -1 && r.n == n);
    let count = |n: i32| rots.iter().filter(|r| r.det == 1 && r.n == n).count();
    let dim = at(&|r: &Rot| r.det == 1 && r.n == 1).unwrap_or(1.0).round() as i32;
    let parity = improper(1).map_or("", |c| if c > 0.0 { "g" } else { "u" });
    let z = [0, 0, 1];
    let along = |r: &Rot, a: [i32; 3]| r.axis == a || r.axis == a.map(|x| -x);
    let number = |c: Option<f64>| c.map_or("", |c| if c > 0.0 { "1" } else { "2" });

    if count(3) == 8 {
        // cubic
        let s = number(proper(4).or(improper(4)));
        return format!("{}{s}{parity}", match dim { 1 => "A", 2 => return format!("E{parity}"), _ => "T" });
    }
    let six = count(6) > 0;
    let mirror = at(&|r: &Rot| r.det == -1 && r.n == 2 && along(r, z));
    let prime = if parity.is_empty() && !six && (rots.len() == 2 || count(3) > 0) {
        let h = if rots.len() == 2 { improper(2) } else { mirror };
        h.map_or("", |c| if c > 0.0 { "'" } else { "\"" })
    } else {
        ""
    };
    if dim == 2 {
        let s = if six { number(proper(6)) } else { "" };
        return format!("E{s}{parity}{prime}");
    }
    let four = count(4) > 0 || improper(4).is_some();
    if !six && !four && count(3) == 0 {
        let twos = count(2);
        if twos == 3 {
            // 222, mmm
            let c = [z, [0, 1, 0], [1, 0, 0]].map(|a| at(&|r: &Rot| r.det == 1 && r.n == 2 && along(r, a)).unwrap_or(1.0));
            let k = if c.iter().all(|c| *c > 0.0) { None } else { c.iter().position(|c| *c > 0.0) };
            return k.map_or(format!("A{parity}"), |k| format!("B{}{parity}", k + 1));
        }
        let mirrors = rots.iter().filter(|r| r.det == -1 && r.n == 2).count();
        if twos == 1 && mirrors == 2 {
            // mm2: B1 is even under the xz mirror, whose normal is y
            let a = proper(2).unwrap_or(1.0) > 0.0;
            let xz = at(&|r: &Rot| r.det == -1 && r.n == 2 && along(r, [0, 1, 0]));
            return format!("{}{}", if a { "A" } else { "B" }, number(xz));
        }
        let b = proper(2).is_some_and(|c| c < 0.0);
        return format!("{}{parity}{prime}", if b { "B" } else { "A" });
    }
    let main = if six { proper(6) } else if four { proper(4).or(improper(4)) } else { None };
    // 1 / 2: twofold axes across the main axis (along a, if there are two kinds), else the mirrors through it
    let across = |det: i32| {
        let side = |r: &Rot| r.det == det && r.n == 2 && !along(r, z);
        let a = [[1, 0, 0], [0, 1, 0], [1, 1, 0]];
        let a = if four { &a[..2] } else { &a[..] };
        at(&|r: &Rot| side(r) && a.iter().any(|a| along(r, *a))).or(at(&side))
    };
    let s = number(across(1).or(across(-1)));
    format!("{}{s}{parity}{prime}", if main.is_some_and(|c| c < 0.0) { "B" } else { "A" })
}

/// Irreps of the group with their names and activities. `std`: in standard axes, `cart`: Cartesian.
fn irreps(std: &[Int3], cart: &[Matrix3<f64>]) -> Vec<Irrep> {
    let rots: Vec<Rot> = std.iter().map(|m| Rot::new(*m)).collect();
    let n = std.len() as f64;
    const PAIRS: [(usize, usize, &str); 6] = [(0, 0, "xx"), (1, 1, "yy"), (2, 2, "zz"), (1, 2, "yz"), (0, 2, "xz"), (0, 1, "xy")];
    let mut out: Vec<Irrep> = characters(std)
        .into_iter()
        .map(|chi| {
            let mean = |f: &dyn Fn(&Matrix3<f64>) -> f64| chi.iter().zip(cart).map(|(c, r)| c * f(r)).sum::<f64>() / n;
            // diagonal elements of the projectors onto this irrep
            let ir = (0..3).filter(|k| mean(&|r| r[(*k, *k)]) > 1e-3).map(|k| ["x", "y", "z"][k]).collect();
            let raman = PAIRS.iter().filter(|(a, b, _)| mean(&|r| r[(*a, *a)] * r[(*b, *b)] + r[(*a, *b)] * r[(*b, *a)]) > 1e-3).map(|p| p.2).collect();
            // the symmetric cube of the vector representation
            let cube = mean(&|r| {
                let (r2, t) = (r * r, r.trace());
                (t.powi(3) + 3.0 * t * r2.trace() + 2.0 * (r2 * r).trace()) / 6.0
            });
            Irrep { name: mulliken(&rots, &chi), ir, raman, hyper_raman: cube > 0.5, chi }
        })
        .collect();
    let parity = |s: &str| s.contains('u') || s.contains('"');
    out.sort_by(|a, b| (parity(&a.name), &a.name).cmp(&(parity(&b.name), &b.name)));
    out
}

/// How many times every irrep occurs in a representation; None if the numbers are not whole.
fn decompose(irreps: &[Irrep], chi: &[f64]) -> Option<Vec<usize>> {
    irreps
        .iter()
        .map(|i| {
            let norm: f64 = i.chi.iter().map(|c| c * c).sum();
            let n = i.chi.iter().zip(chi).map(|(a, b)| a * b).sum::<f64>() / norm;
            ((n - n.round()).abs() < 0.1 && n > -0.1).then_some(n.round() as usize)
        })
        .collect()
}

/// Space group and the Cartesian rotations of a crystal.
pub fn rotations(lattice: &[[f64; 3]; 3], symbols: &[String], frac: &[f64], tolerance: f64) -> Result<(i32, Vec<Matrix3<f64>>), String> {
    let number = |s: &String| symbols.iter().position(|n| n == s).unwrap_or(0) as i32 + 1;
    let rows = Matrix3::from_fn(|i, j| lattice[i][j]);
    let sites = frac.chunks_exact(3).map(|f| Vector3::new(f[0], f[1], f[2])).collect();
    let cell = Cell::new(Lattice::new(rows), sites, symbols.iter().map(number).collect());
    let sym = MoyoDataset::new(&cell, tolerance, AngleTolerance::Default, Setting::Standard, true)
        .map_err(|e| format!("The symmetry could not be found ({e})."))?;
    let basis = rows.transpose();
    let inverse = basis.try_inverse().ok_or("The lattice vectors are not independent.")?;
    let mut out: Vec<Matrix3<f64>> = vec![];
    for op in sym.operations.iter() {
        let r = basis * op.rotation.map(|x| x as f64) * inverse;
        if out.iter().all(|o| (o - r).norm() > 1e-3) {
            out.push(r);
        }
    }
    Ok((sym.number, out))
}

/// Symmetry of all modes at the q-point `iq`, which must be Γ. `tolerance`: of the atomic positions, Å.
/// `split`: tell LO from TO modes.
pub fn analyse(d: &Dataset, iq: usize, tolerance: f64, split: bool) -> Result<GammaModes, String> {
    let names = d.elements();
    let numbers = d.symbols.iter().map(|s| names.iter().position(|n| n == s).unwrap_or(0) as i32 + 1).collect();
    let lattice = Matrix3::from_fn(|i, j| d.lattice[i][j]); // rows
    let frac: Vec<Vector3<f64>> = d.frac.chunks_exact(3).map(|f| Vector3::new(f[0], f[1], f[2])).collect();
    let cell = Cell::new(Lattice::new(lattice), frac.clone(), numbers);
    let sym = MoyoDataset::new(&cell, tolerance, AngleTolerance::Default, Setting::Standard, true)
        .map_err(|e| format!("The symmetry could not be found with this tolerance ({e})."))?;

    let basis = lattice.transpose();
    let inverse = basis.try_inverse().ok_or("The lattice vectors are not independent.")?;
    let to_std = sym.std_linear.try_inverse().ok_or("The standard cell could not be found.")?;
    // operations with the same rotation differ by lattice vectors of the primitive cell
    let mut std: Vec<Int3> = vec![];
    let mut cart: Vec<Matrix3<f64>> = vec![];
    let mut ops: Vec<(usize, Matrix3<f64>, Vec<usize>)> = vec![]; // rotation, Cartesian matrix, where the atoms go
    for op in sym.operations.iter() {
        let r = op.rotation.map(|x| x as f64);
        let s = int(&(to_std * r * sym.std_linear));
        let k = std.iter().position(|m| *m == s).unwrap_or_else(|| {
            std.push(s);
            cart.push(basis * r * inverse);
            std.len() - 1
        });
        let image = |a: usize| {
            let x = r * frac[a] + op.translation;
            let far = |b: usize| (basis * (x - frac[b]).map(|v| v - v.round())).norm();
            (0..d.nat).filter(|b| d.symbols[*b] == d.symbols[a]).min_by(|b, c| far(*b).total_cmp(&far(*c))).unwrap_or(a)
        };
        ops.push((k, cart[k], (0..d.nat).map(image).collect()));
    }
    let irreps = irreps(&std, &cart);
    let copies = (ops.len() / std.len()).max(1) as f64; // primitive cells in the cell of the file

    // eigenvectors at Γ; for a reciprocal lattice vector q ≠ 0 the phase of every atom is taken along
    let q = &d.q[3 * iq..][..3];
    let vectors: Vec<Vec<[(f64, f64); 3]>> = (0..d.nb)
        .map(|b| {
            let e = physics::eigenvector(d, iq, b, None);
            e.chunks_exact(6)
                .zip(&frac)
                .map(|(e, f)| {
                    let (s, c) = (TAU * (q[0] * f[0] + q[1] * f[1] + q[2] * f[2])).sin_cos();
                    [0, 1, 2].map(|k| (e[2 * k] * c - e[2 * k + 1] * s, e[2 * k] * s + e[2 * k + 1] * c))
                })
                .collect()
        })
        .collect();
    // <e| g e> of one mode, averaged over the operations with the same rotation
    let character = |b: usize| {
        let e = &vectors[b];
        let mut chi = vec![0.0; std.len()];
        for (k, r, image) in &ops {
            let mut sum = 0.0;
            for (a, to) in image.iter().enumerate() {
                for i in 0..3 {
                    let re: f64 = (0..3).map(|j| r[(i, j)] * e[a][j].0).sum();
                    let im: f64 = (0..3).map(|j| r[(i, j)] * e[a][j].1).sum();
                    sum += e[*to][i].0 * re + e[*to][i].1 * im;
                }
            }
            chi[*k] += sum / copies;
        }
        chi
    };
    let one = std.iter().position(|m| *m == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).unwrap_or(0);
    let mass: f64 = d.masses.iter().sum();
    let translation = |b: usize| -> f64 {
        (0..3)
            .map(|c| {
                let sum = |f: &dyn Fn((f64, f64)) -> f64| vectors[b].iter().zip(&d.masses).map(|(e, m)| f(e[c]) * (m / mass).sqrt()).sum::<f64>();
                sum(&|e| e.0).powi(2) + sum(&|e| e.1).powi(2)
            })
            .sum()
    };

    let freq = |b: usize| d.freqs[iq * d.nb + b];
    let add = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    let mut groups: Vec<(Vec<usize>, Vec<f64>)> = physics::degenerate_sets(d, iq)
        .into_iter()
        .map(|s| {
            let chi = s.iter().fold(vec![0.0; std.len()], |a, b| add(&a, &character(*b)));
            (s, chi)
        })
        .collect();
    let near = 1.0 / 33.35641;
    let main_irrep = |g: &(Vec<usize>, Vec<f64>)| {
        irreps.iter().position(|i| {
            let norm: f64 = i.chi.iter().map(|c| c * c).sum();
            let n = i.chi.iter().zip(&g.1).map(|(a, b)| a * b).sum::<f64>() / norm;
            n * i.chi[one] > 0.9 * g.0.len() as f64
        })
    };
    let (direction, towards) = approach(d, iq).map_or((None, String::new()), |a| (Some(a.0), a.1));
    // the direction of q within the polarizations of an irrep, and whether symmetry fixes the partners
    let order = std.len() as f64;
    let polar: Vec<(f64, Vector3<f64>, bool)> = irreps
        .iter()
        .map(|i| {
            let norm = i.chi.iter().map(|c| c * c).sum::<f64>() / order;
            let m = i.chi.iter().zip(&cart).fold(Matrix3::zeros(), |m, (c, r)| m + r * (c * i.chi[one] / (order * norm)));
            let u = m * direction.unwrap_or_else(Vector3::zeros);
            let unique = norm < 1.5 && m.trace() < i.chi[one] + 0.5;
            (u.norm_squared(), u.try_normalize(1e-6).unwrap_or_else(Vector3::zeros), unique)
        })
        .collect();
    let optical = |g: &(Vec<usize>, Vec<f64>)| -> Option<Optical> {
        if !split || direction.is_none() {
            return None;
        }
        let n = g.0.len() as f64;
        let Some(i) = main_irrep(g) else {
            // q between the axes mixes modes of different irreps
            let ir: f64 = irreps.iter().filter(|i| !i.ir.is_empty()).map(|i| {
                let norm: f64 = i.chi.iter().map(|c| c * c).sum();
                i.chi.iter().zip(&g.1).map(|(a, b)| a * b).sum::<f64>() / norm * i.chi[one]
            }).sum();
            return (ir > 0.9 * n && decompose(&irreps, &g.1).is_none()).then_some(Optical::Mixed);
        };
        if irreps[i].ir.is_empty() {
            return None;
        }
        let (along, u, unique) = polar[i];
        if along < 1e-4 {
            return Some(Optical::To);
        }
        if !unique {
            return Some(Optical::Mixed);
        }
        // the part of the modes that transforms like a vector along q
        let part = g.1.iter().zip(&cart).map(|(c, r)| c * (u.transpose() * r * u)[(0, 0)]).sum::<f64>() * irreps[i].chi[one] / order;
        Some(match part / n {
            x if x < 0.1 => Optical::To,
            x if along < 0.999 && x > 0.1 => Optical::Mixed,
            x if x > 0.9 => Optical::Lo,
            _ if decompose(&irreps, &g.1).is_some() => Optical::Both,
            _ => Optical::Mixed,
        })
    };
    // parts of a degenerate set that LO-TO splitting has separated are complete as they are
    let separated = |g: &(Vec<usize>, Vec<f64>)| matches!(optical(g), Some(Optical::Lo | Optical::To));
    let whole = |chi: &[f64]| decompose(&irreps, chi).is_some();
    // different modes that only happen to have nearly the same frequency
    let mut i = 0;
    while i < groups.len() {
        let branches = &groups[i].0;
        if main_irrep(&groups[i]).is_none() && branches.iter().any(|b| translation(*b) < 0.5) {
            let sum = |b: &[usize]| b.iter().fold(vec![0.0; std.len()], |a, b| add(&a, &character(*b)));
            let cut = (1..branches.len()).map(|k| (branches[..k].to_vec(), branches[k..].to_vec())).find(|(a, b)| {
                let (x, y) = (sum(a), sum(b));
                let fits = |b: &[usize], x: &[f64]| x[one] > 0.9 * b.len() as f64 && (whole(x) || separated(&(b.to_vec(), x.to_vec())));
                fits(a, &x) && fits(b, &y)
            });
            if let Some((a, b)) = cut {
                let (x, y) = (sum(&a), sum(&b));
                groups[i] = (a, x);
                groups.insert(i + 1, (b, y));
            }
        }
        i += 1;
    }
    // parts of one degenerate set that small numerical errors have split
    let mut i = 0;
    while i < groups.len() {
        if !whole(&groups[i].1) && !separated(&groups[i]) {
            if let Some(irrep) = main_irrep(&groups[i]) {
                let last = |k: usize| freq(groups[k].0[groups[k].0.len() - 1]);
                let partner = (i + 1..groups.len())
                    .take_while(|k| freq(groups[*k].0[0]) - last(i) < near)
                    .find(|k| !whole(&groups[*k].1) && main_irrep(&groups[*k]) == Some(irrep));
                if let Some(k) = partner {
                    let (branches, chi) = groups.remove(k);
                    groups[i].0.extend(branches);
                    groups[i].1 = add(&groups[i].1, &chi);
                    continue; // T modes have three parts
                }
            }
        }
        i += 1;
    }
    let sets = groups
        .into_iter()
        .map(|g| {
            let (kind, main) = (optical(&g), main_irrep(&g));
            let part = separated(&g);
            let (mut branches, chi) = g;
            let n = branches.len() as f64;
            let mean = branches.iter().map(|b| freq(*b)).sum::<f64>() / n;
            let acoustic = branches.iter().map(|b| translation(*b)).sum::<f64>() > 0.9 * n;
            branches.sort();
            let folded = chi[one] < 0.1 * n;
            let irreps = if folded { None } else { decompose(&irreps, &chi) };
            let mut irreps: Vec<_> = irreps.unwrap_or_default().into_iter().enumerate().filter(|x| x.1 > 0).collect();
            if let (true, true, Some(i)) = (irreps.is_empty() && !folded, part, main) {
                irreps.push((i, 1));
            }
            let optical = if acoustic || folded { None } else { kind };
            ModeSet { branches, freq: mean, irreps, acoustic, folded, optical, to_freq: None }
        })
        .collect();

    // the mechanical representation: atoms that stay in place count with the trace of the rotation
    let mut chi = vec![0.0; std.len()];
    for (k, r, image) in &ops {
        chi[*k] += r.trace() * image.iter().enumerate().filter(|(a, b)| a == *b).count() as f64 / copies;
    }
    let total = decompose(&irreps, &chi).ok_or("The structure does not fit its symmetry; try another tolerance.")?;
    let acoustic = decompose(&irreps, &cart.iter().map(|r| r.trace()).collect::<Vec<_>>()).unwrap_or_default();
    let point_group = sym.arithmetic_crystal_class().geometric_crystal_class.to_string();
    let along = polar.iter().map(|p| if direction.is_some() { p.0 } else { -1.0 }).collect();
    Ok(GammaModes { iq, towards, along, number: sym.number, space_group: sym.hm_symbol.clone(), point_group, irreps, sets, total, acoustic })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Dataset {
        crate::data::parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap()
    }

    /// Rotations of a space group with its standard axes, and Cartesian ones.
    fn group(number: i32) -> (Vec<Int3>, Vec<Matrix3<f64>>) {
        let mut std: Vec<Int3> = vec![];
        for o in moyo::data::operations_from_number(number, Setting::Standard, false).unwrap().iter() {
            let m = int(&o.rotation.map(|x| x as f64));
            if !std.contains(&m) {
                std.push(m);
            }
        }
        let hexagonal = (143..195).contains(&number);
        let b = if hexagonal { Matrix3::new(1.0, -0.5, 0.0, 0.0, 0.75f64.sqrt(), 0.0, 0.0, 0.0, 1.0) } else { Matrix3::identity() };
        let cart = std.iter().map(|m| b * real(m) * b.try_inverse().unwrap()).collect();
        (std, cart)
    }

    #[test]
    fn all_point_groups_have_the_irreps_of_the_textbook() {
        // a space group of every point group: its irreps, the IR active and the Raman active ones
        let book = "1|A|A|A
2|Ag Au|Au|Ag
3|A B|A B|A B
6|A' A\"|A' A\"|A' A\"
10|Ag Bg Au Bu|Au Bu|Ag Bg
16|A B1 B2 B3|B1 B2 B3|A B1 B2 B3
25|A1 A2 B1 B2|A1 B1 B2|A1 A2 B1 B2
47|Ag B1g B2g B3g Au B1u B2u B3u|B1u B2u B3u|Ag B1g B2g B3g
75|A B E|A E|A B E
81|A B E|B E|A B E
83|Ag Bg Eg Au Bu Eu|Au Eu|Ag Bg Eg
89|A1 A2 B1 B2 E|A2 E|A1 B1 B2 E
99|A1 A2 B1 B2 E|A1 E|A1 B1 B2 E
111|A1 A2 B1 B2 E|B2 E|A1 B1 B2 E
115|A1 A2 B1 B2 E|B2 E|A1 B1 B2 E
123|A1g A2g B1g B2g Eg A1u A2u B1u B2u Eu|A2u Eu|A1g B1g B2g Eg
143|A E|A E|A E
147|Ag Eg Au Eu|Au Eu|Ag Eg
149|A1 A2 E|A2 E|A1 E
150|A1 A2 E|A2 E|A1 E
156|A1 A2 E|A1 E|A1 E
162|A1g A2g Eg A1u A2u Eu|A2u Eu|A1g Eg
168|A B E1 E2|A E1|A E1 E2
174|A' E' A\" E\"|E' A\"|A' E' E\"
175|Ag Bg E1g E2g Au Bu E1u E2u|Au E1u|Ag E1g E2g
177|A1 A2 B1 B2 E1 E2|A2 E1|A1 E1 E2
183|A1 A2 B1 B2 E1 E2|A1 E1|A1 E1 E2
187|A1' A2' E' A1\" A2\" E\"|E' A2\"|A1' E' E\"
191|A1g A2g B1g B2g E1g E2g A1u A2u B1u B2u E1u E2u|A2u E1u|A1g E1g E2g
195|A E T|T|A E T
200|Ag Eg Tg Au Eu Tu|Tu|Ag Eg Tg
207|A1 A2 E T1 T2|T1|A1 E T2
215|A1 A2 E T1 T2|T2|A1 E T2
221|A1g A2g Eg T1g T2g A1u A2u Eu T1u T2u|T1u|A1g Eg T2g";
        for line in book.lines() {
            let c: Vec<&str> = line.split('|').collect();
            let (std, cart) = group(c[0].parse().unwrap());
            let list = irreps(&std, &cart);
            let names = |f: &dyn Fn(&Irrep) -> bool| {
                let mut v: Vec<String> = list.iter().filter(|i| f(i)).map(|i| i.name.clone()).collect();
                v.sort();
                v
            };
            for (have, want) in [(names(&|_| true), c[1]), (names(&|i| !i.ir.is_empty()), c[2]), (names(&|i| !i.raman.is_empty()), c[3])] {
                let mut want: Vec<&str> = want.split(' ').collect();
                want.sort();
                assert_eq!(have, want, "space group {}", c[0]);
            }
            // IR active modes are always hyper-Raman active
            assert!(list.iter().all(|i| i.ir.is_empty() || i.hyper_raman));
        }
    }

    /// Two atoms in a cubic cell (zinc blende): T2 splits into TO (twice) and LO along q.
    #[test]
    fn lo_and_to_of_a_cubic_crystal() {
        let mut d = example();
        d.lattice = [[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]];
        d.symbols = vec!["Zn".into(), "S".into()];
        d.frac = vec![0.0, 0.0, 0.0, 0.25, 0.25, 0.25];
        d.masses = vec![1.0, 1.0];
        (d.nat, d.nb, d.nq) = (2, 6, 2);
        d.q = vec![0.0, 0.0, 0.0, 0.0, 0.1, 0.1]; // along x
        d.dist = vec![0.0, 0.1];
        (d.seg_n, d.labels) = (vec![2], vec![["Γ".into(), "X".into()]]);
        d.eig = vec![0.0; 2 * 6 * 12];
        for iq in 0..2 {
            for b in 0..6 {
                let c = [0, 1, 2, 1, 2, 0][b]; // the last mode moves along x
                let at = (iq * 6 + b) * 12 + 2 * c;
                d.eig[at] = 0.5f32.sqrt();
                d.eig[at + 6] = if b < 3 { 0.5f32.sqrt() } else { -(0.5f32.sqrt()) };
            }
        }
        for (lo, split) in [(12.0, Splitting::Yes), (10.0, Splitting::No)] {
            d.freqs = [0.0, 0.0, 0.0, 10.0, 10.0, lo].repeat(2);
            let (g, s) = analyse_all(&d, 1e-3).unwrap();
            assert_eq!((s, g[0].number, g[0].towards.as_str()), (split, 216, "X"));
            let sets: Vec<_> = g[0].sets.iter().map(|s| (s.branches.len(), s.optical, s.to_freq)).collect();
            if split == Splitting::Yes {
                assert_eq!(sets, [(3, None, None), (2, Some(Optical::To), None), (1, Some(Optical::Lo), Some(10.0))]);
            } else {
                assert_eq!(sets, [(3, None, None), (3, None, None)]);
            }
            assert!(g[0].sets.iter().all(|s| g[0].irreps[s.irreps[0].0].name == "T2"));
        }
    }

    #[test]
    fn example_modes() {
        let d = example();
        for iq in [0, 92, 93] {
            let g = analyse(&d, iq, 1e-3, false).unwrap();
            assert_eq!((g.number, g.point_group.as_str(), g.irreps.len()), (178, "622", 6));
            // the modes add up to the representation expected from the atomic positions
            let mut n = vec![0; 6];
            for s in &g.sets {
                assert!(!s.irreps.is_empty() && !s.folded, "{s:?}");
                s.irreps.iter().for_each(|(i, k)| n[*i] += k);
            }
            assert_eq!(n, g.total);
            assert_eq!(g.sets.iter().map(|s| s.branches.len()).sum::<usize>(), 90);
            assert_eq!(g.sets.iter().filter(|s| s.acoustic).map(|s| s.branches.len()).sum::<usize>(), 3);
        }
    }
}
