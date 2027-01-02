//! Weyl points: isolated points of the Brillouin zone where two neighbouring branches touch and that
//! carry a topological charge. They are found from the dynamical matrix in the whole zone.
use crate::zone::Zone;
use glam::DVec3;
use nalgebra::{Complex, DMatrix, Matrix3, SymmetricEigen, Vector3};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub type C = Complex<f64>;

/// A Hermitian matrix that depends on the wave vector (Cartesian, 1/Å, without 2π).
pub trait Model: Sync {
    fn size(&self) -> usize;
    fn h(&self, k: DVec3) -> DMatrix<C>;
    fn dh(&self, k: DVec3) -> [DMatrix<C>; 3];
    fn both(&self, k: DVec3) -> (DMatrix<C>, [DMatrix<C>; 3]) {
        (self.h(k), self.dh(k))
    }
    /// Frequency (THz) of an eigenvalue.
    fn frequency(&self, e: f64) -> f64;
}

/// Eigenvalues in rising order and the eigenvectors in the same order of columns.
pub fn eigen(h: DMatrix<C>) -> (Vec<f64>, DMatrix<C>) {
    let e = SymmetricEigen::new(h);
    let mut order: Vec<usize> = (0..e.eigenvalues.len()).collect();
    order.sort_by(|a, b| e.eigenvalues[*a].total_cmp(&e.eigenvalues[*b]));
    let v = DMatrix::from_fn(order.len(), order.len(), |i, j| e.eigenvectors[(i, order[j])]);
    (order.iter().map(|i| e.eigenvalues[*i]).collect(), v)
}

/// One Weyl point and its images by symmetry.
#[derive(Clone, Debug)]
pub struct Weyl {
    /// The lower of the two branches, from 0, in order of frequency.
    pub band: usize,
    /// THz
    pub freq: f64,
    /// ±1, or larger for multiple Weyl points.
    pub charge: i32,
    /// Overtilted cone (type II); only for charge ±1.
    pub tilted: bool,
    /// Cartesian wave vectors in the first zone, with the charge of each; the first one is the
    /// calculated one.
    pub images: Vec<(DVec3, i32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Found {
    pub points: Vec<Weyl>,
    /// Pairs of branches (the lower one) that touch along lines or planes.
    pub nodal: Vec<usize>,
    /// Charge that was measured somewhere but could not be assigned to a point: (lower branch, places).
    pub missing: Vec<(usize, usize)>,
    /// Lower branches of points whose charge could not be measured.
    unclear: Vec<usize>,
}

pub struct Progress {
    pub done: AtomicUsize,
    pub total: AtomicUsize,
    pub stop: AtomicBool,
}

impl Default for Progress {
    fn default() -> Self {
        Self { done: 0.into(), total: 1.into(), stop: false.into() }
    }
}

/// The two-band picture around a wave vector: H = (e + t·δ) + (d0 + J δ)·σ.
struct Cone {
    j: Matrix3<f64>,
    tilt: Vector3<f64>,
}

fn cone(dh: &[DMatrix<C>; 3], v: &DMatrix<C>, n: usize) -> Cone {
    let (a, b) = (v.column(n), v.column(n + 1));
    let mut c = Cone { j: Matrix3::zeros(), tilt: Vector3::zeros() };
    for (x, m) in dh.iter().enumerate() {
        let (ma, mb) = (m * a, m * b);
        let (aa, bb, ab) = (a.dotc(&ma).re, b.dotc(&mb).re, a.dotc(&mb));
        c.j[(0, x)] = ab.re;
        c.j[(1, x)] = -ab.im;
        c.j[(2, x)] = 0.5 * (aa - bb);
        c.tilt[x] = 0.5 * (aa + bb);
    }
    c
}

/// Step to the place where the two branches would touch, by the linear picture.
fn step(c: &Cone, gap: f64) -> Vector3<f64> {
    step_down_to(c, gap, 1e-3)
}

/// Directions in which the gap opens more slowly than `least` of the fastest one are left alone.
fn step_down_to(c: &Cone, gap: f64, least: f64) -> Vector3<f64> {
    let svd = c.j.svd(true, true);
    let cut = least * svd.singular_values.max();
    svd.solve(&Vector3::new(0.0, 0.0, 0.5 * gap), cut).unwrap_or_else(|_| Vector3::zeros())
}

fn vec(v: Vector3<f64>) -> DVec3 {
    DVec3::new(v.x, v.y, v.z)
}

struct Touch {
    k: DVec3,
    e: Vec<f64>,
    v: DMatrix<C>,
    cone: Cone,
}

/// Where to start, where the linear picture leads, and the lower branch.
type Seed = (DVec3, DVec3, usize, Arc<Basis>);

struct Cubes {
    n: [usize; 3],
    shift: [f64; 3],
    b: [DVec3; 3],
    a: [DVec3; 3],
    first: usize,
    count: usize,
    charge: Vec<i8>,
}

impl Cubes {
    /// A vector in units of the cube.
    fn place(&self, f: [f64; 3]) -> DVec3 {
        (0..3).map(|i| self.b[i] * (f[i] / self.n[i] as f64)).sum()
    }

    /// The longest diagonal.
    fn size(&self) -> f64 {
        [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, 1.0]].map(|f| self.place(f).length()).into_iter().fold(0.0, f64::max)
    }

    /// Cubes whose charge is not that of the known points, joined to groups of neighbours: their centres
    /// and the sum of the charge. A point very near to a face may be counted in the next cube.
    fn unexplained(&self, band: usize, points: &[Weyl], to_plane: &dyn Fn(DVec3) -> f64) -> Vec<(Vec<DVec3>, i32)> {
        let n = self.n;
        let index = |c: [usize; 3]| (c[0] * n[1] + c[1]) * n[2] + c[2];
        let mut rest: std::collections::BTreeMap<usize, i32> = Default::default();
        for i in 0..n[0] * n[1] * n[2] {
            let c = self.charge[i * self.count + band - self.first];
            if c != 0 {
                rest.insert(i, c as i32);
            }
        }
        for (k, c) in points.iter().filter(|w| w.band == band).flat_map(|w| &w.images) {
            let c3 = [0, 1, 2].map(|i| {
                let x = k.dot(self.a[i]) - self.shift[i];
                (((x - x.floor()) * n[i] as f64) as usize).min(n[i] - 1)
            });
            *rest.entry(index(c3)).or_default() -= c;
        }
        let centre = |i: usize| {
            let c = [i / (n[1] * n[2]), i / n[2] % n[1], i % n[2]];
            self.place([0, 1, 2].map(|k| c[k] as f64 + 0.5 + self.shift[k] * n[k] as f64))
        };
        rest.retain(|_, c| *c != 0);
        // where the branches touch on a plane, and at Γ for the acoustic ones, the flux through the faces
        // has no meaning; the cubes next to it cannot be judged either
        let size = self.size();
        let unclear = |i: usize| to_plane(centre(i)) < 0.5 * size;
        let mut out = vec![];
        while let Some((first, c)) = rest.pop_first() {
            let (mut group, mut sum, mut todo) = (vec![centre(first)], c, vec![first]);
            let mut judged = !unclear(first);
            while let Some(i) = todo.pop() {
                let c = [i / (n[1] * n[2]), i / n[2] % n[1], i % n[2]];
                for d in 0..27 {
                    let e = [d / 9, d / 3 % 3, d % 3];
                    let j = index([0, 1, 2].map(|k| (c[k] + n[k] + e[k] - 1) % n[k]));
                    if let Some(c) = rest.remove(&j) {
                        group.push(centre(j));
                        judged &= !unclear(j);
                        sum += c;
                        todo.push(j);
                    }
                }
            }
            out.push((group, if judged { sum } else { 0 }));
        }
        out
    }
}

pub struct Search<'a, M: Model> {
    m: &'a M,
    zone: &'a Zone,
    /// Cartesian rotations of the crystal, without those that only differ by q -> -q.
    rotations: Vec<Matrix3<f64>>,
    /// Distance of the scanned wave vectors, 1/Å.
    spacing: f64,
    /// Planes on which two branches touch everywhere: lower branch, axis, coordinate.
    planes: std::sync::OnceLock<Vec<(usize, usize, f64)>>,
    /// Charges calculated before: lower branch, wave vector, radius of the sphere.
    charged: Mutex<Vec<(usize, DVec3, f64, Option<i32>)>>,
}

impl<'a, M: Model> Search<'a, M> {
    pub fn new(m: &'a M, zone: &'a Zone, rotations: Vec<Matrix3<f64>>, spacing: f64) -> Self {
        Self { m, zone, rotations, spacing, planes: Default::default(), charged: Default::default() }
    }

    /// Images of a wave vector by rotations and by time reversal, with the sign of the charge.
    fn images(&self, k: DVec3) -> Vec<(DVec3, i32)> {
        let v = Vector3::new(k.x, k.y, k.z);
        let mut out: Vec<(DVec3, i32)> = vec![];
        for r in &self.rotations {
            for t in [1.0, -1.0] {
                // q -> -q by time reversal keeps the charge; mirrors change it
                let p = vec(r * v * t);
                if out.iter().all(|o| !self.same(o.0, p)) {
                    out.push((self.zone.fold(p), r.determinant().signum() as i32));
                }
            }
        }
        out
    }

    /// Distance up to a reciprocal lattice vector; right for small distances.
    fn apart(&self, a: DVec3, b: DVec3) -> f64 {
        let d = self.zone.lattice().map(|l| (a - b).dot(l));
        self.zone.cartesian(&d.map(|x| x - x.round())).length()
    }

    /// Equal up to a reciprocal lattice vector.
    fn same(&self, a: DVec3, b: DVec3) -> bool {
        self.apart(a, b) < 2e-4 * self.zone.radius
    }

    #[cfg(test)]
    fn touch(&self, k: DVec3, n: usize) -> Touch {
        let (e, v) = eigen(self.m.h(k));
        let cone = cone(&self.m.dh(k), &v, n);
        Touch { k, e, v, cone }
    }

    /// On a mirror plane (or another place that an improper operation maps to itself or to -q) the charge
    /// equals its own negative: it is zero, and branches that touch there belong to a line.
    fn mirrored(&self, k: DVec3) -> bool {
        let v = Vector3::new(k.x, k.y, k.z);
        self.rotations.iter().filter(|r| r.determinant() < 0.0).any(|r| self.same(vec(r * v), k) || self.same(vec(-(r * v)), k))
    }

    /// The three acoustic branches always meet at Γ; that is not a Weyl point.
    fn acoustic(&self, k: DVec3, e: f64) -> bool {
        self.zone.fold(k).length() < 0.02 * self.zone.radius && self.m.frequency(e).abs() < 0.05
    }

    /// Distance to the nearest plane on which the branches touch everywhere, 1/Å.
    fn to_plane(&self, k: DVec3, n: usize) -> f64 {
        let a = self.zone.lattice();
        let d = |(_, i, x): &(usize, usize, f64)| {
            let f = k.dot(a[*i]) - x;
            (f - f.round()).abs() / a[*i].length()
        };
        self.planes.get().into_iter().flatten().filter(|p| p.0 == n).map(d).fold(f64::MAX, f64::min)
    }

    fn closed(&self, e: &[f64], n: usize) -> bool {
        (self.m.frequency(e[n + 1]) - self.m.frequency(e[n])).abs() < 2e-6
    }

    /// Newton's method for the touching point of the branches n and n + 1.
    fn refine(&self, start: DVec3, n: usize, reach: f64) -> Option<Touch> {
        self.refine_unless(start, n, reach, 40, &|_| false)
    }

    /// Gives up when `known` says that the way leads to a point already found.
    fn refine_unless(&self, start: DVec3, n: usize, reach: f64, steps: usize, known: &dyn Fn(DVec3) -> bool) -> Option<Touch> {
        self.refine_from(Arc::new(Basis::new(self.m, start)), n, reach, steps, known)
    }

    /// The steps use a small matrix of the nearest branches; the full one is solved only to begin with,
    /// and again at the place where the steps have led.
    fn refine_from(&self, start: Arc<Basis>, n: usize, reach: f64, steps: usize, known: &dyn Fn(DVec3) -> bool) -> Option<Touch> {
        let origin = start.k;
        let mut base = start;
        let mut left = steps;
        loop {
            let linear = cone(&self.m.dh(base.k), &base.v, n);
            let mut s = vec(step(&linear, base.e[n + 1] - base.e[n]));
            if self.closed(&base.e, n) && s.length() < 1e-6 * self.zone.radius {
                return Some(self.polish(Touch { k: base.k, e: base.e.clone(), v: base.v.clone(), cone: linear }, n));
            }
            let small = (self.m.size() > SMALL).then(|| Small::new(&base, n));
            let mut k = base.k;
            loop {
                k += s.clamp_length_max(0.5 * self.spacing);
                left -= 1;
                if left == 0 || k.distance(origin) > reach || s.length() < 1e-12 || known(k) {
                    return None;
                }
                // as good as the small matrix can tell, or too far from where it was made
                let Some(m) = small.as_ref().filter(|_| s.length() > 0.02 * k.distance(base.k) && k.distance(base.k) < self.spacing) else { break };
                let (h, dh) = self.m.both(k);
                let (gap, pair) = m.pair(&h);
                s = vec(step(&cone(&dh, &pair, 0), gap));
            }
            base = Arc::new(Basis::new(self.m, k));
        }
    }

    /// The gap may open so slowly in one direction that it looks closed beside the point as well.
    fn polish(&self, mut t: Touch, n: usize) -> Touch {
        let way = |t: &Touch| vec(step_down_to(&t.cone, t.e[n + 1] - t.e[n], 1e-6));
        let mut s = way(&t);
        for _ in 0..12 {
            if s.length() < 1e-6 * self.zone.radius || s.length() > 0.02 * self.zone.radius {
                break;
            }
            let b = Basis::new(self.m, t.k + s);
            let next = Touch { cone: cone(&self.m.dh(b.k), &b.v, n), k: b.k, e: b.e, v: b.v };
            let further = way(&next);
            if !self.closed(&next.e, n) || further.length() > 0.7 * s.length() {
                break;
            }
            (t, s) = (next, further);
        }
        t
    }

    /// Where a symmetry axis, plane or centre is very near, the point usually lies exactly on it. Branches
    /// that touch quadratically there stop Newton's method a little beside.
    /// A point with a charge of its own beside the axis is kept as well.
    fn settle(&self, t: Touch, n: usize) -> Vec<Touch> {
        let near: Vec<DVec3> = self.images(t.k).iter().map(|i| self.zone.fold(i.0 - t.k)).filter(|d| d.length() < 0.05 * self.zone.radius).collect();
        if near.len() < 2 {
            return vec![t];
        }
        let centre = t.k + near.iter().sum::<DVec3>() / near.len() as f64;
        match self.refine(centre, n, 0.05 * self.zone.radius) {
            // the axis is kept by the symmetry of the matrix, so the point is still on it
            Some(c) if self.images(c.k).len() < self.images(t.k).len() => {
                let twin = near.iter().map(|d| d.length()).filter(|d| *d > 1e-9).fold(f64::MAX, f64::min);
                let radius = 0.4 * self.apart(c.k, t.k).min(twin);
                let own = radius > 1e-4 * self.zone.radius && self.charge(&t, n, radius).is_some_and(|c| c != 0);
                if own { vec![c, t] } else { vec![c] }
            }
            _ => vec![t],
        }
    }

    /// The lowest wave vector among its images: one representative of every orbit.
    fn representative(&self, k: DVec3) -> bool {
        let a = self.zone.lattice();
        let key = |k: DVec3| a.map(|a| {
            let x = k.dot(a);
            let x = x - x.floor();
            if x > 1.0 - 1e-7 { 0.0 } else { x }
        });
        let mine = key(k);
        let v = Vector3::new(k.x, k.y, k.z);
        self.rotations.iter().flat_map(|r| [vec(r * v), -vec(r * v)]).all(|p| {
            let other = key(p);
            for i in 0..3 {
                if (mine[i] - other[i]).abs() > 1e-7 {
                    return mine[i] < other[i];
                }
            }
            true
        })
    }

    /// Directions of the rotation axes.
    fn directions(&self) -> Vec<DVec3> {
        let mut directions: Vec<DVec3> = vec![];
        for r in &self.rotations {
            let m = r * r.determinant().signum() - Matrix3::identity();
            if m.norm() < 1e-6 {
                continue;
            }
            // the axis is perpendicular to all rows of R - 1
            let rows = [0, 1, 2].map(|i| DVec3::new(m[(i, 0)], m[(i, 1)], m[(i, 2)]));
            let axis = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| rows[i].cross(rows[j])).into_iter().max_by(|a, b| a.length().total_cmp(&b.length())).unwrap();
            if let Some(u) = axis.try_normalize() {
                if directions.iter().all(|d| d.dot(u).abs() < 1.0 - 1e-6) {
                    directions.push(u);
                }
            }
        }
        directions
    }

    /// Wave vectors along the rotation axes through the special points: multiple Weyl points lie there.
    fn axes(&self, special: &[DVec3]) -> Vec<DVec3> {
        let n = (self.zone.radius / (0.4 * self.spacing)).ceil() as i32;
        let mut out: Vec<DVec3> = vec![];
        for u in self.directions() {
            for s in special.iter().flat_map(|s| self.images(*s)) {
                for i in -n..n {
                    let k = self.zone.fold(s.0 + u * ((i as f64 + 0.47) / n as f64 * self.zone.radius));
                    // only axes of the crystal, and one of each orbit
                    if self.representative(k) && self.images(k).len() < 2 * self.rotations.len() && out.iter().all(|o| self.apart(*o, k) > 0.1 * self.spacing) {
                        out.push(k);
                    }
                }
            }
        }
        out
    }

    /// Places on the symmetry axes where two branches change their order.
    /// Branches of different symmetry do not overlap at all along an axis. If such a pair is exchanged between
    /// two wave vectors, the lower branches of one are therefore exactly orthogonal to a branch of the other.
    fn exchanged(&self, special: &[DVec3], bands: &std::ops::Range<usize>, p: &Progress) -> Option<Vec<Seed>> {
        let n = (self.zone.radius / (0.4 * self.spacing)).ceil() as i32;
        let d = self.zone.radius / n as f64;
        let mut parts: Vec<(DVec3, DVec3)> = vec![];
        let on_axis = |k: DVec3| self.representative(self.zone.fold(k)) && self.images(k).len() < 2 * self.rotations.len();
        let (mut long, mut short): (Vec<DVec3>, Vec<DVec3>) = Default::default();
        for u in self.directions() {
            for s in special.iter().flat_map(|s| self.images(*s)) {
                let mut add = |from: f64, to: f64, seen: &mut Vec<DVec3>| {
                    let m = s.0 + u * (0.5 * (from + to) * d);
                    if on_axis(m) && seen.iter().all(|o| self.apart(*o, m) > 0.3 * (to - from) * d) {
                        seen.push(m);
                        parts.push((s.0 + u * (from * d), s.0 + u * (to * d)));
                    }
                };
                for i in -n..n {
                    add(i as f64 + 0.013, i as f64 + 1.013, &mut long);
                }
                // branches that meet at the special point would hide an exchange right beside it
                add(0.005, 0.35, &mut short);
                add(-0.35, -0.005, &mut short);
            }
        }
        p.total.fetch_add(parts.len(), Ordering::Relaxed);
        parallel(&parts, p, |(a, b)| {
            let (a, b) = (Arc::new(Basis::new(self.m, *a)), Arc::new(Basis::new(self.m, *b)));
            let swapped = |a: &Basis, b: &Basis, n: usize| {
                (a.v.columns(0, n + 1).adjoint() * b.v.columns(0, n + 1)).singular_values().min() < 1e-5
            };
            let mut out = vec![];
            for n in bands.clone() {
                // touching all along the axis: not an exchange
                if self.closed(&a.e, n) || self.closed(&b.e, n) || !swapped(&a, &b, n) {
                    continue;
                }
                let (mut a, mut b) = (a.clone(), b.clone());
                for _ in 0..12 {
                    let m = Arc::new(Basis::new(self.m, 0.5 * (a.k + b.k)));
                    if self.closed(&m.e, n) {
                        a = m;
                        break;
                    }
                    if swapped(&a, &m, n) { b = m } else { a = m }
                }
                out.push((a.k, a.k, n, a));
            }
            out
        })
    }

    /// `bands`: the lower branches to look at.
    /// `thorough`: prove with the charge of every part of the zone that nothing is missing. This takes longer.
    pub fn run(&self, bands: std::ops::Range<usize>, thorough: bool, p: &Progress) -> Option<Found> {
        let b = self.zone.b;
        let mesh = b.map(|b| ((b.length() / self.spacing).ceil() as usize).max(4));
        let point = |i: f64, j: f64, l: f64| b[0] * (i / mesh[0] as f64) + b[1] * (j / mesh[1] as f64) + b[2] * (l / mesh[2] as f64);
        let scan = |shift: [f64; 3]| {
            let mut scan = vec![];
            for i in 0..mesh[0] {
                for j in 0..mesh[1] {
                    for l in 0..mesh[2] {
                        let (x, y, z) = (i as f64 + shift[0], j as f64 + shift[1], l as f64 + shift[2]);
                        let near = |d: [f64; 3]| self.representative(point(x + d[0], y + d[1], z + d[2]));
                        if near([0.0; 3]) || (0..8).any(|c| near([0, 1, 2].map(|k| if c >> k & 1 == 1 { 0.5 } else { -0.5 }))) {
                            scan.push(point(x, y, z));
                        }
                    }
                }
            }
            scan
        };
        let mut special: Vec<DVec3> = vec![];
        for c in 0..64 {
            let f = [0, 1, 2].map(|k| [0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0][c >> (2 * k) & 3]);
            let k = self.zone.fold(self.zone.cartesian(&f));
            if special.iter().all(|s| !self.images(k).iter().any(|i| self.same(i.0, *s))) {
                special.push(k);
            }
        }
        let bands = bands.start..bands.end.min(self.m.size().saturating_sub(1));
        let reach = 0.5 * point(1.0, 1.0, 1.0).length().max(point(1.0, -1.0, 1.0).length()).max(point(1.0, 1.0, -1.0).length()).max(point(-1.0, 1.0, 1.0).length());
        // planes on which two branches touch everywhere (screw axis + time reversal): band, axis, coordinate
        let mut planes: Vec<(usize, usize, f64)> = vec![];
        for (axis, x) in (0..3).flat_map(|i| [(i, 0.0), (i, 0.5)]) {
            let (b0, b1, b2) = (b[axis], b[(axis + 1) % 3], b[(axis + 2) % 3]);
            let at = [(0.13, 0.29), (0.37, 0.11), (0.71, 0.43), (0.19, 0.83)];
            let e: Vec<Vec<f64>> = parallel(&at, p, |(y, z)| vec![eigen(self.m.h(b0 * x + b1 * *y + b2 * *z)).0])?;
            planes.extend(bands.clone().filter(|n| e.iter().all(|e| self.closed(e, *n))).map(|n| (n, axis, x)));
        }
        let _ = self.planes.set(planes.clone());
        let to_plane = |k: DVec3, n: usize| self.to_plane(k, n);
        let on_plane = |k: DVec3, n: usize| to_plane(k, n) < 1e-5 * self.zone.radius;
        // what the seeds have led to so far
        let known: Mutex<Vec<(usize, Vec<(DVec3, i32)>)>> = Mutex::new(vec![]);
        enum Kind {
            Point(Box<Touch>, usize),
            Nodal(usize),
        }
        let look = |(_, guess, n, base): &Seed| {
            if to_plane(*guess, *n) < 0.05 * self.spacing {
                return vec![];
            }
            let again = |k: DVec3, d: f64| known.lock().unwrap().iter().any(|x| x.0 == *n && x.1.iter().any(|i| self.apart(i.0, k) < d));
            // an exchange on an axis is placed exactly; an estimate is the less exact the longer the way
            let exact = *guess == base.k;
            let near = if exact { 2e-4 * self.zone.radius } else { 0.02 * self.spacing };
            if again(*guess, near + 0.1 * guess.distance(base.k)) {
                return vec![];
            }
            let close = |k: DVec3| again(k, near) || to_plane(k, *n) < 0.02 * self.spacing;
            let Some(t) = self.refine_from(base.clone(), *n, 4.0 * reach, 20, &close) else { return vec![] };
            if self.acoustic(t.k, t.e[*n]) || on_plane(t.k, *n) || again(t.k, 2e-4 * self.zone.radius) {
                return vec![];
            }
            let sort = |t: Touch| {
                if self.mirrored(t.k) || self.nodal(&t, *n) > 0 {
                    return Kind::Nodal(*n);
                }
                known.lock().unwrap().push((*n, self.images(t.k)));
                Kind::Point(Box::new(t), *n)
            };
            self.settle(t, *n).into_iter().filter(|t| !self.acoustic(t.k, t.e[*n])).map(sort).collect()
        };
        let corners: Vec<Kind> = parallel(&special, p, |k| {
            let (e, v) = eigen(self.m.h(*k));
            let dh = self.m.dh(*k);
            let mut out = vec![];
            for n in bands.clone().filter(|n| self.closed(&e, *n)) {
                if self.acoustic(*k, e[n]) || on_plane(*k, n) {
                    continue;
                }
                let t = Touch { k: *k, e: e.clone(), v: v.clone(), cone: cone(&dh, &v, n) };
                out.push(if self.mirrored(*k) || self.nodal(&t, n) > 0 { Kind::Nodal(n) } else { Kind::Point(Box::new(t), n) });
            }
            out
        })?;

        let mut out = Found { nodal: planes.iter().map(|p| p.0).collect(), ..Default::default() };
        let mut unique: Vec<(Box<Touch>, usize, Vec<(DVec3, i32)>)> = vec![];
        let add = |kinds: Vec<Kind>, out: &mut Found, unique: &mut Vec<(Box<Touch>, usize, Vec<(DVec3, i32)>)>| {
            let mut fresh = vec![];
            for kind in kinds {
                match kind {
                    Kind::Nodal(n) => out.nodal.push(n),
                    Kind::Point(t, n) => {
                        if !unique.iter().any(|u| u.1 == n && u.2.iter().any(|i| self.same(i.0, t.k))) {
                            let images = self.images(t.k);
                            unique.push((t, n, images));
                            fresh.push(n);
                        }
                    }
                }
            }
            fresh
        };
        add(corners, &mut out, &mut unique);
        add(parallel(&self.exchanged(&special, &bands, p)?, p, look)?, &mut out, &mut unique);
        // ---- where the linear picture predicts a touching point nearby
        let mut active: Vec<usize> = bands.clone().collect();
        for round in 0..6 {
            let shift = [0.37, 0.41, 0.43].map(|x: f64| (x + 0.5 * round as f64 + 0.11 * (round / 2) as f64).fract());
            let mut scan = scan(shift);
            if round == 0 {
                scan.extend(self.axes(&special));
            }
            p.total.store(p.done.load(Ordering::Relaxed) + 4 * scan.len(), Ordering::Relaxed);
            let wide = if round == 0 { 1.5 } else { 3.0 };
            let mut seeds: Vec<Seed> = parallel(&scan, p, |k| self.predict(*k, wide * reach, &active))?;
            // the shortest way first: those predictions are the best
            seeds.sort_by(|a, b| a.0.distance(a.1).total_cmp(&b.0.distance(b.1)));
            p.total.store(p.done.load(Ordering::Relaxed) + 2 * seeds.len(), Ordering::Relaxed);
            add(parallel(&seeds, p, look)?, &mut out, &mut unique);
            if round == 0 {
                continue;
            }
            // the charges of two branches add up to zero over the zone; if not, points are missing.
            // (Lines and planes carry charge as well, and the acoustic branches at Γ are not counted.)
            self.charges(&unique, &mut out, p)?;
            let sum = |n: usize| out.points.iter().filter(|w| w.band == n).flat_map(|w| &w.images).map(|i| i.1).sum::<i32>();
            active = bands.clone().filter(|n| *n > 2 && !out.nodal.contains(n) && sum(*n) != 0).collect();
            if active.is_empty() || thorough {
                break;
            }
        }
        if !thorough {
            out.missing = bands.filter(|n| active.contains(n) || out.unclear.contains(n)).map(|n| (n, 1)).collect();
            out.points.sort_by(|a, b| a.freq.total_cmp(&b.freq));
            return Some(out);
        }
        // ---- every small cube with a charge must contain a point; search again where it does not
        let cubes = self.cubes(bands.clone(), p)?;
        for round in 0..4 {
            self.charges(&unique, &mut out, p)?;
            out.missing.clear();
            let mut starts: Vec<(DVec3, usize)> = vec![];
            for n in bands.clone() {
                let mut clusters = cubes.unexplained(n, &out.points, &|k| if n < 2 { to_plane(k, n).min(self.zone.fold(k).length() - cubes.size()) } else { to_plane(k, n) });
                if round > 0 {
                    // narrow gaps are not resolved by the cubes: measure what is left with a fine surface
                    for c in clusters.iter_mut().filter(|c| c.1 != 0) {
                        if let Some(rest) = self.recheck(&cubes, &c.0, n, &out.points, &|k| to_plane(k, n), p)? {
                            c.1 = rest;
                        }
                    }
                }
                let open = clusters.iter().filter(|c| c.1 != 0).count();
                // where the branches touch along lines, the flux through the faces has no meaning
                let lines = out.nodal.contains(&n) && planes.iter().all(|p| p.0 != n);
                if lines && round > 0 {
                    continue;
                }
                if open > 0 && !lines {
                    out.missing.push((n, open));
                }
                // two opposite charges side by side: a point next to a face, or a close pair; look once
                starts.extend(clusters.into_iter().filter(|c| c.1 != 0 || round == 0).flat_map(|c| c.0).map(|k| (k, n)));
            }
            if starts.is_empty() || (round > 0 && out.missing.is_empty()) || round == 3 {
                break;
            }
            // one of each orbit is enough at first
            if round < 1 {
                let all = starts.clone();
                starts.retain(|s| self.near_representative(s.0, &cubes));
                if starts.is_empty() {
                    starts = all;
                }
            }
            let side = 3 + round;
            p.total.store(p.done.load(Ordering::Relaxed) + 2 * starts.len(), Ordering::Relaxed);
            let found = parallel(&starts, p, |(k, n)| {
                let mut seeds: Vec<Seed> = vec![];
                for c in 0..side * side * side {
                    let f = [c / (side * side), c / side % side, c % side].map(|i| (i as f64 + 0.5) / side as f64 - 0.5);
                    seeds.extend(self.predict(*k + cubes.place(f), f64::MAX, &[*n]));
                }
                seeds.sort_by(|a, b| a.0.distance(a.1).total_cmp(&b.0.distance(b.1)));
                // different predictions in or near the cube
                let size = cubes.size();
                let mut chosen: Vec<Seed> = vec![];
                for s in seeds {
                    if chosen.len() < 10 + 10 * round && s.1.distance(*k) < 1.2 * size && chosen.iter().all(|c| c.1.distance(s.1) > 0.04 * size) {
                        chosen.push(s);
                    }
                }
                chosen.iter().flat_map(&look).collect()
            })?;
            add(found, &mut out, &mut unique);
        }
        for n in bands.filter(|n| out.unclear.contains(n)) {
            if out.missing.iter().all(|m| m.0 != n) {
                out.missing.push((n, 1));
            }
        }
        out.points.sort_by(|a, b| a.freq.total_cmp(&b.freq));
        Some(out)
    }

    /// Touching points that the linear picture predicts from one wave vector.
    fn predict(&self, k: DVec3, reach: f64, bands: &[usize]) -> Vec<Seed> {
        let base = Arc::new(Basis::new(self.m, k));
        let dh = self.m.dh(k);
        let to = |n: usize| k + vec(step(&cone(&dh, &base.v, n), base.e[n + 1] - base.e[n]));
        bands.iter().map(|&n| (k, to(n), n, base.clone())).filter(|s| s.0.distance(s.1) < reach).collect()
    }

    /// Charge in the box around some cubes that the known points do not explain. Some(None): cannot be told.
    fn recheck(&self, cubes: &Cubes, group: &[DVec3], n: usize, points: &[Weyl], to_plane: &dyn Fn(DVec3) -> f64, p: &Progress) -> Option<Option<i32>> {
        let units = |k: DVec3| [0, 1, 2].map(|i| (k - group[0]).dot(cubes.a[i])).map(|x| x - x.round());
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for k in group {
            for (i, x) in units(*k).into_iter().enumerate() {
                // a little larger: points very near to a face
                lo[i] = lo[i].min(x - 0.63 / cubes.n[i] as f64);
                hi[i] = hi[i].max(x + 0.61 / cubes.n[i] as f64);
            }
        }
        if (0..3).any(|i| (hi[i] - lo[i]) * cubes.n[i] as f64 > 4.5) {
            return Some(None);
        }
        let place = |f: [f64; 3]| group[0] + (0..3).map(|i| cubes.b[i] * f[i]).sum::<DVec3>();
        let middle = place([0, 1, 2].map(|i| 0.5 * (lo[i] + hi[i])));
        let size = (0..3).map(|i| cubes.b[i].length() * (hi[i] - lo[i])).fold(0.0, f64::max);
        if to_plane(middle) < 0.5 * size {
            return Some(Some(0));
        }
        let inside = |k: DVec3| units(k).iter().enumerate().all(|(i, x)| *x > lo[i] && *x < hi[i]);
        let known: i32 = points.iter().filter(|w| w.band == n).flat_map(|w| &w.images).filter(|i| inside(i.0)).map(|i| i.1).sum();
        let left = cubes.b[0].dot(cubes.b[1].cross(cubes.b[2])) < 0.0;
        let mut before = None;
        for fine in [10.0, 17.0, 25.0] {
            let m = [0, 1, 2].map(|i| ((hi[i] - lo[i]) * cubes.n[i] as f64 * fine).ceil() as usize);
            let (mut sum, mut largest) = (0.0, 0.0f64);
            for axis in 0..3 {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                for (side, sign) in [(lo[axis], -1.0), (hi[axis], 1.0)] {
                    let wide = m[u] + 1;
                    let sites: Vec<(usize, usize)> = (0..=m[v]).flat_map(|j| (0..wide).map(move |i| (i, j))).collect();
                    p.total.fetch_add(sites.len(), Ordering::Relaxed);
                    let state = parallel(&sites, p, |(i, j)| {
                        let mut f = [0.0; 3];
                        f[axis] = side;
                        f[u] = lo[u] + (hi[u] - lo[u]) * *i as f64 / m[u] as f64;
                        f[v] = lo[v] + (hi[v] - lo[v]) * *j as f64 / m[v] as f64;
                        vec![eigen(self.m.h(place(f))).1.columns(0, n + 1).into_owned()]
                    })?;
                    let link = |a: usize, b: usize| (state[a].adjoint() * &state[b]).determinant();
                    for j in 0..m[v] {
                        for i in 0..m[u] {
                            let o = j * wide + i;
                            let f = -(link(o, o + 1) * link(o + 1, o + 1 + wide) * link(o + 1 + wide, o + wide) * link(o + wide, o)).arg();
                            largest = largest.max(f.abs());
                            sum += sign * f;
                        }
                    }
                }
            }
            let charge = (sum / (2.0 * PI)).round() as i32;
            if largest < 0.6 * PI || before.replace(charge) == Some(charge) {
                return Some(Some(if left { -charge } else { charge } - known));
            }
        }
        Some(None)
    }

    fn near_representative(&self, k: DVec3, cubes: &Cubes) -> bool {
        self.representative(k) || (0..8).any(|c| self.representative(k + cubes.place([0, 1, 2].map(|i| if c >> i & 1 == 1 { 0.5 } else { -0.5 }))))
    }

    /// The charge inside every cube of a mesh over the whole zone, from the flux of the Berry curvature
    /// through its faces (Fukui, Hatsugai, Suzuki 2005). It needs no search, so nothing is overlooked
    /// except opposite charges in the same cube.
    fn cubes(&self, bands: std::ops::Range<usize>, p: &Progress) -> Option<Cubes> {
        let b = self.zone.b;
        let n = b.map(|b| ((2.2 * b.length() / (2.0 * self.spacing)).ceil() as usize).max(8));
        let shift = [0.0173, 0.0229, 0.0087];
        // layers across the longest direction need the least memory
        let z = (0..3).max_by_key(|i| n[*i]).unwrap();
        let (x, y) = ((z + 1) % 3, (z + 2) % 3);
        let wide = n[x] + 1;
        let sites: Vec<(usize, usize)> = (0..=n[y]).flat_map(|j| (0..wide).map(move |i| (i, j))).collect();
        p.total.store(p.done.load(Ordering::Relaxed) + 2 * sites.len() * (n[z] + 1), Ordering::Relaxed);
        let (from, count, last) = (bands.start, bands.len(), bands.end);
        let layer = |l: usize| {
            parallel(&sites, p, |(i, j)| {
                let k = b[x] * (*i as f64 / n[x] as f64 + shift[x]) + b[y] * (*j as f64 / n[y] as f64 + shift[y]) + b[z] * (l as f64 / n[z] as f64 + shift[z]);
                vec![eigen(self.m.h(k)).1.columns(0, last).into_owned()]
            })
        };
        // phase of the determinant of the lowest m vectors, for every m: a by-product of the elimination
        let link = |a: &DMatrix<C>, b: &DMatrix<C>| {
            let mut m = a.adjoint() * b;
            let (mut phase, mut out) = (C::new(1.0, 0.0), Vec::with_capacity(count));
            for c in 0..last {
                let d = m[(c, c)];
                phase *= if d.norm() > 1e-300 { d / C::new(d.norm(), 0.0) } else { C::new(1.0, 0.0) };
                if c >= from {
                    out.push(phase);
                }
                for j in c + 1..last {
                    let f = m[(c, j)] / d;
                    for i in c + 1..last {
                        let x = m[(i, c)] * f;
                        m[(i, j)] -= x;
                    }
                }
            }
            out
        };
        type Links = Vec<Vec<C>>;
        let at = |i: usize, j: usize| j * wide + i;
        let none = || vec![C::new(1.0, 0.0); count];
        let inside = |v: &Vec<DMatrix<C>>| -> Option<(Links, Links)> {
            let l = parallel(&sites, p, |(i, j)| {
                let u = if *i < n[x] { link(&v[at(*i, *j)], &v[at(i + 1, *j)]) } else { none() };
                let w = if *j < n[y] { link(&v[at(*i, *j)], &v[at(*i, j + 1)]) } else { none() };
                vec![(u, w)]
            })?;
            Some(l.into_iter().unzip())
        };
        let flux = |a: C, b: C, c: C, d: C| -(a * b * c.conj() * d.conj()).arg();
        let mut charge = vec![0i8; n[0] * n[1] * n[2] * count];
        let mut below = layer(0)?;
        let (mut ux, mut uy) = inside(&below)?;
        for l in 0..n[z] {
            let above = layer(l + 1)?;
            let (vx, vy) = inside(&above)?;
            let up = parallel(&sites, p, |(i, j)| vec![link(&below[at(*i, *j)], &above[at(*i, *j)])])?;
            for j in 0..n[y] {
                for i in 0..n[x] {
                    let (o, ox, oy, oxy) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
                    let mut c = [0; 3];
                    (c[x], c[y], c[z]) = (i, j, l);
                    for m in 0..count {
                        let xy = |a: &Links, b: &Links| flux(a[o][m], b[ox][m], a[oy][m], b[o][m]);
                        let yz = |f: usize, t: usize| flux(uy[f][m], up[t][m], vy[f][m], up[f][m]);
                        let zx = |f: usize, t: usize| flux(up[f][m], vx[f][m], up[t][m], ux[f][m]);
                        let sum = xy(&vx, &vy) - xy(&ux, &uy) + yz(ox, oxy) - yz(o, oy) + zx(oy, oxy) - zx(o, ox);
                        charge[(((c[0] * n[1]) + c[1]) * n[2] + c[2]) * count + m] = (sum / (2.0 * PI)).round() as i8;
                    }
                }
            }
            (below, ux, uy) = (above, vx, vy);
        }
        // the axes may form a left-handed system
        if b[0].dot(b[1].cross(b[2])) < 0.0 {
            charge.iter_mut().for_each(|c| *c = -*c);
        }
        Some(Cubes { n, shift, b, a: self.zone.lattice(), first: from, count, charge })
    }

    /// The Weyl points among the isolated touching points.
    fn charges(&self, unique: &[(Box<Touch>, usize, Vec<(DVec3, i32)>)], out: &mut Found, p: &Progress) -> Option<()> {
        let index: Vec<usize> = (0..unique.len()).collect();
        // no other touching point of these branches inside the sphere
        let radius = |i: usize, real: &dyn Fn(usize) -> bool| {
            let (t, n, _) = &unique[i];
            let others = unique.iter().enumerate().filter(|(o, u)| u.1 == *n && real(*o)).flat_map(|(_, u)| &u.2);
            let others = others.map(|o| self.zone.fold(o.0 - t.k).length()).filter(|d| *d > 2e-4 * self.zone.radius);
            others.fold((0.03 * self.zone.radius).min(0.5 * self.to_plane(t.k, *n)), |r, d| r.min(0.4 * d))
        };
        // unclear when something else is close: a smaller sphere. If that fails, the cubes will show it.
        let charge = |i: usize, r: f64| {
            let (t, n, _) = &unique[i];
            let before = self.charged.lock().unwrap().iter().find(|c| c.0 == *n && c.1 == t.k && c.2 == r).map(|c| c.3);
            before.unwrap_or_else(|| {
                let c = [1.0, 0.6, 0.4, 0.2, 0.1, 0.05, 0.03, 0.015].iter().find_map(|f| self.charge(t, *n, f * r));
                self.charged.lock().unwrap().push((*n, t.k, r, c));
                c
            })
        };
        p.total.fetch_add(index.len(), Ordering::Relaxed);
        let first: Vec<(f64, Option<i32>)> = parallel(&index, p, |i| {
            let r = radius(*i, &|_| true);
            vec![(r, charge(*i, r))]
        })?;
        out.unclear = index.iter().filter(|i| first[**i].1.is_none()).map(|i| unique[*i].1).collect();
        // a narrow gap without a charge is not a point and must not disturb its neighbours
        let real = |i: usize| first[i].1 != Some(0);
        let points = parallel(&index, p, |i| {
            let (t, n, images) = &unique[*i];
            let r = radius(*i, &real);
            let Some(charge) = (if r > first[*i].0 { charge(*i, r) } else { first[*i].1 }) else { return vec![] };
            if charge == 0 {
                return vec![];
            }
            let tilted = charge.abs() == 1 && t.cone.j.transpose().try_inverse().is_some_and(|j| (j * t.cone.tilt).norm() > 1.0);
            let f = |i: usize| self.m.frequency(t.e[i]);
            let images = images.iter().map(|(k, s)| (*k, s * charge)).collect();
            vec![Weyl { band: *n, freq: 0.5 * (f(*n) + f(n + 1)), charge, tilted, images }]
        })?;
        out.points = points;
        out.nodal.sort();
        out.nodal.dedup();
        Some(())
    }

    /// 0: an isolated point; 1, 2: the branches touch along a line or a plane through it.
    fn nodal(&self, t: &Touch, n: usize) -> usize {
        let svd = t.cone.j.svd(false, true);
        let (s, Some(v)) = (svd.singular_values, svd.v_t) else { return 0 };
        let flat: Vec<DVec3> = (0..3).filter(|i| s[*i] < 1e-2 * s.max()).map(|i| DVec3::new(v[(i, 0)], v[(i, 1)], v[(i, 2)])).collect();
        let r = 0.02 * self.zone.radius;
        // along a line or plane the branches touch everywhere, not only at a few points close by
        let goes_on = |u: &&DVec3| [1.0, -1.0, 0.63, -0.63, 0.37, -0.37].iter().all(|s: &f64| {
            let d = r * s.abs();
            self.refine(t.k + **u * (r * s), n, 0.3 * d).is_some()
        });
        let lines = flat.iter().filter(goes_on).count();
        // a triple Weyl point opens so slowly beside its axis that it looks like a line or plane
        if lines > 0 && flat.len() == 2 {
            let radius = (0.03 * self.zone.radius).min(0.5 * self.to_plane(t.k, n));
            if [1.0, 0.6, 0.4, 0.25, 0.1].into_iter().any(|r| self.charge(t, n, r * radius).is_some_and(|c| c.abs() > 1)) {
                return 0;
            }
        }
        lines
    }

    /// Flux of the Berry curvature of the lower branches through a small sphere, in units of 2π.
    /// None if the branches touch on the sphere too or the result depends on its radius.
    fn charge(&self, t: &Touch, n: usize, radius: f64) -> Option<i32> {
        let s = t.cone.j.singular_values();
        let f = |i: usize| self.m.frequency(t.e[i]);
        let set: Vec<usize> = (0..t.e.len()).filter(|i| (f(*i) - f(n)).abs() < 1e-5 || *i == n + 1).collect();
        if set.len() == 2 && s.min() > 0.02 * s.max() {
            return Some(t.cone.j.determinant().signum() as i32);
        }
        let fit = Fit::new(self.m, t, &set, radius)?;
        let a = self.flux(radius, n + 1 - set[0], &|d| fit.at(d))?;
        (self.flux(0.5 * radius, n + 1 - set[0], &|d| fit.at(d))? == a).then_some(a)
    }

    /// `state`: eigenvalues and eigenvectors of the branches that meet, at a distance from the point;
    /// `low` of them are below the gap.
    /// Near a triple point the vectors turn within a thousandth of a radian: patches are divided
    /// wherever neighbouring vectors differ.
    fn flux(&self, radius: f64, low: usize, state: &dyn Fn(DVec3) -> (Vec<f64>, DMatrix<C>)) -> Option<i32> {
        const THETA: usize = 24;
        const PHI: usize = 48;
        let count = std::cell::Cell::new(0);
        let at = |i: f64, j: f64| {
            count.set(count.get() + 1);
            let (st, ct) = (PI * i / THETA as f64).sin_cos();
            let (sp, cp) = (2.0 * PI * (j + 0.3) / PHI as f64).sin_cos();
            let (e, v) = state(DVec3::new(st * cp, st * sp, ct) * radius);
            (e[low] - e[low - 1], std::rc::Rc::new(v.columns(0, low).into_owned()))
        };
        let grid: Vec<Vec<_>> = (0..=THETA).map(|i| (0..PHI).map(|j| at(i as f64, j as f64)).collect()).collect();
        let largest = grid.iter().flatten().map(|x| x.0).fold(0.0, f64::max);
        // the smallest gap on the sphere, between the points of the grid
        let mut order: Vec<(f64, usize, usize)> = (0..=THETA).flat_map(|i| (0..PHI).map(move |j| (i, j))).map(|(i, j)| (grid[i][j].0, i, j)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (g, i, j) in order.into_iter().take(3) {
            let (mut best, mut x, mut y, mut h) = (g, i as f64, j as f64, 0.5);
            while h > 1e-8 && best > 3e-8 * largest {
                let next = [(h, 0.0), (-h, 0.0), (0.0, h), (0.0, -h)].map(|(a, b)| (at(x + a, y + b).0, x + a, y + b));
                let next = next.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
                if next.0 < 0.98 * best {
                    (best, x, y) = next;
                } else {
                    h *= 0.5;
                }
            }
            // a line through the sphere closes the gap completely; a triple point leaves more
            if best < 1e-7 * largest {
                return None;
            }
        }
        let link = |a: &DMatrix<C>, b: &DMatrix<C>| (a.adjoint() * b).determinant();
        let mut sum = 0.0;
        let mut todo = vec![];
        for i in 0..THETA {
            for j in 0..PHI {
                let v = |i: usize, j: usize| grid[i][j % PHI].1.clone();
                todo.push((i as f64, j as f64, 1.0f64, 1.0f64, [v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)]));
            }
        }
        while let Some((i, j, h, w, c)) = todo.pop() {
            let l = [link(&c[0], &c[1]), link(&c[1], &c[2]), link(&c[2], &c[3]), link(&c[3], &c[0])];
            let (down, across) = (l[0].norm().min(l[2].norm()), l[1].norm().min(l[3].norm()));
            if down.min(across) > 0.95 {
                sum += (l[0] * l[1] * l[2] * l[3]).arg();
                continue;
            }
            if count.get() > 300_000 || h.min(w) < 1e-9 {
                return None;
            }
            let [a, b, c, d] = c;
            if down < across {
                let (l, r) = (at(i + 0.5 * h, j).1, at(i + 0.5 * h, j + w).1);
                todo.push((i, j, 0.5 * h, w, [a, l.clone(), r.clone(), d]));
                todo.push((i + 0.5 * h, j, 0.5 * h, w, [l, b, c, r]));
            } else {
                let (t, u) = (at(i, j + 0.5 * w).1, at(i + h, j + 0.5 * w).1);
                todo.push((i, j, h, 0.5 * w, [a, b, u.clone(), t.clone()]));
                todo.push((i, j + 0.5 * w, h, 0.5 * w, [t, u, c, d]));
            }
        }
        // with this sign H = +k·σ has the charge +1
        let charge = -sum / (2.0 * PI);
        ((charge - charge.round()).abs() < 0.2).then_some(charge.round() as i32)
    }
}

/// Matrices up to this size are solved directly.
const SMALL: usize = 24;

/// The full solution at one wave vector.
struct Basis {
    k: DVec3,
    e: Vec<f64>,
    v: DMatrix<C>,
}

impl Basis {
    fn new<M: Model>(m: &M, k: DVec3) -> Self {
        let (e, v) = eigen(m.h(k));
        Self { k, e, v }
    }
}

/// The matrix of a few branches around a pair, valid near the wave vector where the full one was solved.
/// The other branches act in second order.
struct Small {
    inside: DMatrix<C>,
    outside: DMatrix<C>,
    /// 1 / (energy of the pair - energy of the other branch)
    weight: Vec<f64>,
    /// Place of the lower branch of the pair.
    at: usize,
}

impl Small {
    fn new(b: &Basis, n: usize) -> Self {
        const MORE: usize = 5;
        let (lo, hi) = (n.saturating_sub(MORE), (n + 2 + MORE).min(b.e.len()));
        let rest: Vec<usize> = (0..lo).chain(hi..b.e.len()).collect();
        let energy = 0.5 * (b.e[n] + b.e[n + 1]);
        Self {
            inside: b.v.columns(lo, hi - lo).into_owned(),
            outside: b.v.select_columns(rest.iter()),
            weight: rest.iter().map(|i| 1.0 / (energy - b.e[*i])).collect(),
            at: n - lo,
        }
    }

    /// Distance of the two eigenvalues and the two eigenvectors.
    fn pair(&self, h: &DMatrix<C>) -> (f64, DMatrix<C>) {
        let hp = h * &self.inside;
        let coupling = self.outside.adjoint() * &hp;
        let mixed = DMatrix::from_fn(coupling.nrows(), coupling.ncols(), |i, j| coupling[(i, j)] * C::new(self.weight[i], 0.0));
        let (e, u) = eigen(self.inside.adjoint() * &hp + coupling.adjoint() * &mixed);
        let u = u.columns(self.at, 2);
        let mut v = &self.inside * u + &self.outside * (mixed * u);
        for mut c in v.column_iter_mut() {
            c /= C::new(c.norm(), 0.0);
        }
        (e[self.at + 1] - e[self.at], v)
    }
}

/// The matrix of only those branches that meet at a point, as a polynomial of the fourth degree inside a
/// sphere. It has their exact eigenvalues, and is much faster to evaluate than the full matrix.
struct Fit {
    radius: f64,
    terms: Vec<DMatrix<C>>,
}

impl Fit {
    /// None if other branches mix with these inside the sphere.
    fn new<M: Model>(m: &M, t: &Touch, set: &[usize], radius: f64) -> Option<Self> {
        let n = set.len();
        let inside = t.v.select_columns(set.iter());
        let exact = |d: DVec3| {
            let (e, v) = eigen(m.h(t.k + d));
            // the same branches there, turned as little as possible into the vectors at the point
            let svd = (inside.adjoint() * v.select_columns(set.iter())).svd(true, true);
            if svd.singular_values.min() < 0.7 {
                return None;
            }
            let u = svd.u? * svd.v_t?;
            let energies = DMatrix::from_fn(n, n, |i, j| C::new(if i == j { e[set[i]] - t.e[set[0]] } else { 0.0 }, 0.0));
            Some(&u * energies * u.adjoint())
        };
        // evenly spread points (Halton) in the ball
        let halton = |mut i: usize, b: usize| {
            let (mut f, mut x) = (1.0, 0.0);
            while i > 0 {
                f /= b as f64;
                x += f * (i % b) as f64;
                i /= b;
            }
            2.0 * x - 1.0
        };
        // on the surface first: other branches show up there, and the rest is not needed then
        let mut points: Vec<DVec3> = (0..30).map(|i| {
            let z = (2 * i + 1) as f64 / 30.0 - 1.0;
            let (s, c) = (i as f64 * 2.399963).sin_cos();
            DVec3::new((1.0 - z * z).sqrt() * c, (1.0 - z * z).sqrt() * s, z)
        }).collect();
        points.extend((1..).map(|i| DVec3::new(halton(i, 2), halton(i, 3), halton(i, 5))).filter(|u| u.length() <= 1.0).take(34));
        let rows: Vec<Vec<f64>> = points.iter().map(|u| monomials(*u)).collect();
        let count = rows[0].len();
        let inverse = DMatrix::from_fn(points.len(), count, |i, j| rows[i][j]).pseudo_inverse(1e-10).ok()?;
        let samples = points.iter().map(|u| exact(*u * radius)).collect::<Option<Vec<_>>>()?;
        let term = |c: usize| samples.iter().enumerate().fold(DMatrix::zeros(n, n), |sum, (i, h)| sum + h * C::new(inverse[(c, i)], 0.0));
        Some(Self { radius, terms: (0..count).map(term).collect() })
    }

    fn at(&self, d: DVec3) -> (Vec<f64>, DMatrix<C>) {
        let n = self.terms[0].nrows();
        let h = monomials(d / self.radius).into_iter().zip(&self.terms).fold(DMatrix::<C>::zeros(n, n), |sum, (x, t)| sum + t * C::new(x, 0.0));
        eigen((&h + h.adjoint()) * C::new(0.5, 0.0))
    }
}

/// x^a y^b z^c with a + b + c ≤ 4.
fn monomials(u: DVec3) -> Vec<f64> {
    let mut out = Vec::with_capacity(35);
    for a in 0..=4 {
        for b in 0..=4 - a {
            for c in 0..=4 - a - b {
                out.push(u.x.powi(a) * u.y.powi(b) * u.z.powi(c));
            }
        }
    }
    out
}

/// Work on all items with all processor threads; None if stopped.
pub fn parallel<T: Sync, R: Send>(items: &[T], p: &Progress, f: impl Fn(&T) -> Vec<R> + Sync) -> Option<Vec<R>> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(1); // the window stays responsive
    let out = Mutex::new(vec![]);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() || p.stop.load(Ordering::Relaxed) {
                    break;
                }
                let r = f(&items[i]);
                out.lock().unwrap().push((i, r));
                p.done.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    if p.stop.load(Ordering::Relaxed) {
        return None;
    }
    let mut out = out.into_inner().unwrap();
    out.sort_by_key(|x| x.0);
    Some(out.into_iter().flat_map(|x| x.1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// H = t·k + d(k)·σ in a cubic crystal with a = 1 Å.
    struct Two<F: Fn(DVec3) -> [f64; 4] + Sync>(F);

    impl<F: Fn(DVec3) -> [f64; 4] + Sync> Model for Two<F> {
        fn size(&self) -> usize {
            2
        }
        fn h(&self, k: DVec3) -> DMatrix<C> {
            let [x, y, z, t] = (self.0)(k);
            DMatrix::from_row_slice(2, 2, &[C::new(t + z, 0.0), C::new(x, -y), C::new(x, y), C::new(t - z, 0.0)])
        }
        fn dh(&self, k: DVec3) -> [DMatrix<C>; 3] {
            [DVec3::X, DVec3::Y, DVec3::Z].map(|u| (self.h(k + u * 1e-5) - self.h(k - u * 1e-5)) * C::new(5e4, 0.0))
        }
        fn frequency(&self, e: f64) -> f64 {
            e + 10.0
        }
    }

    const CUBE: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn search<M: Model>(m: &M, rotations: Vec<Matrix3<f64>>) -> Found {
        let z = Zone::new(&CUBE);
        Search::new(m, &z, rotations, 0.11).run(0..1, true, &Progress::default()).unwrap()
    }

    /// sin x σx + sin y σy + sin z σz: a Weyl point at every point with all coordinates 0 or 1/2,
    /// with the charge (-1)^(number of halves).
    #[test]
    fn eight_points_with_known_charges() {
        let m = Two(|k| [(2.0 * PI * k.x).sin(), (2.0 * PI * k.y).sin(), (2.0 * PI * k.z).sin(), 0.0]);
        let f = search(&m, vec![Matrix3::identity()]);
        assert_eq!((f.points.len(), f.nodal.len(), f.missing.len()), (8, 0, 0));
        for w in &f.points {
            let halves = w.images[0].0.to_array().iter().filter(|x| x.abs() > 0.25).count();
            assert_eq!(w.charge, if halves % 2 == 0 { 1 } else { -1 });
            assert!(!w.tilted && (w.freq - 10.0).abs() < 1e-9 && w.images.len() == 1);
        }
    }

    /// Points at general places; symmetric under q -> -q, so each has a partner of the same charge.
    #[test]
    fn points_at_general_places() {
        let c = |x: f64| (2.0 * PI * x).cos();
        let m = Two(move |k| [c(k.x) - c(0.13), c(k.y) - c(0.21), (2.0 * PI * (k.x + k.y + k.z)).sin() * 0.3 + (2.0 * PI * k.z).sin(), 0.0]);
        // not symmetric itself: search the whole zone by leaving out nothing
        let f = search(&m, vec![Matrix3::identity()]);
        for w in &f.points {
            let k = w.images[0].0;
            assert!((k.x.abs() - 0.13).abs() < 1e-6 && (k.y.abs() - 0.21).abs() < 1e-6, "{k}");
            // the partner that the symmetry q -> -q predicts is a Weyl point, too
            assert_eq!(w.images.len(), 2);
        }
        assert!(f.points.len() == 4 && f.nodal.is_empty() && f.missing.is_empty(), "{:?}", f.points);
    }

    #[test]
    fn lines_and_planes_are_not_points() {
        let s = |x: f64| (2.0 * PI * x).sin();
        let line = search(&Two(move |k| [s(k.x), 0.0, s(k.y), 0.0]), vec![Matrix3::identity()]);
        assert!(line.points.is_empty() && line.nodal == [0], "{line:?}");
        let plane = search(&Two(move |k| [0.0, 0.0, s(k.z), 0.0]), vec![Matrix3::identity()]);
        assert!(plane.points.is_empty() && plane.nodal == [0], "{plane:?}");
        // a gap everywhere
        let gap = search(&Two(move |k| [s(k.x), s(k.y), 2.5 + s(k.z), 0.0]), vec![Matrix3::identity()]);
        assert!(gap.points.is_empty() && gap.nodal.is_empty());
    }

    /// (kx + i ky)² : charge 2 on the axis z.
    #[test]
    fn double_points_and_tilted_cones() {
        let (s, c) = (|x: f64| (2.0 * PI * x).sin(), |x: f64| (2.0 * PI * x).cos());
        let f = search(&Two(move |k| [c(k.x) - c(k.y), s(k.x) * s(k.y), s(k.z) + 0.0 * k.x + 3.0 * (2.0 - c(k.x) - c(k.y)), 0.0]), vec![Matrix3::identity()]);
        let on_axis: Vec<&Weyl> = f.points.iter().filter(|w| w.images[0].0.x.abs() < 1e-4 && w.images[0].0.y.abs() < 1e-4).collect();
        assert!(on_axis.len() == 2 && on_axis.iter().all(|w| w.charge.abs() == 2) && on_axis[0].charge == -on_axis[1].charge, "{f:?}");
        let tilt = search(&Two(move |k| [s(k.x), s(k.y), s(k.z), 1.4 * s(k.z)]), vec![Matrix3::identity()]);
        assert!(tilt.points.len() == 8 && tilt.points.iter().all(|w| w.tilted));
    }

    /// Both ways to the charge give the same sign.
    #[test]
    fn flux_and_determinant_agree() {
        for s in [1.0, -1.0] {
            let m = Two(move |k| [k.x + 0.3 * k.z, 0.7 * k.y, s * k.z + 0.2 * k.x, 0.1 * k.y]);
            let z = Zone::new(&CUBE);
            let g = Search::new(&m, &z, vec![Matrix3::identity()], 0.1);
            let t = g.refine(DVec3::new(0.01, 0.02, -0.01), 0, 0.2).unwrap();
            assert_eq!(g.charge(&t, 0, 0.01), Some(s as i32));
            let fit = Fit::new(&m, &t, &[0, 1], 0.01).unwrap();
            assert_eq!(g.flux(0.01, 1, &|d| fit.at(d)), Some(s as i32));
        }
    }
    /// Two branches whose angular momentum differs by three, as on a sixfold axis; the charge changes sign
    /// where both cubic terms are equal, and the curvature is then concentrated in narrow valleys.
    #[test]
    fn triple_points() {
        for (b, charge) in [(0.0, 3), (0.9, 3), (0.97, 3), (0.998, 3), (1.002, -3), (1.03, -3), (2.0, -3)] {
            let m = Two(move |k| {
                let (re, im) = (k.x.powi(3) - 3.0 * k.x * k.y * k.y, 3.0 * k.x * k.x * k.y - k.y.powi(3));
                [5.0 * (1.0 + b) * re, 5.0 * (1.0 - b) * im, k.z, 0.0]
            });
            let z = Zone::new(&CUBE);
            let g = Search::new(&m, &z, vec![Matrix3::identity()], 0.1);
            let t = g.touch(DVec3::ZERO, 0);
            assert_eq!(g.charge(&t, 0, 0.02), Some(charge), "{b}");
            assert_eq!(g.nodal(&t, 0), 0, "{b}");
        }
    }
    /// A mirror plane reverses the charge, so nothing on it can be a Weyl point.
    #[test]
    fn no_charge_on_a_mirror_plane() {
        let m = Two(|k| [(2.0 * PI * k.x).sin(), (2.0 * PI * k.y).sin(), (2.0 * PI * k.z).sin(), 0.0]);
        let z = Zone::new(&CUBE);
        let mirror = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
        let g = Search::new(&m, &z, vec![Matrix3::identity(), mirror], 0.1);
        for (k, on) in [([0.1, 0.2, 0.0], true), ([0.1, 0.2, 0.5], true), ([0.0, 0.5, 0.2], true), ([0.1, 0.2, 0.3], false)] {
            assert_eq!(g.mirrored(DVec3::from_array(k)), on, "{k:?}");
        }
    }
    /// Two branches with a Weyl point among 38 others that mix with them.
    struct Many;

    impl Model for Many {
        fn size(&self) -> usize {
            40
        }
        fn h(&self, k: DVec3) -> DMatrix<C> {
            let mut m = DMatrix::from_fn(40, 40, |i, j| {
                let (i, j) = (i.min(j), i.max(j));
                let f = (i * 7 + j * 3) as f64;
                let mix = 0.3 * ((f + 1.0).sin() * (2.0 * PI * k.x).sin() + (f + 2.0).sin() * (2.0 * PI * k.y).sin() + (f + 3.0).sin() * (2.0 * PI * k.z).sin());
                C::new(if i == j { (i as f64 - 20.0) * if i == 20 { 0.0 } else { 1.0 } } else { mix }, 0.0)
            });
            m[(20, 20)] = C::new((2.0 * PI * k.z).cos() - 0.3, 0.0);
            m[(21, 21)] = C::new(0.3 - (2.0 * PI * k.z).cos(), 0.0);
            m[(20, 21)] = C::new((2.0 * PI * k.x).sin(), -(2.0 * PI * k.y).sin());
            m[(21, 20)] = m[(20, 21)].conj();
            m
        }
        fn dh(&self, k: DVec3) -> [DMatrix<C>; 3] {
            [DVec3::X, DVec3::Y, DVec3::Z].map(|u| (self.h(k + u * 1e-5) - self.h(k - u * 1e-5)) * C::new(5e4, 0.0))
        }
        fn frequency(&self, e: f64) -> f64 {
            e
        }
    }

    #[test]
    fn small_matrix_leads_to_the_same_point() {
        let z = Zone::new(&CUBE);
        let g = Search::new(&Many, &z, vec![Matrix3::identity()], 0.1);
        let t = g.refine(DVec3::new(0.03, -0.02, 0.17), 20, 0.3).unwrap();
        let (e, _) = eigen(Many.h(t.k));
        assert!((e[21] - e[20]).abs() < 2e-6 && e[20] - e[19] > 0.1, "{:?}", &e[18..23]);
        // and the small matrix agrees with the full one a little beside
        let base = Basis::new(&Many, t.k);
        let k = t.k + DVec3::new(0.004, 0.003, -0.005);
        let (gap, v) = Small::new(&base, 20).pair(&Many.h(k));
        let (e, w) = eigen(Many.h(k));
        assert!((gap / (e[21] - e[20]) - 1.0).abs() < 1e-2, "{gap} {}", e[21] - e[20]);
        assert!((w.column(20).dotc(&v.column(0))).norm() > 0.999);
    }
}
