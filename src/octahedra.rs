//! Finds the coordination octahedra of a structure.
use crate::data::Dataset;
use crate::elements::electronegativity;
use crate::physics::{norm, Pattern};
use std::f64::consts::TAU;

/// A corner: atom of the unit cell and the cell it is in, relative to the cell of the centre.
pub type Corner = (usize, [i32; 3]);

pub struct Octahedron {
    pub centre: usize,
    /// Opposite corners follow each other: (0, 1), (2, 3), (4, 5).
    pub corners: [Corner; 6],
}

/// Corner numbers of the 8 faces (one corner of every opposite pair) and the 12 edges.
pub fn faces() -> impl Iterator<Item = [usize; 3]> {
    (0..8).map(|k| [k & 1, 2 + (k >> 1 & 1), 4 + (k >> 2 & 1)])
}
pub fn edges() -> impl Iterator<Item = [usize; 2]> {
    (0..6).flat_map(|a| (a + 1..6).map(move |b| [a, b])).filter(|[a, b]| a / 2 != b / 2)
}

/// What counts as an octahedron.
#[derive(Clone, Copy, PartialEq)]
pub struct Limits {
    /// Longest distance from the centre to a corner, Å.
    pub distance: f64,
    /// Accept strong distortions, and a seventh neighbour about as close as the sixth.
    pub distorted: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self { distance: 4.0, distorted: false }
    }
}

/// Automatic choice of the corners: elements more electronegative than the centre.
pub fn usual_corner(centre: &str, corner: &str) -> bool {
    matches!((electronegativity(centre), electronegativity(corner)), (Some(a), Some(b)) if b > a)
}

/// Octahedra around the atoms of element `centre`; `corner` tells which elements may be corners.
/// The six nearest of those atoms must form three opposite pairs, so elongated (Jahn-Teller)
/// octahedra are found too. If there is none, the reason for the first atom is returned.
pub fn find(d: &Dataset, centre: &str, corner: impl Fn(&str) -> bool, lim: Limits) -> Result<Vec<Octahedron>, &'static str> {
    let sites: Vec<usize> = (0..d.nat).filter(|s| corner(&d.symbols[*s])).collect();
    if sites.is_empty() {
        return Err("choose the corners");
    }
    let mut why = "";
    let mut out = vec![];
    for c in (0..d.nat).filter(|c| d.symbols[*c] == centre) {
        match around(d, &sites, c, lim) {
            Ok(o) => out.push(o),
            Err(e) if why.is_empty() => why = e,
            Err(_) => {}
        }
    }
    if out.is_empty() { Err(why) } else { Ok(out) }
}

fn around(d: &Dataset, sites: &[usize], c: usize, lim: Limits) -> Result<Octahedron, &'static str> {
    let mut near: Vec<(f64, [f64; 3], Corner)> = vec![];
    for &s in sites {
        // the shifts are counted from the image nearest in fractional coordinates
        let df = [0, 1, 2].map(|k| d.frac[3 * s + k] - d.frac[3 * c + k]);
        for n in 0..125 {
            let shift = [n % 5 - 2, n / 5 % 5 - 2, n / 25 - 2];
            let n = [0, 1, 2].map(|k| shift[k] - df[k].round() as i32);
            if s == c && n == [0; 3] {
                continue; // the centre itself
            }
            let f = [0, 1, 2].map(|k| df[k] + n[k] as f64);
            let v = [0, 1, 2].map(|x| (0..3).map(|k| f[k] * d.lattice[k][x]).sum());
            near.push((norm(v), v, (s, n)));
        }
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (ratio, gap, opposite, right) = if lim.distorted { (2.2, 1.0, -0.5, 0.77) } else { (1.6, 1.08, -0.8, 0.6) };
    if near.len() < 7 || near[5].0 > lim.distance {
        return Err("fewer than six near enough");
    }
    if near[0].0 < 0.5 {
        return Err("a corner lies on the centre");
    }
    // the seventh neighbour must be clearly further away: otherwise it is another polyhedron
    if near[6].0 < gap * near[5].0 {
        return Err("more than six neighbours");
    }
    const SHAPE: &str = "another shape";
    if near[5].0 > ratio * near[0].0 {
        return Err(SHAPE);
    }
    let cos = |a: usize, b: usize| (0..3).map(|k| near[a].1[k] * near[b].1[k]).sum::<f64>() / (near[a].0 * near[b].0);
    let mut order = vec![];
    for a in 0..6 {
        if order.contains(&a) {
            continue;
        }
        let b = (0..6).filter(|b| *b != a && !order.contains(b)).min_by(|x, y| cos(a, *x).total_cmp(&cos(a, *y))).ok_or(SHAPE)?;
        if cos(a, b) > opposite {
            return Err(SHAPE); // the angle is too far from 180 degrees
        }
        order.extend([a, b]);
    }
    if edges().any(|[a, b]| cos(order[a], order[b]).abs() >= right) {
        return Err(SHAPE);
    }
    Ok(Octahedron { centre: c, corners: std::array::from_fn(|k| near[order[k]].2) })
}

/// Position and displacement (re, im) of atom `s` in any cell `n`, also outside the displayed block:
/// a translation by n multiplies the displacement by exp(2πi q·n).
pub fn image(d: &Dataset, p: &Pattern, iq: usize, s: usize, n: [i32; 3]) -> [[f64; 3]; 3] {
    let q = &d.q[3 * iq..][..3];
    let (sn, cs) = (TAU * (0..3).map(|k| q[k] * n[k] as f64).sum::<f64>()).sin_cos();
    let (r, i) = (p.re[s], p.im[s]);
    [
        [0, 1, 2].map(|c| p.pos[s][c] + (0..3).map(|k| n[k] as f64 * d.lattice[k][c]).sum::<f64>()),
        [0, 1, 2].map(|c| r[c] * cs - i[c] * sn),
        [0, 1, 2].map(|c| r[c] * sn + i[c] * cs),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics;

    fn auto(d: &Dataset) -> Vec<Octahedron> {
        let f = |c: &String| find(d, c, |x| usual_corner(c, x), Limits::default()).unwrap_or_default();
        d.elements().iter().flat_map(f).collect()
    }

    fn crystal(a: f64, atoms: &[(&str, [f64; 3])]) -> Dataset {
        Dataset {
            lattice: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
            symbols: atoms.iter().map(|x| x.0.into()).collect(),
            frac: atoms.iter().flat_map(|x| x.1).collect(),
            masses: vec![1.0; atoms.len()],
            q: vec![0.0; 3],
            dist: vec![0.0],
            freqs: vec![],
            eig: vec![],
            nq: 1,
            nb: 0,
            nat: atoms.len(),
            seg_n: vec![1],
            labels: vec![],
        }
    }

    #[test]
    fn perovskite_has_one_and_zincblende_none() {
        let o = [("O", [0.5, 0.5, 0.0]), ("O", [0.5, 0.0, 0.5]), ("O", [0.0, 0.5, 0.5])];
        let d = crystal(3.905, &[&[("Sr", [0.0; 3]), ("Ti", [0.5; 3])], &o[..]].concat());
        let f = auto(&d);
        assert_eq!(f.iter().map(|o| o.centre).collect::<Vec<_>>(), [1]);
        let fcc = [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]];
        let zn: Vec<_> = fcc.iter().map(|p| ("Zn", *p)).collect();
        let s: Vec<_> = fcc.iter().map(|p| ("S", p.map(|x| x + 0.25))).collect();
        assert!(auto(&crystal(5.41, &[zn, s].concat())).is_empty());
        assert_eq!((faces().count(), edges().count()), (8, 12));
    }

    #[test]
    fn chosen_centres_and_corners() {
        // rock salt: octahedra around both elements, in both directions
        let fcc = [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]];
        let na: Vec<_> = fcc.iter().map(|p| ("Na", *p)).collect();
        let cl: Vec<_> = fcc.iter().map(|p| ("Cl", p.map(|x| x + 0.5))).collect();
        let d = crystal(5.64, &[na, cl].concat());
        let lim = Limits::default();
        assert_eq!(auto(&d).len(), 4); // only around Na
        assert_eq!(find(&d, "Cl", |x| x == "Na", lim).unwrap().len(), 4);
        assert!(find(&d, "Na", |_| false, lim).is_err());
        assert!(find(&d, "Na", |x| x == "Na", lim).is_err()); // twelve neighbours
        assert!(find(&d, "Na", |x| x == "Cl", Limits { distance: 2.5, ..lim }).is_err());
    }

    #[test]
    fn example_has_the_six_cucl6() {
        let d = crate::data::parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap();
        let f = auto(&d);
        assert_eq!(f.len(), 6);
        assert!(f.iter().all(|o| d.symbols[o.centre] == "Cu" && o.corners.iter().all(|c| d.symbols[c.0] == "Cl")));
        // an image computed from the first cell = the atom of a repeated cell
        let iq = 95;
        let p = physics::mode_pattern(&d, iq, &physics::eigenvector(&d, iq, 1, None), [2, 1, 2], false);
        for s in 0..d.nat {
            let a = 3 * d.nat + s; // cell (1, 0, 1)
            let i = image(&d, &p, iq, s, [1, 0, 1]);
            for (x, y) in i.iter().zip([p.pos[a], p.re[a], p.im[a]]) {
                assert!((0..3).all(|c| (x[c] - y[c]).abs() < 1e-9));
            }
        }
    }
}
