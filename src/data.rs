//! Phonon data: readers for `*_modes.npz` and phonopy `band.yaml` (with eigenvectors), and the
//! band-path helpers (axis with gaps, continuous branch numbering across segments).
use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::path::Path;

pub struct Dataset {
    pub lattice: [[f64; 3]; 3],
    pub symbols: Vec<String>,
    pub frac: Vec<f64>,   // nat*3
    pub masses: Vec<f64>, // nat
    pub q: Vec<f64>,      // nq*3
    pub dist: Vec<f64>,   // nq
    pub freqs: Vec<f64>,  // nq*nb, THz
    pub eig: Vec<f32>,    // nq*nb*nat*3*2 (re, im)
    pub nq: usize,
    pub nb: usize,
    pub nat: usize,
    pub seg_n: Vec<usize>,
    pub labels: Vec<[String; 2]>,
}

fn clean_label(s: &str) -> String {
    let mut t = s.trim().trim_matches(|c| c == '\'' || c == '"').replace('$', "");
    while let Some(a) = t.find("\\mathrm{") {
        let Some(b) = t[a..].find('}') else { break };
        t = format!("{}{}{}", &t[..a], &t[a + 8..a + b], &t[a + b + 1..]);
    }
    let t: String = t.chars().filter(|c| !"{}\\".contains(*c)).collect();
    match t.to_uppercase().as_str() {
        "G" | "GAMMA" => "Γ".into(),
        "SIGMA" => "Σ".into(),
        "DELTA" => "Δ".into(),
        "LAMBDA" => "Λ".into(),
        _ => t,
    }
}

impl Dataset {
    /// Check that all array sizes agree, so the rest of the program can index freely.
    fn validated(mut self) -> Result<Self, String> {
        let (nq, nb, nat) = (self.nq, self.nb, self.nat);
        if nq == 0 || nb == 0 || nat == 0 {
            return Err("the file contains no phonon modes".into());
        }
        for (name, have, want) in [
            ("frac", self.frac.len(), nat * 3),
            ("masses", self.masses.len(), nat),
            ("q", self.q.len(), nq * 3),
            ("dist", self.dist.len(), nq),
            ("freqs", self.freqs.len(), nq * nb),
            ("eigenvector", self.eig.len(), nq * nb * nat * 6),
        ] {
            if have != want {
                return Err(format!("unexpected size of the {name} block: {have} numbers, expected {want}"));
            }
        }
        if self.freqs.iter().chain(&self.dist).any(|v| !v.is_finite()) {
            return Err("the file contains frequencies that are not finite numbers".into());
        }
        self.seg_n.retain(|n| *n > 0);
        if self.seg_n.iter().sum::<usize>() != nq {
            self.seg_n = vec![nq];
        }
        if self.labels.len() != self.seg_n.len() {
            self.labels = vec![Default::default(); self.seg_n.len()];
        }
        self.connect_segments();
        Ok(self)
    }

    /// phonopy restarts the band numbering at every path segment. Re-number the branches of each
    /// connected segment to continue the previous one.
    fn connect_segments(&mut self) {
        let (nb, row) = (self.nb, self.nat * 6);
        let mut start = 0;
        for s in 0..self.seg_n.len() - 1 {
            let a = start + self.seg_n[s] - 1;
            let (b, n) = (a + 1, self.seg_n[s + 1]);
            start += self.seg_n[s];
            let same_q = (0..3).all(|c| (self.q[3 * a + c] - self.q[3 * b + c]).abs() < 1e-6);
            if !same_q || self.labels[s][1] != self.labels[s + 1][0] {
                continue;
            }
            // |<e_a|e_b>|²
            let overlap = |i: usize, j: usize| {
                let ea = &self.eig[(a * nb + i) * row..][..row];
                let eb = &self.eig[(b * nb + j) * row..][..row];
                let (mut re, mut im) = (0f64, 0f64);
                for (x, y) in ea.chunks_exact(2).zip(eb.chunks_exact(2)) {
                    re += (x[0] * y[0] + x[1] * y[1]) as f64;
                    im += (x[0] * y[1] - x[1] * y[0]) as f64;
                }
                re * re + im * im
            };
            let perm = match_branches(&self.freqs[a * nb..][..nb], &self.freqs[b * nb..][..nb], overlap);
            if perm.iter().enumerate().all(|(i, j)| i == *j) {
                continue;
            }
            for t in b..b + n {
                let f: Vec<f64> = perm.iter().map(|p| self.freqs[t * nb + p]).collect();
                let e: Vec<f32> =
                    perm.iter().flat_map(|p| self.eig[(t * nb + p) * row..][..row].iter().copied()).collect();
                self.freqs[t * nb..][..nb].copy_from_slice(&f);
                self.eig[t * nb * row..][..nb * row].copy_from_slice(&e);
            }
        }
    }

    pub fn formula(&self) -> String {
        let mut count: Vec<(&str, usize)> = vec![];
        for s in &self.symbols {
            match count.iter_mut().find(|c| c.0 == s) {
                Some(c) => c.1 += 1,
                None => count.push((s, 1)),
            }
        }
        count.iter().map(|(s, n)| format!("{s}{n}")).collect::<Vec<_>>().join(" ")
    }

    pub fn elements(&self) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for s in &self.symbols {
            if !out.contains(s) {
                out.push(s.clone());
            }
        }
        out
    }
}

/// Two segments of the path join at a shared q-point: larger differences in frequency (THz) are a
/// real jump of the branch (LO-TO splitting: at Γ the frequencies depend on the direction of q).
pub const JOIN_TOL: f64 = 1e-3;

fn by_frequency(f: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..f.len()).collect();
    order.sort_by(|a, b| f[*a].total_cmp(&f[*b]));
    order
}

/// The mode of the next segment (frequencies `fb`) that continues each mode of the previous one
/// (`fa`) at their shared q-point; always one-to-one. `overlap(i, j)` = |<e_a|e_b>|².
fn match_branches(fa: &[f64], fb: &[f64], overlap: impl Fn(usize, usize) -> f64) -> Vec<usize> {
    let (oa, ob) = (by_frequency(fa), by_frequency(fb));
    if oa.iter().zip(&ob).all(|(i, j)| (fa[*i] - fb[*j]).abs() <= JOIN_TOL) {
        match_equal(fa, fb, overlap)
    } else {
        match_split(fa, fb, &oa, &ob, overlap)
    }
}

/// The same frequencies on both sides: the nearest one, inside degenerate sets the largest overlap.
fn match_equal(fa: &[f64], fb: &[f64], overlap: impl Fn(usize, usize) -> f64) -> Vec<usize> {
    let mut used = vec![false; fb.len()];
    let mut perm = vec![0; fa.len()];
    for i in 0..fa.len() {
        let (mut best, mut best_key) = (usize::MAX, f64::INFINITY);
        for j in (0..fb.len()).filter(|j| !used[*j]) {
            let df = (fa[i] - fb[j]).abs();
            if df > JOIN_TOL && 9.0 + df > best_key {
                continue;
            }
            let key = if df > JOIN_TOL { 10.0 + df } else { 0.0 } + 1.0 - overlap(i, j);
            if best == usize::MAX || key < best_key {
                (best, best_key) = (j, key);
            }
        }
        used[best] = true;
        perm[i] = best;
    }
    perm
}

/// LO-TO splitting. An LO mode is a mixture of several TO modes, so the largest overlap alone gives
/// false pairs. Modes linked by any overlap form groups (in practice: of the same symmetry); inside
/// a group they are paired in the order of frequency.
fn match_split(fa: &[f64], fb: &[f64], oa: &[usize], ob: &[usize], overlap: impl Fn(usize, usize) -> f64) -> Vec<usize> {
    const LINKED: f64 = 1e-4;
    let nb = fa.len();
    let o: Vec<f64> = (0..nb * nb).map(|k| overlap(k / nb, k % nb)).collect();
    // connected components; the modes of the next segment are the nodes nb..2 nb
    let mut group = vec![usize::MAX; 2 * nb];
    let mut groups = 0;
    for first in 0..2 * nb {
        if group[first] != usize::MAX {
            continue;
        }
        group[first] = groups;
        let mut todo = vec![first];
        while let Some(k) = todo.pop() {
            for m in 0..nb {
                let (ij, next) = if k < nb { (k * nb + m, nb + m) } else { (m * nb + k - nb, m) };
                if o[ij] > LINKED && group[next] == usize::MAX {
                    group[next] = groups;
                    todo.push(next);
                }
            }
        }
        groups += 1;
    }
    let mut perm = vec![usize::MAX; nb];
    let (mut rest_a, mut rest_b) = (vec![], vec![]);
    for g in 0..groups {
        let a: Vec<usize> = oa.iter().copied().filter(|i| group[*i] == g).collect();
        let mut b: Vec<usize> = ob.iter().copied().filter(|j| group[nb + j] == g).collect();
        if a.len() == b.len() {
            a.iter().zip(&b).for_each(|(i, j)| perm[*i] = *j);
            continue;
        }
        // should not happen with complete eigenvectors. Keep what is continuous ...
        for i in a {
            let same = (0..b.len()).filter(|k| (fa[i] - fb[b[*k]]).abs() <= JOIN_TOL);
            match same.max_by(|x, y| o[i * nb + b[*x]].total_cmp(&o[i * nb + b[*y]])) {
                Some(k) => perm[i] = b.remove(k),
                None => rest_a.push(i),
            }
        }
        rest_b.extend(b);
    }
    // ... and pair what is left of all such groups in the order of frequency
    rest_a.sort_by(|x, y| fa[*x].total_cmp(&fa[*y]));
    rest_b.sort_by(|x, y| fb[*x].total_cmp(&fb[*y]));
    rest_a.iter().zip(&rest_b).for_each(|(i, j)| perm[*i] = *j);
    perm
}

/// x of every q-point; disconnected pieces of the path are separated by a gap.
pub struct PathAxis {
    pub x: Vec<f64>,
    pub ticks: Vec<(f64, String)>,
    pub piece_start: Vec<bool>,
    pub xmax: f64,
}

pub fn path_axis(d: &Dataset) -> PathAxis {
    let mut ax = PathAxis { x: vec![0.0; d.nq], ticks: vec![], piece_start: vec![false; d.nq], xmax: 0.0 };
    let gap = 0.045 * (d.dist[d.nq - 1] - d.dist[0]);
    let (mut off, mut a) = (0.0, 0);
    for (s, &n) in d.seg_n.iter().enumerate() {
        let [l0, l1] = &d.labels[s];
        let jump = s > 0 && (l0.is_empty() || &d.labels[s - 1][1] != l0);
        if jump {
            off += gap;
        }
        for i in 0..n {
            ax.x[a + i] = d.dist[a + i] - d.dist[a] + off;
        }
        if s == 0 || jump {
            ax.ticks.push((ax.x[a], l0.clone()));
            ax.piece_start[a] = true;
        }
        off = ax.x[a + n - 1];
        ax.ticks.push((off, l1.clone()));
        a += n;
    }
    ax.xmax = if off > 0.0 { off } else { 1.0 };
    ax
}

/// Slope df/dx of every mode for a smooth curve through the calculated points (Steffen's method:
/// no overshoot between the points). Every path segment is separate: kinks at its ends are real.
pub fn slopes(d: &Dataset, ax: &PathAxis) -> Vec<f64> {
    let mut out = vec![0.0; d.nq * d.nb];
    let mut a = 0;
    for &n in &d.seg_n {
        for b in 0..d.nb {
            let f = |i: usize| d.freqs[(a + i) * d.nb + b];
            let h = |i: usize| (ax.x[a + i + 1] - ax.x[a + i]).max(1e-12);
            let s = |i: usize| (f(i + 1) - f(i)) / h(i);
            for i in 0..n {
                out[(a + i) * d.nb + b] = match (i, n) {
                    (_, 0..=1) => 0.0,
                    (_, 2) => s(0),
                    _ if i == 0 || i + 1 == n => {
                        // parabola through the three points at the end
                        let (j, k) = if i == 0 { (0, 1) } else { (n - 2, n - 3) };
                        let p = s(j) + (s(j) - s(k)) * h(j) / (h(j) + h(k));
                        if p * s(j) <= 0.0 { 0.0 } else { p.signum() * p.abs().min(2.0 * s(j).abs()) }
                    }
                    _ => {
                        let (s0, s1, h0, h1) = (s(i - 1), s(i), h(i - 1), h(i));
                        let p = (s0 * h1 + s1 * h0) / (h0 + h1);
                        if s0 * s1 <= 0.0 { 0.0 } else { 2.0 * p.signum() * s0.abs().min(s1.abs()).min(0.5 * p.abs()) }
                    }
                };
            }
        }
        a += n;
    }
    out
}

// ------------------------------------------------------------------ reading files

pub fn load(path: &Path, progress: impl Fn(f32)) -> Result<Dataset, String> {
    let ext = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
    if !["npz", "yaml", "yml"].contains(&ext.as_str()) {
        return Err("use a *_modes.npz or a phonopy band.yaml (with eigenvectors)".into());
    }
    let bytes = std::fs::read(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => "the file does not exist (any more)".into(),
        _ => format!("cannot read the file: {e}"),
    })?;
    if ext == "npz" {
        parse_npz(&bytes)
    } else {
        parse_yaml(&String::from_utf8_lossy(&bytes), progress)
    }
}

enum Values {
    Num(Vec<f64>),
    Cplx(Vec<f32>),
    Text(Vec<String>),
}

struct Npy {
    shape: Vec<usize>,
    v: Values,
}

fn parse_npy(b: &[u8]) -> Result<Npy, String> {
    let bad = || "damaged .npy array".to_string();
    if b.len() < 12 || &b[..6] != b"\x93NUMPY" {
        return Err("not a .npy array".into());
    }
    let (hlen, hstart) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let header = String::from_utf8_lossy(b.get(hstart..hstart + hlen).ok_or_else(bad)?).into_owned();
    let after = |key: &str| header.find(key).map(|i| header[i + key.len()..].trim_start());
    let descr = after("'descr':").and_then(|s| s.split('\'').nth(1)).ok_or_else(bad)?;
    if after("'fortran_order':").is_some_and(|s| s.starts_with("True")) {
        return Err("Fortran-ordered arrays are not supported".into());
    }
    let shape: Vec<usize> = after("'shape':")
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.split(')').next())
        .ok_or_else(bad)?
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    let n = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).ok_or_else(bad)?;
    if descr.starts_with('>') {
        return Err("big-endian arrays are not supported".into());
    }
    let kind = descr.get(1..).ok_or_else(bad)?;
    let raw = &b[hstart + hlen..];
    let width: usize = match kind {
        "f8" | "i8" | "c8" => 8,
        "f4" | "i4" => 4,
        "c16" => 16,
        k if k.starts_with('U') => 4 * k[1..].parse::<usize>().map_err(|_| bad())?,
        _ => return Err(format!("unsupported data type {descr}")),
    };
    let raw = n.checked_mul(width).and_then(|len| raw.get(..len)).ok_or_else(bad)?;
    fn cast<const W: usize, T>(raw: &[u8], f: impl Fn([u8; W]) -> T) -> Vec<T> {
        raw.chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect()
    }
    let v = match kind {
        "f8" => Values::Num(cast(raw, f64::from_le_bytes)),
        "f4" => Values::Num(cast(raw, |c| f32::from_le_bytes(c) as f64)),
        "i8" => Values::Num(cast(raw, |c| i64::from_le_bytes(c) as f64)),
        "i4" => Values::Num(cast(raw, |c| i32::from_le_bytes(c) as f64)),
        "c8" => Values::Cplx(cast(raw, f32::from_le_bytes)),
        "c16" => Values::Cplx(cast(raw, |c| f64::from_le_bytes(c) as f32)),
        _ if width == 0 => Values::Text(vec![String::new(); n]),
        _ => Values::Text(
            raw.chunks_exact(width)
                .map(|w| cast(w, u32::from_le_bytes).into_iter().filter(|c| *c != 0).filter_map(char::from_u32).collect())
                .collect(),
        ),
    };
    Ok(Npy { shape, v })
}

pub fn parse_npz(bytes: &[u8]) -> Result<Dataset, String> {
    let mut z = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("not a valid .npz file: {e}"))?;
    let mut a: HashMap<String, Npy> = HashMap::new();
    for i in 0..z.len() {
        let mut f = z.by_index(i).map_err(|e| e.to_string())?;
        let name = f.name().trim_end_matches(".npy").to_string();
        if !["lattice", "symbols", "frac", "masses", "q", "dist", "freqs", "eig", "seg_n", "labels"].contains(&name.as_str()) {
            continue;
        }
        let mut buf = vec![];
        f.read_to_end(&mut buf).map_err(|e| format!("array '{name}': {e}"))?;
        a.insert(name.clone(), parse_npy(&buf).map_err(|e| format!("array '{name}': {e}"))?);
    }
    fn num(a: &mut HashMap<String, Npy>, k: &str) -> Result<Vec<f64>, String> {
        match a.remove(k) {
            Some(Npy { v: Values::Num(v), .. }) => Ok(v),
            Some(_) => Err(format!("the array '{k}' is not numeric")),
            None => Err(format!("the .npz has no '{k}' array")),
        }
    }
    fn text(a: &mut HashMap<String, Npy>, k: &str) -> Option<Vec<String>> {
        match a.remove(k) {
            Some(Npy { v: Values::Text(v), .. }) => Some(v),
            _ => None,
        }
    }
    let shape = a.get("freqs").map(|f| f.shape.clone()).unwrap_or_default();
    let freqs = num(&mut a, "freqs")?;
    let [nq, nb] = shape[..] else { return Err("'freqs' must have the shape (q-points, branches)".into()) };
    let symbols = text(&mut a, "symbols").ok_or("the .npz has no 'symbols' array")?;
    let eig = match a.remove("eig") {
        Some(Npy { v: Values::Cplx(v), .. }) => v,
        _ => return Err("the .npz has no complex 'eig' array".into()),
    };
    let l = num(&mut a, "lattice")?;
    if l.len() != 9 {
        return Err("'lattice' must be 3 x 3".into());
    }
    Dataset {
        lattice: [[l[0], l[1], l[2]], [l[3], l[4], l[5]], [l[6], l[7], l[8]]],
        nat: symbols.len(),
        symbols,
        frac: num(&mut a, "frac")?,
        masses: num(&mut a, "masses")?,
        q: num(&mut a, "q")?,
        dist: num(&mut a, "dist")?,
        freqs,
        eig,
        nq,
        nb,
        seg_n: num(&mut a, "seg_n").unwrap_or_default().iter().map(|v| *v as usize).collect(),
        labels: text(&mut a, "labels")
            .unwrap_or_default()
            .chunks_exact(2)
            .map(|c| [clean_label(&c[0]), clean_label(&c[1])])
            .collect(),
    }
    .validated()
}

/// All numbers of a line such as `- [ 0.1, -0.2 ]` or `  distance:  0.5`.
pub fn nums(s: &str) -> impl Iterator<Item = f64> + '_ {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || "+-.".contains(c))).filter_map(|t| t.parse().ok())
}

/// Fast line parser of a phonopy band.yaml.
pub fn parse_yaml(text: &str, progress: impl Fn(f32)) -> Result<Dataset, String> {
    let iph = text.find("\nphonon:").ok_or("no 'phonon:' section - is this a phonopy band.yaml?")?;
    let head: Vec<&str> = text[..iph].lines().collect();
    let (mut lattice, mut symbols, mut frac, mut masses) = (vec![], vec![], vec![], vec![]);
    let (mut seg_n, mut labels) = (vec![], vec![]);
    for (i, l) in head.iter().enumerate() {
        let t = l.trim_start();
        if l.starts_with("lattice:") {
            for row in head.iter().skip(i + 1).take(3) {
                lattice.extend(nums(row.split('#').next().unwrap_or("")).take(3));
            }
        } else if l.starts_with("segment_nqpoint:") {
            seg_n = head[i + 1..].iter().map_while(|r| r.strip_prefix("- ")?.trim().parse().ok()).collect();
        } else if l.starts_with("labels:") {
            for r in head[i + 1..].iter().take_while(|r| r.starts_with("- [")) {
                let mut parts = r.trim_start_matches("- [").trim_end().trim_end_matches(']').splitn(2, ',');
                let mut next = || clean_label(parts.next().unwrap_or(""));
                labels.push([next(), next()]);
            }
        } else if let Some(s) = l.strip_prefix("- symbol:") {
            symbols.push(s.split('#').next().unwrap_or("").trim().to_string());
        } else if t.starts_with("coordinates:") && symbols.len() > frac.len() / 3 {
            frac.extend(nums(t).take(3));
        } else if t.starts_with("mass:") && symbols.len() > masses.len() {
            masses.extend(nums(t).take(1));
        }
    }
    if lattice.len() != 9 {
        return Err("no lattice found in the band.yaml".into());
    }
    let body = &text[iph + 9..];
    let (mut q, mut dist, mut freqs, mut eig) = (vec![], vec![], vec![], vec![]);
    let (mut done, mut report) = (0usize, 0usize);
    for line in body.lines() {
        done += line.len() + 1;
        if done > report {
            progress(done as f32 / body.len() as f32);
            report += body.len() / 100 + 1;
        }
        let t = line.trim();
        if t.starts_with("- [") {
            let mut n = nums(t);
            if let (Some(a), Some(b), None) = (n.next(), n.next(), n.next()) {
                eig.extend([a as f32, b as f32]);
            }
        } else if let Some(s) = t.strip_prefix("frequency:") {
            freqs.push(s.trim().parse().map_err(|_| format!("bad frequency '{}'", s.trim()))?);
        } else if t.starts_with("- q-position:") {
            q.extend(nums(t).take(3));
        } else if t.starts_with("distance:") {
            dist.extend(nums(t).take(1));
        }
    }
    if eig.is_empty() {
        return Err("this band.yaml has no eigenvectors (phonopy: --eigvecs or EIGENVECTORS = .TRUE.)".into());
    }
    let nq = q.len() / 3;
    Dataset {
        lattice: [0, 1, 2].map(|i| [lattice[3 * i], lattice[3 * i + 1], lattice[3 * i + 2]]),
        nat: symbols.len(),
        nb: freqs.len() / nq.max(1),
        nq,
        symbols,
        frac,
        masses,
        q,
        dist,
        freqs,
        eig,
        seg_n,
        labels,
    }
    .validated()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chain of six one-dimensional modes: TO modes 1, 3, 5 and, seen from the other direction, LO
    /// modes that mix them; two modes of another symmetry and one that does not change.
    fn split() -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
        let fa = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let fb = vec![1.5, 2.0, 3.8, 4.0, 5.9, 6.0];
        let mut o = vec![vec![0.0; 6]; 6];
        for (i, row) in [(0, [0.2, 0.1, 0.7]), (2, [0.7, 0.2, 0.1]), (4, [0.1, 0.7, 0.2])] {
            for (j, v) in [0, 2, 4].into_iter().zip(row) {
                o[i][j] = v;
            }
        }
        (1..6).step_by(2).for_each(|k| o[k][k] = 1.0);
        (fa, fb, o)
    }

    #[test]
    fn split_branches_are_paired_in_order_within_their_symmetry() {
        let (fa, fb, o) = split();
        assert_eq!(match_branches(&fa, &fb, |i, j| o[i][j]), [0, 1, 2, 3, 4, 5]);
        // the numbering of either side does not matter
        let (pa, pb) = ([3, 0, 5, 2, 4, 1], [4, 1, 0, 5, 3, 2]);
        let (ga, gb) = (pa.map(|k| fa[k]), pb.map(|k| fb[k]));
        let perm = match_branches(&ga, &gb, |i, j| o[pa[i]][pb[j]]);
        for (i, j) in perm.iter().enumerate() {
            assert_eq!(pa[i], pb[*j]);
        }
        // overlaps of numerical noise do not join the groups
        let perm = match_branches(&fa, &fb, |i, j| o[i][j] + 9e-5);
        assert_eq!(perm, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn crossing_modes_of_different_symmetry_are_not_swapped() {
        // LO of one symmetry moves from 2 to 9, above the unchanged mode at 5
        let perm = match_branches(&[2.0, 5.0], &[5.0, 9.0], |i, j| if i != j { 1.0 } else { 0.0 });
        assert_eq!(perm, [1, 0]);
    }

    #[test]
    fn numbering_stays_one_to_one_when_groups_do_not_fit() {
        let (fa, fb, o) = split();
        let cases: [&dyn Fn(usize, usize) -> f64; 4] = [
            &|_, _| 0.0,                                          // no mode is linked to any other
            &|i, j| if i == 0 && j < 4 { 0.2 } else { 0.0 },      // one mode linked to four
            &|i, j| if j == 5 { 0.1 } else { o[i][j] * 1e-5 },    // all linked to one
            &|_, _| f64::NAN,
        ];
        for f in cases {
            let mut perm = match_branches(&fa, &fb, f);
            perm.sort();
            assert_eq!(perm, [0, 1, 2, 3, 4, 5]);
        }
        // the unchanged mode stays connected although its group does not fit
        let perm = match_branches(&[1.0, 2.0, 3.0], &[1.0, 2.5, 3.0], |i, j| if i == 2 && j > 0 { 0.5 } else { 0.0 });
        assert_eq!(perm[2], 2);
    }

    #[test]
    fn equal_frequencies_are_matched_by_overlap() {
        let perm = match_branches(&[1.0, 1.0, 2.0], &[1.0004, 1.0, 2.0], |i, j| [[0.1, 0.9, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]][i][j]);
        assert_eq!(perm, [1, 0, 2]);
    }

    #[test]
    fn smooth_curves_stay_between_the_calculated_points() {
        let d = parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap();
        let ax = path_axis(&d);
        let m = slopes(&d, &ax);
        for i in (1..d.nq).filter(|i| !ax.piece_start[*i] && ax.x[*i] - ax.x[*i - 1] > 1e-9) {
            for b in 0..d.nb {
                let (k, l, h) = ((i - 1) * d.nb + b, i * d.nb + b, ax.x[i] - ax.x[i - 1]);
                let (f0, f1) = (d.freqs[k], d.freqs[l]);
                for t in (0..=10).map(|t| t as f64 / 10.0) {
                    let u = 1.0 - t;
                    let y = u * u * (1.0 + 2.0 * t) * f0 + t * t * (1.0 + 2.0 * u) * f1 + t * u * h * (u * m[k] - t * m[l]);
                    assert!(y > f0.min(f1) - 1e-9 && y < f0.max(f1) + 1e-9, "q-point {i}, branch {b}: {f0} {y} {f1}");
                }
            }
        }
    }
}
