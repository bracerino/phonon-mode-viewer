//! The tab "Weyl points": force constants, the search in the background and what it found.
use crate::data::{Dataset, PathAxis};
use crate::dispersion::{Mark, Unit};
use crate::force::ForceConstants;
use crate::symmetry;
use crate::theme::{toggle, Palette};
use crate::weyl::{Found, Progress, Search};
use crate::zone::Zone;
use eframe::egui::{self, vec2, Align2, Color32, FontId, RichText, Sense, Ui};
use nalgebra::Matrix3;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub const PLUS: Color32 = Color32::from_rgb(0xe5, 0x48, 0x4d);
pub const MINUS: Color32 = Color32::from_rgb(0x2f, 0x7c, 0xf0);

pub fn sign_color(charge: i32) -> Color32 {
    if charge > 0 { PLUS } else { MINUS }
}

pub fn signed(charge: i32) -> String {
    format!("{}{}", if charge > 0 { "+" } else { "−" }, charge.abs())
}

pub struct Source {
    pub name: String,
    pub fc: Arc<ForceConstants>,
    pub zone: Arc<Zone>,
    pub number: i32,
    rotations: Vec<Matrix3<f64>>,
    /// With a centre of inversion there are no isolated Weyl points.
    pub inversion: bool,
    /// Largest difference from the frequencies of the open file, THz.
    pub differ: f64,
}

struct Job {
    rx: mpsc::Receiver<Found>,
    progress: Arc<Progress>,
    start: Instant,
    /// Groups of branches: finished, all.
    groups: (usize, usize),
}

/// Pairs of branches searched at once; the results appear group by group.
const GROUP: usize = 6;

impl Drop for Job {
    fn drop(&mut self) {
        self.progress.stop.store(true, Ordering::Relaxed);
    }
}

/// A point of the list, with fractional coordinates.
pub struct Point {
    pub band: usize,
    pub freq: f64,
    pub charge: i32,
    pub tilted: bool,
    pub images: Vec<([f64; 3], i32)>,
}

pub struct Outcome {
    pub points: Vec<Point>,
    nodal: Vec<usize>,
    missing: Vec<(usize, usize)>,
    seconds: f32,
    /// First and last branch, from 1.
    range: (usize, usize),
}

#[derive(Default)]
pub struct WeylTab {
    pub source: Option<Source>,
    loading: Option<mpsc::Receiver<Result<Source, String>>>,
    error: Option<String>,
    job: Option<Job>,
    pub found: Option<Outcome>,
    /// First and last branch, from 1; (0, 0) = not chosen yet.
    range: (usize, usize),
    thorough: bool,
    /// Show only this pair (its lower branch).
    pair: Option<usize>,
    pub chosen: Option<usize>,
    pub marks: Vec<Mark>,
    /// The marks must be calculated again.
    pub stale: bool,
}

pub enum Ask {
    Open,
    /// The dispersion from the force constants along the same path.
    Recalculate,
    /// Straight lines through a point of the list.
    Cut(usize),
    Back,
    SaveList,
}

/// Right-handed cells of the same lattice whose vectors are sums and differences of the given ones.
fn other_vectors(l: &[[f64; 3]; 3]) -> impl Iterator<Item = [[f64; 3]; 3]> {
    let l = *l;
    (0..19683i32).filter_map(move |k| {
        let m = [0, 1, 2].map(|i| [0, 1, 2].map(|j| k / 3i32.pow(3 * i + j) % 3 - 1));
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        (det == 1).then(|| m.map(|r| [0, 1, 2].map(|c| (0..3).map(|i| r[i] as f64 * l[i][c]).sum())))
    })
}

fn prepare(path: &Path, lattice: [[f64; 3]; 3], symbols: Vec<String>, q: Vec<f64>, freqs: Vec<f64>) -> Result<Source, String> {
    let mut fc = ForceConstants::load(path)?;
    let sorted = |s: &[String]| {
        let mut s = s.to_vec();
        s.sort();
        s
    };
    if sorted(&fc.symbols) != sorted(&symbols) {
        return Err(format!("the atoms differ from the open file: {} and {} atoms in the primitive cell", fc.symbols.len(), symbols.len()));
    }
    // the orientation may differ, lengths and angles must not
    let dot = |l: &[[f64; 3]; 3], i: usize, j: usize| (0..3).map(|k| l[i][k] * l[j][k]).sum::<f64>();
    let size = dot(&lattice, 0, 0).max(dot(&lattice, 1, 1)).max(dot(&lattice, 2, 2));
    let fits = |l: &[[f64; 3]; 3]| (0..9).all(|k| (dot(&lattice, k / 3, k % 3) - dot(l, k / 3, k % 3)).abs() < 0.04 * size);
    let (nq, nb) = (q.len() / 3, 3 * symbols.len());
    let differ = |l: &[[f64; 3]; 3]| {
        let zone = Zone::new(l);
        (0..nq).step_by(nq.div_ceil(12).max(1)).fold(0f64, |differ, iq| {
            let mut a = freqs[iq * nb..][..nb].to_vec();
            a.sort_by(f64::total_cmp);
            let (b, _) = fc.modes(zone.cartesian(&q[3 * iq..][..3]));
            a.iter().zip(&b).fold(differ, |m, (a, b)| m.max((a - b).abs()))
        })
    };
    let differ = if fits(&fc.lattice) {
        differ(&fc.lattice)
    } else {
        // the same lattice described by other vectors, for example with exchanged axes
        let best = other_vectors(&fc.lattice).filter(fits).map(|l| (differ(&l), l)).min_by(|a, b| a.0.total_cmp(&b.0));
        let (d, l) = best.ok_or("the primitive cell differs from that of the open file")?;
        fc.describe_by(l);
        d
    };
    let zone = Zone::new(&fc.lattice);
    let (number, rotations) = symmetry::rotations(&fc.lattice, &fc.symbols, &fc.frac, 1e-3)?;
    let inversion = rotations.iter().any(|r| (r + Matrix3::identity()).norm() < 1e-3);
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    Ok(Source { name, fc: Arc::new(fc), zone: Arc::new(zone), number, rotations, inversion, differ })
}

impl WeylTab {
    #[cfg(feature = "selftest")]
    pub fn busy(&self) -> bool {
        self.job.is_some() || self.loading.is_some()
    }

    pub fn load(&mut self, path: &Path, d: &Dataset, ctx: &egui::Context) {
        let (tx, rx) = mpsc::channel();
        let (path, lattice, symbols, q, freqs, ctx) = (path.to_path_buf(), d.lattice, d.symbols.clone(), d.q.clone(), d.freqs.clone(), ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(prepare(&path, lattice, symbols, q, freqs));
            ctx.request_repaint();
        });
        (self.loading, self.error) = (Some(rx), None);
    }

    pub fn start(&mut self, nb: usize, ctx: &egui::Context) {
        let Some(s) = &self.source else { return };
        if self.range == (0, 0) {
            self.range = (1, nb);
        }
        let (lo, hi) = self.range;
        let (tx, rx) = mpsc::channel();
        let progress = Arc::new(Progress::default());
        let (fc, zone, rotations, p, ctx) = (s.fc.clone(), s.zone.clone(), s.rotations.clone(), progress.clone(), ctx.clone());
        let thorough = self.thorough;
        std::thread::spawn(move || {
            for from in (lo - 1..hi - 1).step_by(GROUP) {
                p.done.store(0, Ordering::Relaxed);
                p.total.store(1, Ordering::Relaxed);
                let Some(f) = Search::new(&*fc, &zone, rotations.clone(), 0.1 * zone.radius).run(from..(from + GROUP).min(hi - 1), thorough, &p) else { break };
                if tx.send(f).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
            ctx.request_repaint();
        });
        (self.found, self.chosen, self.pair, self.error, self.stale) = (None, None, None, None, true);
        self.job = Some(Job { rx, progress, start: Instant::now(), groups: (0, (hi - lo).div_ceil(GROUP)) });
    }

    #[cfg(feature = "selftest")]
    pub fn search(&mut self, lo: usize, hi: usize, thorough: bool, ctx: &egui::Context) {
        (self.range, self.thorough) = ((lo, hi), thorough);
        self.start(hi, ctx);
    }

    /// Take over what the threads have finished.
    pub fn poll(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.loading {
            match rx.try_recv() {
                Ok(Ok(s)) => {
                    *self = Self { source: Some(s), stale: true, ..Default::default() };
                }
                Ok(Err(e)) => (self.error, self.loading) = (Some(e), None),
                Err(mpsc::TryRecvError::Empty) => {}
                Err(_) => (self.error, self.loading) = (Some("the reader stopped unexpectedly".into()), None),
            }
        }
        if let (Some(j), Some(s)) = (&mut self.job, &self.source) {
            match j.rx.try_recv() {
                Ok(f) => {
                    let frac = |k: glam::DVec3| {
                        let f = s.zone.lattice().map(|a| k.dot(a));
                        f.map(|x| if x.abs() < 1e-7 { 0.0 } else { x })
                    };
                    let points = f.points.iter().map(|w| Point {
                        band: w.band,
                        freq: w.freq,
                        charge: w.charge,
                        tilted: w.tilted,
                        images: w.images.iter().map(|(k, c)| (frac(s.zone.fold(*k)), *c)).collect(),
                    });
                    let o = self.found.get_or_insert_with(|| Outcome { points: vec![], nodal: vec![], missing: vec![], seconds: 0.0, range: self.range });
                    o.points.extend(points);
                    o.nodal.extend(f.nodal);
                    o.missing.extend(f.missing);
                    o.seconds = j.start.elapsed().as_secs_f32();
                    j.groups.0 += 1;
                    o.range.1 = (self.range.0 + j.groups.0 * GROUP).min(self.range.1);
                    #[cfg(feature = "selftest")]
                    println!("group {} of {}: {:.0} s, {} points, nodal {:?}, missing {:?}", j.groups.0, j.groups.1, o.seconds, o.points.len(), o.nodal, o.missing);
                    self.stale = true;
                    if j.groups.0 == j.groups.1 {
                        self.job = None;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(250)),
                Err(_) => (self.error, self.job) = (Some("the calculation stopped unexpectedly".into()), None),
            }
        }
    }

    fn shown(&self) -> impl Iterator<Item = (usize, &Point)> {
        let pair = self.pair;
        self.found.iter().flat_map(|f| f.points.iter().enumerate()).filter(move |p| pair.is_none_or(|b| p.1.band == b))
    }

    /// Wave vectors for the picture of the zone: fractional coordinates, charge, chosen.
    pub fn dots(&self) -> Vec<([f64; 3], i32, bool)> {
        let mut out: Vec<_> = self.shown().flat_map(|(i, p)| p.images.iter().map(move |(q, c)| (*q, *c, self.chosen == Some(i)))).collect();
        out.sort_by_key(|d| d.2); // the chosen ones on top
        out
    }

    /// The points that lie on the path.
    pub fn find_marks(&mut self, d: &Dataset, ax: &PathAxis, z: &Zone) {
        self.stale = false;
        let mut out: Vec<Mark> = vec![];
        for (i, p) in self.shown() {
            for (q, c) in &p.images {
                for x in on_path(*q, d, ax, z) {
                    if out.iter().all(|m| m.point != i || (m.x - x).abs() > 1e-6) {
                        out.push(Mark { x, freq: p.freq, charge: *c, point: i, band: p.band });
                    }
                }
            }
        }
        self.marks = out;
    }

    /// Height that the rows below the plot need.
    pub fn list_height(&self, available: f32) -> f32 {
        if self.found.is_some() { (0.4 * available).clamp(150.0, 330.0) } else { 0.0 }
    }

    pub fn open_button(&self, ui: &mut Ui) -> bool {
        let save = "phonopy writes this file with\n    phonopy-load --include-fc …   or   phonon.save(settings={'force_constants': True})";
        ui.add_enabled_ui(self.loading.is_none() && self.job.is_none(), |ui| match &self.source {
            None => crate::theme::primary(ui, "Open force constants…").on_hover_text(save),
            Some(s) => ui.button("Force constants…").on_hover_text(format!("{}\nClick: open another file", s.name)),
        })
        .inner
        .clicked()
    }

    /// Everything between the first row and the plot.
    pub fn controls(&mut self, ui: &mut Ui, nb: usize, other: bool, unit: Unit, p: Palette) -> Option<Ask> {
        let mut ask = None;
        let note = |ui: &mut Ui, t: &str| {
            ui.add(egui::Label::new(RichText::new(t).size(13.0).color(p.muted)).wrap());
        };
        if let Some(e) = &self.error {
            ui.add(egui::Label::new(RichText::new(format!("Force constants: {e}")).color(crate::PINK)).wrap());
        }
        if self.loading.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Reading the force constants…");
            });
            return None;
        }
        let Some(s) = &self.source else {
            note(ui, "Most Weyl points are not on the path, so the whole Brillouin zone is searched. That needs the force constants: open the phonopy_params.yaml of the same crystal.");
            return ask;
        };
        if other {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Calculated from the force constants").size(13.0).color(p.muted));
                if ui.button("Back to the opened file").clicked() {
                    ask = Some(Ask::Back);
                }
            });
        } else if s.differ >= 0.02 {
            note(ui, &format!("These force constants give other frequencies than the opened file, by up to {:.2} {}. The Weyl points belong to the force constants.", s.differ * unit.factor(), unit.label()));
            if ui.button("Show their dispersion").on_hover_text("Calculated from the force constants along the same path").clicked() {
                ask = Some(Ask::Recalculate);
            }
        }
        if s.fc.born {
            note(ui, "The file has Born charges. The LO–TO splitting close to Γ is not included in the search.");
        }
        if s.inversion {
            note(ui, &format!("This crystal (space group No. {}) has a centre of inversion. Together with time reversal it forbids isolated Weyl points: branches can only touch along lines.", s.number));
            return ask;
        }
        if let Some(j) = &self.job {
            let (done, total) = (j.progress.done.load(Ordering::Relaxed), j.progress.total.load(Ordering::Relaxed).max(1));
            let mut stop = false;
            ui.horizontal(|ui| {
                stop = ui.button("Stop").on_hover_text("The points found so far are kept").clicked();
                let t = j.start.elapsed().as_secs();
                ui.label(RichText::new(format!("searching {}:{:02}", t / 60, t % 60)).color(p.muted));
                ui.add(egui::ProgressBar::new((j.groups.0 as f32 + (done as f32 / total as f32).min(1.0)) / j.groups.1 as f32))
                    .on_hover_text("The bar can go back: new places to look at appear during the search");
            });
            if stop {
                self.job = None;
            }
            return ask;
        }
        if self.range == (0, 0) {
            self.range = (1, nb);
        }
        let mut go = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.label(RichText::new("Branches").color(p.muted)).on_hover_text("Touching points of every two neighbouring branches in this range.\nA smaller range is faster");
            let (lo, hi) = (self.range.0, self.range.1);
            ui.add(egui::DragValue::new(&mut self.range.0).range(1..=hi - 1).speed(0.1));
            ui.label(RichText::new("to").color(p.muted));
            ui.add(egui::DragValue::new(&mut self.range.1).range(lo + 1..=nb).speed(0.1));
            if toggle(ui, self.thorough, "thorough", p.accent).on_hover_text("Off: find where branches cross, calculate the charges there, and check that they add up to zero.\nOn: also measure the charge of every small part of the zone and search again where a point is missing.\nThis finds the last few points, but takes much longer").clicked() {
                self.thorough = !self.thorough;
            }
            go = crate::theme::primary(ui, "Find Weyl points").clicked();
        });
        if go {
            self.start(nb, ui.ctx());
        }
        ask
    }

    /// Table of the points below the plot.
    pub fn list(&mut self, ui: &mut Ui, unit: Unit, p: Palette) -> Option<Ask> {
        let found = self.found.as_ref()?;
        let mut ask = None;
        let pair = |b: usize| format!("{}–{}", b + 1, b + 2);
        let all: usize = found.points.iter().map(|w| w.images.len()).sum();
        let mut pairs: Vec<usize> = found.points.iter().map(|w| w.band).collect();
        pairs.sort();
        pairs.dedup();
        let before = self.pair;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(RichText::new(format!("{} points", found.points.len())).family(crate::theme::bold()))
                .on_hover_text(format!("{all} with those equivalent by symmetry.\nBranches {} to {}, {:.0} s", found.range.0, found.range.1, found.seconds));
            if found.range.1 < self.range.1 && found.range.0 == self.range.0 {
                ui.label(RichText::new(format!("up to branch {}", found.range.1)).size(12.5).color(p.muted));
            }
            egui::ComboBox::from_id_salt("weyl pair").width(88.0).selected_text(self.pair.map_or("all pairs".into(), pair)).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.pair, None, "all pairs");
                for b in &pairs {
                    ui.selectable_value(&mut self.pair, Some(*b), pair(*b));
                }
            });
            if ui.button("Save").on_hover_text("Save all points as a table (CSV)").clicked() {
                ask = Some(Ask::SaveList);
            }
            if let Some(i) = self.chosen {
                if ui.button("Lines through it").on_hover_text("Dispersion along straight lines through the chosen point W, in the directions a*, b* and c*.\nClick the crossing to see the modes").clicked() {
                    ask = Some(Ask::Cut(i));
                }
            }
        });
        if self.pair != before {
            (self.stale, self.chosen) = (true, None);
        }
        let small = |ui: &mut Ui, t: String, tip: &str| {
            ui.add(egui::Label::new(RichText::new(t).size(12.5).color(p.muted)).truncate()).on_hover_text(tip);
        };
        if !found.nodal.is_empty() {
            let n: Vec<String> = found.nodal.iter().map(|b| pair(*b)).collect();
            small(ui, format!("Touch along lines or planes: {}", n.join(", ")), "These pairs of branches touch along whole lines or planes of the zone (for example because of a screw axis).\nThose are not Weyl points and are not in the list; isolated points of the same pairs are.\nWith lines, the charges cannot prove that the isolated points are complete");
        }
        if !found.missing.is_empty() {
            let n: Vec<String> = found.missing.iter().map(|(b, k)| if *k > 1 { format!("{} ({k}×)", pair(*b)) } else { pair(*b) }).collect();
            ui.add(egui::Label::new(RichText::new(format!("Not complete: {}. Try “thorough”", n.join(", "))).size(12.5).color(crate::PINK)).truncate())
                .on_hover_text("The charges of these pairs do not cancel, so points are missing in the list");
        }
        let width = ui.available_width();
        let x = [0.02, 0.11, 0.26, 0.43, 0.84, 0.93].map(|f| f * width);
        let (head, _) = ui.allocate_exact_size(vec2(width, 18.0), Sense::hover());
        for (x, t) in x.iter().zip(["C", unit.label(), "Branches", "q", "Type", "×"]) {
            ui.painter().text(head.left_center() + vec2(*x, 0.0), Align2::LEFT_CENTER, t, FontId::proportional(12.5), p.muted);
        }
        let mut rows: Vec<(usize, &Point)> = self.shown().collect();
        rows.sort_by(|a, b| a.1.freq.total_cmp(&b.1.freq));
        let on_path: Vec<usize> = self.marks.iter().map(|m| m.point).collect();
        ui.spacing_mut().item_spacing.y = 0.0;
        let mut pick = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, 25.0, rows.len(), |ui, range| {
            for (i, w) in &rows[range] {
                let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 25.0), Sense::click());
                let on = self.chosen == Some(*i);
                if on || resp.hovered() {
                    ui.painter().rect_filled(r.shrink2(vec2(0.0, 1.0)), 6.0, crate::colors::lerp(p.card, p.accent, if on { 0.28 } else { 0.10 }));
                }
                let text = |k: usize, t: String, c: Color32| {
                    ui.painter().text(r.left_center() + vec2(x[k], 0.0), Align2::LEFT_CENTER, t, FontId::proportional(13.0), c);
                };
                let (q, c) = w.images[0];
                text(0, signed(c), sign_color(c));
                text(1, format!("{:.2}", w.freq * unit.factor()).replace('-', "−"), p.fg);
                text(2, pair(w.band), p.muted);
                let star = if on_path.contains(i) { " ●" } else { "" };
                text(3, format!("{:.3}, {:.3}, {:.3}{star}", q[0] + 0.0, q[1] + 0.0, q[2] + 0.0).replace("-0.000", "0.000").replace('-', "−"), p.fg);
                text(4, if w.charge.abs() > 1 { "–" } else if w.tilted { "II" } else { "I" }.into(), p.muted);
                text(5, w.images.len().to_string(), p.muted);
                let tip = "C: topological charge (Chern number). q: fractional coordinates; ● = on the path shown.\nType I: upright cone, II: tilted so much that both branches rise on one side; – = multiple point.\n×: number of points equivalent by symmetry. Click: show it in the plot and in the Brillouin zone";
                if resp.on_hover_text_at_pointer(tip).clicked() {
                    pick = Some((!on).then_some(*i));
                }
            }
        });
        if let Some(c) = pick {
            self.chosen = c;
        }
        ask
    }

    pub fn csv(&self) -> String {
        let mut s = "point,lower_branch,upper_branch,frequency_THz,charge,type,qa,qb,qc\n".to_string();
        for (i, w) in self.found.iter().flat_map(|f| f.points.iter().enumerate()) {
            for (q, c) in &w.images {
                let kind = if w.charge.abs() > 1 { "multiple" } else if w.tilted { "II" } else { "I" };
                s += &format!("{},{},{},{:.6},{c},{kind},{:.6},{:.6},{:.6}\n", i + 1, w.band + 1, w.band + 2, w.freq, q[0], q[1], q[2]);
            }
        }
        s
    }
}

/// Where on the plot is this wave vector (or one equivalent by a reciprocal lattice vector)?
fn on_path(q: [f64; 3], d: &Dataset, ax: &PathAxis, z: &Zone) -> Vec<f64> {
    let (mut out, mut a) = (vec![], 0);
    for n in &d.seg_n {
        let (i, j) = (a, a + n - 1);
        a += n;
        let (from, to) = (&d.q[3 * i..][..3], &d.q[3 * j..][..3]);
        let line = z.cartesian(&[to[0] - from[0], to[1] - from[1], to[2] - from[2]]);
        if line.length() < 1e-9 {
            continue;
        }
        // images in the neighbouring cells around the middle of the segment
        let near = [0, 1, 2].map(|k| {
            let m = 0.5 * (from[k] + to[k]);
            q[k] - from[k] - (q[k] - m).round()
        });
        for s in 0..27 {
            let v = z.cartesian(&[0, 1, 2].map(|k| near[k] + [s / 9, s / 3 % 3, s % 3][k] as f64 - 1.0));
            let t = v.dot(line) / line.length_squared();
            if (-1e-4..=1.0001).contains(&t) && (v - line * t).length() < 2e-4 * z.radius {
                out.push(ax.x[i] + t.clamp(0.0, 1.0) * (ax.x[j] - ax.x[i]));
            }
        }
    }
    out
}

/// The dispersion along straight lines through a wave vector, in the directions a*, b*, c*;
/// the q-point and the number of steps to it.
pub fn cut(s: &Source, q: [f64; 3]) -> (Dataset, usize) {
    const N: usize = 30;
    let centre = s.zone.cartesian(&q);
    let (mut qs, mut dist, mut seg_n, mut labels, mut x) = (vec![], vec![], vec![], vec![], 0.0);
    let length = 0.15 * s.zone.radius;
    for (b, name) in s.zone.b.iter().zip(["a*", "b*", "c*"]) {
        for side in 0..2 {
            for i in 0..=N {
                let t = (i + side * N) as f64 / N as f64 - 1.0;
                let k = centre + b.normalize() * (t * length);
                qs.extend(s.zone.lattice().map(|a| k.dot(a)).map(|x| if x.abs() < 1e-7 { 0.0 } else { x }));
                dist.push(x + length * i as f64 / N as f64);
            }
            x += length;
            seg_n.push(N + 1);
            labels.push(if side == 0 { [format!("−{name}"), "W".into()] } else { ["W".into(), name.to_string()] });
        }
    }
    (s.fc.along(qs, dist, seg_n, labels), N)
}

/// Frequencies worth showing around the crossing of the branches `band` and `band + 1` in such a cut.
pub fn cut_range(d: &Dataset, band: usize, freq: f64) -> [f64; 2] {
    let both = d.freqs.chunks_exact(d.nb).flat_map(|f| [f[band], f[band + 1]]);
    let r = both.fold(0f64, |r, f| r.max((f - freq).abs())) * 1.25;
    [freq - r, freq + r]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_lattice_with_other_vectors() {
        let l = [[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]];
        let wanted = [[0.0, 6.0, 0.0], [0.0, 0.0, 7.0], [5.0, 0.0, 0.0]];
        let mut n = 0;
        for c in other_vectors(&l) {
            let [x, y, z] = c.map(glam::DVec3::from_array);
            assert!((x.dot(y.cross(z)) - 210.0).abs() < 1e-9);
            n += (c == wanted) as usize;
        }
        assert_eq!(n, 1);
    }

    #[test]
    fn points_on_the_path_are_found_in_every_cell() {
        let d = crate::data::parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap();
        let (ax, z) = (crate::data::path_axis(&d), Zone::new(&d.lattice));
        for iq in (0..d.nq).step_by(5) {
            let q = [d.q[3 * iq] + 1.0, d.q[3 * iq + 1] - 2.0, d.q[3 * iq + 2] + 1.0];
            assert!(on_path(q, &d, &ax, &z).iter().any(|x| (x - ax.x[iq]).abs() < 1e-4), "{iq}");
        }
        assert!(on_path([0.1234, 0.05, 0.21], &d, &ax, &z).is_empty());
    }
}
