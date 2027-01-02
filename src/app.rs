//! The program window: state, panels, interaction and exports.
use crate::colors::{hex, ColorMode};
use crate::data::{self, Dataset, PathAxis};
use crate::dispersion::{self, Curves, Event, Look, Plot, Unit};
use crate::elements;
use crate::octahedra::{self, Limits, Octahedron};
use crate::zone::{self, Wave, Zone};
use crate::zone_window::{self, Action, ZoneView};
use crate::symmetry::{self, GammaModes, Optical, Splitting};
use crate::physics::{self, Mix, Pattern, TrajColor};
use crate::scene::{Camera, Renderer, Scene, Solid, Traj, Vertex, View};
use crate::theme::{self, icon, left_label, palette, primary, section, slider, switch, toggle, track, Palette};
use crate::video::Recorder;
use crate::weyl_tab::{self, Ask, WeylTab};
use eframe::egui::{self, pos2, vec2, Align, Align2, Color32, FontId, Id, Key, Layout, Rect, RichText, Sense, Stroke, StrokeKind, Ui};
use egui_phosphor::regular as ph;
use glam::{Vec2, Vec3};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

const EXAMPLE: &[u8] = include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz");
/// Shown beside the name; change the date with the version in Cargo.toml.
const VERSION: &str = concat!("v", env!("CARGO_PKG_VERSION_MAJOR"), ".", env!("CARGO_PKG_VERSION_MINOR"), " · 2027-01-02");
const EXAMPLE_TITLE: &str = "CsCuCl₃, chiral P6₁22 (#178) – DFT PBE+U+D3";

/// Remembered between sessions.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Prefs {
    dark_theme: Option<bool>, // None = dark
    unit: Unit,
    settings_open: bool,
    recent: Vec<PathBuf>,
    /// The user's own defaults.
    defaults: Option<Defaults>,
}

impl Default for Prefs {
    fn default() -> Self {
        Self { dark_theme: None, unit: Unit::Cm, settings_open: true, recent: vec![], defaults: None }
    }
}

/// What the program starts with and "Reset all" brings back.
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Defaults {
    set: Settings,
    plot_color: ColorMode,
}

impl Default for Defaults {
    fn default() -> Self {
        Self { set: Settings::default(), plot_color: ColorMode::Branch }
    }
}

#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Settings {
    atoms: bool,
    trajectories: bool,
    direction: bool,
    bonds: bool,
    octahedra: bool,
    cell: bool,
    amp: f32,
    speed: f32,
    atom_size: f32,
    dot_size: f32,
    line_width: f32,
    bond_cut: f32,
    octa_opacity: f32,
    color: TrajColor,
    hidden: [bool; 5], // legend entries that are switched off
    mass_weighted: bool,
    perspective: bool,
    shading: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            atoms: true,
            trajectories: true,
            direction: true,
            bonds: true,
            octahedra: false,
            cell: true,
            amp: 1.0,
            speed: 1.0,
            atom_size: 0.7,
            dot_size: 1.0,
            line_width: 3.0,
            bond_cut: 2.9,
            octa_opacity: 0.45,
            color: TrajColor::Element,
            hidden: [false; 5],
            mass_weighted: false,
            perspective: false,
            shading: true,
        }
    }
}

/// Octahedra around one element.
struct Octa {
    on: bool,
    /// For every element: it may be a corner.
    corners: Vec<bool>,
    color: Color32,
    found: Result<Vec<Octahedron>, &'static str>,
}

impl Octa {
    fn shown(&self) -> &[Octahedron] {
        self.found.as_ref().ok().filter(|_| self.on).map_or(&[], |f| f)
    }
}

struct Element {
    name: String,
    octa: Octa,
    visible: bool,
    opacity: f32,
    color: Color32,
    radius: f32,
}

struct Atom {
    element: usize,
    class: Option<usize>,
}

struct Loaded {
    d: Dataset,
    ax: PathAxis,
    slopes: Vec<f64>,
    zone: Zone,
    /// The chosen mode as a wave, calculated when the window needs it.
    wave: Option<Wave>,
    j: Vec<[f64; 3]>,
    jav: Vec<[f64; 3]>,
    title: String,
    elements: Vec<Element>,
    sel: (usize, usize),
    reps: [usize; 3],
    /// Combination inside a degenerate set; `mixing` = the combination is shown.
    mix: Mix,
    mixing: bool,
    degenerate: Vec<usize>,
    pattern: Pattern,
    atoms: Vec<Atom>,
    bonds: Vec<[usize; 2]>,
    octa_limits: Limits,
    /// Symmetry of the Γ modes, calculated when the tab is opened.
    gamma: Option<Result<(Vec<GammaModes>, Splitting), String>>,
    /// The Γ point of the path shown in the tab.
    gamma_at: usize,
}

impl Loaded {
    /// Search again, after a change of the corners or limits.
    fn find_octahedra(&mut self) {
        let names: Vec<String> = self.elements.iter().map(|e| e.name.clone()).collect();
        for e in &mut self.elements {
            let corner = |s: &str| names.iter().zip(&e.octa.corners).any(|(n, on)| *on && n == s);
            e.octa.found = octahedra::find(&self.d, &e.name, corner, self.octa_limits);
        }
    }

    /// The automatic choice of centres and corners.
    fn usual_octahedra(&mut self) {
        let names: Vec<String> = self.elements.iter().map(|e| e.name.clone()).collect();
        for e in &mut self.elements {
            e.octa.corners = names.iter().map(|n| octahedra::usual_corner(&e.name, n)).collect();
            e.octa.color = e.color;
        }
        self.octa_limits = Limits::default();
        self.find_octahedra();
        for e in &mut self.elements {
            e.octa.on = e.octa.found.is_ok();
        }
    }
}


struct Loading {
    rx: mpsc::Receiver<Result<Dataset, String>>,
    progress: Arc<AtomicU32>, // per mille
    path: PathBuf,
}

struct VideoJob {
    rec: Recorder,
    size: (i32, i32),
    scale: f32,
    frame: u32,
    frames: u32,
    dphase: f64,
}

struct Export {
    png_scale: f32,
    transparent: bool,
    mark: bool,
    seconds: u32,
    fps: u32,
    video_scale: f32,
    seamless: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Dispersion,
    Gamma,
    Weyl,
}

pub struct App {
    prefs: Prefs,
    set: Settings,
    export: Export,
    data: Option<Loaded>,
    loading: Option<Loading>,
    plot: Plot,
    color: ColorMode,
    renderer: Renderer,
    textures: [egui::TextureId; 2], // structure, plot
    logo: egui::TextureHandle,
    cam: Camera,
    goal: Camera,
    view_rect: Rect,
    playing: bool,
    phase: f64,
    box_mode: bool,
    box_start: Option<egui::Pos2>,
    side_by_side: bool,
    help: bool,
    octa_open: bool,
    zone: ZoneView,
    tab: Tab,
    weyl: WeylTab,
    /// The opened file, while the tab shows a dispersion calculated from force constants.
    original: Option<Loaded>,
    gamma_filter: usize,
    /// Tolerance of the symmetry search, Å.
    gamma_tolerance: f64,
    pacer: crate::Pacer,
    save_now: bool, // write the preferences to disk at once
    degen_open: bool,
    video: Option<VideoJob>,
    toasts: Vec<(String, bool, Instant)>, // text, is an error, since
    #[cfg(feature = "selftest")]
    script: crate::selftest::Script,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<PathBuf>, scale: f32) -> Result<Self, String> {
        theme::install(&cc.egui_ctx);
        cc.egui_ctx.set_zoom_factor(scale); // 1 unless the system hides its scaling (WSL)
        let gl = cc.gl.clone().ok_or("no OpenGL")?;
        let renderer = Renderer::new(gl)?;
        let icon = eframe::icon_data::from_png_bytes(crate::ICON).map_err(|e| e.to_string())?;
        let prefs: Prefs = cc.storage.and_then(|s| eframe::get_value(s, "prefs")).unwrap_or_default();
        let start = prefs.defaults.clone().unwrap_or_default();
        let mut app = Self {
            prefs,
            set: start.set,
            export: Export { png_scale: 2.0, transparent: false, mark: false, seconds: 6, fps: 30, video_scale: 2.0, seamless: true },
            data: None,
            loading: None,
            plot: Plot::default(),
            color: start.plot_color,
            renderer,
            textures: Default::default(),
            logo: cc.egui_ctx.load_texture(
                "logo",
                egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba),
                egui::TextureOptions::LINEAR,
            ),
            cam: Camera::default(),
            goal: Camera::default(),
            view_rect: Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0)),
            playing: true,
            phase: 0.0,
            box_mode: false,
            box_start: None,
            side_by_side: false,
            help: false,
            octa_open: false,
            zone: ZoneView::default(),
            pacer: Default::default(),
            tab: Tab::Dispersion,
            weyl: WeylTab::default(),
            original: None,
            gamma_filter: 0,
            gamma_tolerance: 1e-3,
            save_now: false,
            degen_open: true,
            video: None,
            toasts: vec![],
            #[cfg(feature = "selftest")]
            script: crate::selftest::Script::from_env(),
        };
        if let Some(f) = file {
            app.open(f, &cc.egui_ctx);
        }
        Ok(app)
    }

    fn toast(&mut self, text: impl Into<String>, error: bool) {
        self.toasts.push((text.into(), error, Instant::now()));
        if self.toasts.len() > 3 {
            self.toasts.remove(0);
        }
    }

    // ------------------------------------------------------------------ data
    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        let (tx, rx) = mpsc::channel();
        let progress = Arc::new(AtomicU32::new(0));
        let (p, f, c) = (progress.clone(), path.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = data::load(&f, |x| {
                p.store((1000.0 * x) as u32, Ordering::Relaxed);
                c.request_repaint();
            });
            let _ = tx.send(r);
            c.request_repaint();
        });
        self.loading = Some(Loading { rx, progress, path });
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        let f = rfd::FileDialog::new()
            .set_title("Open phonon modes")
            .add_filter("Phonon modes (band.yaml, *_modes.npz)", &["yaml", "yml", "npz"])
            .pick_file();
        if let Some(f) = f {
            self.open(f, ctx);
        }
    }

    fn open_example(&mut self) {
        match data::parse_npz(EXAMPLE) {
            Ok(d) => {
                self.set = self.defaults_for(true).set;
                // between M and K: every kind of motion occurs, on 6 of the 30 atoms each
                self.use_data(d, EXAMPLE_TITLE.into(), [2, 2, 1], (46, 22));
                self.view_along(Some(2));
                self.goal.rotate(Vec2::new(0.05, 0.07)); // a little from the side: the chains get depth
                self.cam = self.goal;
            }
            Err(e) => self.toast(e, true),
        }
    }

    fn poll_loading(&mut self) {
        let Some(l) = &self.loading else { return };
        let result = match l.rx.try_recv() {
            Ok(r) => r,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(_) => Err("the reader stopped unexpectedly".into()),
        };
        let path = self.loading.take().unwrap().path;
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        match result {
            Ok(d) => {
                if self.set == self.defaults().set {
                    self.set = self.defaults_for(false).set; // the look of the example is not meant for other files
                }
                let sel = (0, 3.min(d.nb - 1));
                self.use_data(d, name, [1; 3], sel);
                let path = std::path::absolute(&path).unwrap_or(path);
                self.prefs.recent.retain(|p| *p != path);
                self.prefs.recent.insert(0, path);
                self.prefs.recent.truncate(8);
            }
            Err(e) => {
                self.prefs.recent.retain(|p| *p != path);
                self.toast(format!("{name}: {e}"), true);
            }
        }
    }

    fn use_data(&mut self, d: Dataset, title: String, reps: [usize; 3], sel: (usize, usize)) {
        let j = physics::angular_momentum(&d);
        let elements = d
            .elements()
            .into_iter()
            .map(|name| {
                let (c, radius) = elements::style(&name);
                let color = crate::colors::atom(&name, hex(c));
                let octa = Octa { on: false, corners: vec![], color, found: Err("") };
                Element { octa, name, visible: true, opacity: 1.0, color, radius }
            })
            .collect();
        let ax = data::path_axis(&d);
        self.data = Some(Loaded {
            slopes: data::slopes(&d, &ax),
            zone: Zone::new(&d.lattice),
            wave: None,
            ax,
            jav: physics::average_degenerate(&d, &j),
            j,
            title,
            elements,
            sel,
            reps,
            mix: Mix { b2: 0, theta: 45.0, phi: 90.0 },
            mixing: false,
            degenerate: vec![],
            pattern: Pattern::default(),
            atoms: vec![],
            bonds: vec![],
            octa_limits: Limits::default(),
            gamma: None,
            gamma_at: 0,
            d,
        });
        if let Some(l) = &mut self.data {
            l.usual_octahedra();
        }
        self.gamma_filter = 0;
        (self.weyl, self.original) = (WeylTab::default(), None);
        self.plot.clear();
        self.select(sel.0 as i64, sel.1 as i64);
        self.view_along(None);
        self.cam = self.goal;
    }

    /// Show a dispersion calculated from the force constants; the opened file is kept.
    fn show_calculated(&mut self, d: Dataset, title: String, sel: (usize, usize)) {
        let (weyl, cam) = (std::mem::take(&mut self.weyl), (self.cam, self.goal));
        let reps = self.data.as_ref().map_or([1; 3], |l| l.reps);
        let original = self.original.take().or(self.data.take());
        self.use_data(d, title, reps, sel);
        (self.weyl, self.original, (self.cam, self.goal)) = (weyl, original, cam);
        self.weyl.stale = true;
    }

    fn show_original(&mut self) {
        if let Some(l) = self.original.take() {
            let sel = l.sel;
            self.data = Some(l);
            self.plot.clear();
            self.weyl.stale = true;
            self.select(sel.0 as i64, sel.1 as i64);
        }
    }

    fn select(&mut self, iq: i64, ib: i64) {
        let Some(l) = &mut self.data else { return };
        l.sel = (iq.clamp(0, l.d.nq as i64 - 1) as usize, ib.clamp(0, l.d.nb as i64 - 1) as usize);
        l.degenerate = physics::degenerate(&l.d, l.sel.0, l.sel.1);
        l.wave = None;
        l.mixing = false;
        if let Some(b) = l.degenerate.iter().find(|b| **b != l.sel.1) {
            l.mix.b2 = *b;
        }
        self.update_pattern();
    }

    /// Recompute the displacement pattern and what follows from it.
    fn update_pattern(&mut self) {
        let Some(l) = &mut self.data else { return };
        let e = physics::eigenvector(&l.d, l.sel.0, l.sel.1, l.mixing.then_some(l.mix));
        l.pattern = physics::mode_pattern(&l.d, l.sel.0, &e, l.reps, self.set.mass_weighted);
        l.atoms = (0..l.pattern.pos.len())
            .map(|a| Atom {
                element: l.elements.iter().position(|e| e.name == l.pattern.sym[a]).unwrap_or(0),
                class: self.set.color.class(&l.pattern, a),
            })
            .collect();
        l.bonds = if self.set.bonds { find_bonds(&l.pattern, &l.atoms, self.set.bond_cut as f64) } else { vec![] };
    }

    // ------------------------------------------------------------------ camera
    fn lattice(&self) -> [Vec3; 3] {
        let Some(l) = &self.data else { return [Vec3::X, Vec3::Y, Vec3::Z] };
        [0, 1, 2].map(|i| to_vec(l.d.lattice[i]) * l.reps[i] as f32)
    }

    fn radius(&self) -> f32 {
        let l = self.lattice();
        corners(&l).iter().map(|c| c.length()).fold(0.0, f32::max) + if self.set.octahedra { 7.0 } else { 3.0 } + self.set.amp
    }

    /// Look along a lattice vector (0..2), or obliquely.
    fn view_along(&mut self, axis: Option<usize>) {
        let l = self.lattice();
        let n = l.map(|v| v.normalize_or(Vec3::X));
        let (dir, up) = match axis {
            Some(2) => (n[2], n[1]),
            Some(k) => (n[k], n[2]),
            None => ((n[0] - n[1]).normalize_or(Vec3::X) + n[2] * 0.55, n[2]),
        };
        self.goal.rot = Camera::looking_along(dir, up);
        self.fit();
    }

    /// The whole cell in view, keeping the viewing direction.
    fn fit(&mut self) {
        self.goal.target = Vec3::ZERO;
        let (mut w, mut h) = (0f32, 0f32);
        for c in corners(&self.lattice()) {
            let p = self.goal.rot.inverse() * c;
            (w, h) = (w.max(p.x.abs()), h.max(p.y.abs()));
        }
        let pad = 1.2 + self.set.amp;
        let mut half = (h + pad).max((w + pad) / self.aspect()) * 1.12;
        if self.set.perspective {
            half *= 1.25; // the near part of the cell looks larger
        }
        self.goal.half = half;
    }

    fn aspect(&self) -> f32 {
        (self.view_rect.width() / self.view_rect.height().max(1.0)).max(0.1)
    }

    fn zoom_view(&mut self, f: f32, at: Vec2) {
        let (aspect, r) = (self.aspect(), self.radius());
        self.goal.zoom_at(f, at, aspect, (0.4, 6.0 * r));
    }

    // ------------------------------------------------------------------ scene
    fn scene(&self, p: Palette, height_points: f32) -> Scene {
        let mut s = Scene { traj_width: self.set.line_width, radius: self.radius(), ..Default::default() };
        let Some(l) = &self.data else { return s };
        let o = &self.set;
        let lat = self.lattice();
        let origin = -(lat[0] + lat[1] + lat[2]) * 0.5;
        let amp = o.amp as f64;
        let rgba = |c: Color32, a: f32| [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0, a];
        let now: Vec<Vec3> = (0..l.atoms.len()).map(|a| to_vec(l.pattern.at(a, amp, self.phase)) + origin).collect();
        let ball = |pos, r, color| Solid { pos, axis: Vec3::Y * r, r, color };
        for (a, atom) in l.atoms.iter().enumerate() {
            let e = &l.elements[atom.element];
            if !e.visible {
                continue;
            }
            if o.atoms {
                s.spheres.push(ball(now[a], 0.36 * e.radius * o.atom_size + 0.1, rgba(e.color, e.opacity)));
            }
            if !o.trajectories || atom.class.is_some_and(|c| o.hidden[c]) {
                continue;
            }
            let color = match atom.class {
                Some(c) => class_color(o.color.legend()[c].0, p.dark),
                None => readable(e.color, p.dark),
            };
            let c = rgba(color, 1.0);
            let (re, im) = (to_vec(l.pattern.re[a]) * o.amp, to_vec(l.pattern.im[a]) * o.amp);
            let centre = to_vec(l.pattern.pos[a]) + origin;
            s.trajs.push(Traj { pos: centre, re, im, color: [c[0], c[1], c[2]] });
            if !o.atoms {
                s.spheres.push(ball(now[a], (0.09 + 0.03 * o.line_width) * o.dot_size, c));
            }
            if o.direction {
                // a cone at the bright end of the trajectory, along the motion
                let (sn, cs) = (-0.35f32).sin_cos();
                if let Some(dir) = (im * cs - re * sn).try_normalize() {
                    let r = 0.06 + 0.018 * o.line_width;
                    let at = centre + re * cs + im * sn;
                    s.cones.push(Solid { pos: at - dir * 1.3 * r, axis: dir * 2.6 * r, r, color: c });
                }
            }
        }
        if o.bonds {
            let r = 0.075 * o.atom_size.max(0.6);
            for [a, b] in &l.bonds {
                let (ea, eb) = (&l.elements[l.atoms[*a].element], &l.elements[l.atoms[*b].element]);
                if ea.visible && eb.visible {
                    let mid = (now[*a] + now[*b]) * 0.5;
                    let grey = hex(if p.dark { 0xaab6ca } else { 0x9aa7ba });
                    s.cylinders.push(Solid { pos: now[*a], axis: mid - now[*a], r, color: rgba(grey, ea.opacity) });
                    s.cylinders.push(Solid { pos: now[*b], axis: mid - now[*b], r, color: rgba(grey, eb.opacity) });
                }
            }
        }
        if o.octahedra {
            self.add_octahedra(&mut s, l, origin, &now);
        }
        if o.cell {
            let px = 2.0 * self.cam.half / height_points.max(1.0); // Å per point
            let c = corners(&lat);
            let col = rgba(if p.dark { hex(0x8b94a8) } else { hex(0x8a92a3) }, 1.0);
            for (a, b) in [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)] {
                s.cylinders.push(Solid { pos: c[a], axis: c[b] - c[a], r: 0.8 * px, color: col });
            }
        }
        s
    }

    /// Octahedra of all displayed centres. Corners may lie in cells outside the displayed block;
    /// those atoms are drawn as well.
    fn add_octahedra(&self, s: &mut Scene, l: &Loaded, origin: Vec3, now: &[Vec3]) {
        let (o, reps, nat) = (&self.set, l.reps.map(|n| n as i32), l.d.nat);
        let (sn, cs) = self.phase.sin_cos();
        let mut outside = HashSet::new();
        for (cell, i) in (0..l.atoms.len() / nat).zip(0i32..) {
            let at = [i / (reps[1] * reps[2]), i / reps[2] % reps[1], i % reps[2]];
            for oct in l.elements.iter().flat_map(|e| e.octa.shown()) {
                let e = &l.elements[l.atoms[cell * nat + oct.centre].element];
                if !e.visible {
                    continue;
                }
                let corners = oct.corners.map(|(site, shift)| {
                    let n = [0, 1, 2].map(|k| at[k] + shift[k]);
                    if (0..3).all(|k| (0..reps[k]).contains(&n[k])) {
                        return now[((n[0] * reps[1] + n[1]) * reps[2] + n[2]) as usize * nat + site];
                    }
                    let [r, re, im] = octahedra::image(&l.d, &l.pattern, l.sel.0, site, n);
                    let r = to_vec([0, 1, 2].map(|c| r[c] + o.amp as f64 * (re[c] * cs + im[c] * sn))) + origin;
                    let ligand = &l.elements[l.atoms[site].element];
                    if o.atoms && ligand.visible && outside.insert((site, n)) {
                        let radius = 0.36 * ligand.radius * o.atom_size + 0.1;
                        let c = rgb(ligand.color);
                        s.spheres.push(Solid { pos: r, axis: Vec3::Y * radius, r: radius, color: [c[0], c[1], c[2], ligand.opacity] });
                    }
                    r
                });
                let c = rgb(e.octa.color);
                for f in octahedra::faces() {
                    let v = f.map(|k| corners[k]);
                    let normal = (v[1] - v[0]).cross(v[2] - v[0]).normalize_or(Vec3::Z);
                    s.faces.push(v.map(|pos| Vertex { pos, normal, color: [c[0], c[1], c[2], o.octa_opacity] }));
                }
                for [a, b] in octahedra::edges() {
                    let color = [0.7 * c[0], 0.7 * c[1], 0.7 * c[2], 1.0];
                    s.cylinders.push(Solid { pos: corners[a], axis: corners[b] - corners[a], r: 0.035, color });
                }
            }
        }
    }

    // ------------------------------------------------------------------ exports
    fn save_dialog(&self, suffix: &str, kinds: &[(&str, &str)]) -> Option<PathBuf> {
        let l = self.data.as_ref()?;
        let stem: String = l.title.split([',', '.']).next().unwrap_or("phonon").chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
        let stem = stem.trim_end_matches("_modes");
        let mut d = rfd::FileDialog::new().set_file_name(format!("{stem}_{suffix}.{}", kinds[0].1));
        for (name, ext) in kinds {
            d = d.add_filter(*name, &[*ext]);
        }
        let mut f = d.save_file()?;
        if f.extension().is_none() {
            f.set_extension(kinds[0].1);
        }
        Some(f)
    }

    fn done(&mut self, path: &Path, r: Result<(), String>) {
        match r {
            Ok(()) => self.toast(format!("Saved {}", path.file_name().unwrap_or_default().to_string_lossy()), false),
            Err(e) => self.toast(format!("Could not save: {e}"), true),
        }
    }

    fn save_plot(&mut self, path: &Path, look: Look, size: egui::Vec2) {
        let Some(l) = &self.data else { return };
        let marks = if self.tab == Tab::Weyl { &self.weyl.marks[..] } else { &[] };
        let c = Curves { d: &l.d, ax: &l.ax, jav: &l.jav, slopes: &l.slopes, marks, chosen: None };
        let svg = self.plot.svg(&c, look, (size.x.max(400.0), size.y.max(300.0)), self.export.mark.then_some(l.sel));
        let r = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("svg")) {
            std::fs::write(path, svg).map_err(|e| e.to_string())
        } else {
            dispersion::svg_to_png(&svg, 3.0).and_then(|b| std::fs::write(path, b).map_err(|e| e.to_string()))
        };
        self.done(path, r);
    }

    /// Size in pixels for an image of the 3-D view, `scale` x the size on the screen.
    fn image_size(&self, scale: f32, ppp: f32, limit: f32) -> ((i32, i32), f32) {
        let (w, h) = (self.view_rect.width(), self.view_rect.height());
        let k = (scale * ppp).min(limit / w.max(h));
        (((w * k) as i32 / 2 * 2, (h * k) as i32 / 2 * 2), k)
    }

    fn draw_image(&mut self, p: Palette, size: (i32, i32), k: f32, transparent: bool) -> Result<Vec<u8>, String> {
        let s = self.scene(p, self.view_rect.height());
        let v = View { size, scale: k, persp: self.set.perspective, bg: rgb(view_bg(p)), bg2: rgb(view_bg(p)), transparent, shading: self.set.shading };
        self.renderer.draw_image(&s, &self.cam, &v)
    }

    fn save_picture(&mut self, path: &Path, p: Palette, ppp: f32) {
        let (size, k) = self.image_size(self.export.png_scale, ppp, self.renderer.max_size() as f32);
        let r = self.draw_image(p, size, k, self.export.transparent).and_then(|mut px| {
            for c in px.chunks_exact_mut(4).filter(|c| c[3] > 0 && c[3] < 255) {
                for k in 0..3 {
                    c[k] = (c[k] as u32 * 255 / c[3] as u32).min(255) as u8; // PNG has straight alpha
                }
            }
            write_png(path, &px, size.0 as u32, size.1 as u32)
        });
        self.done(path, r);
    }

    fn save_xyz(&mut self, path: &Path) {
        let Some(l) = &self.data else { return };
        let f = l.d.freqs[l.sel.0 * l.d.nb + l.sel.1] * self.prefs.unit.factor();
        let what = format!("branch {} {f:.2} {}", l.sel.1 + 1, ["cm-1", "THz", "meV"][self.prefs.unit as usize]);
        let s = l.pattern.xyz(&l.d.lattice, l.reps, self.set.amp as f64, 24, &what);
        let r = std::fs::write(path, s).map_err(|e| e.to_string());
        self.done(path, r);
    }

    fn start_video(&mut self, path: PathBuf, ppp: f32) {
        let e = &self.export;
        let (size, scale) = self.image_size(e.video_scale, ppp, 3840.0);
        let frames = e.seconds * e.fps;
        let mut dphase = self.set.speed as f64 * OMEGA / e.fps as f64;
        if e.seamless {
            // a whole number of periods: the video can be looped without a jump
            let periods = (dphase * frames as f64 / std::f64::consts::TAU).round().max(1.0);
            dphase = periods * std::f64::consts::TAU / frames as f64;
        }
        match Recorder::new(path, (size.0 as usize, size.1 as usize), e.fps) {
            Ok(rec) => self.video = Some(VideoJob { rec, size, scale, frame: 0, frames, dphase }),
            Err(e) => self.toast(format!("Could not record: {e}"), true),
        }
    }

    fn step_video(&mut self, p: Palette) {
        let start = Instant::now();
        while start.elapsed().as_millis() < 30 {
            let Some(mut job) = self.video.take() else { return };
            let r = self.draw_image(p, job.size, job.scale, false).and_then(|px| {
                let rgb: Vec<u8> = px.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
                job.rec.frame(&rgb)
            });
            if let Err(e) = r {
                return self.toast(format!("The recording failed: {e}"), true);
            }
            self.phase += job.dphase;
            job.frame += 1;
            if job.frame == job.frames {
                match job.rec.finish() {
                    Ok(f) => self.done(&f, Ok(())),
                    Err(e) => self.toast(format!("The recording failed: {e}"), true),
                }
            } else {
                self.video = Some(job);
            }
        }
    }

    // ------------------------------------------------------------------ keyboard
    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::O)) {
            self.open_dialog(ctx);
        }
        if ctx.memory(|m| m.focused().is_some()) || self.data.is_none() {
            return;
        }
        let (iq, ib) = self.data.as_ref().map(|l| (l.sel.0 as i64, l.sel.1 as i64)).unwrap();
        let hit = |k| ctx.input(|i| i.key_pressed(k) && i.modifiers.is_none());
        for (k, dq, db) in [(Key::ArrowRight, 1, 0), (Key::ArrowLeft, -1, 0), (Key::ArrowUp, 0, 1), (Key::ArrowDown, 0, -1)] {
            if hit(k) {
                self.select(iq + dq, ib + db);
            }
        }
        for (k, axis) in [(Key::Num1, Some(0)), (Key::Num2, Some(1)), (Key::Num3, Some(2)), (Key::Num0, None)] {
            if hit(k) {
                self.view_along(axis);
            }
        }
        if hit(Key::Space) {
            self.playing = !self.playing;
        }
        if hit(Key::B) {
            self.zone.open = !self.zone.open;
        }
        if hit(Key::F) {
            self.side_by_side = !self.side_by_side;
        }
        if hit(Key::Escape) {
            if self.box_mode || self.box_start.is_some() {
                self.box_mode = false;
                self.box_start = None;
            } else {
                self.side_by_side = false;
            }
        }
    }

    // ------------------------------------------------------------------ panels
    fn header(&mut self, ui: &mut Ui, p: Palette) {
        ui.horizontal_centered(|ui| {
            let (r, _) = ui.allocate_exact_size(vec2(34.0, 34.0), Sense::hover());
            ui.painter().rect_filled(r, 9.0, p.accent);
            ui.painter().text(r.center(), Align2::CENTER_CENTER, ph::WAVE_SINE, FontId::proportional(22.0), ui.visuals().selection.stroke.color);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                ui.add_space(9.0);
                let (title, sub) = match &self.data {
                    Some(l) => (l.title.clone(), format!("{} atoms ({}) · {} branches · {} q-points", l.d.nat, l.d.formula(), l.d.nb, l.d.nq)),
                    None => ("Phonon Mode Viewer".into(), "Click a dispersion, watch the atoms move".into()),
                };
                let room = (ui.available_width() - 580.0).max(120.0);
                ui.set_max_width(room);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let version = ui.painter().layout_no_wrap(VERSION.into(), FontId::proportional(12.0), p.muted);
                    ui.scope(|ui| {
                        ui.set_max_width((room - version.size().x - 8.0).max(40.0));
                        ui.add(egui::Label::new(RichText::new(title).family(theme::bold()).size(16.0)).truncate());
                    });
                    ui.label(version).on_hover_text("Version and date of Phonon Mode Viewer");
                });
                ui.add(egui::Label::new(RichText::new(sub).size(12.5).color(p.muted)).truncate());
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (glyph, tip) = if p.dark { (ph::SUN, "Light theme") } else { (ph::MOON, "Dark theme") };
                if icon(ui, false, glyph, tip).clicked() {
                    self.prefs.dark_theme = Some(!p.dark);
                }
                if icon(ui, self.help, ph::QUESTION, "Mouse and keyboard").clicked() {
                    self.help = !self.help;
                }
                if self.data.is_some() {
                    if icon(ui, self.prefs.settings_open, ph::SLIDERS_HORIZONTAL, "Show / hide the settings").clicked() {
                        self.prefs.settings_open = !self.prefs.settings_open;
                    }
                    if icon(ui, false, ph::COLUMNS, "Only the dispersion and the structure, side by side (F)").clicked() {
                        self.side_by_side = true;
                    }
                }
                ui.add_space(6.0);
                let recent = ui.menu_button(RichText::new(format!("Recent {}", ph::CARET_DOWN)), |ui| self.recent_menu(ui));
                recent.response.on_hover_text("Files opened before, and the example");
                if self.data.is_some() {
                    self.save_default_button(ui);
                }
                if primary(ui, format!("{}  Open file", ph::FOLDER_OPEN)).on_hover_text("band.yaml or *_modes.npz (Ctrl+O). Files can also be dropped anywhere on the window").clicked() {
                    self.open_dialog(ui.ctx());
                }
            });
        });
    }

    fn recent_menu(&mut self, ui: &mut Ui) {
        ui.set_min_width(260.0);
        if ui.button(format!("{}  Example: chiral CsCuCl₃", ph::ATOM)).clicked() {
            self.open_example();
            ui.close_menu();
        }
        let mut open = None;
        for f in &self.prefs.recent {
            let name = f.file_name().unwrap_or_default().to_string_lossy();
            if ui.button(format!("{}  {name}", ph::FILE)).on_hover_text(f.display().to_string()).clicked() {
                open = Some(f.clone());
            }
        }
        if let Some(f) = open {
            self.open(f, ui.ctx());
            ui.close_menu();
        }
    }

    fn look(&self, p: Palette) -> Look {
        Look {
            unit: self.prefs.unit,
            color: self.color,
            dark: p.dark,
            fg: p.fg,
            muted: p.muted,
            grid: crate::colors::lerp(p.border, p.muted, 0.25),
            bg: p.card,
            area: p.card,
            accent: p.accent,
        }
    }

    /// From right to left.
    fn plot_tools(&mut self, ui: &mut Ui, p: Palette) {
        let narrow = ui.available_width() < 250.0;
        self.save_menu(ui, p);
        self.unit_box(ui);
        let text = if narrow { ph::ARROWS_OUT.to_string() } else { format!("{} Reset zoom", ph::ARROWS_OUT) };
        if ui.add_enabled(self.plot.zoomed(), egui::Button::new(text)).on_hover_text("Reset zoom. Double-click on the plot does the same").clicked() {
            self.plot.reset_zoom();
        }
    }

    fn unit_box(&mut self, ui: &mut Ui) {
        egui::ComboBox::from_id_salt("unit").width(70.0).selected_text(self.prefs.unit.label()).show_ui(ui, |ui| {
            for u in Unit::ALL {
                ui.selectable_value(&mut self.prefs.unit, u, u.label());
            }
        });
    }

    fn save_menu(&mut self, ui: &mut Ui, p: Palette) {
        ui.menu_button(format!("{} Save", ph::DOWNLOAD_SIMPLE), |ui| {
            switch(ui, &mut self.export.mark, "Mark the selected mode");
            if ui.button("Image or vector graphics (PNG, SVG)…").clicked() {
                ui.close_menu();
                if let Some(f) = self.save_dialog("dispersion", &[("PNG image", "png"), ("SVG vector graphics", "svg")]) {
                    self.save_plot(&f, self.look(p), self.plot_size(ui.ctx()));
                }
            }
        })
        .response
        .on_hover_text("Save the plot as shown: colours, unit and zoom");
    }

    /// The names of the tabs and the button of the Brillouin zone.
    fn tabs(&mut self, ui: &mut Ui, p: Palette) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for (tab, name, tip) in [
                (Tab::Dispersion, "Dispersion", "Phonon dispersion along the path"),
                (Tab::Gamma, "Γ modes", "Irreducible representations of the modes at Γ, IR and Raman activity"),
                (Tab::Weyl, "Weyl points", "Points where two branches touch and that carry a topological charge"),
            ] {
                if toggle(ui, self.tab == tab, name, p.accent).on_hover_text(tip).clicked() {
                    self.tab = tab;
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let on = self.zone.open;
                let text = RichText::new(format!("{} {}", ph::HEXAGON, if ui.available_width() < 142.0 { "Zone" } else { "Brillouin zone" })).family(theme::bold());
                let (fill, fg) = if on { (p.accent, ui.visuals().selection.stroke.color) } else { (crate::colors::lerp(p.card, p.accent, 0.18), p.accent) };
                let button = egui::Button::new(text.color(fg)).fill(fill).stroke(Stroke::new(1.5, p.accent));
                let tip = "Where this q-point is in the Brillouin zone,\nand how the wave travels: wavelength, phase and group velocity (key B)";
                if ui.add(button).on_hover_text(tip).clicked() {
                    self.zone.open = !on;
                }
            });
        });
    }

    fn colour_row(&mut self, ui: &mut Ui, p: Palette) {
        ui.label(RichText::new("Colour").color(p.muted));
        for m in ColorMode::ALL {
            let tip = match m {
                ColorMode::Branch => "Colour the curves by branch number",
                ColorMode::Abs => "Colour by the phonon angular momentum |J| (0 = linear, 1 ħ = circular)",
                ColorMode::J(_) => "Colour by this component of the angular momentum, with its sign",
            };
            let tint = if m == ColorMode::Branch { p.accent } else { m.tint() };
            if toggle(ui, self.color == m, m.label(), tint).on_hover_text(tip).clicked() {
                self.color = m;
            }
        }
    }

    fn dispersion_panel(&mut self, ui: &mut Ui, p: Palette) {
        const INFO: f32 = 104.0;
        let full = !self.side_by_side;
        if full {
            self.tabs(ui, p);
            if self.tab == Tab::Gamma {
                self.gamma_panel(ui, p);
                self.info(ui, p);
                return;
            }
        }
        let weyl = full && self.tab == Tab::Weyl;
        let mut ask = None;
        if full && !weyl {
            // in one row if there is room
            let wide = ui.available_width() > 560.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                self.colour_row(ui, p);
                if wide {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| self.plot_tools(ui, p));
                }
            });
            if !wide {
                ui.horizontal(|ui| ui.with_layout(Layout::right_to_left(Align::Center), |ui| self.plot_tools(ui, p)));
            }
        }
        if weyl {
            // the colours are chosen in the first tab
            ui.horizontal(|ui| {
                if self.weyl.open_button(ui) {
                    ask = Some(Ask::Open);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| self.plot_tools(ui, p));
            });
            let (Some(l), other, unit) = (&self.data, self.original.is_some(), self.prefs.unit) else { return };
            ask = self.weyl.controls(ui, l.d.nb, other, unit, p).or(ask);
        }
        if self.color != ColorMode::Branch {
            legend_bar(ui, self.color, p);
        }
        let look = self.look(p);
        let Some(l) = &self.data else { return };
        if self.weyl.stale {
            self.weyl.find_marks(&l.d, &l.ax, &l.zone);
        }
        let marks = if self.tab == Tab::Weyl { &self.weyl.marks[..] } else { &[] };
        let curves = Curves { d: &l.d, ax: &l.ax, jav: &l.jav, slopes: &l.slopes, marks, chosen: self.weyl.chosen };
        let room = ui.available_height() - if full { INFO } else { 0.0 };
        let list = if weyl { self.weyl.list_height(room) } else { 0.0 };
        let size = vec2(ui.available_width(), (room - list).max(120.0));
        ui.ctx().data_mut(|d| d.insert_temp(Id::new("plot size"), size));
        let event = ui.allocate_ui(size, |ui| {
            let (ppp, texture, renderer) = (ui.ctx().pixels_per_point(), self.textures[1], &mut self.renderer);
            self.plot.ui(ui, &curves, look, l.sel, &mut |mesh, size| {
                if let Err(e) = renderer.draw_plot(mesh, (size.x, size.y), ppp) {
                    eprintln!("{e}");
                }
                texture
            })
        }).inner;
        match event {
            Some(Event::Select(iq, ib)) => self.select(iq as i64, ib as i64),
            Some(Event::Mark(i)) => {
                // also the nearest mode of the lower branch
                let m = &self.weyl.marks[i];
                let far = |i: &usize| (l.ax.x[*i] - m.x).abs();
                let iq = (0..l.d.nq).min_by(|a, b| far(a).total_cmp(&far(b))).unwrap_or(0);
                let off = |b: &usize| (l.d.freqs[iq * l.d.nb + b] - m.freq).abs();
                let ib = (0..l.d.nb).min_by(|a, b| off(a).total_cmp(&off(b))).unwrap_or(0);
                self.weyl.chosen = Some(m.point);
                self.select(iq as i64, ib as i64);
            }
            None => {}
        }
        if list > 0.0 {
            let unit = self.prefs.unit;
            let size = vec2(ui.available_width(), list - ui.spacing().item_spacing.y);
            ask = ui.allocate_ui(size, |ui| {
                ui.set_min_height(size.y);
                self.weyl.list(ui, unit, p)
            }).inner.or(ask);
        }
        if full {
            self.info(ui, p);
        }
        if let Some(a) = ask {
            self.answer(a, ui.ctx());
        }
    }

    fn answer(&mut self, ask: Ask, ctx: &egui::Context) {
        match ask {
            Ask::Open => {
                let f = rfd::FileDialog::new().set_title("Open force constants").add_filter("phonopy_params.yaml", &["yaml", "yml"]).pick_file();
                if let (Some(f), Some(l)) = (f, self.original.as_ref().or(self.data.as_ref())) {
                    self.weyl.load(&f, &l.d, ctx);
                }
            }
            Ask::Recalculate => {
                let (Some(s), Some(l)) = (&self.weyl.source, &self.data) else { return };
                let (d, title, sel) = (s.fc.dispersion(&l.d), format!("{} – from force constants", s.name), l.sel);
                self.show_calculated(d, title, sel);
            }
            Ask::Cut(i) => {
                let (Some(s), Some(f)) = (&self.weyl.source, &self.weyl.found) else { return };
                let w = &f.points[i];
                let (q, band) = (w.images[0].0, w.band);
                let (d, iq) = weyl_tab::cut(s, q);
                let title = format!("{} – through W = ({:.3}, {:.3}, {:.3})", s.name, q[0], q[1], q[2]).replace("-", "−");
                let y = weyl_tab::cut_range(&d, band, w.freq);
                self.show_calculated(d, title, (iq, band));
                self.plot.show_frequencies(y);
            }
            Ask::Back => self.show_original(),
            Ask::SaveList => {
                if let Some(f) = self.save_dialog("weyl_points", &[("Table (CSV)", "csv")]) {
                    let r = std::fs::write(&f, self.weyl.csv()).map_err(|e| e.to_string());
                    self.done(&f, r);
                }
            }
        }
    }

    /// Table of the modes at Γ with their symmetry. A click selects a mode.
    fn gamma_panel(&mut self, ui: &mut Ui, p: Palette) {
        let height = (ui.available_height() - 104.0).max(120.0);
        let unit = self.prefs.unit;
        let Some(l) = &mut self.data else { return };
        let mut go = None;
        ui.allocate_ui(vec2(ui.available_width(), height), |ui| {
            ui.set_min_height(height);
            let at_gamma = symmetry::is_gamma(&l.d, l.sel.0);
            if symmetry::gamma(&l.d).is_none() {
                ui.label(RichText::new("This file has no Γ point (q = 0), so there is nothing to show here.").color(p.muted));
                return;
            }
            let tolerance = &mut self.gamma_tolerance;
            let found = l.gamma.get_or_insert_with(|| symmetry::analyse_all(&l.d, *tolerance));
            // Γ can occur several times on the path; the LO modes depend on the direction
            if let (true, Ok((all, _))) = (at_gamma, &found) {
                l.gamma_at = all.iter().position(|g| g.iq == l.sel.0).unwrap_or(0);
            }
            let mut changed = false;
            ui.horizontal(|ui| {
                if let Ok((all, _)) = &found {
                    let g = &all[l.gamma_at.min(all.len() - 1)];
                    let mut job = egui::text::LayoutJob::default();
                    let mut index = false; // P 6_1 2 2: the 1 is an index
                    for c in g.space_group.chars().filter(|c| *c != ' ') {
                        if c != '_' {
                            let size = if index { 10.5 } else { 15.0 };
                            job.append(&c.to_string(), 0.0, egui::TextFormat { font_id: FontId::new(size, theme::bold()), ..format(size, p.fg) });
                        }
                        index = c == '_';
                    }
                    job.append(&format!(" (No. {})", g.number), 0.0, format(14.0, p.fg));
                    ui.label(job);
                    if ui.available_width() > 250.0 {
                        ui.label(RichText::new(format!("point group {}", g.point_group)).color(p.muted));
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("unit").width(70.0).selected_text(unit.label()).show_ui(ui, |ui| {
                        for u in Unit::ALL {
                            ui.selectable_value(&mut self.prefs.unit, u, u.label());
                        }
                    });
                    let drag = egui::DragValue::new(tolerance).range(1e-5..=0.3).speed(2e-4).max_decimals(5).suffix(" Å").update_while_editing(false);
                    changed = ui.add(drag).on_hover_text("Tolerance of the atomic positions in the search for the symmetry.\nIncrease it if the space group found is too low").changed();
                    if ui.available_width() > 150.0 {
                        ui.label(RichText::new("tolerance").color(p.muted));
                    }
                });
            });
            match found {
                Err(e) => {
                    ui.label(RichText::new(e.as_str()).color(p.muted));
                }
                Ok((all, split)) => {
                    let g = &all[l.gamma_at.min(all.len() - 1)];
                    let sum = |ui: &mut Ui, name: &str, n: &[usize], tip: &str| {
                        let mut job = egui::text::LayoutJob::default();
                        job.append(&format!("{name} = "), 0.0, format(13.5, p.muted));
                        let mut first = true;
                        for (i, k) in g.irreps.iter().zip(n).filter(|x| *x.1 > 0) {
                            let k = if *k > 1 { k.to_string() } else { String::new() };
                            job.append(&format!("{}{k}", if first { "" } else { " + " }), 0.0, format(13.5, p.fg));
                            irrep_name(&mut job, &i.name, 13.5, p.fg);
                            first = false;
                        }
                        job.wrap.max_width = ui.available_width();
                        ui.label(job).on_hover_text(tip);
                    };
                    let optical: Vec<usize> = g.total.iter().zip(&g.acoustic).map(|(a, b)| a.saturating_sub(*b)).collect();
                    sum(ui, "Γ optical", &optical, "Expected from the atomic positions");
                    sum(ui, "Γ acoustic", &g.acoustic, "The three translations of the crystal");
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let note = |ui: &mut Ui, t: &str, tip: &str| {
                            ui.label(RichText::new(t).size(13.5).color(p.muted)).on_hover_text(tip);
                        };
                        match split {
                            Splitting::Yes => {
                                note(ui, "LO–TO splitting, q → 0 from", "The frequencies of the LO modes depend on the direction from which the path reaches Γ");
                                let mut names: Vec<&str> = vec![];
                                for (k, m) in all.iter().enumerate() {
                                    if names.contains(&m.towards.as_str()) && k != l.gamma_at {
                                        continue;
                                    }
                                    names.push(&m.towards);
                                    let name = if m.towards.is_empty() { format!("#{}", m.iq) } else { m.towards.clone() };
                                    if toggle(ui, k == l.gamma_at, name, p.accent).on_hover_text(format!("Γ at q-point {}", m.iq)).clicked() {
                                        l.gamma_at = k;
                                        if at_gamma {
                                            go = Some((m.iq, l.sel.1));
                                        }
                                    }
                                }
                            }
                            Splitting::No => note(ui, "No LO–TO splitting in this file", "The frequencies at Γ do not depend on the direction of q. The splitting needs the Born charges\nand the dielectric constant in the calculation (BORN file of phonopy)"),
                            Splitting::Unknown => note(ui, "LO–TO splitting: this path does not tell", "The path reaches Γ only from directions in which split and unsplit modes look the same"),
                        }
                    });
                    let clicked = self::gamma_table(ui, p, g, &mut self.gamma_filter, unit, at_gamma.then_some(l.sel.1), *split == Splitting::Yes);
                    go = clicked.map(|b| (g.iq, b)).or(go);
                }
            }
            if changed {
                l.gamma = None;
            }
        });
        if let Some((iq, ib)) = go {
            self.select(iq as i64, ib as i64);
        }
    }

    fn plot_size(&self, ctx: &egui::Context) -> egui::Vec2 {
        ctx.data(|d| d.get_temp(Id::new("plot size"))).unwrap_or(vec2(700.0, 560.0))
    }

    fn info(&mut self, ui: &mut Ui, p: Palette) {
        let Some(l) = &self.data else { return };
        let (iq, ib) = l.sel;
        let m = iq * l.d.nb + ib;
        let f = l.d.freqs[m] * self.prefs.unit.factor();
        let q = &l.d.q[3 * iq..][..3];
        let tick = l.ax.ticks.iter().find(|t| (t.0 - l.ax.x[iq]).abs() < 1e-9 && !t.1.is_empty()).map(|t| t.1.clone());
        let (j, jav, deg) = (l.j[m], l.jav[m], l.degenerate.len());
        let (nq, nb) = (l.d.nq, l.d.nb);
        let (mut q_in, mut b_in) = (iq, ib + 1);
        egui::Frame::new().fill(p.field).corner_radius(10).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{f:.2}").replace('-', "−")).family(theme::bold()).size(25.0));
                ui.label(RichText::new(self.prefs.unit.label()).color(p.muted).size(15.0));
                if f < 0.0 {
                    pill(ui, "imaginary", crate::PINK);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add(egui::DragValue::new(&mut b_in).range(1..=nb).speed(0.1)).on_hover_text("Branch (↑ ↓ keys)");
                    ui.label(RichText::new("branch").color(p.muted));
                    ui.add(egui::DragValue::new(&mut q_in).range(0..=nq - 1).speed(0.2)).on_hover_text("q-point (← → keys)");
                    ui.label(RichText::new("q-point").color(p.muted));
                });
            });
            let label = tick.map(|t| format!(" = {t}")).unwrap_or_default();
            ui.add(egui::Label::new(minus(format!("q = ({:.4}, {:.4}, {:.4}){label}", q[0], q[1], q[2]))).truncate());
            ui.horizontal(|ui| {
                let jn = physics::norm(j);
                ui.label(format!("J = {} ħ   |J| = {jn:.3} ħ", vector(j)));
                let (t, c) = match jn {
                    x if x > physics::CIRCULAR => ("circular", 0x7b2cbf),
                    x if x > physics::LINEAR => ("elliptical", 0x2a9d8f),
                    _ => ("linear", 0x808694),
                };
                pill(ui, t, hex(c));
                if deg > 1 {
                    let name = format!("{deg}-fold{}", if ui.available_width() > 150.0 { " degenerate" } else { "" });
                    pill(ui, name, hex(0xc77700)).on_hover_text(format!(
                        "{deg}-fold degenerate. The eigenvectors inside this set are not unique.\nThe average over the set does not depend on the choice:\nJ = {} ħ",
                        vector(jav)
                    ));
                }
            });
        });
        if (q_in, b_in) != (iq, ib + 1) {
            self.select(q_in as i64, b_in as i64 - 1);
        }
    }

    fn view_panel(&mut self, ui: &mut Ui, p: Palette) {
        let all = ui.available_rect_before_wrap();
        ui.advance_cursor_after_rect(all);
        let strip = if self.side_by_side { 0.0 } else { 46.0 };
        let r = Rect::from_min_max(all.min, all.max - vec2(0.0, strip));
        if (r.size() - self.view_rect.size()).length() > 0.5 && self.data.is_some() {
            self.view_rect = r;
            if self.cam.target == Vec3::ZERO {
                self.fit();
            }
        }
        self.view_rect = r;
        self.view_input(ui, r);

        let ppp = ui.ctx().pixels_per_point();
        let size = ((r.width() * ppp).round().max(1.0) as i32, (r.height() * ppp).round().max(1.0) as i32);
        let s = self.scene(p, r.height());
        let v = View { size, scale: ppp, persp: self.set.perspective, bg: rgb(view_bg(p)), bg2: rgb(if p.dark { hex(0x0c131f) } else { hex(0xeaf0f7) }), transparent: false, shading: self.set.shading && !self.renderer.software };
        match self.renderer.draw_screen(&s, &self.cam, &v) {
            Ok(()) => {
                let uv = Rect::from_min_max(pos2(0.0, 1.0), pos2(1.0, 0.0));
                let rounding = if strip > 0.0 { egui::CornerRadius { nw: 13, ne: 13, sw: 0, se: 0 } } else { 13.into() };
                ui.painter().add(egui::epaint::RectShape::filled(r, rounding, Color32::WHITE).with_texture(self.textures[0], uv));
            }
            Err(e) => {
                ui.painter().text(r.center(), Align2::CENTER_CENTER, e, FontId::proportional(15.0), p.fg);
            }
        }
        let painter = ui.painter_at(r);
        self.axes_and_elements(&painter, r, p);
        if let (Some(a), Some(b)) = (self.box_start, ui.input(|i| i.pointer.interact_pos())) {
            let b = Rect::from_two_pos(a, b).intersect(r);
            painter.rect(b, 3.0, p.accent.gamma_multiply(0.14), Stroke::new(1.5, p.accent), StrokeKind::Middle);
        }
        if strip > 0.0 {
            let bar = Rect::from_min_max(pos2(all.left(), r.bottom()), all.max);
            self.play_bar(ui, bar, p);
            self.view_tools(ui.ctx(), r, p);
        }
        self.traj_legend(ui.ctx(), r, p);
        self.degenerate_panel(ui.ctx(), r, p);
    }

    /// Directions of a, b, c in the lower left corner, the elements in the lower right one.
    fn axes_and_elements(&self, paint: &egui::Painter, r: Rect, p: Palette) {
        let Some(l) = &self.data else { return };
        // above the legend of the trajectories, if there is one
        let legend = self.set.trajectories && !self.set.color.legend().is_empty();
        let bottom = r.bottom() - if legend { paint.ctx().data(|d| d.get_temp(Id::new("legend height"))).unwrap_or(38.0) + 8.0 } else { 0.0 };
        let o = pos2(r.left() + 48.0, bottom - 46.0);
        let mut axes = [0, 1, 2].map(|k| (self.cam.rot.inverse() * to_vec(l.d.lattice[k]).normalize_or(Vec3::X), hex(AXES[k]), ["a", "b", "c"][k]));
        axes.sort_by(|a, b| a.0.z.total_cmp(&b.0.z));
        for (v, c, name) in axes {
            let d = vec2(v.x, -v.y);
            let tip = o + d * 27.0;
            paint.line_segment([o, tip], Stroke::new(2.4, c));
            if d.length() > 0.25 {
                let u = d.normalized();
                let side = vec2(-u.y, u.x) * 4.2;
                paint.add(egui::Shape::convex_polygon(vec![tip + u * 8.0, tip + side, tip - side], c, Stroke::NONE));
            } else {
                paint.circle_filled(o, 5.0, c); // points at the viewer
            }
            let away = if d.length() > 0.25 { d.normalized() * (27.0 * d.length() + 16.0) } else { vec2(-11.0, 11.0) };
            paint.text(o + away, Align2::CENTER_CENTER, name, FontId::new(14.0, theme::bold()), c);
        }
        if legend && !self.set.atoms && !self.set.octahedra {
            return; // nothing has the colour of its element
        }
        let mut x = r.right() - 18.0;
        for e in l.elements.iter().rev().filter(|e| e.visible) {
            let y = bottom - 24.0;
            x = paint.text(pos2(x, y), Align2::RIGHT_CENTER, &e.name, FontId::new(15.0, theme::bold()), p.fg).left() - 15.0;
            paint.circle_filled(pos2(x, y), 8.0, e.color);
            paint.circle_filled(pos2(x - 2.6, y - 2.8), 2.3, Color32::from_white_alpha(170));
            x -= 24.0;
        }
    }

    fn view_input(&mut self, ui: &mut Ui, r: Rect) {
        let resp = ui.interact(r, Id::new("view"), Sense::click_and_drag());
        let aspect = self.aspect();
        let mods = ui.input(|i| i.modifiers);
        let unit = |p: egui::Pos2| {
            let d = (p - r.center()) * 2.0;
            Vec2::new(d.x / r.width(), -d.y / r.height())
        };
        if resp.drag_started_by(egui::PointerButton::Primary) && (self.box_mode || mods.command) {
            self.box_start = ui.input(|i| i.pointer.press_origin());
        }
        if let Some(a) = self.box_start {
            if !resp.dragged() || resp.drag_stopped() {
                self.box_start = None;
                if let Some(b) = resp.interact_pointer_pos().map(|b| Rect::from_two_pos(a, b).intersect(r)) {
                    if b.width() > 6.0 && b.height() > 6.0 {
                        self.goal.target += self.goal.plane(unit(b.center()), aspect);
                        self.zoom_view((r.width() / b.width()).min(r.height() / b.height()), Vec2::ZERO);
                        self.box_mode = false;
                    }
                }
            }
        } else if resp.dragged() {
            let d = resp.drag_delta() / r.height();
            if resp.dragged_by(egui::PointerButton::Primary) && !mods.shift {
                self.goal.rotate(Vec2::new(d.x, d.y));
                self.cam.rot = self.goal.rot; // follows the hand without a delay
            } else {
                let shift = self.goal.rot * Vec3::new(-d.x, d.y, 0.0) * 2.0 * self.cam.half;
                self.goal.target += shift;
                self.cam.target += shift;
            }
        }
        if resp.double_clicked() {
            self.fit();
        }
        if let Some(pos) = resp.hover_pos() {
            let (s, z) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let f = (s / 260.0).exp() * z;
            if f != 1.0 {
                self.zoom_view(f, unit(pos));
            }
            if self.box_mode || mods.command {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            } else if resp.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }
        }
    }

    fn view_tools(&mut self, ctx: &egui::Context, r: Rect, p: Palette) {
        egui::Area::new(Id::new("tools")).fixed_pos(r.min + vec2(10.0, 10.0)).constrain_to(r).show(ctx, |ui| {
            theme::floating(p).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (k, name) in ["a", "b", "c"].into_iter().enumerate() {
                        let b = egui::Button::new(RichText::new(name).family(theme::bold()).size(15.0).color(hex(AXES[k]))).frame(false).min_size(vec2(28.0, 30.0));
                        if ui.add(b).on_hover_text(format!("Look along {name} (key {})", k + 1)).clicked() {
                            self.view_along(Some(k));
                        }
                    }
                    if icon(ui, false, ph::CUBE, "Oblique view (key 0)").clicked() {
                        self.view_along(None);
                    }
                    ui.separator();
                    if icon(ui, false, ph::PLUS, "Zoom in").clicked() {
                        self.zoom_view(1.35, Vec2::ZERO);
                    }
                    if icon(ui, false, ph::MINUS, "Zoom out").clicked() {
                        self.zoom_view(1.0 / 1.35, Vec2::ZERO);
                    }
                    if icon(ui, self.box_mode, ph::SELECTION_PLUS, "Zoom into a box: click, then drag (or Ctrl+drag at any time)").clicked() {
                        self.box_mode = !self.box_mode;
                    }
                    if icon(ui, false, ph::CORNERS_OUT, "Whole cell in view (double-click)").clicked() {
                        self.fit();
                    }
                    ui.separator();
                    if icon(ui, self.set.perspective, ph::PERSPECTIVE, "Perspective").clicked() {
                        self.set.perspective = !self.set.perspective;
                    }
                });
            });
        });
    }

    /// Hidden while playing, because the moving slider distracts; shown under the mouse and when paused.
    fn play_bar(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let near = |at: Option<egui::Pos2>| at.is_some_and(|at| r.contains(at));
        let (over, held) = ui.input(|i| (near(i.pointer.hover_pos()) && !i.pointer.any_down(), i.pointer.any_down() && near(i.pointer.press_origin())));
        let shown = ui.ctx().animate_bool_with_time(Id::new("play bar"), over || held || !self.playing, 0.15);
        if shown < 1.0 {
            let hint = Rect::from_center_size(r.center(), vec2(44.0, 4.0));
            ui.painter().rect_filled(hint, 2.0, p.border.gamma_multiply(1.0 - shown));
        }
        if shown == 0.0 {
            return;
        }
        ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, p.border.gamma_multiply(shown)));
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(r.shrink2(vec2(12.0, 4.0))), |ui| {
            ui.set_opacity(shown);
            ui.horizontal_centered(|ui| {
                let glyph = if self.playing { ph::PAUSE } else { ph::PLAY };
                if icon(ui, true, glyph, "Play / pause (space)").clicked() {
                    self.playing = !self.playing;
                }
                let turn = std::f64::consts::TAU;
                let mut t = self.phase.rem_euclid(turn) / turn;
                let room = ui.available_width() > 400.0; // else only the phase: speed and amplitude are in the settings too
                let w = (ui.available_width() - if room { 330.0 } else { 0.0 }).clamp(60.0, 420.0);
                let s = track(ui, &mut t, 0.0..=1.0, 0.0, w).on_hover_text("Phase of the vibration: drag to step through one period");
                if s.dragged() || s.changed() {
                    self.phase = t * turn;
                    self.playing = false;
                }
                if !room {
                    return;
                }
                let d = self.defaults().set;
                for (name, v, default, lo, hi, unit) in [
                    ("speed", &mut self.set.speed, d.speed, 0.1, 3.0, "×"),
                    ("amplitude", &mut self.set.amp, d.amp, 0.05, 4.0, " Å"),
                ] {
                    ui.label(RichText::new(name).color(p.muted));
                    let mut x = *v as f64;
                    let s = track(ui, &mut x, lo..=hi, 0.05, 84.0).on_hover_text(format!("{v:.2}{unit} (double-click: default)"));
                    if s.double_clicked() {
                        *v = default;
                    } else if s.changed() {
                        *v = x as f32;
                    }
                }
            });
        });
    }

    fn traj_legend(&mut self, ctx: &egui::Context, r: Rect, p: Palette) {
        let legend = self.set.color.legend();
        if legend.is_empty() || !self.set.trajectories {
            return;
        }
        let area = egui::Area::new(Id::new("legend")).pivot(Align2::LEFT_BOTTOM).fixed_pos(r.left_bottom() + vec2(10.0, -10.0)).constrain_to(r).show(ctx, |ui| {
            theme::floating(p).show(ui, |ui| {
                ui.set_max_width(r.width() - 40.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(3.0, 2.0);
                    for (k, (c, name)) in legend.iter().enumerate() {
                        let on = !self.set.hidden[k];
                        let mut text = egui::text::LayoutJob::default();
                        let f = |c, strike| egui::TextFormat {
                            font_id: FontId::proportional(16.0),
                            color: c,
                            strikethrough: if strike { Stroke::new(1.0, p.muted) } else { Stroke::NONE },
                            ..Default::default()
                        };
                        text.append("● ", 0.0, f(if on { class_color(*c, p.dark) } else { p.border }, false));
                        text.append(name, 0.0, f(if on { p.fg } else { p.muted }, !on));
                        let tip = if on { "Click to hide these trajectories" } else { "Click to show these trajectories" };
                        if ui.add(egui::Button::new(text).frame(false)).on_hover_text(tip).clicked() {
                            self.set.hidden[k] = on;
                        }
                    }
                });
            });
        });
        ctx.data_mut(|d| d.insert_temp(Id::new("legend height"), area.response.rect.height()));
    }

    fn degenerate_panel(&mut self, ctx: &egui::Context, r: Rect, p: Palette) {
        let Some(l) = &mut self.data else { return };
        if l.degenerate.len() < 2 {
            return;
        }
        let (iq, ib) = l.sel;
        let before = (l.mixing, l.mix);
        let mut choose = None;
        let top = if self.side_by_side { 48.0 } else { 62.0 };
        egui::Area::new(Id::new("degenerate")).pivot(Align2::RIGHT_TOP).fixed_pos(r.right_top() + vec2(-10.0, top)).constrain_to(r).show(ctx, |ui| {
            theme::floating(p).inner_margin(10).show(ui, |ui| {
                ui.set_max_width(290.0);
                let caret = if self.degen_open { ph::CARET_DOWN } else { ph::CARET_RIGHT };
                let head = RichText::new(format!("{caret} Degenerate modes ({})", l.degenerate.len())).family(theme::bold());
                if ui.add(egui::Button::new(head).frame(false)).clicked() {
                    self.degen_open = !self.degen_open;
                }
                if !self.degen_open {
                    return;
                }
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for b in &l.degenerate {
                        if toggle(ui, *b == ib && !l.mixing, format!("{}", b + 1), p.accent).on_hover_text(format!("Eigenvector of branch {} as given in the file", b + 1)).clicked() {
                            choose = Some(*b);
                        }
                    }
                    if toggle(ui, l.mixing, "combine", hex(0xc77700)).on_hover_text("Show a combination of two of these modes").clicked() {
                        l.mixing = !l.mixing;
                    }
                });
                if !l.mixing {
                    return;
                }
                ui.horizontal(|ui| {
                    ui.label(format!("cos θ · e({}) + exp(iφ) sin θ ·", ib + 1));
                    if l.degenerate.len() > 2 {
                        egui::ComboBox::from_id_salt("b2").width(50.0).selected_text(format!("e({})", l.mix.b2 + 1)).show_ui(ui, |ui| {
                            for b in l.degenerate.iter().filter(|b| **b != ib) {
                                ui.selectable_value(&mut l.mix.b2, *b, format!("e({})", b + 1));
                            }
                        });
                    } else {
                        ui.label(format!("e({})", l.mix.b2 + 1));
                    }
                });
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for (name, phi, tip) in [("e₁+i e₂", 90.0, "circular if e₁ and e₂ are perpendicular linear motions"), ("e₁−i e₂", -90.0, "the opposite circular combination"), ("e₁+e₂", 0.0, "in phase"), ("e₁−e₂", 180.0, "in antiphase")] {
                        let on = l.mix.theta == 45.0 && l.mix.phi == phi;
                        if toggle(ui, on, name, p.accent).on_hover_text(tip).clicked() {
                            (l.mix.theta, l.mix.phi) = (45.0, phi);
                        }
                    }
                });
                for (name, v, range) in [("θ", &mut l.mix.theta, 0.0..=90.0), ("φ", &mut l.mix.phi, -180.0..=180.0)] {
                    ui.horizontal(|ui| {
                        left_label(ui, 14.0, RichText::new(name));
                        track(ui, v, range, 1.0, 190.0);
                        ui.label(RichText::new(minus(format!("{v:.0}°"))).color(p.muted));
                    });
                }
                let j = physics::eig_j(&physics::eigenvector(&l.d, iq, ib, Some(l.mix)));
                ui.label(format!("J = {} ħ", vector(j)));
            });
        });
        let changed = before != (l.mixing, l.mix);
        if let Some(b) = choose {
            self.select(iq as i64, b as i64);
        } else if changed {
            self.update_pattern();
        }
    }

    fn defaults(&self) -> Defaults {
        self.defaults_for(self.data.as_ref().is_some_and(|l| l.title == EXAMPLE_TITLE))
    }

    /// The saved defaults or else the built-in ones. The built-in ones of the example show only the
    /// trajectories, coloured by their polarization.
    fn defaults_for(&self, example: bool) -> Defaults {
        match &self.prefs.defaults {
            Some(d) => d.clone(),
            None if example => Defaults {
                set: Settings { atoms: false, bonds: false, color: TrajColor::PolSense(2), ..Default::default() },
                ..Default::default()
            },
            None => Defaults::default(),
        }
    }

    /// Keep the present settings as defaults.
    fn save_default_button(&mut self, ui: &mut Ui) {
        let now = Defaults { set: self.set.clone(), plot_color: self.color };
        let save = egui::Button::new(format!("{} Save as default", ph::FLOPPY_DISK));
        let tip = "The program starts with the present settings from now on, and \"Reset all\" returns to them.\nIncluded: everything shown, colours, motion and sizes. Not included: the elements and the cell repeats, which belong to a structure.";
        if ui.add_enabled(now != self.defaults_for(false), save).on_hover_text(tip).on_disabled_hover_text("These are the defaults already").clicked() {
            self.prefs.defaults = Some(now);
            self.save_now = true;
            self.toast("Saved as default", false);
        }
    }

    /// Back to the built-in defaults; shown only if there are saved ones.
    fn original_button(&mut self, ui: &mut Ui) {
        if self.prefs.defaults.is_some() && ui.button("Original").on_hover_text("Forget the saved defaults and use the original settings of the program").clicked() {
            self.prefs.defaults = None;
            Defaults { set: self.set, plot_color: self.color } = self.defaults();
            self.save_now = true;
            self.toast("Original defaults restored", false);
        }
    }

    fn settings_panel(&mut self, ui: &mut Ui, p: Palette) {
        let Defaults { set: d, plot_color } = self.defaults();
        let before = (self.set.clone(), self.data.as_ref().map(|l| l.reps));
        ui.horizontal(|ui| {
            ui.label(RichText::new("Settings").family(theme::bold()).size(16.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button(format!("{} Reset all", ph::ARROW_COUNTER_CLOCKWISE)).on_hover_text("All settings, the elements and the cell repeats back to their defaults").clicked() {
                    (self.set, self.color) = (d.clone(), plot_color);
                    if let Some(l) = &mut self.data {
                        l.reps = [1; 3];
                        l.elements.iter_mut().for_each(|e| (e.visible, e.opacity) = (true, 1.0));
                        l.usual_octahedra();
                    }
                }
                self.original_button(ui);
            });
        });
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let s = &mut self.set;
            section(ui, "SHOW");
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for (name, v) in [("Atoms", &mut s.atoms), ("Trajectories", &mut s.trajectories), ("Direction", &mut s.direction), ("Bonds", &mut s.bonds), ("Octahedra", &mut s.octahedra), ("Cell", &mut s.cell)] {
                    if toggle(ui, *v, name, p.accent).clicked() {
                        *v = !*v;
                    }
                }
            });
            if let (true, Some(l)) = (s.octahedra, &mut self.data) {
                section(ui, "OCTAHEDRA");
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let mut any = false;
                    for e in l.elements.iter_mut().filter(|e| e.octa.found.is_ok()) {
                        any = true;
                        if toggle(ui, e.octa.on, &e.name, e.octa.color).on_hover_text("Octahedra around this element").clicked() {
                            e.octa.on = !e.octa.on;
                        }
                    }
                    if !any {
                        ui.label(RichText::new("none found").color(p.muted));
                    }
                    if ui.button(format!("{} Choose…", ph::GEAR)).on_hover_text("Which elements are centres and corners, distances, colours").clicked() {
                        self.octa_open = !self.octa_open;
                    }
                });
                slider(ui, "Opacity", &mut s.octa_opacity, d.octa_opacity, 0.05..=1.0, 0.05, "");
            }
            section(ui, "TRAJECTORY COLOUR");
            egui::ComboBox::from_id_salt("tcolor").height(360.0).width(ui.available_width() - 8.0).selected_text(s.color.label()).show_ui(ui, |ui| {
                for c in TrajColor::ALL {
                    if ui.selectable_value(&mut s.color, c, c.label()).clicked() {
                        s.hidden = [false; 5];
                    }
                }
            });
            section(ui, "MOTION AND SIZES");
            slider(ui, "Amplitude", &mut s.amp, d.amp, 0.05..=4.0, 0.05, " Å");
            slider(ui, "Speed", &mut s.speed, d.speed, 0.1..=3.0, 0.05, "×");
            if s.atoms {
                slider(ui, "Atom size", &mut s.atom_size, d.atom_size, 0.2..=2.5, 0.05, "×");
            } else {
                slider(ui, "Dot size", &mut s.dot_size, d.dot_size, 0.2..=2.0, 0.05, "×");
            }
            slider(ui, "Line width", &mut s.line_width, d.line_width, 1.0..=10.0, 0.5, "");
            if s.bonds {
                slider(ui, "Bond cutoff", &mut s.bond_cut, d.bond_cut, 1.5..=4.0, 0.1, " Å");
            }
            switch(ui, &mut s.mass_weighted, "Mass-weighted (eigenvector)").on_hover_text("Show the eigenvector itself instead of the real displacements e/√m");
            switch(ui, &mut s.shading, "Contact shadows").on_hover_text("Soft shadows where atoms are close to each other");
            if let Some(l) = &mut self.data {
                section(ui, "ELEMENTS");
                for e in &mut l.elements {
                    ui.horizontal(|ui| {
                        let glyph = if e.visible { ph::EYE } else { ph::EYE_SLASH };
                        if icon(ui, false, glyph, "Show / hide this element").clicked() {
                            e.visible = !e.visible;
                        }
                        let (c, _) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::hover());
                        ui.painter().circle(c.center(), 7.5, e.color, Stroke::new(1.0, p.muted.gamma_multiply(0.6)));
                        left_label(ui, 24.0, RichText::new(&e.name).family(theme::bold()));
                        let w = (ui.available_width() - 56.0).max(50.0);
                        let mut x = e.opacity as f64;
                        let t = track(ui, &mut x, 0.05..=1.0, 0.05, w).on_hover_text("Opacity (double-click: 100 %)");
                        if t.double_clicked() {
                            e.opacity = 1.0;
                        } else if t.changed() {
                            e.opacity = x as f32;
                        }
                        ui.label(RichText::new(format!("{:.0} %", 100.0 * e.opacity)).color(p.muted));
                    });
                }
                section(ui, "REPEAT THE CELL");
                ui.horizontal(|ui| {
                    for (k, n) in l.reps.iter_mut().enumerate() {
                        if k > 0 {
                            ui.add_space(8.0);
                        }
                        stepper(ui, ["a", "b", "c"][k], hex(AXES[k]), n, 1..=8);
                    }
                });
                let q = &l.d.q[3 * l.sel.0..][..3];
                if q.iter().any(|x| x.abs() > 1e-6) && l.reps == [1; 3] {
                    ui.label(RichText::new("q ≠ 0: neighbouring cells move with a phase difference. Repeat the cell to see the wave.").size(12.5).color(p.muted));
                }
            }
            section(ui, "SAVE THE STRUCTURE VIEW");
            self.save_section(ui, p);
        });
        let now = (self.set.clone(), self.data.as_ref().map(|l| l.reps));
        if now.0.perspective != before.0.perspective || now.1 != before.1 {
            self.fit();
        }
        // at once, not at the end of the frame: the structure drawn next must have the atoms of the new cell count
        if now != before && self.data.is_some() {
            self.update_pattern();
            ui.ctx().request_repaint();
        }
    }

    fn save_section(&mut self, ui: &mut Ui, p: Palette) {
        let ppp = ui.ctx().pixels_per_point();
        let sizes = |ui: &mut Ui, id: &str, v: &mut f32| {
            egui::ComboBox::from_id_salt(id).width(52.0).selected_text(format!("{v:.0}×")).show_ui(ui, |ui| {
                for k in [1.0, 2.0, 4.0] {
                    ui.selectable_value(v, k, format!("{k:.0}×"));
                }
            })
            .response
            .on_hover_text("Resolution relative to the screen");
        };
        ui.horizontal(|ui| {
            if ui.button(format!("{}  Picture", ph::CAMERA)).on_hover_text("PNG image of the current view").clicked() {
                if let Some(f) = self.save_dialog("mode", &[("PNG image", "png")]) {
                    self.save_picture(&f, p, ppp);
                }
            }
            sizes(ui, "png scale", &mut self.export.png_scale);
            switch(ui, &mut self.export.transparent, "transparent");
        });
        ui.horizontal(|ui| {
            let ready = self.video.is_none();
            if ui.add_enabled(ready, egui::Button::new(format!("{}  Video", ph::FILM_STRIP))).on_hover_text("MP4 (H.264) of the current view").clicked() {
                if let Some(f) = self.save_dialog("mode", &[("MP4 video", "mp4")]) {
                    self.start_video(f, ppp);
                }
            }
            sizes(ui, "video scale", &mut self.export.video_scale);
            ui.add(egui::DragValue::new(&mut self.export.seconds).range(1..=120).speed(0.1).suffix(" s")).on_hover_text("Length");
            egui::ComboBox::from_id_salt("fps").width(66.0).selected_text(format!("{} fps", self.export.fps)).show_ui(ui, |ui| {
                for f in [24, 30, 60] {
                    ui.selectable_value(&mut self.export.fps, f, format!("{f} fps"));
                }
            });
        });
        switch(ui, &mut self.export.seamless, "Seamless loop").on_hover_text("Adjusts the speed slightly, so the video holds a whole number of periods");
        if ui.button(format!("{}  Animation as XYZ", ph::EXPORT)).on_hover_text("One period as extended XYZ, for OVITO, VESTA or ASE").clicked() {
            if let Some(f) = self.save_dialog("mode", &[("Extended XYZ", "xyz")]) {
                self.save_xyz(&f);
            }
        }
    }

    fn welcome(&mut self, ui: &mut Ui, p: Palette) {
        let r = ui.available_rect_before_wrap();
        let box_ = Rect::from_center_size(r.center(), vec2(560.0, 360.0).min(r.size()));
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(box_), |ui| {
            theme::card(p).inner_margin(30).show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add(egui::Image::new(&self.logo).max_size(vec2(84.0, 84.0)));
                    ui.add_space(8.0);
                    ui.label(RichText::new("Open your phonon modes").family(theme::bold()).size(23.0));
                    ui.add_space(4.0);
                    ui.label(RichText::new("Drop a phonopy band.yaml (written with eigenvectors) or a *_modes.npz file anywhere on this window.").color(p.muted));
                    ui.add_space(14.0);
                    if primary(ui, format!("{}  Open file…", ph::FOLDER_OPEN)).clicked() {
                        self.open_dialog(ui.ctx());
                    }
                    ui.add_space(2.0);
                    if ui.button(format!("{}  Try the example: chiral CsCuCl₃", ph::ATOM)).clicked() {
                        self.open_example();
                    }
                });
            });
        });
    }

    /// Window: which elements have octahedra around them, and with which corners.
    fn octahedra_window(&mut self, ctx: &egui::Context, p: Palette) {
        let Some(l) = &mut self.data else { return };
        let mut open = self.octa_open && self.set.octahedra;
        if !open {
            self.octa_open = false;
            return;
        }
        let at = pos2(24.0, 170.0); // over the dispersion: the structure stays visible
        egui::Window::new("Octahedra").open(&mut open).resizable(false).collapsible(true).default_pos(at).show(ctx, |ui| {
            ui.set_max_width(470.0);
            let all: Vec<(String, Color32)> = l.elements.iter().map(|e| (e.name.clone(), e.color)).collect();
            let mut changed = false;
            ui.label(RichText::new("Switch on one or more centres and choose their corners.").color(p.muted));
            ui.add_space(4.0);
            egui::ScrollArea::vertical().max_height(330.0).show(ui, |ui| {
                egui::Grid::new("octahedra").num_columns(4).spacing([18.0, 9.0]).show(ui, |ui| {
                    for t in ["Centre", "Corners", "Colour", "Found in the unit cell"] {
                        ui.label(RichText::new(t).family(theme::bold()).size(13.0).color(p.muted));
                    }
                    ui.end_row();
                    for e in &mut l.elements {
                        if toggle(ui, e.octa.on, &e.name, e.color).on_hover_text("Show the octahedra around this element").clicked() {
                            e.octa.on = !e.octa.on;
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.set_max_width(170.0);
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for ((name, color), on) in all.iter().zip(&mut e.octa.corners) {
                                if toggle(ui, *on, name, *color).clicked() {
                                    *on = !*on;
                                    e.octa.on = true;
                                    changed = true;
                                }
                            }
                        });
                        ui.color_edit_button_srgba(&mut e.octa.color).on_hover_text("Colour of these octahedra");
                        let (text, c) = match &e.octa.found {
                            Ok(f) => (f.len().to_string(), p.fg),
                            Err(why) => (format!("none: {why}"), p.muted),
                        };
                        ui.allocate_ui(vec2(165.0, 20.0), |ui| ui.add(egui::Label::new(RichText::new(text).color(c).size(13.0)).wrap()));
                        ui.end_row();
                    }
                });
            });
            ui.separator();
            let lim = &mut l.octa_limits;
            let mut x = lim.distance as f32;
            slider(ui, "Distance ≤", &mut x, 4.0, 1.5..=6.0, 0.1, " Å");
            if x != lim.distance as f32 {
                lim.distance = (x as f64 * 10.0).round() / 10.0;
                changed = true;
            }
            changed |= switch(ui, &mut lim.distorted, "Accept strongly distorted ones")
                .on_hover_text("Also if opposite corners are far from 180°, or a seventh corner is about as close as the sixth")
                .changed();
            ui.add_space(4.0);
            if ui.button(format!("{} Automatic", ph::ARROW_COUNTER_CLOCKWISE)).on_hover_text("Corners: the elements more electronegative than the centre. Centres: every element with octahedra").clicked() {
                l.usual_octahedra();
            } else if changed {
                l.find_octahedra();
            }
        });
        self.octa_open = open;
    }

    /// Window: the Brillouin zone and the chosen mode as a wave.
    fn zone_window(&mut self, ctx: &egui::Context, p: Palette) {
        let (Some(l), true) = (&mut self.data, self.zone.open) else { return };
        let screen = ctx.screen_rect();
        let size = zone_window::window_size(screen);
        let (mut open, mut action) = (true, None);
        let dots = self.weyl.dots();
        let forces = self.weyl.source.as_ref().map(|s| s.fc.clone());
        let v = &mut self.zone;
        let (sel, rot) = (l.sel, self.cam.rot);
        // over the settings: the dispersion and the structure stay visible
        let at = pos2(screen.right() - size.x - 50.0, 68.0);
        egui::Window::new("Brillouin zone").order(egui::Order::Foreground).open(&mut open).resizable(true).collapsible(true).default_pos(at).default_size(size).min_size(vec2(size.x, 500.0))
            .max_size(screen.size() - vec2(40.0, 110.0)) // egui remembers the size and the place, also after a restart
            .show(ctx, |ui| {
            let wave = l.wave.get_or_insert_with(|| {
                let w = zone::wave(&l.d, &l.zone, sel.0, sel.1);
                match &forces {
                    Some(f) => w.with_forces(&l.d, f, sel.0, sel.1),
                    None => w,
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Show").color(p.muted));
                for (on, name, tip) in [
                    (&mut v.points, "Points", "Names of the main points of the path"),
                    (&mut v.reciprocal, "a* b* c*", "Directions of the reciprocal lattice vectors (solid).\nThe fractional coordinates of q count along them.\na* is perpendicular to b and c, b* to a and c, c* to a and b"),
                    (&mut v.crystal, "a b c", "Directions of the lattice vectors of the crystal (dashed).\nc and c* point the same way if c is perpendicular to a and b"),
                ] {
                    if toggle(ui, *on, name, p.accent).on_hover_text(tip).clicked() {
                        *on = !*on;
                    }
                }
                if !dots.is_empty() && toggle(ui, v.weyl, "Weyl", p.accent).on_hover_text("Weyl points of the list, red: positive charge, blue: negative").clicked() {
                    v.weyl = !v.weyl;
                }
            });
            let size = vec2(ui.available_width(), (ui.available_height() - zone_window::BELOW).max(150.0));
            action = zone_window::picture(ui, size, &l.d, &l.zone, wave, sel.0, rot, v, if v.weyl { &dots } else { &[] }, p);
            ui.label(RichText::new("Turns with the crystal · drag: rotate · click the path: choose q").size(12.5).color(p.muted));
            ui.add_space(3.0);
            zone_window::values(ui, &l.d, wave, sel, p);
            ui.add_space(3.0);
            zone_window::sketch(ui, size.x, wave, v.time, p);
            ui.add(egui::Label::new(RichText::new(zone_window::meaning(&l.d, wave, sel)).size(13.5)).wrap());
        });
        self.zone.open = open;
        match action {
            Some(Action::Select(iq)) => self.select(iq as i64, sel.1 as i64),
            Some(Action::Rotate(d)) => {
                self.goal.rotate(d);
                self.cam.rot = self.goal.rot;
                ctx.request_repaint();
            }
            None => {}
        }
    }

    fn overlays(&mut self, ctx: &egui::Context, p: Palette) {
        self.octahedra_window(ctx, p);
        self.zone_window(ctx, p);
        let screen = ctx.screen_rect();
        let mut help = self.help;
        egui::Window::new("Mouse and keyboard").open(&mut help).resizable(false).collapsible(false).default_pos(screen.center() - vec2(250.0, 230.0)).show(ctx, |ui| {
            for (title, rows) in HELP {
                section(ui, title);
                egui::Grid::new(*title).num_columns(2).spacing([24.0, 5.0]).show(ui, |ui| {
                    for (k, what) in *rows {
                        ui.label(RichText::new(*k).family(theme::bold()));
                        ui.label(*what);
                        ui.end_row();
                    }
                });
            }
            ui.add_space(6.0);
            ui.label(RichText::new(format!("Phonon Mode Viewer {VERSION}")).size(12.0).color(p.muted));
        });
        self.help = help;

        let busy = if let Some(l) = &self.loading {
            let name = l.path.file_name().unwrap_or_default().to_string_lossy();
            Some((format!("Reading {name}"), l.progress.load(Ordering::Relaxed) as f32 / 1000.0, false))
        } else {
            self.video.as_ref().map(|v| ("Recording the video".to_string(), v.frame as f32 / v.frames as f32, true))
        };
        if let Some((text, f, cancel)) = busy {
            egui::Area::new(Id::new("busy")).order(egui::Order::Foreground).anchor(Align2::CENTER_BOTTOM, [0.0, -30.0]).show(ctx, |ui| {
                theme::floating(p).inner_margin(14).show(ui, |ui| {
                    ui.set_width(300.0);
                    ui.horizontal(|ui| {
                        ui.add(egui::Label::new(text).truncate());
                        if cancel {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Cancel").clicked() {
                                    self.video = None;
                                }
                            });
                        }
                    });
                    ui.add(egui::ProgressBar::new(f).desired_height(7.0));
                });
            });
        }

        // messages: errors stay longer; a click closes them
        self.toasts.retain(|t| t.2.elapsed().as_secs_f32() < if t.1 { 14.0 } else { 4.0 });
        let mut close = None;
        egui::Area::new(Id::new("toasts")).order(egui::Order::Foreground).anchor(Align2::CENTER_TOP, [0.0, 68.0]).show(ctx, |ui| {
            for (k, (text, error, _)) in self.toasts.iter().enumerate() {
                let c = if *error { hex(0xd9363e) } else { hex(0x1f8a5b) };
                let glyph = if *error { ph::WARNING } else { ph::CHECK_CIRCLE };
                let r = egui::Frame::new().fill(c).corner_radius(10).inner_margin(egui::Margin::symmetric(14, 10)).show(ui, |ui| {
                    ui.set_max_width(440.0);
                    ui.label(RichText::new(format!("{glyph}  {text}")).color(Color32::WHITE));
                });
                if r.response.interact(Sense::click()).clicked() {
                    close = Some(k);
                }
            }
        });
        if let Some(k) = close {
            self.toasts.remove(k);
        }
        if !self.toasts.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }

        if self.side_by_side {
            egui::Area::new(Id::new("exit")).order(egui::Order::Foreground).anchor(Align2::RIGHT_TOP, [-20.0, 18.0]).show(ctx, |ui| {
                if ui.button(format!("{} Full layout", ph::X)).on_hover_text("Esc or F").clicked() {
                    self.side_by_side = false;
                }
            });
        }
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let paint = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, Id::new("drop")));
            paint.rect(screen.shrink(10.0), 18.0, p.accent.gamma_multiply(0.22), Stroke::new(3.0, p.accent), StrokeKind::Inside);
            paint.text(screen.center(), Align2::CENTER_CENTER, "Drop the file to open it", FontId::new(28.0, theme::bold()), p.fg);
        }
    }

    #[cfg(feature = "selftest")]
    fn command(&mut self, w: &[String], ctx: &egui::Context, p: Palette) {
        match w[0].as_str() {
            "example" => self.open_example(),
            "open" => self.open(w[1].clone().into(), ctx),
            "select" => self.select(w[1].parse().unwrap(), w[2].parse::<i64>().unwrap() - 1),
            "pause" => (self.playing, self.phase) = (false, 0.6),
            "dark" => self.prefs.dark_theme = Some(w[1] == "1"),
            "plot" => self.save_plot(w[1].as_ref(), self.look(p), self.plot_size(ctx)),
            "picture" => {
                self.export.transparent = w.len() > 2;
                self.save_picture(w[1].as_ref(), p, 1.0)
            }
            "size" => ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(vec2(w[1].parse().unwrap(), w[2].parse().unwrap()))),
            "xyz" => self.save_xyz(w[1].as_ref()),
            "video" => self.start_video(w[1].clone().into(), 1.0),
            "octahedra" => self.set.octahedra = true,
            "gamma" => self.tab = Tab::Gamma,
            "patient" => self.script.patient = w[1] == "1",
            "weyl" => self.tab = Tab::Weyl,
            "force" => self.weyl.load(w[1].as_ref(), &self.data.as_ref().unwrap().d, ctx),
            "recalculate" => self.answer(Ask::Recalculate, ctx),
            "find" => self.weyl.search(w[1].parse().unwrap(), w[2].parse().unwrap(), w.len() > 3, ctx),
            "choose" => self.weyl.chosen = Some(w[1].parse().unwrap()),
            "cut" => self.answer(Ask::Cut(self.weyl.chosen.unwrap()), ctx),
            "back" => self.show_original(),
            "csv" => std::fs::write(&w[1], self.weyl.csv()).unwrap(),
            "zone" => (self.zone.open, self.zone.crystal) = (true, w.len() > 1),
            "fc" => {
                let t = Instant::now();
                let fc = crate::force::ForceConstants::load(w[1].as_ref()).unwrap();
                println!("read {:.2} s", t.elapsed().as_secs_f32());
                let d = &self.data.as_ref().unwrap().d;
                let t = Instant::now();
                let e = fc.dispersion(d);
                println!("dispersion {:.2} s", t.elapsed().as_secs_f32());
                for (i, f) in e.freqs.iter().enumerate() {
                    println!("freq {} {} {f:.8}", i / e.nb, i % e.nb);
                }
                let z = Zone::new(&fc.lattice);
                let (number, r) = symmetry::rotations(&fc.lattice, &fc.symbols, &fc.frac, 1e-3).unwrap();
                println!("group {number}, {} rotations", r.len());
                let t = Instant::now();
                let n = |i: usize| w[i].parse::<usize>().unwrap();
                let p = crate::weyl::Progress::default();
                let found = crate::weyl::Search::new(&fc, &z, r, w[4].parse().unwrap()).run(n(2)..n(3), w.len() > 5, &p).unwrap();
                println!("search {:.1} s, {} steps, {} points, nodal {:?}, missing {:?}", t.elapsed().as_secs_f32(), p.done.load(Ordering::Relaxed), found.points.len(), found.nodal, found.missing);
                for x in &found.points {
                    let q = z.lattice().map(|a| x.images[0].0.dot(a));
                    println!("weyl {} {:.5} {} {} {} {:.6} {:.6} {:.6}", x.band, x.freq, x.charge, x.tilted, x.images.len(), q[0], q[1], q[2]);
                }
            }
            "faces" => {
                let z = &self.data.as_ref().unwrap().zone;
                z.b.iter().for_each(|b| println!("b {} {} {}", b.x, b.y, b.z));
                for (k, f) in z.faces.iter().enumerate() {
                    f.iter().for_each(|v| println!("face {k} {} {} {}", v.x, v.y, v.z));
                }
            }
            "waves" => {
                let l = self.data.as_ref().unwrap();
                for iq in (0..l.d.nq).step_by(w.get(1).map_or(1, |n| n.parse().unwrap())) {
                    for ib in 0..l.d.nb {
                        let mut v = zone::wave(&l.d, &l.zone, iq, ib);
                        if let Some(s) = &self.weyl.source {
                            v = v.with_forces(&l.d, &s.fc, iq, ib);
                            let (f, g) = (v.flow.map_or((glam::DVec3::NAN, 0), |f| (f.v, f.modes)), v.group.map_or(glam::DVec3::NAN, |g| g.along));
                            println!("flow {iq} {ib} {:.6} {:.6} {:.6} {} {:.6} {:.6} {:.6}", f.0.x, f.0.y, f.0.z, f.1, g.x, g.y, g.z);
                        }
                        let g = v.group.map_or((f64::NAN, false), |g| (g.speed, g.sure));
                        println!("wave {iq} {ib} {:.6} {:.5} {} {:.5}", l.d.freqs[iq * l.d.nb + ib], g.0, g.1, v.phase.unwrap_or(f64::NAN));
                    }
                }
            }
            "joins" => {
                let Some(l) = &self.data else { return };
                let (d, mut a) = (&l.d, 0);
                for (k, n) in d.seg_n[..d.seg_n.len() - 1].iter().enumerate() {
                    a += n;
                    let (f, g) = (&d.freqs[(a - 1) * d.nb..][..d.nb], &d.freqs[a * d.nb..][..d.nb]);
                    let diff = |b: &usize| (f[*b] - g[*b]).abs();
                    let b = (0..d.nb).max_by(|x, y| diff(x).total_cmp(&diff(y))).unwrap();
                    let n = (0..d.nb).filter(|b| diff(b) > 1e-3).count();
                    println!("join {} | {}: {n} differ, largest {:.1} -> {:.1} (branch {})", d.labels[k][1], d.labels[k + 1][0], f[b] * 33.35641, g[b] * 33.35641, b + 1);
                }
            }
            "irreps" => {
                let l = self.data.as_ref().unwrap();
                let t = Instant::now();
                let (all, split) = symmetry::analyse_all(&l.d, 1e-3).unwrap();
                println!("splitting {split:?} {:.0} ms", t.elapsed().as_secs_f32() * 1e3);
                for (g, s) in all.iter().flat_map(|g| g.sets.iter().map(move |s| (g, s))) {
                    let n: Vec<String> = s.irreps.iter().map(|(i, k)| format!("{k}{}", g.irreps[*i].name)).collect();
                    println!("set {:.5} {} {} {} {} {} {} {:?} {:?} {}", s.freq, s.branches.len(), if n.is_empty() { "?".into() } else { n.join("+") }, s.acoustic, s.folded, g.iq, g.towards, s.optical, s.to_freq, g.number);
                }
            }
            "state" => {
                let l = self.data.as_ref();
                println!("{}: reps {:?} atoms {} sel {:?} zoomed {} cam {:?} set.bonds {} n bonds {} playing {} mix {:?}", w[1], l.map(|l| l.reps), l.map_or(0, |l| l.atoms.len()), l.map(|l| l.sel), self.plot.zoomed(), self.cam, self.set.bonds, l.map_or(0, |l| l.bonds.len()), self.playing, l.map(|l| (l.mixing, l.mix)));
            }
            _ => panic!("unknown command {w:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_keep_the_defaults() {
        let set = Settings { amp: 2.5, bonds: false, color: TrajColor::PolSense(1), hidden: [true, false, false, false, false], ..Default::default() };
        let p = Prefs { defaults: Some(Defaults { set, plot_color: ColorMode::J(2) }), recent: vec!["a.npz".into()], ..Default::default() };
        let text = ron::to_string(&p).unwrap();
        let q: Prefs = ron::from_str(&text).unwrap();
        assert!(q.defaults == p.defaults && q.recent == p.recent);
        // written by an earlier version, and one with settings that are missing
        let q: Prefs = ron::from_str(r#"(dark:Some(false),unit:Cm,settings_open:true,recent:["x"])"#).unwrap();
        assert!(q.defaults.is_none() && q.recent.len() == 1);
        let q: Prefs = ron::from_str("(defaults:Some((set:(amp:3.0))))").unwrap();
        assert!(q.defaults.unwrap().set == Settings { amp: 3.0, ..Default::default() });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let sleep = if self.video.is_none() { self.pacer.frame() } else { None };
        if let Some(until) = sleep {
            // drawn last, just before the picture is shown
            let wait = eframe::egui_glow::CallbackFn::new(move |_, painter| {
                use eframe::glow::HasContext;
                unsafe { painter.gl().flush() };
                std::thread::sleep(until.saturating_duration_since(Instant::now()));
            });
            let top = egui::LayerId::new(egui::Order::Debug, Id::new("pacer"));
            ctx.layer_painter(top).add(egui::PaintCallback { rect: ctx.screen_rect(), callback: std::sync::Arc::new(wait) });
        }
        if self.textures[0] == self.textures[1] {
            self.textures = self.renderer.textures().map(|t| frame.register_native_glow_texture(t));
        }
        let dark = self.prefs.dark_theme.unwrap_or(true);
        ctx.set_theme(if dark { egui::Theme::Dark } else { egui::Theme::Light });
        let p = palette(dark);
        #[cfg(feature = "selftest")]
        if let Some(w) = if self.script.patient && self.weyl.busy() { None } else { self.script.step(ctx) } {
            self.command(&w, ctx, p);
        }
        if let Some(f) = ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone())) {
            self.open(f, ctx);
        }
        self.poll_loading();
        let forces = |w: &WeylTab| w.source.as_ref().map(|s| std::sync::Arc::as_ptr(&s.fc));
        let before = forces(&self.weyl);
        self.weyl.poll(ctx);
        if let (true, Some(l)) = (forces(&self.weyl) != before, &mut self.data) {
            l.wave = None; // the force constants know the whole group velocity
        }
        self.keys(ctx);

        let dt = ctx.input(|i| i.stable_dt).min(0.1);
        if self.video.is_some() {
            self.step_video(p);
            ctx.request_repaint();
        } else if self.playing && self.data.is_some() {
            self.phase = (self.phase + dt as f64 * self.set.speed as f64 * OMEGA).rem_euclid(std::f64::consts::TAU);
            self.zone.time += dt as f64 * self.set.speed as f64;
            // nobody sees a minimized window; restoring it starts the drawing again
            if ctx.input(|i| i.viewport().minimized) != Some(true) {
                ctx.request_repaint();
            }
        }
        if self.cam.follow(&self.goal, dt) {
            ctx.request_repaint();
        }

        let focus = self.side_by_side && self.data.is_some();
        let gap = egui::Frame::new().fill(p.bg);
        ctx.layer_painter(egui::LayerId::background()).rect_filled(ctx.screen_rect(), 0.0, p.bg);
        if !focus {
            let bar = egui::Frame::new().fill(p.card).inner_margin(egui::Margin::symmetric(16, 0));
            egui::TopBottomPanel::top("header").exact_height(58.0).frame(bar).show(ctx, |ui| self.header(ui, p));
        }
        let mut before = None;
        if self.data.is_none() {
            egui::CentralPanel::default().frame(gap).show(ctx, |ui| self.welcome(ui, p));
        } else {
            let side = gap.inner_margin(egui::Margin { left: 4, right: 10, top: 10, bottom: 10 });
            egui::SidePanel::right("settings").exact_width(352.0).resizable(false).show_separator_line(false).frame(side).show_animated(
                ctx,
                self.prefs.settings_open && !focus,
                |ui| theme::card(p).show(ui, |ui| self.settings_panel(ui, p)),
            );
            before = Some(self.set.clone()); // changes from here on: the play bar, the legend
            let width = ctx.available_rect().width();
            let side = gap.inner_margin(egui::Margin { left: 10, right: 4, top: 10, bottom: 10 });
            egui::SidePanel::left(if focus { "plot, side by side" } else { "plot" })
                .default_width(width * 0.5)
                .width_range(416.0..=(width - 380.0).max(420.0))
                .show_separator_line(false)
                .frame(side)
                .show(ctx, |ui| {
                    theme::card(p).show(ui, |ui| {
                        ui.set_min_size(ui.available_size());
                        self.dispersion_panel(ui, p)
                    })
                });
            let middle = gap.inner_margin(egui::Margin { left: 6, right: 6, top: 10, bottom: 10 });
            egui::CentralPanel::default().frame(middle).show(ctx, |ui| {
                theme::card(p).inner_margin(1).show(ui, |ui| self.view_panel(ui, p));
            });
        }
        self.overlays(ctx, p);
        if std::mem::take(&mut self.save_now) {
            if let Some(s) = frame.storage_mut() {
                self.save(s);
                s.flush();
            }
        }
        if before.is_some_and(|b| b != self.set) {
            self.update_pattern();
            ctx.request_repaint();
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        // tests must not change the settings of the user
        if cfg!(not(feature = "selftest")) || std::env::var_os("PMV_SAVE").is_some() {
            eframe::set_value(storage, "prefs", &self.prefs);
        }
    }

    #[cfg(feature = "selftest")]
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        self.script.input(raw);
    }
}

/// Phase per second at speed 1.
const OMEGA: f64 = std::f64::consts::TAU / 1.6;
pub const AXES: [u32; 3] = [0xe5484d, 0x2fa866, 0x3b82f6];

type HelpRows = &'static [(&'static str, &'static str)];
const HELP: &[(&str, HelpRows)] = &[
    (
        "DISPERSION",
        &[
            ("Click", "show the nearest mode"),
            ("Drag", "zoom into a box"),
            ("Wheel, Shift+wheel", "zoom the frequency, the path"),
            ("Double-click", "whole dispersion"),
            ("← →   ↑ ↓", "next q-point, next branch"),
        ],
    ),
    (
        "STRUCTURE",
        &[
            ("Drag", "rotate"),
            ("Right-drag, Shift+drag", "move"),
            ("Wheel", "zoom at the pointer"),
            ("Ctrl+drag", "zoom into a box"),
            ("Double-click", "whole cell"),
            ("1  2  3  0", "view along a, b, c, oblique"),
        ],
    ),
    ("PROGRAM", &[("Space", "play / pause"), ("B", "Brillouin zone"), ("F", "dispersion and structure only"), ("Ctrl+O", "open a file")]),
];

fn to_vec(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
}

/// Corners of the cell, centred on the origin; bit 2, 1, 0 of the index = a, b, c.
fn corners(l: &[Vec3; 3]) -> [Vec3; 8] {
    std::array::from_fn(|k| (0..3).map(|i| l[i] * if k >> (2 - i) & 1 == 1 { 0.5 } else { -0.5 }).sum())
}

fn view_bg(p: Palette) -> Color32 {
    if p.dark {
        hex(0x142033)
    } else {
        Color32::WHITE
    }
}

fn rgb(c: Color32) -> [f32; 3] {
    [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0]
}

/// The dark red and dark blue of the trajectory classes are too dark for the dark theme.
fn class_color(c: u32, dark: bool) -> Color32 {
    hex(match c {
        0xb3001b if dark => 0xf0364f,
        0x0b3d91 if dark => 0x4a78f5,
        c => c,
    })
}

/// Element colours that would vanish against the background are made darker or lighter.
fn readable(c: Color32, dark: bool) -> Color32 {
    let l = (c.r().max(c.g()).max(c.b()) as f32 + c.r().min(c.g()).min(c.b()) as f32) / 510.0;
    match dark {
        true if l < 0.3 => crate::colors::lerp(c, Color32::WHITE, 0.4),
        false if l > 0.85 => crate::colors::lerp(c, Color32::BLACK, 0.35),
        _ => c,
    }
}

/// (+0.123, −0.456, 0.000)
fn vector(v: [f64; 3]) -> String {
    let f = |x: f64| if x.abs() < 0.0005 { "0.000".into() } else { minus(format!("{x:+.3}")) };
    format!("({}, {}, {})", f(v[0]), f(v[1]), f(v[2]))
}

fn format(size: f32, color: Color32) -> egui::TextFormat {
    egui::TextFormat { font_id: FontId::proportional(size), color, valign: Align::BOTTOM, ..Default::default() }
}

/// Mulliken symbol with its index in small letters.
fn irrep_name(job: &mut egui::text::LayoutJob, name: &str, size: f32, color: Color32) {
    let (letter, index) = name.split_at(1);
    job.append(letter, 0.0, format(size, color));
    let prime = index.trim_start_matches(|c: char| c.is_alphanumeric());
    job.append(&index[..index.len() - prime.len()], 0.0, format(size * 0.72, color));
    job.append(prime, 0.0, format(size, color));
}

/// Returns the branch that was clicked.
fn gamma_table(ui: &mut Ui, p: Palette, g: &GammaModes, filter: &mut usize, unit: Unit, selected: Option<usize>, split: bool) -> Option<usize> {
    let kind = |s: &symmetry::ModeSet, f: usize| {
        let any = |t: &dyn Fn(&symmetry::Irrep) -> bool| !s.acoustic && s.irreps.iter().any(|(i, _)| t(&g.irreps[*i]));
        match f {
            0 => true,
            1 => s.optical.is_some() || any(&|i| !i.ir.is_empty()), // mixed LO/TO modes have no irrep
            2 => any(&|i| !i.raman.is_empty()),
            3 => any(&|i| i.hyper_raman),
            _ => any(&|i| i.ir.is_empty() && i.raman.is_empty()),
        }
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        for (k, (name, tip)) in [
            ("All", "All modes at Γ"),
            ("IR", "Infrared active"),
            ("Raman", "Raman active"),
            ("Hyper-Raman", "Hyper-Raman active"),
            ("Neither", "Neither infrared nor Raman active (silent in both)"),
        ]
        .into_iter()
        .enumerate()
        {
            let n = g.sets.iter().filter(|s| kind(s, k)).count();
            if toggle(ui, *filter == k, format!("{name} {n}"), p.accent).on_hover_text(tip).clicked() {
                *filter = k;
            }
        }
    });
    let width = ui.available_width();
    // the last one is the column LO/TO
    let x = if split { [0.02, 0.19, 0.33, 0.64, 0.73, 0.45] } else { [0.02, 0.24, 0.42, 0.58, 0.70, 2.0] }.map(|f| f * width);
    let (head, _) = ui.allocate_exact_size(vec2(width, 20.0), Sense::hover());
    for (x, t) in x.iter().zip([unit.label(), "Branch", "Irrep", "IR", "Raman", if split { "LO / TO" } else { "" }]) {
        ui.painter().text(head.left_center() + vec2(*x, 0.0), Align2::LEFT_CENTER, t, FontId::proportional(12.5), p.muted);
    }
    let sets: Vec<&symmetry::ModeSet> = g.sets.iter().filter(|s| kind(s, *filter)).collect();
    let mut go = None;
    if sets.is_empty() {
        ui.label(RichText::new("No such modes").color(p.muted));
    }
    ui.spacing_mut().item_spacing.y = 0.0;
    egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, 27.0, sets.len(), |ui, rows| {
        for s in &sets[rows] {
            let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 27.0), Sense::click());
            let on = selected.is_some_and(|b| s.branches.contains(&b));
            if on || resp.hovered() {
                ui.painter().rect_filled(r.shrink2(vec2(0.0, 1.0)), 6.0, crate::colors::lerp(p.card, p.accent, if on { 0.28 } else { 0.10 }));
            }
            let text = |k: usize, t: &str, c: Color32| {
                ui.painter().text(r.left_center() + vec2(x[k], 0.0), Align2::LEFT_CENTER, t, FontId::proportional(13.5), c);
            };
            text(0, &minus(format!("{:.2}", s.freq * unit.factor())), if s.freq * 33.35641 < -0.5 { crate::PINK } else { p.fg });
            let b = &s.branches;
            let run = b.len() > 1 && b[b.len() - 1] - b[0] == b.len() - 1;
            text(1, &if run { format!("{}–{}", b[0] + 1, b[b.len() - 1] + 1) } else { b.iter().map(|b| (b + 1).to_string()).collect::<Vec<_>>().join(", ") }, p.muted);
            let mut job = egui::text::LayoutJob::default();
            for (i, (k, n)) in s.irreps.iter().enumerate() {
                let n = if *n > 1 { n.to_string() } else { String::new() };
                job.append(&format!("{}{n}", if i > 0 { " + " } else { "" }), 0.0, format(14.5, p.fg));
                irrep_name(&mut job, &g.irreps[*k].name, 14.5, p.fg);
            }
            if s.irreps.is_empty() {
                job.append(if s.folded { "folded" } else { "?" }, 0.0, format(13.5, p.muted));
            }
            let galley = ui.fonts(|f| f.layout_job(job));
            let after_irreps = (x[2] + galley.size().x + 10.0 - x[3]).max(0.0);
            ui.painter().galley(pos2(r.left() + x[2], r.center().y - galley.size().y / 2.0), galley, p.fg);
            let parts = |f: &dyn Fn(&symmetry::Irrep) -> &Vec<&'static str>| {
                let mut out: Vec<&str> = vec![];
                for (i, _) in &s.irreps {
                    f(&g.irreps[*i]).iter().for_each(|t| if !out.contains(t) { out.push(t) });
                }
                out.join(" ")
            };
            if let Some(o) = s.optical {
                let name = match o {
                    Optical::Lo => "LO",
                    Optical::To => "TO",
                    Optical::Both => "TO + LO",
                    Optical::Mixed => "mixed",
                };
                let mut job = egui::text::LayoutJob::simple_singleline(name.into(), FontId::proportional(13.5), if o == Optical::Lo { p.accent } else { p.fg });
                if let Some(f) = s.to_freq {
                    job.append(&minus(format!("{:+.2}", (s.freq - f) * unit.factor())), 5.0, format(12.0, p.muted));
                }
                let galley = ui.fonts(|f| f.layout_job(job));
                ui.painter().galley(pos2(r.left() + x[5], r.center().y - galley.size().y / 2.0), galley, p.fg);
            }
            if s.acoustic {
                let at = r.left_center() + vec2(x[3] + after_irreps, 0.0);
                ui.painter().text(at, Align2::LEFT_CENTER, "acoustic", FontId::proportional(13.5), p.muted);
            } else if !s.irreps.is_empty() {
                let (ir, raman) = (parts(&|i| &i.ir), parts(&|i| &i.raman));
                if ir.is_empty() && raman.is_empty() {
                    text(3, if s.irreps.iter().all(|(i, _)| g.irreps[*i].silent()) { "silent" } else { "only hyper-Raman" }, p.muted);
                } else {
                    text(3, if ir.is_empty() { "–" } else { &ir }, p.fg);
                    text(4, if raman.is_empty() { "–" } else { &raman }, p.fg);
                }
            }
            let tip = if s.optical == Some(Optical::Mixed) {
                "In this direction of q, symmetry does not separate LO from TO modes"
            } else if s.optical.is_some() {
                "LO: polarized along q, TO: across q. The number after LO is the distance to the TO mode\nof the same irrep, counted in the order of frequency. Click: show the mode"
            } else if s.folded {
                "The cell in the file is a multiple of the primitive cell.\nThis mode belongs to another q-point of the primitive cell"
            } else if s.irreps.is_empty() {
                "These modes do not transform like whole irreps.\nTry another tolerance"
            } else {
                "IR: directions of light polarization that excite the mode.\nRaman: components of the Raman tensor that may be non-zero.\nx, y, z are the Cartesian axes of the file. Click: show the mode"
            };
            if resp.on_hover_text_at_pointer(tip).clicked() {
                go = Some(b[0]);
            }
        }
    });
    go
}

fn minus(s: String) -> String {
    s.replace('-', "−")
}

fn pill(ui: &mut Ui, text: impl Into<String>, c: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(c)
        .corner_radius(9)
        .inner_margin(egui::Margin::symmetric(8, 1))
        .show(ui, |ui| ui.label(RichText::new(text).size(12.0).color(Color32::WHITE)))
        .response
}

/// Name, −, number, +. The number can also be typed or dragged.
fn stepper(ui: &mut Ui, name: &str, color: Color32, n: &mut usize, range: std::ops::RangeInclusive<usize>) {
    ui.spacing_mut().item_spacing.x = 3.0;
    ui.spacing_mut().button_padding.x = 3.0;
    ui.spacing_mut().interact_size.x = 24.0;
    ui.label(RichText::new(name).family(theme::bold()).color(color));
    let button = |ui: &mut Ui, on: bool, glyph: &str, tip: String| {
        ui.add_enabled(on, egui::Button::new(RichText::new(glyph).size(14.0)).min_size(vec2(22.0, 26.0))).on_hover_text(tip).clicked()
    };
    if button(ui, *n > *range.start(), ph::MINUS, format!("One cell less along {name}")) {
        *n -= 1;
    }
    ui.add(egui::DragValue::new(n).range(range.clone()).speed(0.05)).on_hover_text("Click to type a number, or drag");
    if button(ui, *n < *range.end(), ph::PLUS, format!("One cell more along {name}")) {
        *n += 1;
    }
}

fn legend_bar(ui: &mut Ui, m: ColorMode, p: Palette) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
    let bar = Rect::from_center_size(r.center(), vec2(190.0, 12.0));
    let mut mesh = egui::Mesh::default();
    for k in 0..=48 {
        let u = k as f32 / 48.0;
        let x = egui::lerp(bar.x_range(), u);
        mesh.colored_vertex(pos2(x, bar.top()), m.bar(u, p.dark));
        mesh.colored_vertex(pos2(x, bar.bottom()), m.bar(u, p.dark));
        if k > 0 {
            let i = 2 * k;
            mesh.add_triangle(i - 2, i - 1, i);
            mesh.add_triangle(i - 1, i, i + 1);
        }
    }
    let paint = ui.painter();
    paint.add(mesh);
    paint.rect_stroke(bar, 2.0, Stroke::new(1.0, p.border), StrokeKind::Outside);
    let (a, b) = m.ends();
    let f = FontId::proportional(14.0);
    paint.text(bar.left_center() - vec2(9.0, 0.0), Align2::RIGHT_CENTER, a, f.clone(), p.fg);
    paint.text(bar.right_center() + vec2(9.0, 0.0), Align2::LEFT_CENTER, b, f, p.fg);
}

/// Pairs of atoms of different elements closer than `cut`.
fn find_bonds(p: &Pattern, atoms: &[Atom], cut: f64) -> Vec<[usize; 2]> {
    let key = |r: [f64; 3]| r.map(|x| (x / cut).floor() as i32);
    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    let mut out = vec![];
    for (a, r) in p.pos.iter().enumerate() {
        let k = key(*r);
        for n in 0..27 {
            let c = [k[0] + n % 3 - 1, k[1] + n / 3 % 3 - 1, k[2] + n / 9 - 1];
            for &b in grid.get(&c).into_iter().flatten() {
                let s = p.pos[b];
                if atoms[a].element != atoms[b].element && physics::norm([0, 1, 2].map(|c| r[c] - s[c])) < cut {
                    out.push([b, a]);
                }
            }
        }
        grid.entry(k).or_default().push(a);
    }
    out
}

pub fn write_png(path: &Path, rgba: &[u8], w: u32, h: u32) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().and_then(|mut w| w.write_image_data(rgba)).map_err(|e| e.to_string())
}
