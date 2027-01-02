//! The dispersion plot: smooth anti-aliased branches, click = nearest mode, drag = zoom box,
//! wheel = zoom. Also written as SVG / PNG.
use crate::colors::ColorMode;
use crate::data::{Dataset, PathAxis, JOIN_TOL};
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Mesh, Pos2, Rect, Sense, Shape, Stroke, StrokeKind};
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Unit {
    Cm,
    Thz,
    Mev,
}

impl Unit {
    pub const ALL: [Unit; 3] = [Unit::Cm, Unit::Thz, Unit::Mev];
    pub fn factor(self) -> f64 {
        [33.35641, 1.0, 4.135667696][self as usize]
    }
    pub fn label(self) -> &'static str {
        ["cm⁻¹", "THz", "meV"][self as usize]
    }
}

/// What the plot shows; everything that changes the picture of the curves.
#[derive(Clone, Copy, PartialEq)]
pub struct Look {
    pub unit: Unit,
    pub color: ColorMode,
    pub dark: bool,
    pub fg: Color32,
    pub muted: Color32,
    pub grid: Color32,
    pub bg: Color32,
    /// Background of the plot area.
    pub area: Color32,
    pub accent: Color32,
}

/// A Weyl point on the path.
pub struct Mark {
    pub x: f64,
    /// THz
    pub freq: f64,
    pub charge: i32,
    /// Its number in the list.
    pub point: usize,
    /// The lower of the two branches.
    pub band: usize,
}

pub struct Curves<'a> {
    pub d: &'a Dataset,
    pub ax: &'a PathAxis,
    pub jav: &'a [[f64; 3]],
    pub slopes: &'a [f64],
    pub marks: &'a [Mark],
    /// The chosen Weyl point.
    pub chosen: Option<usize>,
}

impl Curves<'_> {
    /// Does branch `b` jump between the q-points `i - 1` and `i`, the same point of the path listed
    /// twice? (LO-TO splitting at Γ.) No line is drawn there.
    fn jumps(&self, i: usize, b: usize) -> bool {
        let f = |i: usize| self.d.freqs[i * self.d.nb + b];
        self.ax.x[i] - self.ax.x[i - 1] < 1e-9 && (f(i) - f(i - 1)).abs() > JOIN_TOL
    }
}

/// Draws the mesh of the curves into an image of the given size (points); redrawn only when it changes.
pub type DrawCurves<'a> = dyn FnMut(&Mesh, egui::Vec2) -> egui::TextureId + 'a;

/// Visible ranges: x along the path, y in THz.
#[derive(Clone, Copy, PartialEq)]
struct Range {
    x: [f64; 2],
    y: [f64; 2],
}

#[derive(Default)]
pub struct Plot {
    goal: Option<Range>, // None = everything
    cur: Option<Range>,  // follows the goal smoothly
    drag: Option<Pos2>,
    wanted: Option<[f64; 2]>,
    image: Option<(Key, egui::TextureId)>,
}

#[derive(Clone, Copy, PartialEq)]
struct Key {
    range: Range,
    rect: Rect,
    look: Look,
    ppp: f32,
}

pub enum Event {
    Select(usize, usize),
    /// The index of a mark.
    Mark(usize),
}

fn full(c: &Curves) -> Range {
    let (lo, hi) = c.d.freqs.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let lo = if lo < -0.02 * hi { lo - 0.05 * (hi - lo) } else { 0.0 };
    Range { x: [0.0, c.ax.xmax], y: [lo, (hi + 0.04 * (hi - lo)).max(lo + 1e-3)] }
}

/// Maps data to the screen.
#[derive(Clone, Copy)]
struct Map {
    r: Rect,
    v: Range,
}

impl Map {
    fn x(&self, x: f64) -> f32 {
        self.r.left() + ((x - self.v.x[0]) / (self.v.x[1] - self.v.x[0])) as f32 * self.r.width()
    }
    fn y(&self, y: f64) -> f32 {
        self.r.bottom() - ((y - self.v.y[0]) / (self.v.y[1] - self.v.y[0])) as f32 * self.r.height()
    }
    fn inv(&self, p: Pos2) -> (f64, f64) {
        let fx = ((p.x - self.r.left()) / self.r.width()) as f64;
        let fy = ((self.r.bottom() - p.y) / self.r.height()) as f64;
        (self.v.x[0] + fx * (self.v.x[1] - self.v.x[0]), self.v.y[0] + fy * (self.v.y[1] - self.v.y[0]))
    }
}

impl Plot {
    pub fn zoomed(&self) -> bool {
        self.goal.is_some()
    }
    pub fn reset_zoom(&mut self) {
        self.goal = None;
    }
    /// Zoom to these frequencies, THz.
    pub fn show_frequencies(&mut self, y: [f64; 2]) {
        self.wanted = Some(y);
    }
    /// New data: forget the zoom without an animation.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, c: &Curves, look: Look, sel: (usize, usize), draw: &mut DrawCurves) -> Option<Event> {
        let (outer, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let r = Rect::from_min_max(outer.min + vec2(64.0, 8.0), outer.max - vec2(12.0, 32.0));
        if r.width() < 40.0 || r.height() < 40.0 {
            return None;
        }
        let everything = full(c);
        if let Some(y) = self.wanted.take() {
            self.set(Range { x: everything.x, y }, everything);
        }
        let goal = self.goal.unwrap_or(everything);
        let v = self.follow(ui, goal);
        let map = Map { r, v };
        let mut event = None;

        // ---- input
        let hover = resp.hover_pos().filter(|_| self.drag.is_none());
        let spot = |m: &Mark| pos2(map.x(m.x), map.y(m.freq));
        let marked = |p: Pos2| {
            let far = |i: &usize| spot(&c.marks[*i]).distance(p);
            (0..c.marks.len()).filter(|i| far(i) < 9.0).min_by(|a, b| far(a).total_cmp(&far(b)))
        };
        let over = hover.and_then(marked);
        let picked = hover.filter(|_| over.is_none()).and_then(|p| pick(c, &map, p));
        if resp.drag_started_by(egui::PointerButton::Primary) {
            self.drag = ui.input(|i| i.pointer.press_origin());
        }
        let now = resp.interact_pointer_pos();
        let zoom_box = self.drag.zip(now).map(|(a, b)| {
            let mut b = Rect::from_two_pos(a, b);
            // a flat box zooms one axis only
            if b.width() < 8.0 {
                b = Rect::from_x_y_ranges(r.x_range(), b.y_range());
            } else if b.height() < 8.0 {
                b = Rect::from_x_y_ranges(b.x_range(), r.y_range());
            }
            b.intersect(r)
        });
        if resp.drag_stopped() {
            if let Some(b) = zoom_box.filter(|b| b.width() > 4.0 && b.height() > 4.0) {
                let (x0, y0) = map.inv(b.left_bottom());
                let (x1, y1) = map.inv(b.right_top());
                self.set(Range { x: [x0, x1], y: [y0, y1] }, everything);
            }
            self.drag = None;
        }
        if resp.double_clicked() {
            self.goal = None;
        } else if resp.clicked() {
            if let Some(i) = now.and_then(marked) {
                event = Some(Event::Mark(i));
            } else if let Some((iq, ib)) = now.and_then(|p| pick(c, &map, p)) {
                event = Some(Event::Select(iq, ib));
            }
        }
        if let Some(p) = hover {
            let (scroll, shift) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers.shift));
            let s = scroll.x + scroll.y;
            if s != 0.0 {
                let k = (-s as f64 / 260.0).exp();
                let (fx, fy) = (
                    ((p.x - r.left()) / r.width()).clamp(0.0, 1.0) as f64,
                    ((r.bottom() - p.y) / r.height()).clamp(0.0, 1.0) as f64,
                );
                let mut g = goal;
                let (axis, f) = if shift { (&mut g.x, fx) } else { (&mut g.y, fy) };
                let at = axis[0] + f * (axis[1] - axis[0]);
                *axis = [at - (at - axis[0]) * k, at + (axis[1] - at) * k];
                self.set(g, everything);
            }
        }

        // ---- drawing
        let p = ui.painter_at(outer);
        let inner = p.with_clip_rect(r);
        let font = FontId::proportional(14.0);
        let u = look.unit.factor();
        let line = Stroke::new(1.0, look.grid.gamma_multiply(0.55));
        let boxes: Vec<Rect> = pieces(c.ax)
            .map(|(a, b)| Rect::from_x_y_ranges(map.x(a)..=map.x(b), r.y_range()).intersect(r))
            .filter(|b| b.width() > 0.0)
            .collect();
        for b in &boxes {
            p.rect_filled(*b, 0.0, look.area);
        }
        let (step, ticks) = y_ticks(v.y[0] * u, v.y[1] * u, (r.height() / 52.0).clamp(3.0, 10.0) as f64);
        for t in ticks {
            let y = map.y(t / u);
            for b in &boxes {
                p.hline(b.x_range(), y, line);
            }
            p.text(pos2(r.left() - 9.0, y), Align2::RIGHT_CENTER, fmt(t, step), font.clone(), look.fg);
        }
        for (x, _) in c.ax.ticks.iter().filter(|t| t.0 >= v.x[0] - 1e-9 && t.0 <= v.x[1] + 1e-9) {
            let x = map.x(*x);
            p.extend(Shape::dashed_line(&[pos2(x, r.top()), pos2(x, r.bottom())], Stroke::new(1.0, look.grid.gamma_multiply(1.4)), 4.0, 5.0));
        }
        for (x, label) in x_labels(c.ax, &map, 15.0) {
            p.text(pos2(x, r.bottom() + 7.0), Align2::CENTER_TOP, label, FontId::new(15.0, crate::theme::bold()), look.fg);
        }
        let g = p.layout_no_wrap(format!("Frequency ({})", look.unit.label()), FontId::proportional(14.5), look.fg);
        let at = pos2(outer.left(), r.center().y + g.size().x / 2.0);
        p.add(egui::epaint::TextShape::new(at, g, look.muted).with_angle(-std::f32::consts::FRAC_PI_2));
        if v.y[0] < 0.0 {
            let y = map.y(0.0);
            inner.extend(Shape::dashed_line(&[pos2(r.left(), y), pos2(r.right(), y)], Stroke::new(1.0, look.muted), 5.0, 4.0));
        }

        let ppp = ui.ctx().pixels_per_point();
        let key = Key { range: v, rect: r, look, ppp };
        if self.image.as_ref().is_none_or(|m| m.0 != key) {
            let mut mesh = curves_mesh(c, &map, look, 1.0 / ppp);
            mesh.translate(-r.min.to_vec2());
            self.image = Some((key, draw(&mesh, r.size())));
        }
        let uv = Rect::from_min_max(pos2(0.0, 1.0), pos2(1.0, 0.0));
        inner.image(self.image.as_ref().unwrap().1, r, uv, Color32::WHITE);
        for b in &boxes {
            p.rect_stroke(*b, 0.0, Stroke::new(1.0, look.muted.gamma_multiply(0.75)), StrokeKind::Middle);
        }

        // the selected and the hovered branch stand out
        let single = |ib: usize, halo: Color32, w: f32| {
            let mut m = Mesh::default();
            branch_curve(c, ib, &map, |_| halo, |pts| polyline(&mut m, pts, w + 4.0, 1.0));
            let t = ib as f32 / (c.d.nb - 1).max(1) as f32;
            let color = |j| look.color.bar(look.color.position(t, j), look.dark);
            branch_curve(c, ib, &map, color, |pts| polyline(&mut m, pts, w, 1.0 / ppp));
            inner.add(m);
        };
        single(sel.1, look.area, 3.2);
        if let Some((_, ib)) = picked {
            single(ib, look.fg.gamma_multiply(0.28), 2.6);
        }
        let at = |(iq, ib): (usize, usize)| pos2(map.x(c.ax.x[iq]), map.y(c.d.freqs[iq * c.d.nb + ib]));
        if let Some(h) = picked {
            inner.circle(at(h), 4.5, look.bg, Stroke::new(2.0, look.fg));
        }
        for (i, m) in c.marks.iter().enumerate() {
            let (s, color) = (spot(m), crate::weyl_tab::sign_color(m.charge));
            let big = c.chosen == Some(m.point) || over == Some(i);
            let size = if big { 8.0 } else { 6.0 };
            inner.circle(s, size, color, Stroke::new(if big { 2.0 } else { 1.2 }, if big { look.fg } else { look.bg }));
            let (w, pen) = (0.5 * size, Stroke::new(1.6, Color32::WHITE));
            inner.hline(s.x - w..=s.x + w, s.y, pen);
            if m.charge > 0 {
                inner.vline(s.x, s.y - w..=s.y + w, pen);
            }
        }
        let s = at(sel);
        inner.extend(Shape::dashed_line(&[pos2(s.x, r.top()), pos2(s.x, r.bottom())], Stroke::new(1.3, crate::PINK.gamma_multiply(0.8)), 5.0, 4.0));
        // not cut off at the frame, but hidden when it lies outside the zoomed region
        let top = p.with_clip_rect(r.expand(12.0));
        if r.expand(1.0).contains(s) {
            top.circle_filled(s, 12.0, crate::PINK.gamma_multiply(0.20));
            top.circle(s, 5.5, crate::PINK, Stroke::new(2.0, look.bg));
            let text = format!("{:.2} {}", c.d.freqs[sel.0 * c.d.nb + sel.1] * u, look.unit.label()).replace('-', "−");
            let g = p.layout_no_wrap(text, FontId::new(14.0, crate::theme::bold()), crate::PINK);
            let size = g.size() + vec2(18.0, 10.0);
            let x = if s.x + 14.0 + size.x < r.right() { s.x + 14.0 } else { s.x - 14.0 - size.x };
            let y = (s.y - size.y - 10.0).clamp(r.top() + 4.0, r.bottom() - size.y - 4.0);
            let tag = Rect::from_min_size(pos2(x, y), size);
            p.rect(tag, 7.0, look.bg, Stroke::new(1.2, crate::PINK), StrokeKind::Inside);
            p.galley(tag.min + vec2(9.0, 5.0), g, crate::PINK);
        }
        if let Some(b) = zoom_box {
            inner.rect(b, 3.0, look.accent.gamma_multiply(0.14), Stroke::new(1.5, look.accent), StrokeKind::Middle);
        }
        if let Some(m) = over.map(|i| &c.marks[i]) {
            resp.on_hover_ui_at_pointer(|ui| {
                ui.strong(format!("Weyl point, charge {}", crate::weyl_tab::signed(m.charge)));
                ui.label(format!("{:.2} {} · branches {} and {}", m.freq * u, look.unit.label(), m.band + 1, m.band + 2));
            });
        } else if let Some((iq, ib)) = picked {
            let m = iq * c.d.nb + ib;
            let j = c.jav[m];
            resp.on_hover_ui_at_pointer(|ui| {
                ui.strong(format!("{:.2} {}", c.d.freqs[m] * u, look.unit.label()));
                ui.label(format!("branch {} · q-point {iq}", ib + 1));
                ui.label(format!("J = ({:.2}, {:.2}, {:.2}) ħ", j[0] + 0.0, j[1] + 0.0, j[2] + 0.0));
            });
        }
        event
    }

    fn set(&mut self, mut g: Range, all: Range) {
        g.x = [g.x[0].max(all.x[0]), g.x[1].min(all.x[1])];
        // frequencies may be zoomed out a little beyond the data, not without limit
        let h = all.y[1] - all.y[0];
        g.y = [g.y[0].max(all.y[0] - 0.5 * h), g.y[1].min(all.y[1] + 0.5 * h)];
        if g.x[1] - g.x[0] < 1e-6 * all.x[1] || g.y[1] - g.y[0] < 1e-6 * h {
            return;
        }
        let same = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() < 1e-9 * (b[1] - b[0]);
        self.goal = (!(same(g.x, all.x) && same(g.y, all.y))).then_some(g);
    }

    fn follow(&mut self, ui: &egui::Ui, goal: Range) -> Range {
        let Some(cur) = &mut self.cur else {
            self.cur = Some(goal);
            return goal;
        };
        if *cur != goal {
            let f = 1.0 - (-ui.input(|i| i.stable_dt.min(0.05)) as f64 * 16.0).exp();
            let mut rest = 0f64;
            for (c, g) in [(&mut cur.x, goal.x), (&mut cur.y, goal.y)] {
                for k in 0..2 {
                    c[k] += (g[k] - c[k]) * f;
                    rest = rest.max((g[k] - c[k]).abs() / (g[1] - g[0]));
                }
            }
            if rest < 5e-4 {
                *cur = goal;
            }
            ui.ctx().request_repaint();
        }
        *cur
    }

    /// The plot in its current zoom as SVG; `mark` = also the selected mode.
    pub fn svg(&self, c: &Curves, look: Look, size: (f32, f32), mark: Option<(usize, usize)>) -> String {
        let v = self.goal.unwrap_or_else(|| full(c));
        let legend = look.color != ColorMode::Branch;
        let top = if legend { 44.0 } else { 14.0 };
        let r = Rect::from_min_max(pos2(78.0, top), pos2(size.0 - 18.0, size.1 - 40.0));
        let map = Map { r, v };
        let col = |c: Color32| format!("#{:02x}{:02x}{:02x}", c.r(), c.g(), c.b());
        let (fg, u) = (col(look.fg), look.unit.factor());
        let mut s = String::new();
        let _ = write!(
            s,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}" viewBox="0 0 {0} {1}" font-family="Inter, Arial, sans-serif"><rect width="{0}" height="{1}" fill="{2}"/><clipPath id="c"><rect x="{3}" y="{4}" width="{5}" height="{6}"/></clipPath>"#,
            size.0, size.1, col(look.bg), r.left(), r.top(), r.width(), r.height()
        );
        let text = |s: &mut String, x: f32, y: f32, anchor: &str, px: f32, t: &str| {
            let _ = write!(s, r#"<text x="{x:.2}" y="{y:.2}" text-anchor="{anchor}" font-size="{px}" fill="{fg}">{t}</text>"#);
        };
        let line = |s: &mut String, a: Pos2, b: Pos2, w: f32, c: Color32, more: &str| {
            let _ = write!(
                s,
                r#"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="{w}" {more}/>"#,
                a.x, a.y, b.x, b.y, col(c)
            );
        };
        let boxes: Vec<Rect> = pieces(c.ax)
            .map(|(a, b)| Rect::from_x_y_ranges(map.x(a)..=map.x(b), r.y_range()).intersect(r))
            .filter(|b| b.width() > 0.0)
            .collect();
        let (step, ticks) = y_ticks(v.y[0] * u, v.y[1] * u, (r.height() / 55.0).clamp(3.0, 12.0) as f64);
        for t in ticks {
            let y = map.y(t / u);
            for b in &boxes {
                line(&mut s, pos2(b.left(), y), pos2(b.right(), y), 1.0, look.grid, r#"stroke-opacity="0.45""#);
            }
            text(&mut s, r.left() - 8.0, y + 5.5, "end", 16.0, &fmt(t, step));
        }
        for (x, _) in c.ax.ticks.iter().filter(|t| t.0 >= v.x[0] - 1e-9 && t.0 <= v.x[1] + 1e-9) {
            line(&mut s, pos2(map.x(*x), r.top()), pos2(map.x(*x), r.bottom()), 1.0, look.muted, r#"stroke-dasharray="4 5""#);
        }
        for (x, label) in x_labels(c.ax, &map, 18.0) {
            text(&mut s, x, r.bottom() + 24.0, "middle", 18.0, &escape(&label));
        }
        if v.y[0] < 0.0 {
            let y = map.y(0.0);
            line(&mut s, pos2(r.left(), y), pos2(r.right(), y), 1.0, look.fg, r#"stroke-dasharray="5 4""#);
        }
        let cy = r.center().y;
        let _ = write!(
            s,
            r#"<text transform="translate(20 {cy:.1}) rotate(-90)" text-anchor="middle" font-size="17" fill="{fg}">Frequency ({})</text>"#,
            look.unit.label()
        );
        // curves: one path per colour (J on 80 steps of the scale)
        const BINS: usize = 80;
        let nb = c.d.nb;
        let mut paths = vec![String::new(); if legend { BINS + 1 } else { nb }];
        for b in 0..nb {
            for i in 0..c.d.nq - 1 {
                if c.ax.piece_start[i + 1] || c.ax.x[i + 1] < v.x[0] || c.ax.x[i] > v.x[1] {
                    continue;
                }
                if c.jumps(i + 1, b) {
                    continue;
                }
                let (m, m2) = (i * nb + b, (i + 1) * nb + b);
                let k = if legend {
                    let f = |m: usize| look.color.position(0.0, c.jav[m]);
                    (0.5 * (f(m) + f(m2)) * BINS as f32).round() as usize
                } else {
                    b
                };
                let (a, e) = (c.ax.x[i], c.ax.x[i + 1]);
                let (fa, fe, h) = (c.d.freqs[m], c.d.freqs[m2], (e - a) / 3.0);
                let seg = format!(
                    "M{:.2} {:.2}C{:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
                    map.x(a), map.y(fa), map.x(a + h), map.y(fa + h * c.slopes[m]),
                    map.x(e - h), map.y(fe - h * c.slopes[m2]), map.x(e), map.y(fe)
                );
                paths[k].push_str(&seg);
            }
        }
        s.push_str(r#"<g clip-path="url(#c)" fill="none" stroke-linecap="round">"#);
        for (k, p) in paths.iter().enumerate().filter(|p| !p.1.is_empty()) {
            let t = if legend { k as f32 / BINS as f32 } else { k as f32 / (nb - 1).max(1) as f32 };
            let w = if legend { 2.6 } else { 1.6 };
            let _ = write!(s, r#"<path d="{p}" stroke="{}" stroke-width="{w}"/>"#, col(look.color.bar(t, look.dark)));
        }
        if let Some((iq, ib)) = mark {
            let (x, y) = (map.x(c.ax.x[iq]), map.y(c.d.freqs[iq * nb + ib]));
            let _ = write!(s, r#"<circle cx="{x:.2}" cy="{y:.2}" r="7" stroke="{}" stroke-width="2.8"/>"#, col(crate::PINK));
        }
        for m in c.marks {
            let (x, y) = (map.x(m.x), map.y(m.freq));
            let bar = if m.charge > 0 { format!("M{x:.2} {:.2}v7", y - 3.5) } else { String::new() };
            let _ = write!(
                s,
                r##"<circle cx="{x:.2}" cy="{y:.2}" r="6.5" fill="{}" stroke="{}" stroke-width="1.2"/><path d="M{:.2} {y:.2}h7{bar}" stroke="#ffffff" stroke-width="1.7"/>"##,
                col(crate::weyl_tab::sign_color(m.charge)), col(look.bg), x - 3.5
            );
        }
        s.push_str("</g>");
        for b in &boxes {
            let _ = write!(
                s,
                r#"<rect x="{}" y="{}" width="{}" height="{}" fill="none" stroke="{fg}" stroke-width="1.1"/>"#,
                b.left(), b.top(), b.width(), b.height()
            );
        }
        if legend {
            let (w, x) = (200.0, r.center().x - 100.0);
            s.push_str(r#"<linearGradient id="g">"#);
            for k in 0..=40 {
                let u = k as f32 / 40.0;
                let _ = write!(s, r#"<stop offset="{u}" stop-color="{}"/>"#, col(look.color.bar(u, look.dark)));
            }
            let _ = write!(
                s,
                r#"</linearGradient><rect x="{x}" y="14" width="{w}" height="12" rx="3" fill="url(#g)" stroke="{fg}" stroke-opacity="0.35"/>"#
            );
            let (a, b) = look.color.ends();
            text(&mut s, x - 10.0, 25.5, "end", 15.0, &a);
            text(&mut s, x + w + 10.0, 25.5, "start", 15.0, &b);
        }
        s.push_str("</svg>");
        s
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;")
}

/// SVG -> PNG file
pub fn svg_to_png(svg: &str, scale: f32) -> Result<Vec<u8>, String> {
    use resvg::{tiny_skia, usvg};
    let mut opt = usvg::Options { font_family: "Inter".into(), ..Default::default() };
    opt.fontdb_mut().load_font_data(crate::INTER.to_vec());
    let tree = usvg::Tree::from_str(svg, &opt).map_err(|e| e.to_string())?;
    let size = tree.size().to_int_size().scale_by(scale).ok_or("bad image size")?;
    let mut px = tiny_skia::Pixmap::new(size.width(), size.height()).ok_or("bad image size")?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut px.as_mut());
    px.encode_png().map_err(|e| e.to_string())
}

fn y_ticks(y0: f64, y1: f64, n: f64) -> (f64, Vec<f64>) {
    let raw = (y1 - y0) / n;
    let p = 10f64.powf(raw.log10().floor());
    let f = raw / p;
    let step = p * if f < 1.5 { 1.0 } else if f < 3.5 { 2.0 } else if f < 7.5 { 5.0 } else { 10.0 };
    let (a, b) = ((y0 / step).ceil() as i64, (y1 / step + 1e-9).floor() as i64);
    (step, (a..=b).map(|k| k as f64 * step).collect())
}

fn fmt(v: f64, step: f64) -> String {
    let digits = if step >= 1.0 { 0 } else { (-step.log10().floor()).max(0.0) as usize };
    format!("{v:.digits$}").replace('-', "−")
}

/// Nearest mode within 18 points of the pointer.
fn pick(c: &Curves, map: &Map, p: Pos2) -> Option<(usize, usize)> {
    const R: f32 = 18.0;
    if !map.r.expand(4.0).contains(p) {
        return None;
    }
    let (nb, mut best) = (c.d.nb, (R, None));
    for i in 0..c.d.nq - 1 {
        let (xa, xb) = (map.x(c.ax.x[i]), map.x(c.ax.x[i + 1]));
        if c.ax.piece_start[i + 1] || xb < p.x - R || xa > p.x + R {
            continue;
        }
        for b in (0..nb).filter(|b| !c.jumps(i + 1, *b)) {
            let a = pos2(xa, map.y(c.d.freqs[i * nb + b]));
            let e = pos2(xb, map.y(c.d.freqs[(i + 1) * nb + b])) - a;
            let t = ((p - a).dot(e) / e.length_sq().max(1e-6)).clamp(0.0, 1.0);
            let dist = (a + e * t).distance(p);
            if dist < best.0 {
                best = (dist, Some((if t < 0.5 { i } else { i + 1 }, b)));
            }
        }
    }
    best.1
}

/// x ranges of the connected pieces of the path.
fn pieces(ax: &PathAxis) -> impl Iterator<Item = (f64, f64)> + '_ {
    let n = ax.x.len();
    (0..n).filter(|i| ax.piece_start[*i]).map(move |a| {
        let e = (a + 1..n).find(|i| ax.piece_start[*i]).unwrap_or(n);
        (ax.x[a], ax.x[e - 1])
    })
}

/// Names of the special points on the screen; two that would overlap are joined to "A|L".
fn x_labels(ax: &PathAxis, map: &Map, size: f32) -> Vec<(f32, String)> {
    let mut out: Vec<(f32, String)> = vec![];
    for (x, name) in ax.ticks.iter().filter(|t| t.0 >= map.v.x[0] - 1e-9 && t.0 <= map.v.x[1] + 1e-9) {
        let x = map.x(*x);
        match out.last_mut() {
            Some(l) if x - l.0 < size * 0.38 * (l.1.chars().count() + name.chars().count()) as f32 => {
                *l = (0.5 * (l.0 + x), if l.1 == *name { name.clone() } else { format!("{}|{name}", l.1) });
            }
            _ => out.push((x, name.clone())),
        }
    }
    out
}

/// One branch as smooth pieces of screen points, coloured by J.
fn branch_curve(c: &Curves, b: usize, map: &Map, color: impl Fn([f64; 3]) -> Color32, mut f: impl FnMut(&[(Pos2, Color32)])) {
    let nb = c.d.nb;
    let mut pts: Vec<(Pos2, Color32)> = vec![];
    for i in 0..c.d.nq {
        let m = i * nb + b;
        if c.ax.piece_start[i] {
            f(&pts);
            pts.clear();
            pts.push((pos2(map.x(c.ax.x[i]), map.y(c.d.freqs[m])), color(c.jav[m])));
            continue;
        }
        let (x0, x1) = (c.ax.x[i - 1], c.ax.x[i]);
        let h = x1 - x0;
        let px = map.x(x1) - map.x(x0);
        if px < 0.02 || x1 < map.v.x[0] || x0 > map.v.x[1] {
            // the shared q-point of two segments is listed twice; or outside the zoomed region
            if px >= 0.02 || c.jumps(i, b) {
                f(&pts);
                pts.clear();
                pts.push((pos2(map.x(x1), map.y(c.d.freqs[m])), color(c.jav[m])));
            }
            continue;
        }
        let (f0, f1, s0, s1) = (c.d.freqs[m - nb], c.d.freqs[m], c.slopes[m - nb], c.slopes[m]);
        let (j0, j1) = (c.jav[m - nb], c.jav[m]);
        let n = (px / 4.0).ceil().clamp(1.0, 40.0) as usize;
        for k in 1..=n {
            let t = k as f64 / n as f64;
            let u = 1.0 - t;
            let y = u * u * (1.0 + 2.0 * t) * f0 + t * t * (1.0 + 2.0 * u) * f1 + t * u * h * (u * s0 - t * s1);
            pts.push((pos2(map.x(x0 + t * h), map.y(y)), color([0, 1, 2].map(|c| u * j0[c] + t * j1[c]))));
        }
    }
    f(&pts);
}

fn curves_mesh(c: &Curves, map: &Map, look: Look, feather: f32) -> Mesh {
    let mut m = Mesh::default();
    let nb = c.d.nb;
    let width = if look.color == ColorMode::Branch { 1.8 } else { 2.6 };
    for b in 0..nb {
        let t = b as f32 / (nb - 1).max(1) as f32;
        let color = |j| look.color.bar(look.color.position(t, j), look.dark);
        branch_curve(c, b, map, color, |pts| polyline(&mut m, pts, width, feather));
    }
    m
}

/// Anti-aliased line strip with a colour per point.
fn polyline(m: &mut Mesh, pts: &[(Pos2, Color32)], width: f32, feather: f32) {
    if pts.len() < 2 {
        return;
    }
    let base = m.vertices.len() as u32;
    let (inner, outer) = ((0.5 * (width - feather)).max(0.0), 0.5 * (width + feather));
    let fade = (width / feather).min(1.0);
    for (i, (p, c)) in pts.iter().enumerate() {
        let n = |a: Pos2, b: Pos2| (b - a).normalized().rot90();
        let normal = match i {
            0 => n(pts[0].0, pts[1].0),
            i if i + 1 == pts.len() => n(pts[i - 1].0, *p),
            _ => {
                let (a, b) = (n(pts[i - 1].0, *p), n(*p, pts[i + 1].0));
                let s = (a + b).normalized();
                s / s.dot(a).max(0.35) // mitre, limited at sharp turns
            }
        };
        let c = if fade < 1.0 { c.gamma_multiply(fade) } else { *c };
        m.colored_vertex(*p - normal * outer, Color32::TRANSPARENT);
        m.colored_vertex(*p - normal * inner, c);
        m.colored_vertex(*p + normal * inner, c);
        m.colored_vertex(*p + normal * outer, Color32::TRANSPARENT);
        if i > 0 {
            let k = base + 4 * i as u32;
            for s in 0..3 {
                m.add_triangle(k - 4 + s, k - 3 + s, k + s);
                m.add_triangle(k - 3 + s, k + s, k + 1 + s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two segments that meet at Γ; branch 1 jumps there, branch 0 does not.
    #[test]
    fn no_line_where_a_branch_jumps() {
        let mut d = crate::data::parse_npz(include_bytes!("../assets/CsCuCl3_P6122_DFT_modes.npz")).unwrap();
        (d.nq, d.nb) = (6, 2);
        d.freqs = vec![1.0, 2.0, 1.1, 2.1, 1.2, 2.2, 1.2, 4.0, 1.1, 4.1, 1.0, 4.2];
        let x = vec![0.0, 0.5, 1.0, 1.0, 1.5, 2.0];
        let ax = PathAxis { x, ticks: vec![], piece_start: vec![true, false, false, false, false, false], xmax: 2.0 };
        let c = Curves { d: &d, ax: &ax, jav: &[[0.0; 3]; 12], slopes: &[0.0; 12], marks: &[], chosen: None };
        let map = Map { r: Rect::from_min_max(pos2(0.0, 0.0), pos2(200.0, 100.0)), v: Range { x: [0.0, 2.0], y: [0.0, 5.0] } };
        for (b, pieces) in [(0, 1), (1, 2)] {
            let mut n = 0;
            branch_curve(&c, b, &map, |_| Color32::WHITE, |pts| {
                n += (pts.len() > 1) as usize;
                assert!(pts.windows(2).all(|p| p[1].0.x > p[0].0.x + 0.1), "vertical line");
            });
            assert_eq!(n, pieces, "branch {b}");
        }
        // the middle of the jump cannot be picked, its ends can
        assert!(pick(&c, &map, pos2(100.0, map.y(3.1))).is_none());
        assert!(matches!(pick(&c, &map, pos2(100.0, map.y(4.0))), Some((3, 1))));
        assert!(matches!(pick(&c, &map, pos2(100.0, map.y(2.2))), Some((2, 1))));
    }
}
