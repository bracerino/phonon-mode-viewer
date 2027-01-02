//! Window: the Brillouin zone with the path and the chosen mode as a travelling wave.
use crate::theme::{self, Palette};
use crate::zone::{self, Flow, Wave, Zone};
use crate::{data::Dataset, PINK};
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, Ui};
use glam::{DVec3, Quat};

/// What the window shows and the time of its moving sketch.
pub struct ZoneView {
    pub open: bool,
    pub reciprocal: bool,
    pub crystal: bool,
    pub points: bool,
    pub weyl: bool,
    pub time: f64,
}

impl Default for ZoneView {
    fn default() -> Self {
        Self { open: false, reciprocal: true, crystal: false, points: true, weyl: true, time: 0.0 }
    }
}

pub enum Action {
    Select(usize),
    Rotate(glam::Vec2),
}

const AXES: [u32; 3] = crate::app::AXES;

fn hex(c: u32) -> Color32 {
    Color32::from_rgb((c >> 16) as u8, (c >> 8) as u8, c as u8)
}

/// Draws the zone in the orientation of the crystal.
pub fn picture(ui: &mut Ui, size: egui::Vec2, d: &Dataset, z: &Zone, w: &Wave, sel: usize, rot: Quat, v: &ZoneView, dots: &[([f64; 3], i32, bool)], p: Palette) -> Option<Action> {
    let (r, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let paint = ui.painter_at(r);
    paint.rect_filled(r, 10.0, p.field);
    let (o, scale) = (r.center(), 0.33 * r.height().min(r.width()) as f64 / z.radius);
    let big = (r.height().min(r.width()) / 330.0).clamp(1.0, 1.7); // text and lines grow with the window
    let inv = rot.inverse();
    let turn = |k: DVec3| inv * k.as_vec3();
    let at = |k: DVec3| {
        let t = turn(k) * scale as f32;
        pos2(o.x + t.x, o.y - t.y)
    };
    let arrow = |from: Pos2, to: Pos2, width: f32, c: Color32| {
        let width = width * big;
        let d = to - from;
        if d.length() < 3.0 {
            paint.circle_filled(from, width + 1.5, c); // along the line of sight
            return;
        }
        let u = d.normalized();
        let head = (3.2 * width).min(0.6 * d.length());
        let side = vec2(-u.y, u.x) * head * 0.5;
        paint.line_segment([from, to - u * head * 0.8], Stroke::new(width, c));
        paint.add(Shape::convex_polygon(vec![to, to - u * head + side, to - u * head - side], c, Stroke::NONE));
    };
    let text = |at: Pos2, t: &str, size: f32, c: Color32| {
        let size = size * big;
        for s in [vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0)] {
            paint.text(at + s, Align2::CENTER_CENTER, t, FontId::new(size, theme::bold()), p.field);
        }
        paint.text(at, Align2::CENTER_CENTER, t, FontId::new(size, theme::bold()), c);
    };

    // ---- the cell: hidden edges, what is inside, visible edges
    let front = |f: &[DVec3]| {
        let n = (f[1] - f[0]).cross(f[2] - f[0]);
        turn(if n.dot(f[0]) < 0.0 { -n } else { n }).z > 0.0
    };
    let outline = |f: &[DVec3], s: Stroke| {
        paint.add(Shape::closed_line(f.iter().map(|v| at(*v)).collect(), s));
    };
    for f in z.faces.iter().filter(|f| !front(f)) {
        outline(f, Stroke::new(1.0, p.muted.gamma_multiply(0.35)));
    }

    // ---- directions of the lattice, all of the same length: only the directions matter
    let axes = |vectors: [DVec3; 3], names: [&str; 3], length: f64, dashed: bool| {
        for ((a, name), c) in vectors.into_iter().zip(names).zip(AXES) {
            let tip = a.normalize() * length * z.radius;
            let (from, to, c) = (at(DVec3::ZERO), at(tip), hex(c));
            if dashed {
                paint.extend(Shape::dashed_line(&[from, to], Stroke::new(1.4, c), 5.0, 4.0));
                arrow(from + (to - from) * 0.9, to, 1.4, c);
            } else {
                arrow(from, to, 1.6, c);
            }
            let away = (to - from).normalized();
            text(to + if away.is_finite() { away * 11.0 * big } else { vec2(10.0, 10.0) }, name, 13.5, c);
        }
    };
    let crystal = d.lattice.map(DVec3::from_array);
    // one label for both where they have the same direction
    let same = [0, 1, 2].map(|k| v.reciprocal && v.crystal && crystal[k].normalize().dot(z.b[k].normalize()) > 0.9999);
    if v.reciprocal {
        let name = |k: usize| if same[k] { "" } else { ["a*", "b*", "c*"][k] };
        axes(z.b, [0, 1, 2].map(name), 1.12, false);
    }
    if v.crystal {
        let name = |k: usize| if same[k] { ["a, a*", "b, b*", "c, c*"][k] } else { ["a", "b", "c"][k] };
        axes(crystal, [0, 1, 2].map(name), 1.32, true);
    }

    // ---- the path
    let q = |i: usize| z.cartesian(&d.q[3 * i..][..3]);
    let (now, mut a) = (zone::segment(d, sel).0, 0);
    let mut names: Vec<(DVec3, String)> = vec![];
    for (s, n) in d.seg_n.iter().enumerate() {
        let (from, to) = (q(a), q(a + n - 1));
        let stroke = if s == now { Stroke::new(3.0, p.accent) } else { Stroke::new(1.8, p.fg.gamma_multiply(0.55)) };
        paint.line_segment([at(from), at(to)], stroke);
        for (k, name) in [(from, &d.labels[s][0]), (to, &d.labels[s][1])] {
            if !name.is_empty() && names.iter().all(|x| x.0.distance(k) > 1e-5 * z.radius) {
                names.push((k, name.clone()));
            }
        }
        a += n;
    }
    for f in z.faces.iter().filter(|f| front(f)) {
        paint.add(Shape::convex_polygon(f.iter().map(|v| at(*v)).collect(), p.accent.gamma_multiply(0.035), Stroke::NONE));
        outline(f, Stroke::new(1.3, p.muted.gamma_multiply(0.9)));
    }

    // ---- Weyl points
    for (q, charge, chosen) in dots {
        let c = at(z.fold(z.cartesian(q)));
        let color = crate::weyl_tab::sign_color(*charge);
        if *chosen {
            paint.circle(c, 6.0 * big, color, Stroke::new(1.8, p.fg));
        } else {
            paint.circle(c, 3.0 * big, color.gamma_multiply(0.85), Stroke::new(0.7, p.field));
        }
    }

    // ---- main points, the wave vector, the group velocity
    let centre = at(DVec3::ZERO);
    if v.points {
        for (k, name) in &names {
            let c = at(*k);
            paint.circle(c, 3.6 * big, p.fg, Stroke::new(1.0, p.field));
            let out = c - centre;
            let out = if out.length() > 6.0 { out.normalized() * 13.0 * big } else { vec2(-10.0, 10.0) };
            text(c + out, name, 14.0, p.fg);
        }
    }
    let dot = at(q(sel));
    if w.wavelength.is_some() {
        arrow(centre, at(w.k), 2.8, PINK);
    }
    if w.folded {
        paint.extend(Shape::dashed_line(&[at(w.k), dot], Stroke::new(1.2, PINK), 3.0, 3.0));
        paint.circle_stroke(at(w.k), 5.0, Stroke::new(1.6, PINK));
    }
    if let Some(v) = w.flow.map(|f| f.v).or(w.group.map(|g| g.along * g.speed)).filter(|v| v.length() > 0.02) {
        // longer = faster, but not in proportion: the speeds differ by orders of magnitude
        let length = (0.12 + 0.5 * (1.0 - (-v.length() / 4.0).exp())) * z.radius;
        arrow(dot, at(q(sel) + v.normalize() * length), 2.8, group_color(p));
    }
    paint.circle(dot, 5.5 * big, PINK, Stroke::new(1.5, p.field));

    // ---- mouse
    let hover = resp.hover_pos().filter(|_| !resp.dragged());
    let near = hover.and_then(|m| {
        // of two points that cover each other, the one in front
        let depth = |i: usize| turn(q(i)).z * scale as f32;
        let cost = |i: usize| at(q(i)).distance(m) - 0.01 * depth(i);
        (0..d.nq).filter(|i| at(q(*i)).distance(m) < 12.0).min_by(|a, b| cost(*a).total_cmp(&cost(*b)))
    });
    let mut action = None;
    if let Some(i) = near {
        paint.circle_stroke(at(q(i)), 7.0, Stroke::new(1.8, p.fg));
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        if resp.clicked() {
            action = Some(Action::Select(i));
        }
        let f = &d.q[3 * i..][..3];
        let name = names.iter().find(|n| n.0.distance(q(i)) < 1e-5 * z.radius).map(|n| format!("{}  ", n.1)).unwrap_or_default();
        resp.on_hover_text_at_pointer(format!("{name}q = ({:.3}, {:.3}, {:.3})\nClick: show this q-point", f[0], f[1], f[2]).replace('-', "−"));
    } else if resp.dragged() {
        let m = resp.drag_delta() / r.height();
        action = Some(Action::Rotate(glam::Vec2::new(m.x, m.y)));
    }
    action
}

pub fn group_color(p: Palette) -> Color32 {
    hex(if p.dark { 0xfbbf24 } else { 0xb45309 })
}

fn speed(v: f64) -> String {
    if v < 0.995 { format!("{:.0} m/s", v * 1000.0) } else { format!("{v:.2} km/s") }
}

/// Which way the energy goes compared with the crests: 1 with them, -1 against them; None if the path
/// does not run along the wave vector.
fn sense(w: &Wave) -> Option<f64> {
    let c = w.group?.along.dot(w.k.try_normalize()?);
    (c.abs() > 0.999).then_some(c.signum())
}

/// Angle between the energy flow and the wave vector, degrees.
fn angle(w: &Wave) -> Option<f64> {
    Some(w.flow?.v.try_normalize()?.dot(w.k.try_normalize()?).clamp(-1.0, 1.0).acos().to_degrees())
}

/// The values of the chosen mode, each with an explanation.
pub fn values(ui: &mut Ui, d: &Dataset, w: &Wave, (iq, ib): (usize, usize), p: Palette) {
    let f = d.freqs[iq * d.nb + ib];
    let labels = &d.labels[zone::segment(d, iq).0];
    let gamma = w.wavelength.is_none();
    let mut rows: Vec<(Option<Color32>, &str, String, String, &str)> = vec![];
    let dir = w.k.normalize_or_zero();
    let unit = |v: DVec3| format!("({:.2}, {:.2}, {:.2})", v.x + 0.0, v.y + 0.0, v.z + 0.0).replace("-0.00", "0.00").replace('-', "−");
    rows.push((
        Some(PINK),
        "Wave vector |q|",
        format!("{:.3} Å⁻¹", w.k.length() * std::f64::consts::TAU),
        if gamma { "no direction".into() } else { format!("along {}", unit(dir)) },
        "Always drawn from Γ (q = 0) to the chosen point, also where the path itself does not start at Γ.\nIts direction is the one in which the crests of the wave move, in the Cartesian axes of the file.\nIts length is 2π / wavelength",
    ));
    rows.push((
        None,
        "Wavelength λ",
        w.wavelength.map_or("infinite".into(), |l| format!("{l:.1} Å")),
        if gamma { "all cells move in phase".into() } else { String::new() },
        "Distance between two crests, 2π / |q|",
    ));
    rows.push((
        None,
        "Frequency f",
        format!("{f:.3} THz").replace('-', "−"),
        if f > 1e-3 { format!("period {:.3} ps", 1.0 / f) } else { String::new() },
        "Number of vibrations of every atom in a second",
    ));
    rows.push((
        Some(PINK),
        "Phase velocity",
        w.phase.map_or("–".into(), speed),
        if w.phase.is_some() { "crests, along q".into() } else if gamma { "not defined at q = 0".into() } else { "imaginary mode".into() },
        "Speed of the crests: ω / |q| = f · λ.\nNo energy moves with this speed. It is calculated with the shortest wave vector,\nbecause q and q + a reciprocal lattice vector give the same motion of the atoms",
    ));
    let (value, note) = match (w.flow, w.group) {
        (Some(Flow { v, .. }), _) if v.length() < 0.005 => ("0 m/s".into(), "no energy moves".into()),
        (Some(Flow { v, .. }), _) => (speed(v.length()), match angle(w) {
            Some(a) => format!("energy, {a:.0}° from q"),
            None => format!("energy, along {}", unit(v.normalize())),
        }),
        (None, Some(g)) => {
            let to = &labels[(g.speed > 0.0) as usize];
            let still = g.speed.abs() < 0.005;
            let note = match to {
                _ if still => "no energy along the path".into(),
                _ if !g.sure => format!("towards {to}; branches mix here").into(),
                t if t.is_empty() => "energy, along the path".into(),
                t => format!("energy, towards {t}"),
            };
            (format!("{}{}", if g.sure { "" } else { "≈ " }, if still { "0 m/s".into() } else { speed(g.speed.abs()) }), note)
        }
        (None, None) => ("–".into(), if f < 0.0 { "imaginary mode".into() } else { String::new() }),
    };
    let slope = "Slope of the branch: dω/dq. The speed of a wave packet, which carries the energy (sound, heat).\n";
    let tip = match w.flow {
        Some(Flow { v, modes }) => {
            let mut t = format!("{slope}From the force constants, in all directions.\nDirection {}, in the Cartesian axes of the file", unit(v.normalize_or_zero()));
            if let Some(g) = w.group {
                t += &format!("\nPart along the path: {}", speed(v.dot(g.along).abs()));
            }
            if modes > 1 {
                t += &format!("\nAverage of {modes} modes that are degenerate along the path");
            }
            t
        }
        None => format!("{slope}The dispersion contains only its part along the path. On symmetry lines that is often all of it;\nelsewhere there may be another part across the path.\nThe force constants (tab Weyl points) give the whole velocity.\n≈: the mode changes its character between the calculated q-points, the value is less certain"),
    };
    rows.push((
        Some(group_color(p)),
        "Group velocity",
        value,
        note,
        &tip,
    ));
    egui::Grid::new("wave").num_columns(3).spacing([12.0, 5.0]).show(ui, |ui| {
        for (c, name, value, note, tip) in rows {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(vec2(9.0, 9.0), Sense::hover());
                if let Some(c) = c {
                    ui.painter().circle_filled(r.center(), 4.5, c);
                }
                ui.label(RichText::new(name).color(p.muted)).on_hover_text(tip);
            });
            ui.label(RichText::new(value).family(theme::bold())).on_hover_text(tip);
            ui.label(RichText::new(note).size(13.0).color(p.muted)).on_hover_text(tip);
            ui.end_row();
        }
    });
}

/// A wave packet seen from the side; the speeds of the crests and of the packet are in the right ratio.
pub fn sketch(ui: &mut Ui, width: f32, w: &Wave, time: f64, p: Palette) {
    let packet = match w.flow {
        Some(f) => w.k.try_normalize().map(|k| f.v.dot(k)), // the part that goes with the crests
        None => sense(w).zip(w.group).map(|(s, g)| s * g.speed),
    };
    let (r, _) = ui.allocate_exact_size(vec2(width, 62.0), Sense::hover());
    let paint = ui.painter_at(r);
    paint.rect_filled(r, 8.0, p.field);
    let Some(vp) = w.phase else {
        paint.text(r.center(), Align2::CENTER_CENTER, "no travelling wave", FontId::proportional(13.5), p.muted);
        return;
    };
    let fastest = vp.max(packet.unwrap_or(0.0).abs()).max(1e-6);
    let pixels = |v: f64| v / fastest * 45.0 * time;
    const LENGTH: f64 = 34.0;
    let (wide, high) = (r.width() as f64, 0.36 * r.height() as f64);
    // the packet leaves on one side and comes back on the other
    let middle = packet.map(|v| (0.5 * wide + pixels(v)).rem_euclid(wide));
    let envelope = |x: f64| match middle {
        Some(m) => {
            let u = (x - m + 0.5 * wide).rem_euclid(wide) - 0.5 * wide;
            (-(u / (0.17 * wide)).powi(2)).exp()
        }
        None => 0.8,
    };
    let point = |x: f64, y: f64| pos2(r.left() + x as f32, r.center().y - (high * y) as f32);
    let line = |f: &dyn Fn(f64) -> f64, s: Stroke| {
        let n = (wide / 2.0) as usize;
        paint.add(Shape::line((0..=n).map(|i| i as f64 * wide / n as f64).map(|x| point(x, f(x))).collect(), s));
    };
    if let Some(m) = middle {
        let c = group_color(p);
        line(&envelope, Stroke::new(1.2, c.gamma_multiply(0.7)));
        line(&|x| -envelope(x), Stroke::new(1.2, c.gamma_multiply(0.7)));
        let t = point(m, 1.0) - vec2(0.0, 1.0);
        paint.add(Shape::convex_polygon(vec![t, t + vec2(-5.0, -7.0), t + vec2(5.0, -7.0)], c, Stroke::NONE));
    }
    let shift = pixels(vp);
    line(&|x| envelope(x) * ((x - shift) / LENGTH * std::f64::consts::TAU).cos(), Stroke::new(1.8, p.fg));
    // one crest to follow with the eye
    let whole = (wide / LENGTH).ceil() * LENGTH;
    let x = (0.5 * wide / LENGTH).round() * LENGTH + shift;
    let x = x.rem_euclid(whole);
    if x < wide {
        paint.circle_filled(point(x, envelope(x)), 4.5, PINK);
    }
}

/// What this mode does, in a sentence.
pub fn meaning(d: &Dataset, w: &Wave, (iq, ib): (usize, usize)) -> String {
    let f = d.freqs[iq * d.nb + ib];
    if f < -1.0 / 33.35641 {
        return "Imaginary frequency: this displacement does not vibrate or travel, it grows. The structure is unstable.".into();
    }
    let Some(g) = w.group else { return String::new() };
    let Some(vp) = w.phase else {
        return if f.abs() < 1.0 / 33.35641 {
            "Acoustic mode at Γ: here the group velocity is the speed of sound in the direction of the path.".into()
        } else {
            "At Γ all cells move in phase: there is no travelling crest.".into()
        };
    };
    if let Some(f) = w.flow {
        let v = f.v.length();
        return match angle(w) {
            _ if v < 0.03 * vp.max(0.5) => "The branch is flat here in all directions: the crests move, but almost no energy travels.",
            Some(a) if a < 10.0 && v > 0.9 * vp => "Crests and energy travel together at nearly the same speed, as in sound.",
            Some(a) if a < 10.0 => "The energy travels in the direction of the crests, but slower than they do.",
            Some(a) if a > 170.0 => "The energy travels against the crests, because the frequency falls with growing |q|.",
            Some(a) if a < 80.0 => "The energy travels obliquely to the crests, partly to the side.",
            Some(a) if a < 100.0 => "The energy travels sideways, almost perpendicular to the motion of the crests.",
            _ => "The energy travels obliquely backwards, partly against the crests.",
        }.into();
    }
    let still = g.speed.abs() < 0.03 * vp.max(0.5);
    match sense(w) {
        _ if still => "The branch is flat here: the crests move, but almost no energy travels along the path.".into(),
        None if w.forces => "Only the velocity along the path is known here: the force constants give another frequency.".into(),
        None => "Only the velocity along the path is known here. Force constants (tab Weyl points) give all directions.".into(),
        Some(s) if s * g.speed < 0.0 => "The energy travels against the crests, because the frequency falls with growing |q|.".into(),
        Some(_) if g.speed.abs() > 0.9 * vp => "Crests and energy travel together at nearly the same speed, as in sound.".into(),
        Some(_) => "The energy travels in the direction of the crests, but slower than they do.".into(),
    }
}

/// Size of the window before the user changes it.
pub fn window_size(screen: Rect) -> egui::Vec2 {
    vec2(390.0, (BELOW + 45.0 + 330.0).min(screen.height() - 130.0))
}

/// Height of everything below the picture. Constant, so that the window keeps its size from mode to mode.
pub const BELOW: f32 = 300.0;
