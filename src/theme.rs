//! Look of the program: fonts, colours and a few styled widgets.
use crate::colors::hex;
use eframe::egui::{self, epaint::Shadow, Color32, CornerRadius, FontFamily, FontId, Margin, Response, RichText, Stroke, TextStyle, Ui};

#[derive(Clone, Copy)]
pub struct Palette {
    pub dark: bool,
    pub bg: Color32,
    pub card: Color32,
    pub fg: Color32,
    pub muted: Color32,
    pub border: Color32,
    pub accent: Color32,
    pub field: Color32,
}

pub fn palette(dark: bool) -> Palette {
    let c = |l: u32, d: u32| hex(if dark { d } else { l });
    Palette {
        dark,
        bg: c(0xf1f4f8, 0x0a0f18),
        card: c(0xffffff, 0x101826),
        fg: c(0x16233a, 0xeff4fb),
        muted: c(0x566479, 0x9fadc3),
        border: c(0xd5dde8, 0x25334a),
        accent: c(0x0b7f6b, 0x4fe0bd),
        field: c(0xf0f4f9, 0x19243a),
    }
}

pub fn bold() -> FontFamily {
    FontFamily::Name("bold".into())
}

pub fn install(ctx: &egui::Context) {
    let mut f = egui::FontDefinitions::default();
    f.font_data.insert("inter".into(), egui::FontData::from_static(crate::INTER).into());
    f.font_data.insert("inter-bold".into(), egui::FontData::from_static(crate::INTER_BOLD).into());
    f.families.get_mut(&FontFamily::Proportional).unwrap().insert(0, "inter".into());
    egui_phosphor::add_to_fonts(&mut f, egui_phosphor::Variant::Regular);
    let mut b = f.families[&FontFamily::Proportional].clone();
    b[0] = "inter-bold".into();
    f.families.insert(bold(), b);
    ctx.set_fonts(f);

    for theme in [egui::Theme::Light, egui::Theme::Dark] {
        let p = palette(theme == egui::Theme::Dark);
        ctx.style_mut_of(theme, |s| {
            s.text_styles = [
                (TextStyle::Small, FontId::proportional(13.0)),
                (TextStyle::Body, FontId::proportional(15.0)),
                (TextStyle::Button, FontId::proportional(15.0)),
                (TextStyle::Monospace, FontId::monospace(13.0)),
                (TextStyle::Heading, FontId::new(17.0, bold())),
            ]
            .into();
            s.spacing.item_spacing = egui::vec2(8.0, 7.0);
            s.spacing.button_padding = egui::vec2(10.0, 5.0);
            s.spacing.interact_size.y = 26.0;
            s.spacing.window_margin = Margin::same(12);
            s.spacing.scroll = egui::style::ScrollStyle::thin();
            s.interaction.selectable_labels = false;
            s.interaction.tooltip_delay = 0.35;
            let v = &mut s.visuals;
            v.panel_fill = p.bg;
            v.window_fill = p.card;
            v.extreme_bg_color = p.field;
            v.faint_bg_color = p.field;
            v.window_stroke = Stroke::new(1.0, p.border);
            v.window_corner_radius = CornerRadius::same(12);
            v.menu_corner_radius = CornerRadius::same(10);
            let shadow = Shadow { offset: [0, 6], blur: 22, spread: 0, color: Color32::from_black_alpha(if p.dark { 110 } else { 32 }) };
            v.window_shadow = shadow;
            v.popup_shadow = shadow;
            v.selection.bg_fill = p.accent;
            v.selection.stroke = Stroke::new(1.0, if p.dark { hex(0x06281f) } else { Color32::WHITE });
            v.interact_cursor = Some(egui::CursorIcon::PointingHand);
            v.hyperlink_color = p.accent;
            let w = &mut v.widgets;
            w.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
            w.noninteractive.fg_stroke.color = p.fg;
            for (s, mix, line) in [(&mut w.inactive, 0.0, 0.0), (&mut w.hovered, 0.10, 0.55), (&mut w.active, 0.2, 0.9), (&mut w.open, 0.10, 0.4)] {
                let fill = crate::colors::lerp(p.field, p.accent, mix);
                s.bg_fill = fill;
                s.weak_bg_fill = fill;
                s.bg_stroke = Stroke::new(1.0, crate::colors::lerp(p.border, p.accent, line));
                s.fg_stroke = Stroke::new(1.3, p.fg);
                s.corner_radius = CornerRadius::same(8);
                s.expansion = 0.0;
            }
        });
    }
}

pub fn card(p: Palette) -> egui::Frame {
    egui::Frame::new().fill(p.card).stroke(Stroke::new(1.0, p.border)).corner_radius(14).inner_margin(Margin::same(14))
}

/// Floating panel over the 3-D view.
pub fn floating(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.card.gamma_multiply(0.94))
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(12)
        .inner_margin(Margin::same(6))
        .shadow(Shadow { offset: [0, 3], blur: 12, spread: 0, color: Color32::from_black_alpha(if p.dark { 90 } else { 22 }) })
}

/// Button that is on or off, tinted with its own colour.
pub fn toggle(ui: &mut Ui, on: bool, text: impl Into<String>, tint: Color32) -> Response {
    let card = ui.visuals().window_fill;
    let mix = |f| crate::colors::lerp(card, tint, f);
    let text = RichText::new(text).family(if on { bold() } else { FontFamily::Proportional });
    let b = egui::Button::new(text).fill(mix(if on { 0.30 } else { 0.09 })).stroke(Stroke::new(if on { 1.6 } else { 1.0 }, mix(if on { 1.0 } else { 0.28 })));
    ui.add(b)
}

pub fn primary(ui: &mut Ui, text: impl Into<String>) -> Response {
    let (fill, fg) = (ui.visuals().selection.bg_fill, ui.visuals().selection.stroke.color);
    ui.add(egui::Button::new(RichText::new(text).color(fg).family(bold())).fill(fill).stroke(Stroke::NONE))
}

/// Flat icon button with a tooltip; highlighted while on.
pub fn icon(ui: &mut Ui, on: bool, glyph: &str, tip: &str) -> Response {
    let v = ui.visuals();
    let (accent, fg) = (v.selection.bg_fill, v.widgets.inactive.fg_stroke.color);
    let mut b = egui::Button::new(RichText::new(glyph).size(17.0).color(if on { accent } else { fg })).min_size(egui::vec2(32.0, 30.0));
    b = if on { b.fill(accent.gamma_multiply(0.18)).stroke(Stroke::NONE) } else { b.frame(false) };
    ui.add(b).on_hover_text(tip)
}

/// Slider: a thin rail with a round handle. The value moves with the mouse; a double-click is reported in the response.
pub fn track(ui: &mut Ui, v: &mut f64, range: std::ops::RangeInclusive<f64>, step: f64, width: f32) -> Response {
    let (r, mut resp) = ui.allocate_exact_size(egui::vec2(width, 24.0), egui::Sense::click_and_drag());
    let (lo, hi) = (*range.start(), *range.end());
    let rail = r.shrink2(egui::vec2(8.0, 0.0));
    if let Some(p) = resp.interact_pointer_pos().filter(|_| ui.is_enabled() && !resp.double_clicked()) {
        let x = lo + ((p.x - rail.left()) / rail.width()).clamp(0.0, 1.0) as f64 * (hi - lo);
        let x = if step > 0.0 { (lo + ((x - lo) / step).round() * step).min(hi) } else { x };
        if x != *v {
            *v = x;
            resp.mark_changed();
        }
    }
    let vis = ui.visuals();
    let (accent, border) = (vis.selection.bg_fill, vis.widgets.noninteractive.bg_stroke.color);
    let on = resp.hovered() || resp.dragged();
    let grow = ui.ctx().animate_bool(resp.id, on);
    let x = egui::lerp(rail.x_range(), (((*v - lo) / (hi - lo)) as f32).clamp(0.0, 1.0));
    let (y, paint) = (r.center().y, ui.painter());
    let bar = |a: f32, b: f32| egui::Rect::from_x_y_ranges(a..=b, y - 2.0..=y + 2.0);
    let rest = crate::colors::lerp(border, vis.widgets.inactive.fg_stroke.color, 0.12);
    paint.rect_filled(bar(rail.left(), rail.right()), 2.0, rest);
    paint.rect_filled(bar(rail.left(), x), 2.0, accent);
    paint.circle_filled(egui::pos2(x, y), 6.5 + 4.0 * grow, accent.gamma_multiply(0.22 * grow));
    let knob = if vis.dark_mode { vis.widgets.inactive.fg_stroke.color } else { Color32::WHITE };
    paint.circle(egui::pos2(x, y), 6.5 + 0.7 * grow, knob, Stroke::new(2.0, accent));
    resp
}

/// Label + slider + value. A double-click on the slider, or the arrow, brings back the default.
pub fn slider(ui: &mut Ui, label: &str, v: &mut f32, default: f32, range: std::ops::RangeInclusive<f32>, step: f64, suffix: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        left_label(ui, 86.0, RichText::new(label));
        let mut x = *v as f64;
        let w = (ui.available_width() - 90.0).max(60.0);
        let r = track(ui, &mut x, *range.start() as f64..=*range.end() as f64, step, w).on_hover_text("Double-click: default");
        if r.double_clicked() {
            *v = default;
        } else if r.changed() {
            *v = x as f32;
        }
        let digits = if step < 0.1 { 2 } else { 1 };
        left_label(ui, 52.0, RichText::new(format!("{v:.digits$}{suffix}")).color(ui.visuals().weak_text_color()));
        if (*v - default).abs() > 1e-4
            && ui
                .add(egui::Button::new(RichText::new(egui_phosphor::regular::ARROW_COUNTER_CLOCKWISE).size(13.0)).frame(false))
                .on_hover_text("Back to the default")
                .clicked()
        {
            *v = default;
        }
    });
}

pub fn left_label(ui: &mut Ui, width: f32, text: RichText) {
    ui.allocate_ui_with_layout(egui::vec2(width, 24.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(width);
        ui.add(egui::Label::new(text).truncate());
    });
}

/// On / off switch with a label.
pub fn switch(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        let (r, a) = ui.allocate_exact_size(egui::vec2(32.0, 18.0), egui::Sense::click());
        let b = ui.add(egui::Label::new(label).sense(egui::Sense::click()));
        let mut resp = a.union(b);
        if resp.clicked() {
            *on = !*on;
            resp.mark_changed();
        }
        let f = ui.ctx().animate_bool(resp.id, *on);
        let vis = ui.visuals();
        let off = crate::colors::lerp(vis.widgets.noninteractive.bg_stroke.color, vis.widgets.inactive.fg_stroke.color, 0.25);
        ui.painter().rect_filled(r, 9.0, crate::colors::lerp(off, vis.selection.bg_fill, f));
        let x = egui::lerp(r.left() + 9.0..=r.right() - 9.0, f);
        ui.painter().circle_filled(egui::pos2(x, r.center().y), 6.5, Color32::WHITE);
        resp
    })
    .inner
}

pub fn section(ui: &mut Ui, title: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(title).family(bold()).size(13.0).color(ui.visuals().weak_text_color()));
}
