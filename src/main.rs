//! Phonon Mode Viewer: click a phonon dispersion and watch the atoms move.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod colors;
mod data;
mod dispersion;
mod elements;
mod force;
mod octahedra;
mod physics;
mod scene;
#[cfg(feature = "selftest")]
mod selftest;
mod symmetry;
mod theme;
mod video;
mod weyl;
mod weyl_tab;
#[cfg(target_os = "linux")]
mod wsl;
mod zone;
mod zone_window;

use eframe::egui;

pub const ICON: &[u8] = include_bytes!("../assets/icon.png");
pub const INTER: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
pub const INTER_BOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");
/// Colour of the selected mode.
pub const PINK: egui::Color32 = egui::Color32::from_rgb(0xff, 0x4f, 0x8b);

/// There is no console to print to: an internal error is shown in a message box.
fn report_panics() {
    let default = std::panic::take_hook();
    let main = std::thread::current().id();
    std::panic::set_hook(Box::new(move |info| {
        default(info);
        if std::thread::current().id() == main {
            message(&format!("The program stopped because of an internal error:\n\n{info}"));
        }
    }));
}

fn message(text: &str) {
    rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title("Phonon Mode Viewer").set_description(text).show();
}

/// Saves processor time while the picture moves. Windows graphics drivers may wait for the screen
/// (vsync) by keeping a processor core fully busy, so most of that wait is slept through here:
/// after the drawing was handed to the graphics card, which works in the meantime.
#[derive(Default)]
pub struct Pacer {
    last: Option<std::time::Instant>,
    /// Durations of the first frames, without sleeping: their median is the period of the screen.
    trial: Vec<f32>,
    period: f32,
    late: u32,
}

impl Pacer {
    /// Called at the start of every frame, which is just after a refresh of the screen.
    /// Returns until when to sleep after drawing.
    pub fn frame(&mut self) -> Option<std::time::Instant> {
        let now = std::time::Instant::now();
        let dt = self.last.replace(now).map_or(1.0, |t| (now - t).as_secs_f32());
        if !cfg!(windows) || dt > 0.1 {
            return None; // the first frame after a rest
        }
        if self.period == 0.0 {
            self.trial.push(dt);
            if self.trial.len() == 30 {
                self.trial.sort_by(f32::total_cmp);
                self.period = self.trial[15];
                self.trial.clear();
            }
            return None;
        }
        // often late: another screen, or a structure that takes longer to draw
        self.late = if dt > 1.3 * self.period { self.late + 10 } else { self.late.saturating_sub(1) };
        if self.late > 60 {
            (self.period, self.late) = (0.0, 0);
            return None;
        }
        // the exact timing of the last milliseconds is left to the driver
        let sleep = self.period.min(0.035) - 0.004;
        (sleep > 0.0).then(|| now + std::time::Duration::from_secs_f32(sleep))
    }
}

fn main() {
    if cfg!(all(windows, not(feature = "selftest"))) {
        report_panics();
    }
    // a file given on the command line ("Open with" in the Explorer)
    let file = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    #[cfg(target_os = "linux")]
    let scale = {
        wsl::hand_over(file.as_deref());
        wsl::use_gpu();
        wsl::scale()
    };
    #[cfg(not(target_os = "linux"))]
    let scale = 1.0;
    let icon = eframe::icon_data::from_png_bytes(ICON).unwrap_or_default();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Phonon Mode Viewer")
            .with_app_id("phonon-mode-viewer")
            .with_icon(icon)
            .with_inner_size([1480.0 * scale, 900.0 * scale])
            .with_min_inner_size([1180.0 * scale, 660.0 * scale])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Glow,
        centered: true,
        ..Default::default()
    };
    let result = eframe::run_native("phonon-mode-viewer", options, Box::new(|cc| Ok(Box::new(app::App::new(cc, file, scale)?))));
    if let Err(e) = result {
        message(&format!(
            "The program could not start: {e}\n\nIt needs a graphics driver with OpenGL 3.3 or newer; updating the driver usually helps."
        ));
        std::process::exit(1);
    }
}
