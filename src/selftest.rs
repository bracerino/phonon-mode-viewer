//! Scripted input for testing (cargo feature `selftest`): the environment variable PMV_SCRIPT holds
//! commands separated by ';' - see `step`. Not part of the released program.
use eframe::egui::{self, pos2, Event, Key, Modifiers, PointerButton, Pos2};
use std::collections::VecDeque;

pub struct Script {
    /// Wait while a calculation is running.
    pub patient: bool,
    todo: VecDeque<String>,
    wait: u32,
    now: VecDeque<Vec<Event>>, // events of the coming frames
    mods: Modifiers,
    shot: Option<String>,
    clock: Option<std::time::Instant>,
    last: std::time::Instant,
    times: Vec<f32>, // of the frames, ms
}

impl Script {
    pub fn from_env() -> Self {
        let s = std::env::var("PMV_SCRIPT").unwrap_or_default();
        Self {
            todo: s.split(';').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect(),
            patient: false,
            wait: 5,
            now: Default::default(),
            mods: Modifiers::NONE,
            shot: None,
            clock: None,
            last: std::time::Instant::now(),
            times: vec![],
        }
    }

    pub fn input(&mut self, raw: &mut egui::RawInput) {
        raw.events.retain(|e| matches!(e, Event::Screenshot { .. })); // the real mouse must not interfere
        if let Some(e) = self.now.pop_front() {
            raw.events.extend(e);
            raw.modifiers = self.mods;
        }
    }

    /// Next command for the program itself ("export png /x.png", "open /x.npz", ...).
    pub fn step(&mut self, ctx: &egui::Context) -> Option<Vec<String>> {
        ctx.request_repaint();
        self.times.push(self.last.elapsed().as_secs_f32() * 1e3);
        self.last = std::time::Instant::now();
        let image = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| if let Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None })
        });
        if let Some((img, path)) = image.and_then(|i| Some((i, self.shot.take()?))) {
            let px: Vec<u8> = img.pixels.iter().flat_map(|p| p.to_array()).collect();
            crate::app::write_png(path.as_ref(), &px, img.size[0] as u32, img.size[1] as u32).unwrap();
            println!("shot {path}");
        }
        if self.shot.is_some() || !self.now.is_empty() {
            return None;
        }
        if self.wait > 0 {
            self.wait -= 1;
            return None;
        }
        let words: Vec<String> = self.todo.pop_front()?.split_whitespace().map(String::from).collect();
        let n = |k: usize| words[k].parse::<f32>().unwrap();
        let button = |pos: Pos2, button, pressed, modifiers| Event::PointerButton { pos, button, pressed, modifiers };
        self.mods = if words.iter().any(|w| w == "ctrl") {
            Modifiers { ctrl: true, command: true, ..Default::default() }
        } else if words.iter().any(|w| w == "shift") {
            Modifiers::SHIFT
        } else {
            Modifiers::NONE
        };
        let (m, left) = (self.mods, PointerButton::Primary);
        match words[0].as_str() {
            "wait" => self.wait = n(1) as u32,
            "fps" => match self.clock.take() {
                None => {
                    self.clock = Some(std::time::Instant::now());
                    self.times.clear();
                    self.wait = n(1) as u32;
                    self.todo.push_front(words.join(" "));
                }
                Some(t) => {
                    self.times.sort_by(f32::total_cmp);
                    let at = |f: f32| self.times[((self.times.len() - 1) as f32 * f) as usize];
                    let fps = n(1) / t.elapsed().as_secs_f32();
                    println!("{fps:.1} frames per second; ms per frame: median {:.1}, 95 % {:.1}, longest {:.1}", at(0.5), at(0.95), at(1.0));
                }
            },
            "shot" => {
                self.shot = Some(words[1].clone());
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            }
            "move" => self.now.push_back(vec![Event::PointerMoved(pos2(n(1), n(2)))]),
            "click" | "double" => {
                let p = pos2(n(1), n(2));
                self.now.push_back(vec![Event::PointerMoved(p)]);
                self.now.push_back(vec![]);
                for _ in 0..if words[0] == "double" { 2 } else { 1 } {
                    self.now.push_back(vec![button(p, left, true, m)]);
                    self.now.push_back(vec![button(p, left, false, m)]);
                }
            }
            "drag" => {
                let (a, b) = (pos2(n(1), n(2)), pos2(n(3), n(4)));
                let which = if words.iter().any(|w| w == "right") { PointerButton::Secondary } else { left };
                self.now.push_back(vec![Event::PointerMoved(a)]);
                self.now.push_back(vec![button(a, which, true, m)]);
                for k in 1..=8 {
                    self.now.push_back(vec![Event::PointerMoved(a + (b - a) * (k as f32 / 8.0))]);
                }
                if !words.iter().any(|w| w == "hold") {
                    self.now.push_back(vec![button(b, which, false, m)]);
                }
            }
            "scroll" => {
                self.now.push_back(vec![Event::PointerMoved(pos2(n(1), n(2)))]);
                let delta = egui::vec2(0.0, n(3));
                self.now.push_back(vec![Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta, modifiers: m }]);
            }
            "key" => {
                let key = Key::from_name(&words[1]).unwrap();
                let e = |pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: m };
                self.now.push_back(vec![e(true)]);
                self.now.push_back(vec![e(false)]);
            }
            "quit" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            _ => return Some(words),
        }
        None
    }
}
