//! Colour scales of the dispersion.
use eframe::egui::Color32;

/// From green over blue to violet: neighbouring branches differ, the plot stays calm.
const BRANCH: &[u32] = &[0x0b8a6f, 0x1787a8, 0x3b6fd1, 0x6a55cf, 0x9a45bd];
const BRANCH_DARK: &[u32] = &[0x4fe0bd, 0x52c4ec, 0x7aa5ff, 0xa58cff, 0xd58cf5];
const VIRIDIS_R: &[u32] =
    &[0xfde725, 0xb5de2b, 0x6ece58, 0x35b779, 0x1f9e89, 0x26828e, 0x31688e, 0x3e4989, 0x482878, 0x440154];
/// On a dark background the scale runs from grey to bright yellow, so the large values stand out.
const VIRIDIS_DARK: &[u32] = &[0x5c4a9c, 0x4a6fb0, 0x3390a8, 0x25ac8e, 0x4fc46a, 0x9bd93c, 0xfde725];
/// Grey, not white, in the middle: branches without angular momentum stay visible.
const BWR: &[u32] = &[0x1238e0, 0x4f6fe8, 0x93a5e6, 0xb9bdc6, 0xe8a09c, 0xe95c57, 0xd90f1e];
const BWR_DARK: &[u32] = &[0x4d7dff, 0x3b5cc0, 0x46568c, 0x565b68, 0x8a4646, 0xc04545, 0xff5a5a];

pub fn hex(h: u32) -> Color32 {
    Color32::from_rgb((h >> 16) as u8, (h >> 8) as u8, h as u8)
}

pub fn lerp(a: Color32, b: Color32, f: f32) -> Color32 {
    let m = |x: u8, y: u8| (x as f32 + f * (y as f32 - x as f32)).round() as u8;
    Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
}

/// Element colour for the 3-D view: Jmol colours are very dark or glaring for some elements.
pub fn atom(name: &str, jmol: Color32) -> Color32 {
    let own = match name {
        "H" => 0xe9eef6,
        "C" => 0x8d98a9,
        "N" => 0x5c8cf5,
        "O" => 0xf2606b,
        "F" => 0x9ade6b,
        "S" => 0xf2cf4a,
        "Cl" => 0x45d08a,
        "Br" => 0xc9604f,
        "I" => 0xb565d6,
        "Cu" => 0xe59a5c,
        "Rb" => 0x9d74e6,
        "Cs" => 0xa287f0,
        "Ba" => 0x4cc26a,
        "Sr" => 0x63d873,
        _ => 0,
    };
    if own != 0 {
        return hex(own);
    }
    let light = 0.30 * jmol.r() as f32 + 0.59 * jmol.g() as f32 + 0.11 * jmol.b() as f32;
    let calm = lerp(jmol, Color32::from_gray(light as u8), 0.2);
    lerp(calm, Color32::WHITE, ((115.0 - light) / 200.0).max(0.0))
}

fn sample(stops: &[u32], t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
    let i = (t as usize).min(stops.len() - 2);
    lerp(hex(stops[i]), hex(stops[i + 1]), t - i as f32)
}

#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum ColorMode {
    Branch,
    Abs,
    J(usize),
}

impl ColorMode {
    pub const ALL: [ColorMode; 5] = [ColorMode::Branch, ColorMode::Abs, ColorMode::J(0), ColorMode::J(1), ColorMode::J(2)];

    pub fn label(self) -> &'static str {
        match self {
            ColorMode::Branch => "Branch",
            ColorMode::Abs => "|J|",
            ColorMode::J(c) => ["Jx", "Jy", "Jz"][c],
        }
    }

    pub fn tint(self) -> Color32 {
        hex([0x4675ed, 0x23a36a, 0xe0436f][match self {
            ColorMode::Branch => 0,
            ColorMode::Abs => 1,
            ColorMode::J(_) => 2,
        }])
    }

    /// Colour along the legend bar, u = 0..1
    pub fn bar(self, u: f32, dark: bool) -> Color32 {
        match self {
            ColorMode::Branch => sample(if dark { BRANCH_DARK } else { BRANCH }, u),
            ColorMode::Abs => {
                if u < 0.12 {
                    let (grey, first) = if dark { (0x4a4f5c, VIRIDIS_DARK[0]) } else { (0xc4c4c4, VIRIDIS_R[0]) };
                    lerp(hex(grey), hex(first), u / 0.12)
                } else {
                    sample(if dark { VIRIDIS_DARK } else { VIRIDIS_R }, (u - 0.12) / 0.88)
                }
            }
            ColorMode::J(_) => sample(if dark { BWR_DARK } else { BWR }, u),
        }
    }

    /// Position 0..1 on the legend bar of a mode; J on a square-root scale.
    pub fn position(self, branch: f32, j: [f64; 3]) -> f32 {
        match self {
            ColorMode::Branch => branch,
            ColorMode::Abs => (crate::physics::norm(j).min(1.0) as f32).sqrt(),
            ColorMode::J(c) => 0.5 + 0.5 * (j[c].abs().min(1.0) as f32).sqrt() * j[c].signum() as f32,
        }
    }

    pub fn ends(self) -> (String, String) {
        match self {
            ColorMode::Branch => ("first".into(), "last branch".into()),
            ColorMode::Abs => ("|J|  0".into(), "1 ħ".into()),
            ColorMode::J(_) => (format!("{}  −1", self.label()), "+1 ħ".into()),
        }
    }
}
