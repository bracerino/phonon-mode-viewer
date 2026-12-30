//! Running inside WSL. A Linux window there reaches the screen through a remote-desktop connection, which
//! stutters however fast the picture is drawn. So the Windows build is started instead if there is one.
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn active() -> bool {
    std::env::var_os("WSL_DISTRO_NAME").is_some() && Path::new("/dev/dxg").exists()
}

/// Replace this process by the Windows program. Returns only if that is not possible or not wanted.
pub fn hand_over(file: Option<&Path>) {
    if !active() || cfg!(feature = "selftest") || std::env::var_os("PMV_LINUX").is_some() {
        return;
    }
    let Some(exe) = windows_build() else { return };
    let mut c = Command::new(exe);
    if let Some(f) = file {
        match windows_path(f) {
            Some(p) => c.arg(p),
            None => return,
        };
    }
    println!("Opening the Windows build, which runs more smoothly than a Linux window in WSL (PMV_LINUX=1 prevents this).");
    let e = c.exec();
    eprintln!("The Windows build did not start ({e}); using the Linux one.");
}

/// dist/ of the project this program was built in (target/release/phonon-mode-viewer)
fn windows_build() -> Option<PathBuf> {
    let name = concat!("dist/PhononModeViewer-", env!("CARGO_PKG_VERSION"), "-portable.exe");
    let exe = std::env::current_exe().ok()?.ancestors().nth(3)?.join(name);
    exe.exists().then_some(exe)
}

fn windows_path(f: &Path) -> Option<String> {
    let out = Command::new("wslpath").arg("-w").arg(std::path::absolute(f).ok()?).output().ok()?;
    let p = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !p.is_empty()).then_some(p)
}

/// Mesa draws on the processor unless it is told to use the graphics card through Direct3D 12.
pub fn use_gpu() {
    let chosen = ["GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE", "MESA_LOADER_DRIVER_OVERRIDE"].iter().any(|v| std::env::var_os(v).is_some());
    if active() && !chosen && Path::new("/usr/lib/wsl/lib/libd3d12.so").exists() {
        std::env::set_var("GALLIUM_DRIVER", "d3d12"); // no other threads yet
    }
}

/// Display scaling set in Windows (1.5 = 150 %). WSL does not pass it on to the programs: they would be tiny.
pub fn scale() -> f32 {
    if !active() {
        return 1.0;
    }
    let log = std::fs::read("/mnt/wslg/weston.log").unwrap_or_default();
    last_scale(&String::from_utf8_lossy(&log)).unwrap_or(1.0)
}

fn last_scale(log: &str) -> Option<f32> {
    let s = log.rsplit_once("desktopScaleFactor:")?.1;
    let n: f32 = s[..s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len())].parse().ok()?;
    (100.0..=400.0).contains(&n).then_some(n / 100.0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_the_latest_scaling() {
        let log = "rdpMonitor[0]: desktopScaleFactor:100, x\nrdpMonitor[0]: desktopScaleFactor:150, deviceScaleFactor:140\n";
        assert_eq!(super::last_scale(log), Some(1.5));
        assert_eq!(super::last_scale("nothing"), None);
        assert_eq!(super::last_scale("desktopScaleFactor:0"), None);
    }
}
