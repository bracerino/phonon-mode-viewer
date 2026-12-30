//! Icon, version information and manifest of the Windows executable (packaging/app.rc is a template).
use std::{env::var, fs, path::Path};

fn main() {
    for f in ["packaging/app.rc", "packaging/app.manifest", "assets/icon.ico"] {
        println!("cargo:rerun-if-changed={f}");
    }
    let version = var("CARGO_PKG_VERSION").unwrap();
    let rc = fs::read_to_string("packaging/app.rc")
        .unwrap()
        .replace("@COMMAS@", &version.replace('.', ","))
        .replace("@VERSION@", &version)
        .replace("@ROOT@", &var("CARGO_MANIFEST_DIR").unwrap().replace('\\', "/"));
    let out = Path::new(&var("OUT_DIR").unwrap()).join("app.rc");
    fs::write(&out, rc).unwrap();
    embed_resource::compile(&out, embed_resource::NONE).manifest_optional().unwrap();
}
