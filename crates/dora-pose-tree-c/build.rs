use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");

    let crate_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );
    let config_path = crate_dir.join("cbindgen.toml");
    let header_path = crate_dir.join("include").join("dora_pose_tree.h");

    let config = cbindgen::Config::from_file(&config_path)
        .unwrap_or_else(|err| panic!("failed to load {}: {err}", config_path.display()));

    let bindings = cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .unwrap_or_else(|err| panic!("cbindgen failed to generate dora_pose_tree.h: {err}"));

    let mut generated = Vec::new();
    bindings.write(&mut generated);

    let unchanged = fs::read(&header_path)
        .ok()
        .is_some_and(|existing| existing == generated);

    if !unchanged {
        if let Some(parent) = header_path.parent() {
            fs::create_dir_all(parent).unwrap_or_else(|err| {
                panic!("failed to create header dir {}: {err}", parent.display())
            });
        }
        fs::write(&header_path, &generated).unwrap_or_else(|err| {
            panic!("failed to write header {}: {err}", header_path.display())
        });
    }
}
