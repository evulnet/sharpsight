//! On Windows, the icon goes into the exe as a resource (Explorer's, and the window's).

fn main() {
    println!("cargo:rerun-if-changed=sharpsight.rc");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("sharpsight.rc", embed_resource::NONE).manifest_optional().unwrap();
    }
}
