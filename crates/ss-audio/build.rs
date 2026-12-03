//! Compiles the vendored Signalsmith Stretch (header-only C++) behind a small C interface.

fn main() {
    println!("cargo::rerun-if-changed=cpp/stretch.cpp");
    println!("cargo::rerun-if-changed=vendor");
    cc::Build::new()
        .cpp(true)
        .std("c++14")
        .file("cpp/stretch.cpp")
        .include("vendor")
        // It runs on the audio thread and is ~10x slower unoptimised, so always optimise,
        // even in debug builds.
        .opt_level(2)
        .debug(false)
        .warnings(false)
        .define("_USE_MATH_DEFINES", None)
        .compile("ss_stretch");
}
