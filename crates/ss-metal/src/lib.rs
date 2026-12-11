//! Sharpsight's GPU work on Apple's Metal, for macOS: our own device and queue, buffers in
//! the memory the CPU and GPU share, and the kernels (`shaders/*.metal`, ported from
//! `ss-cuda`'s CUDA), compiled from source when first wanted.
//!
//! Kernels take one argument struct, as bytes, laid out as the CUDA kernels' are: buffers
//! appear in it by their GPU address, and each dispatch says which buffers it uses.
//! Elsewhere than macOS this crate is empty.

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::*;
#[cfg(target_os = "macos")]
pub mod deint;
#[cfg(target_os = "macos")]
pub mod interp;
#[cfg(target_os = "macos")]
pub mod luma;
#[cfg(target_os = "macos")]
pub mod nn;
#[cfg(target_os = "macos")]
pub mod upscale;
pub mod weights;
