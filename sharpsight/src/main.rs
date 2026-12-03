//! Sharpsight: a video player that makes video look better as it plays.

mod app;
mod audio;
mod bench;
mod crop;
mod deint;
mod demux;
mod engine;
mod enginetest;
mod panel;
mod player;
mod render;
mod settings;
mod shortcuts;
mod shot;
mod source;
mod stats;
mod subs;
mod thumbs;
mod tracks;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about, args_conflicts_with_subcommands = true)]
struct Cli {
    /// Show debug messages.
    #[arg(long, global = true)]
    debug: bool,
    /// A video to play.
    file: Option<std::path::PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Download NVIDIA's Video Effects SDK (RTX Video Super Resolution), about 440 MB.
    Setup,
    /// Time Video Super Resolution on a video's frames.
    Bench(bench::Bench),
    /// Play a file without a window, printing the performance readouts.
    #[command(hide = true)]
    EngineTest(enginetest::EngineTest),
    /// Draw the window offscreen and save it as a PNG.
    #[command(hide = true)]
    Screenshot(app::Screenshot),
    /// Try VSR with each pixel format, to see which it takes.
    #[command(hide = true)]
    VsrProbe,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(if cli.debug {
        "debug"
    } else {
        "info"
    }))
    .init();
    match cli.command {
        None => app::run(cli.file),
        Some(Command::Setup) => {
            let dir = sharpsight_vfx::setup::install(&|s| println!("{s}"))?;
            println!("in {}", dir.display());
            Ok(())
        }
        Some(Command::Bench(b)) => bench::run(b),
        Some(Command::EngineTest(t)) => enginetest::run(t),
        Some(Command::Screenshot(s)) => app::screenshot(s),
        Some(Command::VsrProbe) => bench::probe(),
    }
}
