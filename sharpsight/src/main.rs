//! Sharpsight: a video player that makes video look better as it plays.

mod bench;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Show debug messages.
    #[arg(long, global = true)]
    debug: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download NVIDIA's Video Effects SDK (RTX Video Super Resolution), about 440 MB.
    Setup,
    /// Time Video Super Resolution on a video's frames.
    Bench(bench::Bench),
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
        Command::Setup => {
            let dir = sharpsight_vfx::setup::install(&|s| println!("{s}"))?;
            println!("in {}", dir.display());
            Ok(())
        }
        Command::Bench(b) => bench::run(b),
    }
}
