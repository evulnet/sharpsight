//! Sharpsight: a video player that makes video look better as it plays.

// A window, not a console, on Windows; [`attach_console`] gives the commands that print
// somewhere to print when started from a terminal.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod audio;
mod auto;
mod bench;
mod crop;
mod deint;
mod demux;
mod engine;
mod enginetest;
mod export;
mod flowtest;
mod fonts;
mod instance;
#[cfg(not(target_os = "macos"))]
mod interop;
#[cfg(target_os = "macos")]
#[path = "interop_none.rs"]
mod interop;
mod panel;
mod player;
mod playlist;
mod refresh;
mod register;
mod render;
mod settings;
mod shortcuts;
mod shot;
mod source;
mod stats;
mod steady;
mod subs;
mod thumbs;
mod tracks;
mod update;
mod watch;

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
    Setup(Setup),
    /// Export a video enhanced, with the saved settings, without a window.
    Export(export::ExportCli),
    /// Time Video Super Resolution on a video's frames.
    Bench(bench::Bench),
    /// Play a file without a window, printing the performance readouts.
    #[command(hide = true)]
    EngineTest(enginetest::EngineTest),
    /// The GPU's optical flow hardware on known motion, timed, or saving a training set's flow.
    #[command(hide = true)]
    FlowTest(flowtest::FlowTest),
    /// Draw the window offscreen and save it as a PNG.
    #[command(hide = true)]
    Screenshot(app::Screenshot),
    /// Try VSR with each pixel format, to see which it takes.
    #[command(hide = true)]
    VsrProbe,
    /// List the displays' modes, and the refresh rate each frame rate would get.
    #[command(hide = true)]
    DisplayModes,
    /// Offer Sharpsight for video files (Open with, and Settings' default apps), for this
    /// user. The installer runs this.
    Register,
    /// Stop offering it.
    Unregister,
}

#[derive(clap::Args)]
struct Setup {
    /// NVIDIA's package, already downloaded (it's checked all the same).
    #[arg(long, value_name = "WHEEL")]
    from: Option<std::path::PathBuf>,
    /// Print where NVIDIA's package is and its SHA-256, a line each (for the installer).
    #[arg(long, hide = true, conflicts_with = "from")]
    wheel: bool,
}

/// Started from a terminal with nowhere else for output to go: print to that terminal.
/// (Output already redirected is left where it goes.) False if there's nowhere: started
/// from a shortcut.
#[cfg(windows)]
fn attach_console() -> bool {
    use std::ffi::c_void;
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn AttachConsole(pid: u32) -> i32;
    }
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    // SAFETY: plain calls; a null handle means there's none.
    unsafe {
        if GetStdHandle(STD_OUTPUT_HANDLE).is_null() && GetStdHandle(STD_ERROR_HANDLE).is_null() {
            return AttachConsole(ATTACH_PARENT_PROCESS) != 0;
        }
    }
    true
}

/// Sharpsight's own crates in detail, the libraries it uses less so.
const VERBOSE: &str = "info,sharpsight=debug,sharpsight_media=debug,sharpsight_audio=debug,sharpsight_vfx=debug,\
                       sharpsight_cuda=debug,sharpsight_subs=debug";

/// The player's log, in the settings folder: `sharpsight.log`, started afresh each run,
/// with the run before's kept as `sharpsight.old.log` (something that went wrong is often
/// only told of after a restart). None if it can't be made.
fn log_file() -> Option<std::fs::File> {
    let dir = settings::config_dir();
    std::fs::create_dir_all(&dir).ok()?;
    let (log, old) = (dir.join("sharpsight.log"), dir.join("sharpsight.old.log"));
    let _ = std::fs::remove_file(&old);
    let _ = std::fs::rename(&log, &old);
    std::fs::File::create(log).ok()
}

fn main() -> Result<()> {
    #[cfg(windows)]
    let console = attach_console();
    #[cfg(not(windows))]
    let console = true;
    let cli = Cli::parse();
    // A video opened from elsewhere goes to the window already open, if there's one (and
    // that's wanted): before the log's started, which would set aside that window's log.
    if cli.command.is_none()
        && let Some(f) = &cli.file
        && settings::Settings::load().open_here
        && instance::hand_off(f)
    {
        return Ok(());
    }
    // The player, started from a shortcut, has nowhere to show its log: it goes to a file,
    // in detail, for finding out what went wrong (this run's only; names of files masked).
    // (SHARPSIGHT_LOG_FILE=1 asks for it anyway, for testing it.)
    let to_file =
        cli.command.is_none() && !console || std::env::var_os("SHARPSIGHT_LOG_FILE").is_some_and(|v| v == "1");
    let file = if to_file { log_file() } else { None };
    let default = if cli.debug || file.is_some() { VERBOSE } else { "info" };
    let mut log = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default));
    if let Some(file) = file {
        log.target(env_logger::Target::Pipe(Box::new(watch::Masked::new(file))));
    }
    log.init();
    match cli.command {
        None => app::run(cli.file),
        Some(Command::Setup(Setup { wheel: true, .. })) => {
            let (url, sha256) =
                sharpsight_vfx::setup::wheel().ok_or_else(|| anyhow::anyhow!("not available for this system"))?;
            println!("{url}\n{sha256}");
            Ok(())
        }
        Some(Command::Setup(s)) => {
            let dir = sharpsight_vfx::setup::install(s.from.as_deref(), &|s| println!("{s}"))?;
            println!("in {}", dir.display());
            Ok(())
        }
        Some(Command::Bench(b)) => bench::run(b),
        Some(Command::Export(e)) => export::cli(e),
        Some(Command::EngineTest(t)) => enginetest::run(t),
        Some(Command::FlowTest(t)) => flowtest::run(t),
        Some(Command::Screenshot(s)) => app::screenshot(s),
        Some(Command::VsrProbe) => bench::probe(),
        Some(Command::DisplayModes) => refresh::list(),
        Some(Command::Register) if cfg!(feature = "store") => {
            anyhow::bail!("the Microsoft Store's Sharpsight is offered for video files by its package")
        }
        Some(Command::Register) => {
            register::register(&std::env::current_exe()?)?;
            println!("Sharpsight is offered for video files");
            Ok(())
        }
        Some(Command::Unregister) => {
            register::unregister()?;
            println!("Sharpsight is no longer offered for video files");
            Ok(())
        }
    }
}
