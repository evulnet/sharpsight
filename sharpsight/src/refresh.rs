//! Matching the display's refresh rate to the video's in full screen, an option that's off by
//! default. For example, 23.976 fps plays at 23.976, 47.952 or 119.88 Hz, and 25 fps at 50 Hz.
//! Each frame is then on screen for the same number of refreshes, so a slow pan doesn't
//! judder the way 24 fps does at 60 Hz. The display goes back to its own rate when full
//! screen ends. (With G-Sync or FreeSync, variable refresh does the same without a switch.)

/// A display mode, as the system lists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    pub size: (u32, u32),
    pub bit_depth: u16,
    pub millihertz: u32,
}

/// The rate a listed refresh really runs at, in Hz. Windows lists the NTSC rates rounded down
/// to whole hertz (59 for 59.94, 23 for 23.976, 119 for 119.88); X11 lists them exactly.
pub fn hz(millihertz: u32) -> f64 {
    if millihertz.is_multiple_of(1000) {
        let up = millihertz / 1000 + 1;
        if up >= 24 && (up.is_multiple_of(12) || up.is_multiple_of(30)) {
            return up as f64 * 1000.0 / 1001.0;
        }
    }
    millihertz as f64 / 1000.0
}

/// How close a refresh rate has to be to a whole multiple of the frame rate: 0.05%. For
/// comparison, 60 Hz with 59.94 fps is 0.1% out, which repeats a frame every 17 seconds.
const TOLERANCE: f64 = 0.0005;

/// The refreshes per frame, if `hz` is a whole multiple of `fps`.
fn multiple(hz: f64, fps: f64) -> Option<u32> {
    let k = (hz / fps).round();
    (k >= 1.0 && ((hz - k * fps) / (k * fps)).abs() < TOLERANCE).then_some(k as u32)
}

/// The mode to switch to for `fps`, or None to leave the display at `desktop`'s rate, either
/// because that already fits or because no mode at the same size does. Of the modes that fit,
/// the highest rate wins, so the controls stay smooth too.
pub fn pick(fps: f64, desktop: Mode, modes: &[Mode]) -> Option<Mode> {
    if !(10.0..=240.0).contains(&fps) || multiple(hz(desktop.millihertz), fps).is_some() {
        return None;
    }
    modes
        .iter()
        .copied()
        .filter(|m| m.size == desktop.size && m.millihertz >= 23_000)
        .filter(|m| multiple(hz(m.millihertz), fps).is_some())
        .max_by_key(|m| (m.millihertz, m.bit_depth))
}

/// For the log and the panel: "23.976 Hz".
pub fn describe(millihertz: u32) -> String {
    let hz = hz(millihertz);
    if (hz - hz.round()).abs() < 0.0005 { format!("{hz:.0} Hz") } else { format!("{hz:.3} Hz") }
}

/// Lists each monitor's modes, and what would be picked for common frame rates, without
/// switching anything (the `display-modes` command).
pub fn list() -> anyhow::Result<()> {
    use winit::application::ApplicationHandler;
    use winit::event::WindowEvent;
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
    use winit::window::WindowId;

    struct Lister;
    impl ApplicationHandler for Lister {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            print_modes(el);
            // Polling, so Windows doesn't wait for a message that never comes before it exits.
            el.set_control_flow(ControlFlow::Poll);
            el.exit();
        }
        fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
    }
    EventLoop::new()?.run_app(&mut Lister)?;
    Ok(())
}

fn print_modes(el: &winit::event_loop::ActiveEventLoop) {
    for monitor in el.available_monitors() {
        let size = monitor.size();
        let Some(now) = monitor.refresh_rate_millihertz() else { continue };
        let desktop = Mode { size: (size.width, size.height), bit_depth: 32, millihertz: now };
        let modes: Vec<Mode> = monitor
            .video_modes()
            .map(|v| Mode {
                size: (v.size().width, v.size().height),
                bit_depth: v.bit_depth(),
                millihertz: v.refresh_rate_millihertz(),
            })
            .collect();
        let mut rates: Vec<u32> = modes.iter().filter(|m| m.size == desktop.size).map(|m| m.millihertz).collect();
        rates.sort_unstable();
        rates.dedup();
        let rates: Vec<String> = rates.into_iter().map(describe).collect();
        println!(
            "{}: {}x{} at {}; {} modes; at this size: {}",
            monitor.name().unwrap_or_default(),
            size.width,
            size.height,
            describe(now),
            modes.len(),
            rates.join(", ")
        );
        for fps in [24_000.0 / 1001.0, 24.0, 25.0, 30_000.0 / 1001.0, 50.0, 60_000.0 / 1001.0, 60.0] {
            let to = pick(fps, desktop, &modes).map_or("stays".into(), |m| describe(m.millihertz));
            println!("  {fps:.3} fps: {to}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILM: f64 = 24_000.0 / 1001.0;
    const NTSC: f64 = 30_000.0 / 1001.0;

    fn mode(hz: u32) -> Mode {
        Mode { size: (3840, 2160), bit_depth: 32, millihertz: hz * 1000 }
    }

    /// A TV's modes, as Windows lists them (whole hertz, NTSC rounded down).
    fn tv() -> Vec<Mode> {
        [23, 24, 25, 29, 30, 50, 59, 60, 119, 120].map(mode).to_vec()
    }

    #[test]
    fn windows_ntsc_rates_are_read_as_ntsc() {
        assert!((hz(59_000) - 59.94).abs() < 0.001);
        assert!((hz(23_000) - FILM).abs() < 1e-9);
        assert!((hz(119_000) - 119.88).abs() < 0.001);
        assert_eq!(hz(60_000), 60.0);
        assert_eq!(hz(144_000), 144.0);
        assert_eq!(hz(165_000), 165.0);
        // X11's are exact already.
        assert_eq!(hz(59_940), 59.94);
    }

    #[test]
    fn film_gets_the_highest_rate_that_fits() {
        assert_eq!(pick(FILM, mode(60), &tv()), Some(mode(119)));
        assert_eq!(pick(24.0, mode(60), &tv()), Some(mode(120)));
        // On X11: exact rates.
        let x11 = [23_976, 60_000, 59_940].map(|m| Mode { millihertz: m, ..mode(0) });
        assert_eq!(pick(FILM, mode(60), &x11), Some(x11[0]));
    }

    #[test]
    fn pal_and_ntsc() {
        assert_eq!(pick(25.0, mode(60), &tv()), Some(mode(50)));
        assert_eq!(pick(50.0, mode(60), &tv()), Some(mode(50)));
        assert_eq!(pick(NTSC, mode(60), &tv()), Some(mode(119)));
        assert_eq!(pick(59.94, mode(60), &tv()), Some(mode(119)));
    }

    #[test]
    fn a_rate_that_already_fits_is_left_alone() {
        assert_eq!(pick(30.0, mode(60), &tv()), None);
        assert_eq!(pick(24.0, mode(144), &[mode(144), mode(120)]), None);
        assert_eq!(pick(60.0, mode(120), &tv()), None);
    }

    #[test]
    fn nothing_fits_or_nothing_sensible() {
        // A monitor with only 60 and 144: 25 fps has nothing to go to.
        assert_eq!(pick(25.0, mode(60), &[mode(60), mode(144)]), None);
        // Other sizes don't count.
        let small = Mode { size: (1920, 1080), ..mode(50) };
        assert_eq!(pick(25.0, mode(60), &[mode(60), small]), None);
        // An unknown or silly frame rate.
        assert_eq!(pick(0.0, mode(60), &tv()), None);
        assert_eq!(pick(1000.0, mode(60), &tv()), None);
        // 60 Hz isn't close enough for 59.94 fps, nor 24 for 23.976.
        assert_eq!(pick(FILM, mode(60), &[mode(24), mode(60)]), None);
    }

    #[test]
    fn the_deeper_mode_wins_a_tie() {
        let shallow = Mode { bit_depth: 16, ..mode(50) };
        assert_eq!(pick(25.0, mode(60), &[shallow, mode(50)]), Some(mode(50)));
    }

    #[test]
    fn described() {
        assert_eq!(describe(23_000), "23.976 Hz");
        assert_eq!(describe(50_000), "50 Hz");
        assert_eq!(describe(59_940), "59.940 Hz");
    }
}
