//! Videos opened from outside (from the file manager, say) while Sharpsight's open: played
//! in the window that's open, if that's the setting, rather than a new one.
//!
//! The window that's open listens on the loopback address, at a port it writes to a file
//! in the settings folder with a key made up afresh each run; another Sharpsight started
//! with a file sends that key and the file's path, and if it's taken, quits.

use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

use winit::event_loop::EventLoopProxy;

use crate::app::Wake;

fn file() -> PathBuf {
    crate::settings::config_dir().join("window.txt")
}

/// The open window, listening. Its file goes when it does.
pub struct Listener {
    key: String,
}

impl Drop for Listener {
    fn drop(&mut self) {
        // Only if it's still this window's (a later one's may have taken over).
        if std::fs::read_to_string(file()).is_ok_and(|s| s.split_whitespace().nth(1) == Some(self.key.as_str())) {
            let _ = std::fs::remove_file(file());
        }
    }
}

/// A key no one else knows: from the standard library's randomly seeded hashing.
fn new_key() -> String {
    let mut parts = [0u64; 2];
    for (i, p) in parts.iter_mut().enumerate() {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_usize(i);
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        h.write_u32(std::process::id());
        *p = h.finish();
    }
    format!("{:016x}{:016x}", parts[0], parts[1])
}

/// Starts listening for files opened elsewhere, each sent on to the window as `Wake::Open`.
pub fn listen(proxy: EventLoopProxy<Wake>) -> Option<Listener> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).ok()?;
    let port = listener.local_addr().ok()?.port();
    let key = new_key();
    let path = file();
    let _ = std::fs::create_dir_all(path.parent()?);
    let temp = path.with_extension("tmp");
    std::fs::write(&temp, format!("{port} {key}\n")).ok()?;
    std::fs::rename(&temp, &path).ok()?;
    let want = key.clone();
    std::thread::Builder::new()
        .name("window-listener".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                if let Some(p) = take(stream, &want) {
                    log::info!("a file opened elsewhere, to play here");
                    if proxy.send_event(Wake::Open(p)).is_err() {
                        return;
                    }
                }
            }
        })
        .ok()?;
    Some(Listener { key })
}

/// What's sent: the key, then the path, a line each. The answer: "ok".
fn take(stream: TcpStream, key: &str) -> Option<PathBuf> {
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    let mut lines = BufReader::new(stream.try_clone().ok()?).take(64 * 1024).lines();
    let sent_key = lines.next()?.ok()?;
    if sent_key.trim() != key {
        log::warn!("something without the window's key asked it to open a file");
        return None;
    }
    let path = PathBuf::from(lines.next()?.ok()?);
    let mut stream = stream;
    stream.write_all(b"ok\n").ok()?;
    Some(path)
}

/// Sends `path` to the window that's open. True if it's taken it (so this one needn't
/// open), false if there's none (or it didn't answer).
pub fn hand_off(path: &Path) -> bool {
    let Some(text) = std::path::absolute(path).ok().and_then(|p| p.to_str().map(str::to_owned)) else {
        return false;
    };
    let Ok(found) = std::fs::read_to_string(file()) else { return false };
    let mut parts = found.split_whitespace();
    let (Some(Ok(port)), Some(key)) = (parts.next().map(str::parse::<u16>), parts.next()) else { return false };
    let at = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut stream) = TcpStream::connect_timeout(&at, Duration::from_millis(500)) else { return false };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    allow_to_come_forward();
    if stream.write_all(format!("{key}\n{text}\n").as_bytes()).is_err() {
        return false;
    }
    let mut answer = String::new();
    BufReader::new(stream).read_line(&mut answer).is_ok() && answer.trim() == "ok"
}

/// Windows only lets the program the user's using bring a window forward: this one was
/// just started by them, so it lets the open window come forward.
#[cfg(windows)]
fn allow_to_come_forward() {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn AllowSetForegroundWindow(pid: u32) -> i32;
    }
    const ASFW_ANY: u32 = u32::MAX;
    // SAFETY: a plain call.
    unsafe {
        AllowSetForegroundWindow(ASFW_ANY);
    }
}

#[cfg(not(windows))]
fn allow_to_come_forward() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_differ() {
        let (a, b) = (new_key(), new_key());
        assert_eq!(a.len(), 32);
        assert_ne!(a, b);
    }

    #[test]
    fn a_file_is_taken_with_the_key_only() {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let at = l.local_addr().unwrap();
        let send = |text: &'static str| {
            std::thread::spawn(move || {
                let mut s = TcpStream::connect(at).unwrap();
                s.write_all(text.as_bytes()).unwrap();
                let mut answer = String::new();
                let _ = BufReader::new(s).read_line(&mut answer);
                answer
            })
        };
        let t = send("secret\n/videos/a.mp4\n");
        let (stream, _) = l.accept().unwrap();
        assert_eq!(take(stream, "secret"), Some(PathBuf::from("/videos/a.mp4")));
        assert_eq!(t.join().unwrap().trim(), "ok");
        let t = send("wrong\n/videos/a.mp4\n");
        let (stream, _) = l.accept().unwrap();
        assert_eq!(take(stream, "secret"), None);
        assert_eq!(t.join().unwrap(), "");
    }
}
