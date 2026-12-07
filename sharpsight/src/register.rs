//! Offering Sharpsight for video files on Windows: under "Open with", and as a choice in
//! Settings' default apps, for this user only (HKEY_CURRENT_USER, no admin). Windows doesn't
//! let programs make themselves the default; the user picks it there.

/// The extensions offered for.
#[cfg_attr(not(windows), allow(dead_code))]
pub const EXTENSIONS: &[&str] = &[
    "3g2", "3gp", "asf", "avi", "divx", "flv", "m2t", "m2ts", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "mts", "ogm",
    "ogv", "rm", "rmvb", "ts", "vob", "webm", "wmv", "y4m",
];

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::path::Path;

    use anyhow::{Result, bail};

    use super::EXTENSIONS;

    type Hkey = *mut c_void;
    const HKEY_CURRENT_USER: Hkey = 0x8000_0001u32 as i32 as isize as Hkey;
    const KEY_ALL_ACCESS: u32 = 0xF003F;
    const KEY_READ: u32 = 0x20019;
    const REG_SZ: u32 = 1;
    const ERROR_FILE_NOT_FOUND: i32 = 2;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegCreateKeyExW(
            key: Hkey,
            sub: *const u16,
            reserved: u32,
            class: *const u16,
            options: u32,
            sam: u32,
            security: *const c_void,
            result: *mut Hkey,
            disposition: *mut u32,
        ) -> i32;
        fn RegOpenKeyExW(key: Hkey, sub: *const u16, options: u32, sam: u32, result: *mut Hkey) -> i32;
        fn RegSetValueExW(key: Hkey, name: *const u16, reserved: u32, kind: u32, data: *const u8, len: u32) -> i32;
        fn RegQueryValueExW(
            key: Hkey,
            name: *const u16,
            reserved: *mut u32,
            kind: *mut u32,
            data: *mut u8,
            len: *mut u32,
        ) -> i32;
        fn RegDeleteValueW(key: Hkey, name: *const u16) -> i32;
        fn RegDeleteTreeW(key: Hkey, sub: *const u16) -> i32;
        fn RegCloseKey(key: Hkey) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentApplicationUserModelId(len: *mut u32, id: *mut u16) -> i32;
    }

    /// The app's id in its package (the Store's install), or None when it isn't packaged.
    fn package_app_id() -> Option<String> {
        let mut buf = [0u16; 256];
        let mut len = buf.len() as u32;
        // SAFETY: `buf` holds `len` u16s; it's written, with its length, on success.
        let r = unsafe { GetCurrentApplicationUserModelId(&mut len, buf.as_mut_ptr()) };
        (r == 0 && len > 1).then(|| String::from_utf16_lossy(&buf[..len as usize - 1]))
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHChangeNotify(event: i32, flags: u32, a: *const c_void, b: *const c_void);
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    /// An open key under HKEY_CURRENT_USER.
    struct Key(Hkey);

    impl Drop for Key {
        fn drop(&mut self) {
            // SAFETY: ours, open.
            unsafe { RegCloseKey(self.0) };
        }
    }

    impl Key {
        fn create(path: &str) -> Result<Key> {
            let mut k = std::ptr::null_mut();
            // SAFETY: a valid path and out-pointer.
            let r = unsafe {
                RegCreateKeyExW(
                    HKEY_CURRENT_USER,
                    wide(path).as_ptr(),
                    0,
                    std::ptr::null(),
                    0,
                    KEY_ALL_ACCESS,
                    std::ptr::null(),
                    &mut k,
                    std::ptr::null_mut(),
                )
            };
            if r != 0 {
                bail!("couldn't write HKEY_CURRENT_USER\\{path} (error {r})");
            }
            Ok(Key(k))
        }

        fn open(path: &str, sam: u32) -> Option<Key> {
            let mut k = std::ptr::null_mut();
            // SAFETY: a valid path and out-pointer.
            let r = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, wide(path).as_ptr(), 0, sam, &mut k) };
            (r == 0).then_some(Key(k))
        }

        /// Sets a string value (`""`: the key's default).
        fn set(&self, name: &str, value: &str) -> Result<()> {
            let v = wide(value);
            // SAFETY: our key; the data's `v`, its length in bytes with the terminator.
            let r = unsafe {
                RegSetValueExW(self.0, wide(name).as_ptr(), 0, REG_SZ, v.as_ptr().cast(), (v.len() * 2) as u32)
            };
            if r != 0 {
                bail!("couldn't set a registry value (error {r})");
            }
            Ok(())
        }

        fn get(&self, name: &str) -> Option<String> {
            let mut buf = vec![0u16; 2048];
            let mut len = (buf.len() * 2) as u32;
            let mut kind = 0;
            // SAFETY: our key; `buf` holds `len` bytes.
            let r = unsafe {
                RegQueryValueExW(
                    self.0,
                    wide(name).as_ptr(),
                    std::ptr::null_mut(),
                    &mut kind,
                    buf.as_mut_ptr().cast(),
                    &mut len,
                )
            };
            if r != 0 || kind != REG_SZ {
                return None;
            }
            buf.truncate(len as usize / 2);
            while buf.last() == Some(&0) {
                buf.pop();
            }
            Some(String::from_utf16_lossy(&buf))
        }

        fn delete_value(&self, name: &str) {
            // SAFETY: our key; a missing value's fine.
            unsafe { RegDeleteValueW(self.0, wide(name).as_ptr()) };
        }
    }

    fn delete_tree(path: &str) -> Result<()> {
        // SAFETY: a valid path under our hive.
        let r = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, wide(path).as_ptr()) };
        if r != 0 && r != ERROR_FILE_NOT_FOUND {
            bail!("couldn't remove HKEY_CURRENT_USER\\{path} (error {r})");
        }
        Ok(())
    }

    const PROG_ID: &str = "Sharpsight.Video";
    const CLASSES: &str = r"Software\Classes";
    const CAPABILITIES: &str = r"Software\Sharpsight\Capabilities";
    const APP_NAME: &str = "Sharpsight";

    fn open_command(exe: &Path) -> String {
        format!("\"{}\" \"%1\"", exe.display())
    }

    /// Windows told file types changed, so Explorer looks again.
    fn tell_explorer() {
        const SHCNE_ASSOCCHANGED: i32 = 0x0800_0000;
        // SAFETY: a plain notification, without items.
        unsafe { SHChangeNotify(SHCNE_ASSOCCHANGED, 0, std::ptr::null(), std::ptr::null()) };
    }

    /// Offers `exe` for video files.
    pub fn register(exe: &Path) -> Result<()> {
        let command = open_command(exe);
        let icon = format!("\"{}\",0", exe.display());

        let prog = Key::create(&format!(r"{CLASSES}\{PROG_ID}"))?;
        prog.set("", "Video")?;
        prog.set("FriendlyTypeName", "Video")?;
        Key::create(&format!(r"{CLASSES}\{PROG_ID}\DefaultIcon"))?.set("", &icon)?;
        Key::create(&format!(r"{CLASSES}\{PROG_ID}\shell\open\command"))?.set("", &command)?;

        let app = format!(r"{CLASSES}\Applications\sharpsight.exe");
        Key::create(&app)?.set("FriendlyAppName", APP_NAME)?;
        Key::create(&format!(r"{app}\shell\open\command"))?.set("", &command)?;
        let types = Key::create(&format!(r"{app}\SupportedTypes"))?;

        let caps = Key::create(CAPABILITIES)?;
        caps.set("ApplicationName", APP_NAME)?;
        caps.set("ApplicationDescription", "A video player that makes video look better as it plays")?;
        caps.set("ApplicationIcon", &icon)?;
        let assoc = Key::create(&format!(r"{CAPABILITIES}\FileAssociations"))?;

        for ext in EXTENSIONS {
            Key::create(&format!(r"{CLASSES}\.{ext}\OpenWithProgids"))?.set(PROG_ID, "")?;
            types.set(&format!(".{ext}"), "")?;
            assoc.set(&format!(".{ext}"), PROG_ID)?;
        }
        Key::create(r"Software\RegisteredApplications")?.set(APP_NAME, CAPABILITIES)?;
        tell_explorer();
        Ok(())
    }

    /// Takes back what [`register`] did (leaving whatever's the default to Windows).
    pub fn unregister() -> Result<()> {
        if let Some(k) = Key::open(r"Software\RegisteredApplications", KEY_ALL_ACCESS) {
            k.delete_value(APP_NAME);
        }
        for ext in EXTENSIONS {
            if let Some(k) = Key::open(&format!(r"{CLASSES}\.{ext}\OpenWithProgids"), KEY_ALL_ACCESS) {
                k.delete_value(PROG_ID);
            }
        }
        delete_tree(r"Software\Sharpsight")?;
        delete_tree(&format!(r"{CLASSES}\Applications\sharpsight.exe"))?;
        delete_tree(&format!(r"{CLASSES}\{PROG_ID}"))?;
        tell_explorer();
        Ok(())
    }

    /// Offered for video files, by this exe.
    pub fn registered(exe: &Path) -> bool {
        Key::open(&format!(r"{CLASSES}\{PROG_ID}\shell\open\command"), KEY_READ)
            .and_then(|k| k.get(""))
            .is_some_and(|c| c.eq_ignore_ascii_case(&open_command(exe)))
    }

    /// Opens Settings at Sharpsight's default apps page (Windows 11; the general page on 10).
    pub fn open_default_apps() {
        // Installed from the Store, Sharpsight's the package's app, known by its id.
        let url = match package_app_id() {
            Some(id) => format!("ms-settings:defaultapps?registeredAUMID={id}"),
            None => format!("ms-settings:defaultapps?registeredAppUser={APP_NAME}"),
        };
        let mut c = std::process::Command::new("explorer.exe");
        c.arg(url);
        let _ = c.spawn();
    }
}

#[cfg(windows)]
pub use imp::{open_default_apps, register, registered, unregister};

#[cfg(not(windows))]
mod imp {
    use std::path::Path;

    use anyhow::{Result, bail};

    pub fn register(_: &Path) -> Result<()> {
        bail!("only on Windows (elsewhere, the desktop file does this)")
    }

    pub fn unregister() -> Result<()> {
        Ok(())
    }

    pub fn registered(_: &Path) -> bool {
        false
    }

    pub fn open_default_apps() {}
}

#[cfg(not(windows))]
pub use imp::{open_default_apps, register, registered, unregister};
